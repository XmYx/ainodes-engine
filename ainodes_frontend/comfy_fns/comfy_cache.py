"""Output cache for adapted ComfyUI nodes.

Why not reuse `comfy_execution.caching` directly: its `BasicCache` subclasses
are built around a `DynamicPrompt` - a frozen prompt dict with string node ids
and link tuples, produced by the web UI and consumed once per queued prompt.
aiNodes has a live, mutable `QGraphicsScene` graph instead, with no prompt to
freeze. What *is* worth reusing is the **key**: ComfyUI decides a node's
identity from its class, its `IS_CHANGED` value, its literal inputs and the
ordered signatures of its ancestors, and that logic is reproduced here against
the aiNodes graph (see `CacheKeySetInputSignature` in ComfyUI).

Getting this right is what makes loaders stop re-reading checkpoints from
disk: the loader's outputs - the `ModelPatcher` objects - stay in this cache,
so `comfy.model_management` goes on managing the same objects it would inside
ComfyUI, keeping them resident and evicting them under pressure. That is the
model cache; this is the output cache that keeps it reachable.
"""
import itertools
import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

MISS = object()


class Unhashable:
    """Stands in for a value that cannot take part in a key.

    Same trick ComfyUI uses: NaN never equals itself, so a node whose inputs
    contain one of these can never produce a cache hit.
    """

    def __init__(self):
        self.value = float("NaN")

    def __repr__(self):
        return "<unhashable>"


def to_hashable(obj):
    """ComfyUI's `to_hashable`, kept behaviour-identical on purpose."""
    if isinstance(obj, (int, float, str, bool, bytes, type(None))):
        return obj
    if isinstance(obj, Mapping):
        try:
            items = sorted(obj.items())
        except TypeError:
            items = list(obj.items())
        return frozenset((to_hashable(k), to_hashable(v)) for k, v in items)
    if isinstance(obj, Sequence):
        return frozenset(zip(itertools.count(), [to_hashable(i) for i in obj]))
    return Unhashable()


class OutputCache:
    """Keyed on an input signature, optionally bounded like `--cache-lru`."""

    def __init__(self, max_entries=0):
        self.max_entries = int(max_entries or 0)
        self._entries = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # ------------------------------------------------------------- key making
    def signature(self, node):
        """The cache key for an aiNodes node, ancestors included."""
        ancestors, order = self._ordered_ancestry(node)
        signature = [self._immediate_signature(node, order)]
        for ancestor in ancestors:
            signature.append(self._immediate_signature(ancestor, order))
        try:
            return to_hashable(signature)
        except Exception as exc:
            logger.debug("could not build a cache key for %s: %s", node, exc)
            return Unhashable()

    def _immediate_signature(self, node, ancestor_order):
        description = getattr(node, "comfy_description", None)
        class_type = getattr(node, "comfy_key", None) or type(node).__name__

        parts = [class_type, _is_changed_value(node)]

        if _needs_node_id(node, description):
            parts.append(str(node.id))

        for name, value in sorted(_widget_values(node).items()):
            parts.append((name, value))

        for index, port in enumerate(_ports(description)):
            upstream = _upstream(node, index)
            if upstream is None:
                parts.append((port, None))
                continue
            ancestor, socket_index = upstream
            parts.append((port, ("ANCESTOR",
                                 ancestor_order.get(id(ancestor), -1),
                                 socket_index)))
        return parts

    def _ordered_ancestry(self, node):
        ancestors = []
        order = {}
        self._walk_ancestry(node, ancestors, order)
        return ancestors, order

    def _walk_ancestry(self, node, ancestors, order):
        description = getattr(node, "comfy_description", None)
        for index in range(len(_ports(description))):
            upstream = _upstream(node, index)
            if upstream is None:
                continue
            ancestor, _socket = upstream
            if id(ancestor) in order:
                continue
            ancestors.append(ancestor)
            order[id(ancestor)] = len(ancestors) - 1
            self._walk_ancestry(ancestor, ancestors, order)

    # ------------------------------------------------------------- the store
    def get(self, key):
        if isinstance(key, Unhashable):
            self.misses += 1
            return MISS
        try:
            entry = self._entries[key]
        except (KeyError, TypeError):
            self.misses += 1
            return MISS
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def set(self, key, values, ui=None):
        if isinstance(key, Unhashable):
            return False
        try:
            self._entries[key] = (values, ui)
            self._entries.move_to_end(key)
        except TypeError:
            return False
        self._evict()
        return True

    def _evict(self):
        if not self.max_entries:
            return
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clean_unused(self, live_keys):
        """Drop entries no live node would ask for.

        ComfyUI calls the equivalent after every prompt; aiNodes calls it when
        a graph run finishes, which is what keeps cached GPU tensors from
        accumulating across edits.
        """
        live = set()
        for key in live_keys:
            if not isinstance(key, Unhashable):
                live.add(key)
        removed = 0
        for key in list(self._entries):
            if key not in live:
                del self._entries[key]
                removed += 1
        if removed:
            logger.debug("output cache: dropped %d stale entries", removed)
        return removed

    def clear(self):
        count = len(self._entries)
        self._entries.clear()
        return count

    def __len__(self):
        return len(self._entries)

    def stats(self):
        total = self.hits + self.misses
        rate = (self.hits / total * 100.0) if total else 0.0
        return (f"output cache: {len(self._entries)} entries, "
                f"{self.hits} hits / {self.misses} misses ({rate:.0f}%)"
                + (f", {self.evictions} evicted" if self.evictions else ""))


#: The process-wide cache, created by :func:`configure`.
cache = OutputCache()


def configure(max_entries=0):
    global cache
    cache = OutputCache(max_entries=max_entries)
    return cache


# ------------------------------------------------------------------- helpers

def _ports(description):
    if description is None:
        return []
    return [port.name for port in description.ports]


def _upstream(node, index):
    """``(ancestor_node, socket_index)`` for input ``index``, or ``None``."""
    try:
        result = node.getInput(index)
    except Exception:
        return None
    if not result:
        return None
    try:
        ancestor, socket_index = result
    except (TypeError, ValueError):
        return None
    if ancestor is None:
        return None
    return ancestor, socket_index


def _widget_values(node):
    description = getattr(node, "comfy_description", None)
    content = getattr(node, "content", None)
    if description is None or content is None:
        return {}
    reader = getattr(content, "read_comfy_values", None)
    if reader is None:
        return {}
    try:
        values = dict(reader(description.widgets))
    except Exception:
        return {}
    for extra in getattr(node, "comfy_js_widgets", None) or ():
        widget = getattr(content, extra["name"], None)
        if widget is None:
            continue
        try:
            values[extra["name"]] = content.read_widget(widget)
        except Exception:
            pass
    return values


def _needs_node_id(node, description):
    """Nodes ComfyUI refuses to share a cache entry between."""
    node_class = getattr(node, "comfy_description", None)
    node_class = node_class.node_class if node_class is not None else None
    if node_class is not None and getattr(node_class, "NOT_IDEMPOTENT", False):
        return True
    if description is not None and "UNIQUE_ID" in set(description.hidden.values()):
        return True
    return False


def _is_changed_value(node):
    """``IS_CHANGED`` / ``fingerprint_inputs``, as ComfyUI feeds the key.

    ComfyUI deliberately passes only the node's own inputs here and never
    cached upstream outputs, and treats a raised exception as "always changed"
    by substituting NaN.
    """
    description = getattr(node, "comfy_description", None)
    if description is None:
        return False
    node_class = description.node_class

    name = None
    try:
        from comfy_api.internal import _ComfyNodeInternal, first_real_override

        if (isinstance(node_class, type) and issubclass(node_class, _ComfyNodeInternal)
                and first_real_override(node_class, "fingerprint_inputs") is not None):
            name = "fingerprint_inputs"
    except Exception:
        pass
    if name is None and hasattr(node_class, "IS_CHANGED"):
        name = "IS_CHANGED"
    if name is None:
        return False

    kwargs = dict(_widget_values(node))
    try:
        from .adapter_nodes.comfy_invoke import invoke

        values, _ui = invoke(node_class, kwargs, function_name=name,
                             expected_outputs=0)
        return to_hashable(list(values))
    except Exception as exc:
        logger.debug("IS_CHANGED failed for %s: %s", description.key, exc)
        return float("NaN")
