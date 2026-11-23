"""VRAM management and out-of-memory fallbacks, borrowed from ComfyUI's playbook.

ComfyUI survives tight VRAM with a handful of moves: a global VRAM state that
decides where weights live, `free_memory()` before a big allocation,
`soft_empty_cache()` between runs, and per-node retries at a smaller
granularity (tiled VAE, smaller batch).  aiNodes executes nodes itself, so it
has to make those moves itself - this module is where they live.

The ladder in :func:`run_with_fallback` is deliberately ordered cheapest-first:
evicting cached models costs a reload, splitting a batch costs wall clock, and
dropping the whole process into low-VRAM mode costs throughput for everything
that follows. Nothing here *prevents* an OOM; it makes one recoverable.
"""
import gc
import logging
import math

logger = logging.getLogger(__name__)

#: Set by :func:`init`.
_available = False
_mm = None

#: Nodes with a cheaper equivalent to fall back to, ComfyUI's own tiled paths.
#: ``extra`` is merged into the kwargs; keys the substitute does not declare are
#: dropped by comfy_invoke, so an over-broad default is harmless.
TILED_SUBSTITUTES = {
    "VAEDecode": ("VAEDecodeTiled", {"tile_size": 512, "overlap": 64,
                                     "temporal_size": 64, "temporal_overlap": 8}),
    "VAEEncode": ("VAEEncodeTiled", {"tile_size": 512, "overlap": 64,
                                     "temporal_size": 64, "temporal_overlap": 8}),
}


def init():
    """Bind to ComfyUI's model_management once it is importable."""
    global _available, _mm
    if _available:
        return True
    try:
        import comfy.model_management as model_management

        _mm = model_management
        _available = True
    except Exception as exc:
        logger.debug("comfy.model_management unavailable: %s", exc)
        _available = False
    return _available


def available():
    return _available or init()


def oom_exception_types():
    """Exception classes that mean "out of memory" on this build."""
    types = []
    if available():
        candidate = getattr(_mm, "OOM_EXCEPTION", None)
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            types.append(candidate)
    try:
        import torch

        for name in ("OutOfMemoryError",):
            candidate = getattr(torch.cuda, name, None)
            if isinstance(candidate, type) and candidate not in types:
                types.append(candidate)
        candidate = getattr(torch, "OutOfMemoryError", None)
        if isinstance(candidate, type) and candidate not in types:
            types.append(candidate)
    except Exception:
        pass
    return tuple(types) or (RuntimeError,)


def is_oom(exc):
    """``True`` for a real OOM, including the ones that arrive as RuntimeError.

    ROCm and some XPU builds raise a plain ``RuntimeError`` whose message is
    the only thing identifying it, so the text is checked as well as the type.
    """
    if isinstance(exc, oom_exception_types()) and not isinstance(exc, RuntimeError):
        return True
    text = str(exc).lower()
    needles = ("out of memory", "cuda error: out of memory", "hip out of memory",
               "failed to allocate", "cublas_status_alloc_failed",
               "can't allocate memory", "insufficient memory")
    return any(needle in text for needle in needles)


# ------------------------------------------------------------------ VRAM state

VRAM_STATE_NAMES = {
    "novram": "NO_VRAM",
    "low": "LOW_VRAM",
    "lowvram": "LOW_VRAM",
    "medium": "NORMAL_VRAM",
    "normal": "NORMAL_VRAM",
    "normalvram": "NORMAL_VRAM",
    "high": "HIGH_VRAM",
    "highvram": "HIGH_VRAM",
    "gpu_only": "SHARED",
}


def vram_state():
    if not available():
        return "unknown"
    return getattr(_mm.vram_state, "name", str(_mm.vram_state))


def set_vram_state(name):
    """Move ComfyUI's global VRAM state, the way its CLI flags would.

    Returns the new state name, or ``None`` when the name is not recognised.
    """
    if not available():
        return None
    target = VRAM_STATE_NAMES.get(str(name).lower())
    if target is None:
        return None
    state = getattr(_mm.VRAMState, target, None)
    if state is None:
        return None
    if _mm.vram_state is state:
        return target
    logger.info("VRAM state %s -> %s", vram_state(), target)
    _mm.vram_state = state
    return target


def lower_vram_state():
    """Step down one notch. ``True`` when there was somewhere to step to."""
    ladder = ["HIGH_VRAM", "NORMAL_VRAM", "LOW_VRAM", "NO_VRAM"]
    current = vram_state()
    if current not in ladder:
        return False
    index = ladder.index(current)
    if index >= len(ladder) - 1:
        return False
    return set_vram_state(ladder[index + 1].lower()) is not None


# ------------------------------------------------------------------- reporting

def device():
    if not available():
        return None
    try:
        return _mm.get_torch_device()
    except Exception:
        return None


def free_memory_bytes():
    if not available():
        return None
    try:
        return int(_mm.get_free_memory(device()))
    except Exception:
        return None


def describe_memory():
    """One line for the console: free / total on the compute device."""
    if not available():
        return "memory: comfy.model_management unavailable"
    free = free_memory_bytes()
    try:
        total = int(_mm.get_total_memory(device()))
    except Exception:
        total = None
    loaded = len(getattr(_mm, "current_loaded_models", []) or [])
    parts = [f"vram_state={vram_state()}"]
    if free is not None and total:
        parts.append(f"free={free / 2**30:.2f}GiB/{total / 2**30:.2f}GiB")
    elif free is not None:
        parts.append(f"free={free / 2**30:.2f}GiB")
    parts.append(f"models_loaded={loaded}")
    return "memory: " + " ".join(parts)


# -------------------------------------------------------------------- actions

def soft_empty_cache(force=False):
    if available():
        try:
            _mm.soft_empty_cache(force)
            return True
        except Exception:
            pass
    try:
        from ainodes_frontend.base import device as device_helper

        device_helper.empty_cache()
        return True
    except Exception:
        return False


def free_for(memory_required, keep_loaded=()):
    """Ask ComfyUI to evict loaded models until ``memory_required`` fits."""
    if not available():
        return False
    try:
        _mm.free_memory(int(memory_required), device(), keep_loaded=list(keep_loaded))
        return True
    except Exception as exc:
        logger.debug("free_memory failed: %s", exc)
        return False


def unload_all():
    if not available():
        return False
    try:
        _mm.unload_all_models()
        soft_empty_cache(force=True)
        gc.collect()
        return True
    except Exception as exc:
        logger.debug("unload_all_models failed: %s", exc)
        return False


def cleanup_models():
    """Drop models nothing references any more (ComfyUI does this per prompt)."""
    if not available():
        return False
    for name in ("cleanup_models_gc", "cleanup_models"):
        function = getattr(_mm, name, None)
        if function is None:
            continue
        try:
            function()
        except TypeError:
            try:
                function(keep_clone_weights_loaded=True)
            except Exception:
                pass
        except Exception:
            pass
    return True


# ------------------------------------------------------------- size estimation

def tensor_bytes(value):
    """Rough byte size of a tensor / latent dict / list of them."""
    try:
        import torch
    except Exception:
        return 0

    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def estimate_required(kwargs, factor=3.0, floor=256 * 2**20):
    """A deliberately crude "how much headroom should we ask for".

    ComfyUI computes this per model from the real module sizes; aiNodes calls
    arbitrary nodes, so the only thing available generically is the size of the
    inputs. ``factor`` covers the output plus intermediates.
    """
    total = sum(tensor_bytes(value) for value in kwargs.values())
    return int(max(floor, total * factor))


# ------------------------------------------------------------ batch splitting

def _batch_size(value):
    try:
        import torch
    except Exception:
        return None
    if isinstance(value, torch.Tensor) and value.ndim >= 3:
        return int(value.shape[0])
    if isinstance(value, dict) and "samples" in value:
        samples = value["samples"]
        if isinstance(samples, torch.Tensor) and samples.ndim >= 3:
            return int(samples.shape[0])
    return None


def splittable_batch(kwargs):
    """The common batch size across batched inputs, or ``None``.

    Only splits when every batched input agrees, otherwise a node that pairs a
    batch with a single conditioning would be sliced wrongly.
    """
    sizes = {name: _batch_size(value) for name, value in kwargs.items()}
    sizes = {name: size for name, size in sizes.items() if size and size > 1}
    if not sizes:
        return None
    distinct = set(sizes.values())
    if len(distinct) != 1:
        return None
    return sizes


def _slice_value(value, start, stop):
    try:
        import torch
    except Exception:
        return value
    if isinstance(value, torch.Tensor):
        return value[start:stop]
    if isinstance(value, dict) and "samples" in value:
        out = dict(value)
        total = value["samples"].shape[0]
        out["samples"] = value["samples"][start:stop]
        mask = out.get("noise_mask")
        if isinstance(mask, torch.Tensor) and mask.shape[0] == total:
            out["noise_mask"] = mask[start:stop]
        # ComfyUI derives each latent's noise from its position in the batch
        # (comfy.sample.prepare_noise). A slice must carry its absolute
        # indices, or every chunk is noised as if it were items 0..k and a
        # split KSampler returns duplicate images.
        existing = value.get("batch_index")
        if existing is not None and len(existing) == total:
            out["batch_index"] = list(existing[start:stop])
        else:
            out["batch_index"] = list(range(start, stop))
        return out
    return value


def split_kwargs(kwargs, batched_names, start, stop):
    out = dict(kwargs)
    for name in batched_names:
        out[name] = _slice_value(kwargs[name], start, stop)
    return out


def merge_chunk_outputs(chunks, drop_batch_index=False):
    """Concatenate the per-chunk result tuples back into one.

    ``drop_batch_index`` removes the indices the slicer added, when the
    original input had none, so the merged latent looks like an unsplit run.
    """
    import torch

    if not chunks:
        return ()
    width = max(len(chunk) for chunk in chunks)
    merged = []
    for index in range(width):
        values = [chunk[index] for chunk in chunks if index < len(chunk)]
        values = [value for value in values if value is not None]
        if not values:
            merged.append(None)
        elif isinstance(values[0], torch.Tensor):
            merged.append(torch.cat(values, dim=0))
        elif isinstance(values[0], dict) and "samples" in values[0]:
            out = dict(values[0])
            out["samples"] = torch.cat([value["samples"] for value in values], dim=0)
            indices = [value.get("batch_index") for value in values]
            if drop_batch_index or any(index is None for index in indices):
                out.pop("batch_index", None)
            else:
                out["batch_index"] = [i for index in indices for i in index]
            masks = [value.get("noise_mask") for value in values]
            if all(isinstance(mask, torch.Tensor) for mask in masks):
                out["noise_mask"] = torch.cat(masks, dim=0)
            merged.append(out)
        elif isinstance(values[0], list):
            flat = []
            for value in values:
                flat.extend(value)
            merged.append(flat)
        else:
            # Not concatenable (a model, a string, a VAE): the first chunk's
            # value is the same object every chunk produced.
            merged.append(values[0])
    return tuple(merged)


# ------------------------------------------------------------------ the ladder

class OutOfMemory(RuntimeError):
    """Raised when every fallback has been tried."""


def run_with_fallback(call, kwargs, node_title="node", expected_outputs=0,
                      substitute=None, allow_batch_split=True,
                      min_chunk=1, on_step=None):
    """Run ``call(kwargs)`` and climb the fallback ladder on an OOM.

    ``call`` takes the keyword dict and returns ``(values, ui)``.
    ``substitute`` is an optional ``(name, extra_kwargs, call)`` for a cheaper
    equivalent node, used before the process-wide measures.
    ``on_step`` is called with a short string before each retry, so the UI and
    console can say what is being tried.
    """
    def announce(message):
        logger.info("[%s] %s", node_title, message)
        if on_step is not None:
            try:
                on_step(message)
            except Exception:
                pass

    required = estimate_required(kwargs)
    attempts = []

    # 0 - as asked, after asking ComfyUI to make room the way it would itself
    free_for(required)
    try:
        return call(kwargs)
    except Exception as exc:
        if not is_oom(exc):
            raise
        attempts.append("direct")
        announce(f"out of memory ({describe_memory()}); freeing cached models")

    # 1 - evict what is not pinned, empty the allocator cache
    cleanup_models()
    free_for(required)
    soft_empty_cache(force=True)
    gc.collect()
    try:
        return call(kwargs)
    except Exception as exc:
        if not is_oom(exc):
            raise
        attempts.append("after free_memory")

    # 2 - a cheaper equivalent node, e.g. tiled VAE decode
    if substitute is not None:
        name, extra, substitute_call = substitute
        announce(f"retrying through {name}")
        merged = dict(kwargs)
        merged.update(extra)
        try:
            return substitute_call(merged)
        except Exception as exc:
            if not is_oom(exc):
                raise
            attempts.append(f"{name}")

    # 3 - split the batch and concatenate
    if allow_batch_split:
        batched = splittable_batch(kwargs)
        if batched:
            names = list(batched)
            total = next(iter(batched.values()))
            chunk = max(min_chunk, total // 2)
            while chunk >= min_chunk:
                announce(f"retrying in batches of {chunk} (batch is {total})")
                try:
                    chunks = []
                    for start in range(0, total, chunk):
                        stop = min(total, start + chunk)
                        piece = split_kwargs(kwargs, names, start, stop)
                        free_for(estimate_required(piece))
                        values, _ui = call(piece)
                        chunks.append(values)
                        soft_empty_cache()
                    had_index = any(isinstance(kwargs[name], dict)
                                    and "batch_index" in kwargs[name]
                                    for name in names)
                    return merge_chunk_outputs(chunks,
                                               drop_batch_index=not had_index), None
                except Exception as exc:
                    if not is_oom(exc):
                        raise
                    attempts.append(f"batch={chunk}")
                    if chunk == min_chunk:
                        break
                    chunk = max(min_chunk, chunk // 2)

    # 4 - give the whole process less to hold on to
    if lower_vram_state():
        announce(f"dropping to {vram_state()} and reloading")
        unload_all()
        free_for(required)
        try:
            return call(kwargs)
        except Exception as exc:
            if not is_oom(exc):
                raise
            attempts.append(f"vram_state={vram_state()}")

    # 5 - out of ideas
    unload_all()
    raise OutOfMemory(
        f"{node_title} ran out of memory and every fallback failed "
        f"(tried: {', '.join(attempts)}). {describe_memory()}. "
        "Try a smaller resolution or batch size, or start aiNodes with "
        "--vram low."
    )


def substitute_for(node_key, invoke):
    """Build the ``substitute`` argument for a known node key.

    ``invoke`` is called as ``invoke(substitute_node_key, kwargs)``.
    """
    entry = TILED_SUBSTITUTES.get(node_key)
    if entry is None:
        return None
    name, extra = entry
    if name == node_key:
        return None
    try:
        import nodes

        if name not in nodes.NODE_CLASS_MAPPINGS:
            return None
    except Exception:
        return None
    return name, extra, (lambda merged: invoke(name, merged))
