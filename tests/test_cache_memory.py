#!/usr/bin/env python3
"""Unit tests for the output cache and the OOM fallback ladder.

CPU only by design: out-of-memory conditions are simulated by raising the
same exception types ComfyUI and torch raise, so the ladder's behaviour is
checked without needing - or touching - a GPU.

    python tests/test_cache_memory.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("AINODES_DEVICE", "cpu")

from ainodes_frontend import early_env  # noqa: E402

early_env.apply([])

import torch  # noqa: E402

from ainodes_frontend.comfy_fns import comfy_cache, comfy_memory  # noqa: E402


def oom():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


class OOMDetection(unittest.TestCase):
    def test_torch_oom_is_oom(self):
        self.assertTrue(comfy_memory.is_oom(oom()))

    def test_rocm_style_runtime_error_is_oom(self):
        self.assertTrue(comfy_memory.is_oom(RuntimeError("HIP out of memory")))

    def test_ordinary_errors_are_not_oom(self):
        self.assertFalse(comfy_memory.is_oom(ValueError("bad shape")))
        self.assertFalse(comfy_memory.is_oom(RuntimeError("size mismatch")))


class FallbackLadder(unittest.TestCase):
    def setUp(self):
        # free_for/soft_empty_cache talk to ComfyUI when it is importable;
        # these tests only care about the retry decisions.
        self._free_for = comfy_memory.free_for
        self._lower = comfy_memory.lower_vram_state
        comfy_memory.free_for = lambda *a, **k: True
        comfy_memory.lower_vram_state = lambda: False
        self.steps = []

    def tearDown(self):
        comfy_memory.free_for = self._free_for
        comfy_memory.lower_vram_state = self._lower

    def run_ladder(self, call, kwargs, **extra):
        return comfy_memory.run_with_fallback(
            call, kwargs, node_title="test", on_step=self.steps.append, **extra)

    def test_success_needs_no_retry(self):
        values, _ = self.run_ladder(lambda kw: ((kw["x"] * 2,), None),
                                    {"x": torch.ones(2, 3, 4)})
        self.assertEqual(values[0].sum().item(), 48)
        self.assertEqual(self.steps, [])

    def test_recovers_after_freeing_memory(self):
        calls = {"n": 0}

        def call(kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise oom()
            return (kw["x"] + 1,), None

        values, _ = self.run_ladder(call, {"x": torch.zeros(1, 4, 4)})
        self.assertEqual(calls["n"], 2)
        self.assertEqual(values[0].sum().item(), 16)
        self.assertTrue(any("freeing" in step for step in self.steps))

    def test_non_oom_errors_propagate_untouched(self):
        def call(kw):
            raise ValueError("not a memory problem")

        with self.assertRaises(ValueError):
            self.run_ladder(call, {"x": torch.zeros(2, 2, 2)})

    def test_batch_split_matches_direct_result(self):
        """Fails for batches > 2, so the ladder must split and concatenate."""
        latent = {"samples": torch.arange(8 * 4 * 2 * 2, dtype=torch.float32)
                  .reshape(8, 4, 2, 2)}
        image = torch.rand(8, 2, 2, 3)

        def call(kw):
            if kw["latent"]["samples"].shape[0] > 2:
                raise oom()
            return ({"samples": kw["latent"]["samples"] * 3}, kw["image"] + 1), None

        values, _ = self.run_ladder(call, {"latent": latent, "image": image,
                                           "scale": 3.0})
        self.assertEqual(tuple(values[0]["samples"].shape), (8, 4, 2, 2))
        self.assertTrue(torch.equal(values[0]["samples"], latent["samples"] * 3))
        self.assertTrue(torch.equal(values[1], image + 1))
        self.assertTrue(any("batches of" in step for step in self.steps))

    def test_mixed_batch_sizes_are_not_split(self):
        self.assertIsNone(comfy_memory.splittable_batch(
            {"a": torch.zeros(4, 2, 2), "b": torch.zeros(2, 2, 2)}))
        self.assertEqual(
            comfy_memory.splittable_batch({"a": torch.zeros(4, 2, 2),
                                           "b": {"samples": torch.zeros(4, 4, 2, 2)}}),
            {"a": 4, "b": 4})

    def test_batch_split_can_be_disabled(self):
        def call(kw):
            raise oom()

        with self.assertRaises(comfy_memory.OutOfMemory):
            self.run_ladder(call, {"x": torch.zeros(4, 2, 2)},
                            allow_batch_split=False)
        self.assertFalse(any("batches of" in step for step in self.steps))

    def test_substitute_is_tried_before_splitting(self):
        used = []

        def call(kw):
            raise oom()

        def tiled(kw):
            used.append(kw.get("tile_size"))
            return (torch.ones(1),), None

        values, _ = self.run_ladder(
            call, {"x": torch.zeros(4, 2, 2)},
            substitute=("VAEDecodeTiled", {"tile_size": 512}, tiled))
        self.assertEqual(used, [512])
        self.assertEqual(values[0].item(), 1.0)

    def test_exhaustion_names_every_attempt(self):
        def call(kw):
            raise oom()

        with self.assertRaises(comfy_memory.OutOfMemory) as ctx:
            self.run_ladder(call, {"x": torch.zeros(4, 2, 2)})
        message = str(ctx.exception)
        self.assertIn("direct", message)
        self.assertIn("batch=1", message)
        self.assertIn("--vram low", message)


class SplitNoise(unittest.TestCase):
    """A split KSampler must noise each latent exactly as an unsplit one."""

    def test_split_latents_get_the_same_noise_as_the_full_batch(self):
        try:
            from ainodes_frontend.comfy_fns import comfy_bootstrap

            comfy_bootstrap.ensure_comfy(device_backend="cpu",
                                         load_custom_nodes=False)
            from comfy.sample import prepare_noise
        except Exception as exc:
            self.skipTest(f"ComfyUI not importable: {exc}")

        latent = {"samples": torch.zeros(6, 4, 8, 8)}
        full = prepare_noise(latent["samples"], 1234, None)

        pieces = []
        for start in range(0, 6, 2):
            piece = comfy_memory._slice_value(latent, start, start + 2)
            pieces.append(prepare_noise(piece["samples"], 1234,
                                        piece["batch_index"]))
        self.assertTrue(torch.equal(torch.cat(pieces), full),
                        "chunked noise differs from full-batch noise")

    def test_existing_batch_index_is_sliced_not_replaced(self):
        latent = {"samples": torch.zeros(4, 4, 2, 2), "batch_index": [10, 11, 12, 13]}
        piece = comfy_memory._slice_value(latent, 2, 4)
        self.assertEqual(piece["batch_index"], [12, 13])

    def test_merge_drops_indices_the_slicer_invented(self):
        chunks = [({"samples": torch.zeros(2, 1, 1, 1), "batch_index": [0, 1]},),
                  ({"samples": torch.zeros(2, 1, 1, 1), "batch_index": [2, 3]},)]
        merged = comfy_memory.merge_chunk_outputs(chunks, drop_batch_index=True)
        self.assertNotIn("batch_index", merged[0])
        kept = comfy_memory.merge_chunk_outputs(chunks, drop_batch_index=False)
        self.assertEqual(kept[0]["batch_index"], [0, 1, 2, 3])


class Hashing(unittest.TestCase):
    def test_parity_with_comfyui(self):
        """Our to_hashable must agree with ComfyUI's on the shapes it handles."""
        try:
            # Through the bootstrap, as the app does: it puts ComfyUI into CPU
            # mode, without which ComfyUI refuses to import once the GPU is
            # hidden by early_env.
            from ainodes_frontend.comfy_fns import comfy_bootstrap

            comfy_bootstrap.ensure_comfy(device_backend="cpu",
                                         load_custom_nodes=False)
            from comfy_execution.caching import to_hashable as comfy_to_hashable
        except Exception as exc:
            self.skipTest(f"ComfyUI not importable: {exc}")
        samples = [
            ["KSampler", False, ("seed", 3), ("cfg", 7.5)],
            {"b": [1, 2, {"c": None}], "a": "text"},
            ("x", ("ANCESTOR", 0, 1)),
        ]
        for sample in samples:
            self.assertEqual(comfy_cache.to_hashable(sample),
                             comfy_to_hashable(sample))

    def test_unhashable_never_equals_itself(self):
        a = comfy_cache.to_hashable(object())
        self.assertIsInstance(a, comfy_cache.Unhashable)
        self.assertIs(comfy_cache.OutputCache().get(a), comfy_cache.MISS)


# ---- fake aiNodes nodes, just enough for the signature walk ----

class Port:
    def __init__(self, name):
        self.name = name


class Description:
    def __init__(self, key, node_class, ports=(), widgets=(), hidden=None):
        self.key = key
        self.node_class = node_class
        self.ports = [Port(p) for p in ports]
        self.widgets = list(widgets)
        self.hidden = hidden or {}


class Content:
    def __init__(self, values):
        self.values = values

    def read_comfy_values(self, specs):
        return dict(self.values)

    def read_widget(self, widget):
        return widget


class FakeNode:
    _next = 0

    def __init__(self, key, node_class, values=None, ports=(), hidden=None):
        FakeNode._next += 1
        self.id = FakeNode._next
        self.comfy_key = key
        self.comfy_description = Description(key, node_class, ports, hidden=hidden)
        self.content = Content(values or {})
        self.upstream = {}

    def getInput(self, index):
        return self.upstream.get(index)


class Plain:
    FUNCTION = "run"


class Counting:
    FUNCTION = "run"
    calls = 0

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        cls.calls += 1
        return cls.calls


class NotIdempotent:
    FUNCTION = "run"
    NOT_IDEMPOTENT = True


class Signatures(unittest.TestCase):
    def test_same_inputs_same_key(self):
        cache = comfy_cache.OutputCache()
        a = FakeNode("EmptyLatentImage", Plain, {"width": 512, "height": 512})
        b = FakeNode("EmptyLatentImage", Plain, {"width": 512, "height": 512})
        self.assertEqual(cache.signature(a), cache.signature(b))

    def test_widget_change_changes_key(self):
        cache = comfy_cache.OutputCache()
        a = FakeNode("EmptyLatentImage", Plain, {"width": 512})
        b = FakeNode("EmptyLatentImage", Plain, {"width": 768})
        self.assertNotEqual(cache.signature(a), cache.signature(b))

    def test_upstream_change_propagates(self):
        cache = comfy_cache.OutputCache()
        source = FakeNode("EmptyLatentImage", Plain, {"width": 512})
        target = FakeNode("LatentUpscale", Plain, {"scale": 2}, ports=["samples"])
        target.upstream[0] = (source, 0)
        before = cache.signature(target)
        source.content.values["width"] = 1024
        self.assertNotEqual(before, cache.signature(target))

    def test_is_changed_is_honoured(self):
        cache = comfy_cache.OutputCache()
        node = FakeNode("LoadImage", Counting, {"image": "a.png"})
        self.assertNotEqual(cache.signature(node), cache.signature(node))

    def test_not_idempotent_nodes_do_not_share(self):
        cache = comfy_cache.OutputCache()
        a = FakeNode("Random", NotIdempotent, {"x": 1})
        b = FakeNode("Random", NotIdempotent, {"x": 1})
        self.assertNotEqual(cache.signature(a), cache.signature(b))

    def test_unique_id_hidden_input_does_not_share(self):
        cache = comfy_cache.OutputCache()
        a = FakeNode("Preview", Plain, {"x": 1}, hidden={"uid": "UNIQUE_ID"})
        b = FakeNode("Preview", Plain, {"x": 1}, hidden={"uid": "UNIQUE_ID"})
        self.assertNotEqual(cache.signature(a), cache.signature(b))


class Store(unittest.TestCase):
    def test_hit_and_miss_counts(self):
        cache = comfy_cache.OutputCache()
        key = comfy_cache.to_hashable(["k", 1])
        self.assertIs(cache.get(key), comfy_cache.MISS)
        cache.set(key, ("v",), None)
        self.assertEqual(cache.get(key), (("v",), None))
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_lru_bound(self):
        cache = comfy_cache.OutputCache(max_entries=2)
        keys = [comfy_cache.to_hashable(["k", i]) for i in range(3)]
        for key in keys:
            cache.set(key, (key,), None)
        self.assertEqual(len(cache), 2)
        self.assertIs(cache.get(keys[0]), comfy_cache.MISS)
        self.assertEqual(cache.evictions, 1)

    def test_clean_unused(self):
        cache = comfy_cache.OutputCache()
        keep, drop = (comfy_cache.to_hashable(["k", i]) for i in range(2))
        cache.set(keep, (1,), None)
        cache.set(drop, (2,), None)
        self.assertEqual(cache.clean_unused([keep]), 1)
        self.assertEqual(len(cache), 1)
        self.assertIsNot(cache.get(keep), comfy_cache.MISS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
