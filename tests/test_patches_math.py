"""Mathematical & structural unit tests for Model2Metal MPS patches."""
from __future__ import annotations

import importlib
import re
import sys
import types

import pytest

from model2metal.patches.minimax_h3_mps import (
    chunked_swiglu,
    fold_adaln_projection,
    install_lakonlab_macos_shim,
)
from model2metal.patches.wan22_mps import (
    WAN22_TAYLORSEER_CACHE_IDENTIFIERS,
    WAN22_TAYLORSEER_SKIP_IDENTIFIERS,
    apply_wan22_lightx2v_4step,
)


class _TinyMatrix:
    """Minimal pure-Python 1D/2D tensor supporting `fold_adaln_projection` without torch."""

    def __init__(self, data, dtype="bf16"):
        self.data = data
        self.dtype = dtype

    def float(self) -> "_TinyMatrix":
        return _TinyMatrix(self.data, dtype="fp32")

    def to(self, dtype) -> "_TinyMatrix":
        return _TinyMatrix(self.data, dtype=dtype)

    @property
    def T(self) -> "_TinyMatrix":
        rows = len(self.data)
        cols = len(self.data[0])
        return _TinyMatrix([[self.data[r][c] for r in range(rows)] for c in range(cols)], dtype=self.dtype)

    def __matmul__(self, other: "_TinyMatrix") -> "_TinyMatrix":
        if isinstance(other.data[0], list):
            # 2D @ 2D
            out = [
                [sum(a * b for a, b in zip(row, col)) for col in zip(*other.data)]
                for row in self.data
            ]
            return _TinyMatrix(out, dtype=self.dtype)
        # 2D @ 1D
        out = [sum(a * b for a, b in zip(row, other.data)) for row in self.data]
        return _TinyMatrix(out, dtype=self.dtype)

    def __add__(self, other: "_TinyMatrix") -> "_TinyMatrix":
        return _TinyMatrix([a + b for a, b in zip(self.data, other.data)], dtype=self.dtype)


def test_fold_adaln_projection_exact_equivalence_pure_python() -> None:
    """Verify `(W @ basis.T) @ c + (b + W @ mean) == W @ (mean + c @ basis) + b`."""
    # D_out=3, D_in=4, rank=2
    w = _TinyMatrix([
        [0.5, -1.2, 0.3, 0.8],
        [-0.4, 0.7, 1.1, -0.2],
        [0.9, 0.1, -0.6, 0.4],
    ], dtype="bf16")
    b = _TinyMatrix([0.1, -0.3, 0.25], dtype="bf16")
    basis = _TinyMatrix([
        [1.0, 0.0, -0.5, 0.25],
        [0.0, 1.0, 0.25, -0.5],
    ], dtype="fp32")
    mean = _TinyMatrix([0.2, -0.1, 0.4, 0.3], dtype="fp32")
    c = [1.5, -0.75]

    w_pruned, b_folded = fold_adaln_projection(w, b, basis, mean)
    assert w_pruned.dtype == "bf16"
    assert b_folded.dtype == "bf16"

    # Full unpruned: x = mean + c @ basis; y_ref = W @ x + b
    x_full = [
        mean.data[j] + c[0] * basis.data[0][j] + c[1] * basis.data[1][j]
        for j in range(4)
    ]
    y_ref = (w @ _TinyMatrix(x_full)).data
    y_ref = [y_ref[i] + b.data[i] for i in range(3)]

    # Folded pruned: y_fold = W_pruned @ c + b_folded
    y_fold = (w_pruned @ _TinyMatrix(c) + b_folded).data

    for a, b_val in zip(y_ref, y_fold):
        assert abs(a - b_val) < 1e-12


def test_wan22_taylorseer_regex_matches_wan_transformer_modules() -> None:
    skip_re = [re.compile(p) for p in WAN22_TAYLORSEER_SKIP_IDENTIFIERS]
    cache_re = [re.compile(p) for p in WAN22_TAYLORSEER_CACHE_IDENTIFIERS]

    for idx in (0, 1, 19, 39):
        name = f"blocks.{idx}"
        assert any(r.search(name) for r in skip_re), f"{name} must match skip pattern"
        assert not any(r.search(name) for r in cache_re)

    assert any(r.search("proj_out") for r in cache_re)
    assert not any(r.search("proj_out") for r in skip_re)
    assert not any(r.search("patch_embedding") for r in skip_re)


def test_lakonlab_macos_shim_registry_and_build() -> None:
    saved_modules = dict(sys.modules)
    saved_meta = list(sys.meta_path)
    try:
        for key in list(sys.modules):
            if key == "mmcv" or key.startswith("mmcv."):
                sys.modules.pop(key, None)

        install_lakonlab_macos_shim()

        mmcv_utils = importlib.import_module("mmcv.utils")
        reg = mmcv_utils.Registry("models")

        @reg.register_module()
        class DummyNet:
            def __init__(self, width: int, depth: int = 2):
                self.width = width
                self.depth = depth

        obj = mmcv_utils.build_from_cfg({"type": "DummyNet", "width": 64}, reg, default_args={"depth": 4})
        assert isinstance(obj, DummyNet)
        assert obj.width == 64
        assert obj.depth == 4

        # Unspecified mmcv subpackages should resolve smoothly as stub packages
        ops_mod = importlib.import_module("mmcv.ops.nonexistent_cuda_ext")
        assert ops_mod is not None
    finally:
        sys.meta_path[:] = saved_meta
        for key in list(sys.modules):
            if key not in saved_modules:
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def test_wan22_lightx2v_fusion_delta_guard() -> None:
    class _FakeScalarTensor:
        def __init__(self, val: float):
            self.val = float(val)

        def detach(self):
            return self

        def float(self):
            return self

        def clone(self):
            return _FakeScalarTensor(self.val)

        def __sub__(self, other):
            return _FakeScalarTensor(self.val - other.val)

        def abs(self):
            return _FakeScalarTensor(abs(self.val))

        def max(self):
            return self

        def item(self) -> float:
            return self.val

    class _FakeTransformer:
        def __init__(self, w0: float):
            self.blocks = [types.SimpleNamespace(attn1=types.SimpleNamespace(to_q=types.SimpleNamespace(weight=_FakeScalarTensor(w0))))]

    class _FakePipe:
        def __init__(self, apply_delta: float):
            self.scheduler = types.SimpleNamespace(config={"num_train_timesteps": 1000})
            self.transformer = _FakeTransformer(1.0)
            self.transformer_2 = _FakeTransformer(2.0)
            self._delta = apply_delta

        def load_lora_weights(self, *a, **k):
            pass

        def set_adapters(self, *a, **k):
            pass

        def fuse_lora(self, adapter_names, lora_scale=1.0, components=None):
            if "transformer" in (components or []):
                self.transformer.blocks[0].attn1.to_q.weight.val += self._delta
            if "transformer_2" in (components or []):
                self.transformer_2.blocks[0].attn1.to_q.weight.val += self._delta

        def unload_lora_weights(self):
            pass

    fake_diffusers = types.ModuleType("diffusers")

    class _FakeSched:
        @classmethod
        def from_config(cls, cfg, shift=5.0):
            return types.SimpleNamespace(config=cfg, shift=shift)

    fake_diffusers.FlowMatchEulerDiscreteScheduler = _FakeSched

    prev_diffusers = sys.modules.get("diffusers")
    sys.modules["diffusers"] = fake_diffusers
    try:
        good_pipe = _FakePipe(apply_delta=0.05)
        d_hi, d_lo = apply_wan22_lightx2v_4step(good_pipe, "hi.safetensors", "lo.safetensors")
        assert abs(d_hi - 0.05) < 1e-6
        assert abs(d_lo - 0.05) < 1e-6
        assert good_pipe.scheduler.shift == 5.0

        bad_pipe = _FakePipe(apply_delta=0.0)
        with pytest.raises(RuntimeError, match="did not modify weights"):
            apply_wan22_lightx2v_4step(bad_pipe, "hi.safetensors", "lo.safetensors")
    finally:
        if prev_diffusers is None:
            sys.modules.pop("diffusers", None)
        else:
            sys.modules["diffusers"] = prev_diffusers


def test_chunked_swiglu_matches_unchunked_when_torch_available() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    w1 = nn.Linear(16, 64, bias=False)
    w2 = nn.Linear(32, 16, bias=False)
    x = torch.randn(2, 35, 16)

    with torch.no_grad():
        h = w1(x)
        g, u = h.chunk(2, dim=-1)
        ref = w2(F.silu(g) * u)
        got = chunked_swiglu(w1, w2, x, chunk_tokens=11)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_wan22_mlx_key_mapping_and_roofline() -> None:
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from model2metal.patches.wan22_mlx import map_diffusers_wan_key
    from model2metal.registry import load_registry
    from model2metal.roofline import compute_profile_roofline

    assert map_diffusers_wan_key("patch_embedding.weight") == "patch_embedding_proj.weight"
    assert map_diffusers_wan_key("blocks.0.norm2.weight") == "blocks.0.norm3.weight"
    assert map_diffusers_wan_key("blocks.39.attn1.to_out.0.weight") == "blocks.39.self_attn.o.weight"
    assert map_diffusers_wan_key("blocks.12.attn2.to_q.bias") == "blocks.12.cross_attn.q.bias"
    assert map_diffusers_wan_key("blocks.5.ffn.net.0.proj.weight") == "blocks.5.ffn.fc1.weight"
    assert map_diffusers_wan_key("blocks.5.scale_shift_table") == "blocks.5.modulation"
    assert map_diffusers_wan_key("proj_out.weight") == "head.head.weight"
    assert map_diffusers_wan_key("scale_shift_table") == "head.modulation"

    for rec in load_registry():
        assert isinstance(rec.meta.get("aa_score"), (int, float)), f"{rec.slug} missing aa_score"
        for p in rec.profiles:
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            assert rf["gate"] in ("roofline_optimal", "near_roofline", "kernel_bottleneck")
            assert 0.0 < float(rf["primary_pct"]) <= 100.0, f"{rec.slug}:{p['profile_id']} invalid roofline pct: {rf['primary_pct']}"


def test_omlx_kv_roll_capacity_guard_pure_python() -> None:
    """Verify O(1) capacity guard avoids redundant mx.concatenate while expanding on overflow."""
    from model2metal.patches.omlx_kv_roll_fix import patch_omlx_kv_roll_reserve_room

    concat_calls = 0

    class _FakeArray:
        def __init__(self, shape, dtype="bf16"):
            self.shape = shape
            self.dtype = dtype

        def __getitem__(self, item):
            # Support arr[..., :length, :]
            sl = item[1]
            return _FakeArray((self.shape[0], self.shape[1], sl.stop, self.shape[3]), self.dtype)

    class _FakeKVCache:
        def __init__(self, offset: int, alloc: int, step: int = 256):
            self.offset = offset
            self.step = step
            self.keys = _FakeArray((1, 4, alloc, 64))
            self.values = _FakeArray((1, 4, alloc, 64))

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.zeros = lambda shape, dtype=None: _FakeArray(shape, dtype)
    fake_mx.broadcast_to = lambda arr, shape: _FakeArray(shape, arr.dtype)

    def _fake_concat(arrs, axis=2):
        nonlocal concat_calls
        concat_calls += 1
        total_len = sum(a.shape[axis] for a in arrs)
        s = list(arrs[0].shape)
        s[axis] = total_len
        return _FakeArray(tuple(s), arrs[0].dtype)

    fake_mx.concatenate = _fake_concat

    fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
    fake_cache_mod.KVCache = _FakeKVCache
    fake_kv_roll = types.ModuleType("omlx.patches.kv_roll")
    fake_kv_roll._ladder_capacity = lambda needed, step: ((needed + step - 1) // step) * step
    fake_kv_roll.reserve_append_room = lambda caches: None
    fake_fused = types.ModuleType("omlx.patches.mlx_lm_mtp.fused_batch")
    fake_fused.reserve_append_room = fake_kv_roll.reserve_append_room

    injected = {
        "mlx": types.ModuleType("mlx"),
        "mlx.core": fake_mx,
        "mlx_lm": types.ModuleType("mlx_lm"),
        "mlx_lm.models": types.ModuleType("mlx_lm.models"),
        "mlx_lm.models.cache": fake_cache_mod,
        "omlx": types.ModuleType("omlx"),
        "omlx.patches": types.ModuleType("omlx.patches"),
        "omlx.patches.kv_roll": fake_kv_roll,
        "omlx.patches.mlx_lm_mtp": types.ModuleType("omlx.patches.mlx_lm_mtp"),
        "omlx.patches.mlx_lm_mtp.fused_batch": fake_fused,
    }
    injected["omlx.patches"].kv_roll = fake_kv_roll
    injected["omlx.patches.mlx_lm_mtp"].fused_batch = fake_fused

    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        assert patch_omlx_kv_roll_reserve_room() is True
        assert patch_omlx_kv_roll_reserve_room() is False  # idempotent
        assert fake_fused.reserve_append_room is fake_kv_roll.reserve_append_room

        # Case 1: Sufficient capacity (offset=1000, step=256, alloc=2048) -> O(1) zero copies!
        c_ok = _FakeKVCache(offset=1000, alloc=2048, step=256)
        fake_kv_roll.reserve_append_room([c_ok])
        assert concat_calls == 0
        assert c_ok.keys.shape[2] == 2048

        # Case 2: Capacity exceeded (offset=1900, step=256, needed=2156 > alloc=2048) -> expands cleanly!
        c_grow = _FakeKVCache(offset=1900, alloc=2048, step=256)
        fake_kv_roll.reserve_append_room([c_grow])
        assert concat_calls == 2  # keys + values
        assert c_grow.keys.shape[2] == 2304
        assert c_grow.values.shape[2] == 2304
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_enable_two_stage_mps_offload_hooks_pure_python() -> None:
    """Verify mutual-exclusion MPS offload hooks keep TE and DiT never co-resident on MPS."""
    from model2metal.patches.minimax_h3_mps import enable_two_stage_mps_offload

    class _FakeDev:
        def __init__(self, dev_type: str):
            self.type = dev_type

    class _FakeParam:
        def __init__(self, dev: str):
            self.device = _FakeDev(dev)

    class _FakeMod:
        def __init__(self, dev: str = "cpu"):
            self._param = _FakeParam(dev)
            self._hooks = []

        def parameters(self):
            return iter([self._param])

        def to(self, dev: str):
            self._param.device = _FakeDev(dev)
            return self

        def register_forward_pre_hook(self, fn):
            self._hooks.append(fn)

        def run_forward(self):
            for fn in self._hooks:
                fn(self, ())

    class _FakePipe:
        def __init__(self):
            self.text_encoder = _FakeMod("cpu")
            self.text_encoder.model = _FakeMod("cpu")
            self.transformer = _FakeMod("mps")
            self.vae = _FakeMod("cpu")

    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda d: _FakeDev(d)
    empty_calls = 0

    def _empty():
        nonlocal empty_calls
        empty_calls += 1

    fake_torch.mps = types.SimpleNamespace(empty_cache=_empty)
    prev_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        pipe = _FakePipe()
        enable_two_stage_mps_offload(pipe)
        assert pipe._execution_device.type == "mps"
        assert pipe.text_encoder._param.device.type == "mps"
        assert pipe.transformer._param.device.type == "cpu"
        assert pipe.vae._param.device.type == "mps"

        # Entering transformer forward offloads text_encoder -> cpu and moves transformer -> mps
        pipe.transformer.run_forward()
        assert pipe.text_encoder._param.device.type == "cpu"
        assert pipe.transformer._param.device.type == "mps"

        # Entering text_encoder.model forward offloads transformer -> cpu and reloads text_encoder -> mps
        pipe.text_encoder.model.run_forward()
        assert pipe.transformer._param.device.type == "cpu"
        assert pipe.text_encoder._param.device.type == "mps"
        assert empty_calls >= 3
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch

