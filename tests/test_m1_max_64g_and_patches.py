"""Unit tests for E-009 Apple M1 Max 64GB profiles, 24C ceiling calibration, and Level-4 Apple7 patches."""
from __future__ import annotations

import sys
import types

from model2metal.hardware import normalize_chip_family
from model2metal.patches.omlx_m1_tq_fix import patch_omlx_m1_turboquant
from model2metal.registry import load_registry
from model2metal.roofline import resolve_chip_ceilings
from model2metal.runners.dit_2stage import build_arg_parser
from model2metal.schema import VALID_ROLE_TAGS, classify_usability_tier


def test_m1_max_64g_tier_integrity_and_unlocks() -> None:
    assert resolve_chip_ceilings("Apple M1 Max (24-core GPU)", ram_gb=64) == (400.0, 15.6)
    assert resolve_chip_ceilings("Apple M1 Max (32-core GPU)", ram_gb=64) == (400.0, 20.8)

    records = load_registry()
    by_slug = {r.slug: r for r in records}
    assert by_slug["qwen3.8-flash-next"].min_ram_gb == 64
    assert by_slug["minimax-h3"].min_ram_gb <= 64

    m1_64_count = 0
    for rec in records:
        p64 = [
            p for p in rec.profiles
            if int(p["ram_gb"]) == 64 and normalize_chip_family(p["chip"]) == "m1-max"
        ]
        if not p64:
            continue
        m1_64_count += len(p64)
        for p in p64:
            assert p.get("role_tag") in VALID_ROLE_TAGS, (rec.slug, p["profile_id"])
            tier = classify_usability_tier(rec.category, p)
            assert tier["is_admissible"], (rec.slug, p["profile_id"], tier)
            if not tier["is_recommendable"]:
                assert p.get("recommended") is False and p.get("tier_recommended") is False
        has_usable = any(classify_usability_tier(rec.category, p)["is_recommendable"] for p in p64)
        assert sum(1 for p in p64 if p.get("tier_recommended") is True) == (1 if has_usable else 0), rec.slug
    # 31 active M1 Max 64GB profiles (2 Gemma-4 mlx-4bit profiles superseded under Batch 2B v2.1 Gate 2)
    assert m1_64_count == 31


def test_omlx_m1_tq_fix_routes_dim256_on_g13_only(monkeypatch) -> None:
    calls: list[tuple[int, int, int]] = []

    def fake_kernel(k_bits: int, v_bits: int, dim: int):
        calls.append((k_bits, v_bits, dim))
        return f"1pass:{dim}"

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.device_info = lambda: {"architecture": "applegpu_g16s"}  # M4 Max -> no-op
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx

    fake_tq = types.ModuleType("mlx_vlm.turboquant")
    fake_tq._fused_mse_decode_kernel = fake_kernel
    fake_vlm_pkg = types.ModuleType("mlx_vlm")
    fake_vlm_pkg.turboquant = fake_tq

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm_pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.turboquant", fake_tq)

    assert patch_omlx_m1_turboquant() is False
    assert fake_tq._fused_mse_decode_kernel(4, 4, 256) == "1pass:256"

    # Switch to Apple7 M1 Max (g13s): dim>=256 must return None (2-pass), dim=128 passes through, idempotent
    fake_mx.device_info = lambda: {"architecture": "applegpu_g13s"}
    assert patch_omlx_m1_turboquant() is True
    assert patch_omlx_m1_turboquant() is False  # idempotent
    assert fake_tq._fused_mse_decode_kernel(4, 4, 256) is None
    assert fake_tq._fused_mse_decode_kernel(4, 4, 128) == "1pass:128"


def test_dit_2stage_supports_compute_precision_float16() -> None:
    ap = build_arg_parser()
    ns = ap.parse_args(["--arch", "flux2-4b", "--model-dir", "/tmp/m", "--prompt", "hi", "--compute-precision", "float16"])
    assert ns.compute_precision == "float16"
