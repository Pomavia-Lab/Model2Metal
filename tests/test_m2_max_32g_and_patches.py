"""Unit tests for E-010 Apple M2 Max 32GB profiles, 30C ceiling calibration, and Apple8 TurboQuant patch."""
from __future__ import annotations

import sys
import types

from model2metal.engines import resolve_profile_weights
from model2metal.hardware import normalize_chip_family
from model2metal.patches.omlx_m1_tq_fix import patch_omlx_m1_turboquant
from model2metal.registry import load_registry
from model2metal.roofline import resolve_chip_ceilings
from model2metal.schema import VALID_ROLE_TAGS, classify_usability_tier


def test_m2_max_32g_tier_integrity_and_unlocks() -> None:
    assert resolve_chip_ceilings("Apple M2 Max (30-core GPU)", ram_gb=32) == (400.0, 21.5)
    assert resolve_chip_ceilings("Apple M2 Max (38-core GPU)", ram_gb=32) == (400.0, 27.2)

    records = load_registry()
    by_slug = {r.slug: r for r in records}
    assert by_slug["minimax-h3-image"].min_ram_gb <= 32
    assert by_slug["minimax-h3"].min_ram_gb <= 32

    m2_32_count = 0
    sudo_count = 0
    exp_count = 0
    for rec in records:
        p32 = [
            p for p in rec.profiles
            if int(p["ram_gb"]) == 32 and normalize_chip_family(p["chip"]) == "m2-max"
        ]
        if not p32:
            continue
        m2_32_count += len(p32)
        for p in p32:
            assert p.get("role_tag") in VALID_ROLE_TAGS, (rec.slug, p["profile_id"])
            tier = classify_usability_tier(rec.category, p)
            assert tier["is_admissible"], (rec.slug, p["profile_id"], tier)
            if p.get("requires_sudo") is True:
                sudo_count += 1
            if not tier["is_recommendable"]:
                exp_count += 1
                assert p.get("recommended") is False and p.get("tier_recommended") is False
        has_usable = any(classify_usability_tier(rec.category, p)["is_recommendable"] for p in p32)
        assert sum(1 for p in p32 if p.get("tier_recommended") is True) == (1 if has_usable else 0), rec.slug

    # 28 active M2 Max 32GB profiles (m2-max-32g-3bit-fp16-ple-dflash2 + m2-max-32g-4bit-fp16-tq4-64k superseded under v2.1 Gate 2)
    assert m2_32_count == 28
    assert sudo_count == 5
    assert exp_count == 4

    # Verify UD-Q5_K_XL and UD-Q6_K_XL allow_patterns in engines.py
    q5_prof = next(p for p in by_slug["qwen3.6-35b-a3b"].profiles if p["profile_id"] == "m2-max-32g-llamacpp-ud-q5-k-xl-sudo")
    w5 = resolve_profile_weights(by_slug["qwen3.6-35b-a3b"].meta, q5_prof)
    assert "*UD-Q5_K_XL*" in w5["allow_patterns"]

    q6_prof = next(p for p in by_slug["gemma-4-26b-a4b"].profiles if p["profile_id"] == "m2-max-32g-llamacpp-ud-q6-k-xl-sudo")
    w6 = resolve_profile_weights(by_slug["gemma-4-26b-a4b"].meta, q6_prof)
    assert "*UD-Q6_K_XL*" in w6["allow_patterns"]


def test_omlx_m1_tq_fix_also_covers_apple8_g14(monkeypatch) -> None:
    def fake_kernel(k_bits: int, v_bits: int, dim: int):
        return f"1pass:{dim}"

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.device_info = lambda: {"architecture": "applegpu_g14s"}  # Apple8 M2 Max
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

    assert patch_omlx_m1_turboquant() is True
    assert patch_omlx_m1_turboquant() is False  # idempotent
    assert fake_tq._fused_mse_decode_kernel(4, 4, 256) is None
    assert fake_tq._fused_mse_decode_kernel(4, 4, 128) == "1pass:128"
