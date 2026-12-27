"""Batch A core contract tests: 3-state swap gate, hw.model/chassis, hardware_match, unified disk thresholds, T15 & T16."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from model2metal import hardware, mcp_server, registry, schema

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_llm_profile(**overrides: Any) -> dict[str, Any]:
    prof: dict[str, Any] = {
        "profile_id": "m4-16g-sample-llm",
        "bench_spec_version": "1.1",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 16,
        "min_ram_gb": 16,
        "macos": "27.2.1",
        "min_macos": "26.4",
        "min_chip": "m3",
        "requires_sudo": False,
        "precision_tier": "2bit",
        "max_zero_swap_ctx": 16384,
        "engine": "Splash v1.8.0",
        "quantization": "GGUF UD-IQ2_XXS",
        "disk_gb": 24.2,
        "mode": "table-offload",
        "recommended": False,
        "tier_recommended": True,
        "role_tag": "daily-best",
        "verified_date": "2026-12-11",
        "bench_env": {
            "timing_source": "legacy_raw_jsonl",
            "swapouts_delta": 0,
            "cold_cache_violations": 0,
        },
        "metrics": {
            "pp_4k_tok_s": 465.4,
            "tg_avg_tok_s": 55.7,
            "tg_4k_tok_s": 47.7,
            "peak_wired_gb": 11.66,
        },
        "quality_check": {
            "passed": True,
            "summary": "3/3 deterministic pass, zero swap.",
        },
        "recipe": {
            "launch_cmd": "splash serve --model example --max-context 16384",
        },
    }
    prof.update(overrides)
    return prof


def _make_experimental_video_profile(**overrides: Any) -> dict[str, Any]:
    prof: dict[str, Any] = {
        "profile_id": "m4-16g-mlx3-4stage-480p-49f",
        "bench_spec_version": "1.1",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 16,
        "min_ram_gb": 16,
        "macos": "27.2.1",
        "min_macos": "14.0",
        "min_chip": "m1",
        "requires_sudo": False,
        "precision_tier": "3bit",
        "timing_mode": "cold_e2e",
        "engine": "mlx-video + M2M 16GB 4-Stage",
        "quantization": "MLX 3-bit",
        "disk_gb": 12.8,
        "mode": "distilled",
        "recommended": False,
        "tier_recommended": False,
        "role_tag": "experimental",
        "verified_date": "2026-12-11",
        "bench_env": {
            "timing_source": "legacy_raw_jsonl",
            "swapouts_delta": 11668,
            "swap_scope": "stage1_umt5",
        },
        "metrics": {
            "gen_s": 1252.24,
            "total_s": 1306.86,
            "cold_e2e_s": 1306.86,
            "warm_gen_s": 1252.24,
            "peak_wired_gb": 6.08,
            "peak_mlx_gb": 11.0,
        },
        "quality_check": {
            "passed": True,
            "summary": "Non-NaN 49f video; 11,668 one-time Stage-1 UMT5 swapouts.",
        },
        "recipe": {
            "launch_cmd": "python wan22_mlx_16gb.py --bits 3 --frames 49",
        },
    }
    prof.update(overrides)
    return prof


def _make_v2_llm_profile(**overrides: Any) -> dict[str, Any]:
    prof = _make_llm_profile(
        bench_spec_version="2.0",
        bench_env={
            "timing_source": "m2m_bench_v2",
            "swapouts_delta": 0,
            "cold_cache_violations": 0,
            "prompt_token_tolerance_pct": 0.5,
        },
        metrics={
            "pp_4k_tok_s": 465.4,
            "tg_avg_tok_s": 55.7,
            "tg_by_task": {
                "code_py": 56.0,
                "code_rust": 55.0,
                "math_reason": 55.5,
                "prose_en": 56.2,
                "structured_json": 55.8,
            },
            "peak_wired_gb": 11.66,
        },
    )
    prof.update(overrides)
    return prof


# === 1. 3-State Swap Contract & T15 ===


def test_swap_state_1_zero_swap_strict_numeric() -> None:
    p = Path("models/llm/qwen4-35b-a3b/profiles/m4-16g-sample-llm.yaml")
    good = _make_llm_profile()
    assert schema.validate_profile(good, "llm", p) == []
    st = schema.classify_swap_state(good)
    assert st == {
        "state": "zero_swap",
        "swapouts_delta": 0,
        "swap_scope": None,
        "zero_swap_verified": True,
    }

    # Bool, negative, fractional, NaN, inf, and strings must all fail
    for bad_val in (False, True, -1, 1.5, float("nan"), float("inf"), "0"):
        bad = _make_llm_profile()
        bad["bench_env"]["swapouts_delta"] = bad_val
        assert any("swapouts_delta" in e for e in schema.validate_profile(bad, "llm", p)), f"Accepted {bad_val!r}"
        assert schema.classify_swap_state(bad)["state"] == "invalid"

    # Stray swap_scope on swapouts_delta == 0 must fail
    stray = _make_llm_profile()
    stray["bench_env"]["swap_scope"] = "stage1_umt5"
    assert any("swap_scope" in e for e in schema.validate_profile(stray, "llm", p))
    assert schema.classify_swap_state(stray)["state"] == "invalid"


def test_swap_state_1b_scoped_init_swap_multistage_media_only() -> None:
    p = Path("models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml")
    good = _make_experimental_video_profile(profile_id="m6-16g-mlx3-4stage-480p-49f")
    good["metrics"]["gen_s"] = 378.59
    good["metrics"]["cold_e2e_s"] = 482.57
    good["usability_tier"] = "usable"
    good["tier_recommended"] = True
    good["role_tag"] = "low-ram"
    good["bench_env"]["swapouts_delta"] = 44436
    good["bench_env"]["swap_scope"] = "stage1_umt5"
    good["bench_env"]["swap_phase"] = "init_only"

    assert schema.validate_profile(good, "video", p) == []
    st = schema.classify_swap_state(good)
    assert st == {
        "state": "scoped_init_swap",
        "swapouts_delta": 44436,
        "swap_scope": "stage1_umt5",
        "zero_swap_verified": False,
    }

    # Forbidden on LLM/VLM even with swap_phase='init_only'
    llm_bad = _make_llm_profile()
    llm_bad["bench_env"]["swapouts_delta"] = 500
    llm_bad["bench_env"]["swap_scope"] = "stage1_load"
    llm_bad["bench_env"]["swap_phase"] = "init_only"
    assert any("image/video" in e for e in schema.validate_profile(llm_bad, "llm", Path("models/llm/x/profiles/y.yaml")))

    # Forbidden with non-init swap_scope
    bad_scope = deepcopy(good)
    bad_scope["bench_env"]["swap_scope"] = "denoise_loop"
    assert any("swap_scope" in e for e in schema.validate_profile(bad_scope, "video", p))
    assert schema.classify_swap_state(bad_scope)["state"] == "invalid"

    # Forbidden on v2.0 certified profiles
    v2_bad = deepcopy(good)
    v2_bad["bench_spec_version"] = "2.0"
    v2_bad["metrics"]["gen_s"] = 482.57
    assert any("v2.0" in e and "swapouts_delta" in e for e in schema.validate_profile(v2_bad, "video", p))

    # Stray swap_phase on swapouts_delta == 0 fails
    stray = deepcopy(good)
    stray["bench_env"]["swapouts_delta"] = 0
    del stray["bench_env"]["swap_scope"]
    assert any("swap_phase" in e for e in schema.validate_profile(stray, "video", p))
    assert schema.classify_swap_state(stray)["state"] == "invalid"


def test_swap_state_2_scoped_experimental_only() -> None:
    p = Path("models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml")
    good = _make_experimental_video_profile()
    assert schema.validate_profile(good, "video", p) == []
    st = schema.classify_swap_state(good)
    assert st == {
        "state": "scoped_experimental_swap",
        "swapouts_delta": 11668,
        "swap_scope": "stage1_umt5",
        "zero_swap_verified": False,
    }

    # Missing swap_scope fails
    no_scope = deepcopy(good)
    del no_scope["bench_env"]["swap_scope"]
    assert any("swap_scope" in e for e in schema.validate_profile(no_scope, "video", p))
    assert schema.classify_swap_state(no_scope)["state"] == "invalid"

    # Non-experimental (usable/smooth) with swapouts_delta > 0 fails even with swap_scope
    usable = deepcopy(good)
    usable["metrics"]["gen_s"] = 400.0  # video usable (<= 900s)
    usable["role_tag"] = "low-ram"
    assert any("only allowed for experimental" in e for e in schema.validate_profile(usable, "video", p))

    # Experimental with recommended=True or tier_recommended=True fails
    rec_bad = deepcopy(good)
    rec_bad["recommended"] = True
    errs = schema.validate_profile(rec_bad, "video", p)
    assert any("recommended" in e for e in errs)

    tier_bad = deepcopy(good)
    tier_bad["tier_recommended"] = True
    errs = schema.validate_profile(tier_bad, "video", p)
    assert any("tier_recommended" in e for e in errs)

    # v2.0 certified profile with swapouts_delta > 0 fails even if experimental
    v2_exp = deepcopy(good)
    v2_exp["bench_spec_version"] = "2.0"
    v2_exp["metrics"]["gen_s"] = 1306.86  # matches cold_e2e_s for v2.0 timing_mode check
    errs = schema.validate_profile(v2_exp, "video", p)
    assert any("v2.0" in e and "swapouts_delta" in e for e in errs)


def test_swap_state_2_cannot_lower_model_min_ram_gb(tmp_path: Path) -> None:
    # Build minimal synthetic repo where 16GB only has a State 2 experimental video profile
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "model2metal"\n', encoding="utf-8")
    mdir = tmp_path / "models" / "video" / "sample-vid"
    pdir = mdir / "profiles"
    pdir.mkdir(parents=True)
    (mdir / "README.md").write_text("# Sample\n", encoding="utf-8")
    (mdir / "meta.yaml").write_text(
        yaml.safe_dump(
            {
                "slug": "sample-vid",
                "name": "Sample Video",
                "category": "video",
                "family": "Sample",
                "source_repo": "example/sample-vid",
                "license": "Apache-2.0",
                "min_ram_gb": 16,
                "summary": "Synthetic test video model.",
            }
        ),
        encoding="utf-8",
    )
    prof = _make_experimental_video_profile(profile_id="m4-16g-exp-swap")
    (pdir / "m4-16g-exp-swap.yaml").write_text(yaml.safe_dump(prof), encoding="utf-8")

    _, errs = registry.validate_repository(tmp_path)
    assert any("min_ram_gb=16" in e for e in errs)


def test_swap_state_3_legacy_v1_preserved_and_v2_rejected_t15() -> None:
    p = Path("models/llm/qwen4-35b-a3b/profiles/m4-16g-sample-llm.yaml")

    # Legacy v1.0 without bench_env passes and is classified State 3 (never forged 0)
    v10 = _make_llm_profile(bench_spec_version="1.0")
    del v10["bench_env"]
    assert schema.validate_profile(v10, "llm", p) == []
    st = schema.classify_swap_state(v10)
    assert st == {
        "state": "legacy_unstructured",
        "swapouts_delta": None,
        "swap_scope": None,
        "zero_swap_verified": False,
    }

    # Legacy v1.0 with swapouts_delta: None also passes as State 3
    v10_null = _make_llm_profile(bench_spec_version="1.0", bench_env={"timing_source": "legacy", "swapouts_delta": None})
    assert schema.validate_profile(v10_null, "llm", p) == []
    assert schema.classify_swap_state(v10_null)["state"] == "legacy_unstructured"

    # v2.0 missing bench_env, bench_env=None, or swapouts_delta=None MUST fail
    for mutate in (
        lambda d: d.pop("bench_env"),
        lambda d: d.__setitem__("bench_env", None),
        lambda d: d["bench_env"].__setitem__("swapouts_delta", None),
        lambda d: d["bench_env"].pop("swapouts_delta"),
    ):
        v2 = _make_v2_llm_profile()
        mutate(v2)
        errs = schema.validate_profile(v2, "llm", p)
        assert any("bench_env" in e or "swapouts_delta" in e for e in errs)

    # v1.1 missing bench_env or swapouts_delta=None MUST fail
    v11_no_env = _make_llm_profile(bench_spec_version="1.1")
    del v11_no_env["bench_env"]
    assert any("bench_env" in e for e in schema.validate_profile(v11_no_env, "llm", p))

    # Version-downgrade bypass: v1.0 carrying v2.0 metrics.tg_by_task or m2m_bench_v2 without swapouts_delta fails
    downgrade_tbt = _make_v2_llm_profile(bench_spec_version="1.0")
    del downgrade_tbt["bench_env"]
    assert any("version-downgrade bypass" in e for e in schema.validate_profile(downgrade_tbt, "llm", p))

    downgrade_env = _make_llm_profile(
        bench_spec_version="1.0",
        bench_env={"timing_source": "m2m_bench_v2", "swapouts_delta": None},
    )
    assert any("version-downgrade bypass" in e for e in schema.validate_profile(downgrade_env, "llm", p))


def test_t15_live_repo_preserves_90_v1_profiles_and_37_recommendations() -> None:
    records = registry.load_registry(REPO_ROOT, include_superseded=False)
    v10_profiles = []
    v10_recs_by_tier: dict[tuple[str, int], int] = {}
    for rec in records:
        for prof in rec.profiles:
            spec_ver = str(prof.get("bench_spec_version") or "1.0")
            if spec_ver == "1.0":
                v10_profiles.append((rec.category, prof))
                assert "bench_env" not in prof or prof["bench_env"] is None
                sw = schema.classify_swap_state(prof)
                assert sw["state"] == "legacy_unstructured"
                assert sw["swapouts_delta"] is None
                assert sw["zero_swap_verified"] is False
                if prof.get("recommended") or prof.get("tier_recommended"):
                    key = (hardware.normalize_chip_family(str(prof.get("chip") or "")), int(prof["ram_gb"]))
                    v10_recs_by_tier[key] = v10_recs_by_tier.get(key, 0) + 1

    # 85 active v1.0 profiles & 34 recommendations preserved (5 v1.0 Gemma-4 mlx-4bit profiles superseded under Batch 2B v2.1 Gate 2)
    assert len(v10_profiles) == 85
    assert sum(v10_recs_by_tier.values()) == 34
    assert v10_recs_by_tier == {
        ("m4", 24): 8,
        ("m4-pro", 24): 9,
        ("m5-ultra", 256): 17,
    }


def test_ablation_steps_swapouts_allows_null_and_validates_final_step() -> None:
    p = Path("models/llm/qwen4-35b-a3b/profiles/m4-16g-sample-llm.yaml")
    prof = _make_llm_profile(
        ablation_steps=[
            {
                "step": "1. Stock baseline (unstructured log)",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "tg_avg_tok_s": 32.0,
                "swapouts": None,
            },
            {
                "step": "2. Optimal",
                "layer": "speculative",
                "public_stage_key": "speculative_decoding",
                "tg_avg_tok_s": 55.7,
                "swapouts": 0,
            },
        ]
    )
    assert schema.validate_profile(prof, "llm", p) == []

    # Boolean swapouts rejected
    bad_bool = deepcopy(prof)
    bad_bool["ablation_steps"][0]["swapouts"] = False
    assert any("ablation_steps[0].swapouts" in e for e in schema.validate_profile(bad_bool, "llm", p))

    # State 2 experimental profile with matching final ablation swapouts passes
    vp = Path("models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml")
    vprof = _make_experimental_video_profile(
        ablation_steps=[
            {
                "step": "1. Stock",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "gen_s": 1285.56,
                "swapouts": 2564857,
            },
            {
                "step": "2. 4-Stage 3-bit",
                "layer": "m2m_opt",
                "public_stage_key": "two_stage_component_evict",
                "gen_s": 1252.24,
                "swapouts": 11668,
            },
        ]
    )
    assert schema.validate_profile(vprof, "video", vp) == []


# === 2. Machine Ledger Chassis / Slug / hw_model Validation ===


def test_validate_machine_ledger_chassis_mac_slug_and_hw_model() -> None:
    path = Path("machines/m4-16g.yaml")
    base: dict[str, Any] = {
        "machine_id": "m4-16g",
        "chip": "Apple M4 (10-core GPU)",
        "ram_gb": 16,
        "gpu_cores": 10,
        "chassis": "Mac mini",
        "mac_slug": "mac-mini-m4-16gb",
        "hw_model": "Mac16,10",
        "calibration": {"dram_bw_gbs": 120.0, "fp16_tflops": 9.2},
        "models": {"qwen4-35b-a3b": {"state": "admitted", "profiles": ["m4-16g-sample"]}},
    }
    assert schema.validate_machine_ledger(base, path) == []

    # hw_model omitted or None is allowed (e.g. m4-pro-24g, m5-ultra-256g)
    no_hwm = deepcopy(base)
    del no_hwm["hw_model"]
    assert schema.validate_machine_ledger(no_hwm, path) == []

    # Mixed chassis rejected
    bad_ch = deepcopy(base)
    bad_ch["chassis"] = "Mac mini / MacBook Air"
    assert any("chassis" in e for e in schema.validate_machine_ledger(bad_ch, path))

    # Mismatched chassis vs mac_slug prefix rejected
    bad_prefix = deepcopy(base)
    bad_prefix["mac_slug"] = "macbook-air-m4-16gb"
    assert any("mac_slug" in e and "mac-mini-" in e for e in schema.validate_machine_ledger(bad_prefix, path))

    # Invalid hw_model rejected
    bad_hwm = deepcopy(base)
    bad_hwm["hw_model"] = "UnknownBox"
    assert any("hw_model" in e for e in schema.validate_machine_ledger(bad_hwm, path))


# === 3. hardware.py hw.model & Chassis Detection (T16) ===


@pytest.mark.parametrize(
    "hw_model,expected_chassis",
    [
        ("Mac16,10", "Mac mini"),
        ("Mac16,11", "Mac mini"),
        ("Mac18,5", "Mac mini"),
        ("Mac16,12", "MacBook Air"),
        ("Mac16,5", "MacBook Pro"),
        ("Mac14,13", "Mac Studio"),
        ("Mac16,9", "Mac Studio"),
        ("Mac13,1", "Mac Studio"),
        ("Mac16,2", "iMac"),
        ("Mac14,8", "Mac Pro"),
        ("Macmini9,1", "Mac mini"),
        ("MacBookAir10,1", "MacBook Air"),
        ("MacBookPro18,3", "MacBook Pro"),
        ("iMac21,1", "iMac"),
    ],
)
def test_parse_chassis_from_hw_model_t16(hw_model: str, expected_chassis: str) -> None:
    assert hardware.parse_chassis_from_hw_model(hw_model) == expected_chassis


def test_detect_hardware_captures_hw_model_chassis_and_mac_slug_t16(monkeypatch: pytest.MonkeyPatch) -> None:
    sysctl_map = {
        "machdep.cpu.brand_string": "Apple M4",
        "hw.memsize": str(16 * 1024**3),
        "hw.model": "Mac16,10",
        "iogpu.wired_limit_mb": "12124",
        "iogpu.wired_lwm_mb": "10240",
    }
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hardware.platform, "mac_ver", lambda: ("27.2.1", ("", "", ""), "arm64"))
    monkeypatch.setattr(hardware, "_sysctl", lambda key: sysctl_map.get(key))
    monkeypatch.setattr(hardware, "_detect_gpu_cores", lambda: 10)
    monkeypatch.setattr(hardware, "_detect_metal_working_set_mb", lambda: 12124)

    hw = hardware.detect_hardware()
    assert hw.hw_model == "Mac16,10"
    assert hw.chassis == "Mac mini"
    assert hw.mac_slug == "mac-mini-m4-16gb"

    # HostHardware auto-derives chassis & mac_slug when constructed with hw_model
    manual = hardware.HostHardware("Darwin", "arm64", "Apple M4", 24, "26.4", 0, 0, 200.0, 10, None, "Mac16,12")
    assert manual.chassis == "MacBook Air"
    assert manual.mac_slug == "macbook-air-m4-24gb"

    # Legacy positional HostHardware without hw_model stays backward compatible
    legacy = hardware.HostHardware("Darwin", "arm64", "Apple M4", 24, "26.4", 0, 0, 200.0, 10)
    assert legacy.hw_model is None
    assert legacy.chassis is None
    assert legacy.mac_slug is None


# === 4. registry.py hardware_match & Evidence Enum (T16) ===


def test_hardware_match_gpu_cores_and_chassis_evidence_t16() -> None:
    lab_m4_24g = {
        "chip": "Apple M4 (10-core GPU)",
        "ram_gb": 24,
        "chassis": "Mac mini",
        "mac_slug": "mac-mini-m4-24gb",
    }

    # 8C != 10C MUST NOT match as exact / same_tier
    assert registry.hardware_match(lab_m4_24g, "m4", 24, 8) == "reference"
    assert registry.classify_hardware_match(lab_m4_24g, "m4", 24, 8, chassis="Mac mini") == "cross_tier_reference"
    assert registry.hardware_match(lab_m4_24g, "m4", 24, 8, detailed=True) == "cross_tier_reference"

    # 10C == 10C on Mac mini -> exact_chassis / same_tier
    assert registry.hardware_match(lab_m4_24g, "m4", 24, 10, chassis="Mac mini") == "same_tier"
    assert (
        registry.classify_hardware_match(lab_m4_24g, "m4", 24, 10, chassis="Mac mini", mac_slug="mac-mini-m4-24gb")
        == "exact_chassis"
    )
    assert (
        registry.hardware_match(
            lab_m4_24g, "m4", 24, 10, chassis="Mac mini", mac_slug="mac-mini-m4-24gb", detailed=True
        )
        == "exact_chassis"
    )

    # Same SoC (M4 10C 24GB) on MacBook Air -> same_soc_reference (and "reference" in legacy mode)
    assert (
        registry.classify_hardware_match(
            lab_m4_24g, "m4", 24, 10, chassis="MacBook Air", mac_slug="macbook-air-m4-24gb"
        )
        == "same_soc_reference"
    )
    assert (
        registry.hardware_match(lab_m4_24g, "m4", 24, 10, chassis="MacBook Air", mac_slug="macbook-air-m4-24gb")
        == "reference"
    )

    # Cross-tier (M4 Max 36GB -> M4 Pro 48GB)
    lab_m4_max_36g = {
        "chip": "Apple M4 Max (32-core GPU)",
        "gpu_cores": 32,
        "ram_gb": 36,
        "chassis": "Mac Studio",
        "mac_slug": "mac-studio-m4-max-36gb",
    }
    assert (
        registry.classify_hardware_match(
            lab_m4_max_36g, "m4-pro", 48, 20, chassis="Mac mini", mac_slug="mac-mini-m4-pro-48gb"
        )
        == "cross_tier_reference"
    )
    assert registry.hardware_match(lab_m4_max_36g, "m4-pro", 48, 20) == "reference"

    # Unspecified target -> unverified / unspecified
    assert registry.classify_hardware_match(lab_m4_24g, None, 24) == "unverified"
    assert registry.classify_hardware_match(None, "m4", 24) == "unverified"
    assert registry.hardware_match(lab_m4_24g, None, 24) == "unspecified"


# === 5. Unified Disk Thresholds (T16) & M4 Pro 24GB tested_macos vs min_macos ===


def test_unified_disk_thresholds_p_plus_2_and_p_plus_15_t16() -> None:
    # P = 24.2 (Qwen4 M4 16GB) -> min 26.2 / rec 39.2
    th = registry.disk_space_thresholds(24.2)
    assert th == {
        "install_disk_gb": 24.2,
        "min_free_disk_gib": 26.2,
        "recommended_free_disk_gib": 39.2,
    }
    assert registry.classify_disk_space(24.2, 24.2)["disk_status"] == "insufficient"
    assert registry.classify_disk_space(24.2, 26.19)["disk_status"] == "insufficient"
    assert registry.classify_disk_space(24.2, 26.2)["disk_status"] == "tight"
    assert registry.classify_disk_space(24.2, 39.19)["disk_status"] == "tight"
    assert registry.classify_disk_space(24.2, 39.2)["disk_status"] == "ok"

    # IEEE 754 float-drift guard (14.2 + 15.0 = 29.200000000000003 in binary float)
    assert registry.disk_space_thresholds(14.2)["recommended_free_disk_gib"] == 29.2
    assert registry.classify_disk_space(14.2, 29.2)["disk_status"] == "ok"

    # Ceil-0.1 rounding for non-tenth values
    assert registry.disk_space_thresholds(24.21) == {
        "install_disk_gb": 24.21,
        "min_free_disk_gib": 26.3,
        "recommended_free_disk_gib": 39.3,
    }

    # Wan2.2 M4 16GB: P = 132.8 -> 134.8 / 147.8
    records = {r.slug: r for r in registry.load_registry(REPO_ROOT)}
    wan_prof = next(
        p for p in records["wan2.2-t2v-a14b"].profiles if p["profile_id"] == "m4-16g-mlx3-4stage-480p-49f"
    )
    assert wan_prof["install_disk_gb"] == pytest.approx(132.8, abs=1e-6)
    compat_insuff = registry.check_profile_compatibility(wan_prof, free_disk_gb=134.7)
    compat_tight = registry.check_profile_compatibility(wan_prof, free_disk_gb=134.8)
    compat_ok = registry.check_profile_compatibility(wan_prof, free_disk_gb=147.8)
    assert compat_insuff["min_free_disk_gib"] == 134.8
    assert compat_insuff["recommended_free_disk_gib"] == 147.8
    assert compat_insuff["disk_status"] == "insufficient"
    assert compat_tight["disk_status"] == "tight"
    assert compat_ok["disk_status"] == "ok"


def test_m4_pro_24g_tested_macos_vs_min_macos_split() -> None:
    records = registry.load_registry(REPO_ROOT, include_superseded=False)
    split_profiles = []
    for rec in records:
        for prof in rec.profiles:
            if (
                hardware.normalize_chip_family(str(prof.get("chip") or "")) == "m4-pro"
                and int(prof.get("ram_gb") or 0) == 24
                and str(prof.get("macos") or "") == "26.3.1"
                and str(prof.get("min_macos") or "") == "26.4"
            ):
                split_profiles.append(prof)

    assert len(split_profiles) == 14
    for prof in split_profiles:
        assert prof["tested_macos"] == "26.3.1"
        c_old = registry.check_profile_compatibility(
            prof, ram_gb=24, chip_family="m4-pro", macos_version="26.3.1"
        )
        assert c_old["min_macos"] == "26.4"
        assert c_old["tested_macos"] == "26.3.1"
        assert c_old["os_ok"] is False
        assert c_old["compatible"] is False

        c_new = registry.check_profile_compatibility(
            prof, ram_gb=24, chip_family="m4-pro", macos_version="26.4"
        )
        assert c_new["os_ok"] is True
        assert c_new["compatible"] is True


def test_mcp_detect_mac_exposes_hw_model_chassis_and_slug(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_hw = hardware.HostHardware(
        "Darwin", "arm64", "Apple M4", 16, "27.2.1", 12124, 10240, 200.0, 10, 12124, "Mac16,10"
    )
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {})
    out = mcp_server.call_tool_impl("m2m_detect_mac", {})
    assert out["hw_model"] == "Mac16,10"
    assert out["chassis"] == "Mac mini"
    assert out["mac_slug"] == "mac-mini-m4-16gb"


def test_live_registry_enriches_chassis_and_wan22_state_2() -> None:
    records = {r.slug: r for r in registry.load_registry(REPO_ROOT, include_superseded=False)}
    q4_m4_16g = next(
        p for p in records["qwen4-35b-a3b"].profiles if p["profile_id"] == "m4-16g-splash-ud-iq2-xxs-ple256-ctx16k"
    )
    assert q4_m4_16g["chassis"] == "Mac mini"
    assert q4_m4_16g["mac_slug"] == "mac-mini-m4-16gb"
    assert q4_m4_16g["hw_model"] == "Mac16,10"
    assert q4_m4_16g["tested_macos"] == "27.2.1"
    assert (
        registry.classify_hardware_match(
            q4_m4_16g, "m4", 16, 10, chassis="Mac mini", mac_slug="mac-mini-m4-16gb"
        )
        == "exact_chassis"
    )
    assert (
        registry.classify_hardware_match(
            q4_m4_16g, "m4", 16, 10, chassis="MacBook Air", mac_slug="macbook-air-m4-16gb"
        )
        == "same_soc_reference"
    )
    assert registry.hardware_match(q4_m4_16g, "m4", 16, 8) == "reference"

    wan_m4 = next(
        p for p in records["wan2.2-t2v-a14b"].profiles if p["profile_id"] == "m4-16g-mlx3-4stage-480p-49f"
    )
    sw = schema.classify_swap_state(wan_m4)
    assert sw["state"] == "scoped_experimental_swap"
    assert sw["swapouts_delta"] == 11668
    assert sw["swap_scope"] == "stage1_umt5"
    assert sw["zero_swap_verified"] is False
    # M6 16GB usable record honestly discloses one-time Stage-1 UMT5 init swap (State 1B)
    wan_m6 = next(
        p for p in records["wan2.2-t2v-a14b"].profiles if p["profile_id"].startswith("m6-16g-")
    )
    sw_m6 = schema.classify_swap_state(wan_m6)
    assert sw_m6 == {
        "state": "scoped_init_swap",
        "swapouts_delta": 44436,
        "swap_scope": "stage1_umt5",
        "zero_swap_verified": False,
    }

