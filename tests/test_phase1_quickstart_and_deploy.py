"""Phase 1 tests: hardware-aware recommendations, engine registry, deploy, quickstart, verify & docs integrity."""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model2metal import cli
from model2metal.engines import (
    CANONICAL_ENGINE_IDS,
    build_personalized_launch_cmd,
    infer_engine_id,
    resolve_install_guide,
    resolve_profile_weights,
)
from model2metal.hardware import HostHardware, normalize_chip_family
from model2metal.mcp_server import call_tool_impl
from model2metal.registry import (
    find_repo_root,
    is_profile_safe_for_ram,
    load_registry,
    recommend_top_picks_for_host,
)
from model2metal.roofline import compute_profile_roofline, compute_three_point_ruler, extract_baseline_short_label
from model2metal.schema import (
    FORBIDDEN_INTERNAL_TERMS,
    VALID_ROLE_TAGS,
    classify_usability_tier,
    extract_max_context_tokens,
    validate_profile,
)


def test_normalize_chip_family_and_baseline_short_label() -> None:
    assert normalize_chip_family("Apple M5 Ultra (80-core GPU)") == "m5-ultra"
    assert normalize_chip_family("Apple M4 Pro (16-core GPU)") == "m4-pro"
    assert normalize_chip_family("Apple M4 (10-core GPU)") == "m4"
    assert normalize_chip_family("m4_pro") == "m4-pro"
    assert normalize_chip_family("M6") == "m6"
    assert normalize_chip_family("Intel Xeon") == ""

    assert extract_baseline_short_label(
        "Ollama 0.40.21 GGUF UD-Q3_K_XL on same M4 24GB (vllm-mlx C4=34.3 & stalls at 4K; llama.cpp Q2=40.1)"
    ) == "Ollama"
    assert extract_baseline_short_label(
        "llama.cpp b13067 UD-IQ3_XXS on same M4 Pro 24GB (E-003 Splash 1.7.8 ctx16K)"
    ) == "llama.cpp"
    assert extract_baseline_short_label("PyTorch 2.15 MPS Diffusers BF16 on same M4 Pro 24GB") == "PyTorch MPS"
    assert extract_baseline_short_label("Stock mflux CLI --low-ram 8-bit single-shot on same M4 24GB") == "Stock mflux"
    assert extract_baseline_short_label("oMLX 0.8.6rc1 stock oQ4e-mtp out-of-box load") == "Stock oMLX"
    assert extract_baseline_short_label("") == ""


def test_schema_validates_tier_recommended_and_role_tag() -> None:
    base_prof = {
        "profile_id": "m4-pro-24g-demo",
        "chip": "Apple M4 Pro (16-core GPU)",
        "ram_gb": 24,
        "engine": "Splash v1.8.0",
        "quantization": "UD-IQ3_XXS",
        "mode": "pure-ram",
        "recommended": False,
        "tier_recommended": True,
        "role_tag": "daily-best",
        "metrics": {"pp_4k_tok_s": 700.0, "tg_peak_tok_s": 110.0},
        "quality_check": {"passed": True, "summary": "3/3 pass"},
        "recipe": {"launch_cmd": "splash serve --model demo:UD-IQ3_XXS"},
    }
    assert validate_profile(base_prof, "llm", Path("models/llm/demo/profiles/m4-pro-24g-demo.yaml")) == []

    bad_prof = dict(base_prof, tier_recommended="yes", role_tag="invalid-role")
    errs = validate_profile(bad_prof, "llm", Path("models/llm/demo/profiles/m4-pro-24g-demo.yaml"))
    assert any("tier_recommended" in e for e in errs)
    assert any("role_tag" in e for e in errs)

    # All 24GB profiles must have valid tier_recommended + role_tag:
    # - tiers with >=1 smooth/usable profile must have exactly 1 tier_recommended=True
    # - experimental-only tiers (e.g. Wan2.2 on base M4 24GB) must have 0 tier_recommended
    records = load_registry()
    for rec in records:
        for chip_tag in ("m4-pro", "m4"):
            p24 = [
                p for p in rec.profiles
                if int(p["ram_gb"]) == 24 and normalize_chip_family(p["chip"]) == chip_tag
            ]
            if not p24:
                continue
            has_usable = any(classify_usability_tier(rec.category, p)["is_recommendable"] for p in p24)
            expected_rec_cnt = 1 if has_usable else 0
            assert sum(1 for p in p24 if p.get("tier_recommended") is True) == expected_rec_cnt, (rec.slug, chip_tag)
            for p in p24:
                assert p.get("role_tag") in VALID_ROLE_TAGS, (rec.slug, p["profile_id"])

    # All 16GB M4 and M6 tiers: every chip tier with at least one Gate 4-eligible zero-sudo profile
    # (smooth/usable, and >=8192 zero-swap context for LLM/VLM) has exactly 1 tier_recommended profile;
    # experimental-only or 4K-only slots (e.g. M4 16GB qwen-image-2.1 / wan2.2, or 4K UD-IQ2_XS after
    # v2.1 Gate 2 superseded 16K UD-IQ2_XXS) have 0.
    for rec in records:
        for chip_tag in ("m4", "m6"):
            p16 = [
                p for p in rec.profiles
                if int(p["ram_gb"]) == 16 and normalize_chip_family(p["chip"]) == chip_tag
            ]
            if not p16:
                continue
            for p in p16:
                assert p.get("role_tag") in VALID_ROLE_TAGS, (rec.slug, p["profile_id"])
            has_gate4_daily_eligible = any(
                classify_usability_tier(rec.category, p)["is_recommendable"]
                and not p.get("requires_sudo")
                and (
                    rec.category not in ("llm", "vlm")
                    or str(p.get("bench_spec_version") or "1.0") == "1.0"
                    or (extract_max_context_tokens(p) or 0) >= 8192
                )
                for p in p16
            )
            expected_rec_cnt = 1 if has_gate4_daily_eligible else 0
            assert sum(1 for p in p16 if p.get("tier_recommended") is True) == expected_rec_cnt, (rec.slug, f"{chip_tag}-16g")
            for p in p16:
                if p.get("tier_recommended") is True:
                    assert "sudo sysctl" not in str((p.get("recipe") or {}).get("launch_cmd") or "").lower(), (rec.slug, p["profile_id"])


def test_engine_registry_maps_all_86_profiles_and_weight_strategies() -> None:
    records = load_registry()
    total = 0
    for rec in records:
        for p in rec.profiles:
            total += 1
            eid = infer_engine_id(p["engine"], p["recipe"])
            assert eid in CANONICAL_ENGINE_IDS, (rec.slug, p["profile_id"], p["engine"])
            weights = resolve_profile_weights(rec.meta, p)
            assert weights["engine_id"] == eid
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            tp = compute_three_point_ruler(rec.category, p, rf, rec.meta)
            assert "baseline_short_label" in tp
    assert total >= 86

    by_slug = {r.slug: r for r in records}

    # 24GB Qwen4 must use Splash native-auto-pull GGUF, NEVER 36GB MLX oQ4e-mtp
    q4_24 = by_slug["qwen4-35b-a3b"].recommended_profiles(ram_gb=24, chip_family="m4-pro")[0]
    w_q4 = resolve_profile_weights(by_slug["qwen4-35b-a3b"].meta, q4_24)
    assert w_q4["weight_strategy"] == "native-auto-pull"
    assert w_q4["splash_model_spec"] == "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS"
    assert "oQ4e-mtp" not in (w_q4["hf_repo"] or "")

    # 24GB FLUX.2-klein-4B & Z-Image-Turbo must use Draw Things .ckpt, not Diffusers BF16
    for img_slug, ckpt in (("flux2-klein-4b", "flux_2_klein_4b_i8x.ckpt"), ("z-image-turbo", "z_image_turbo_1.0_i8x.ckpt")):
        p_img = by_slug[img_slug].recommended_profiles(ram_gb=24, chip_family="m4-pro")[0]
        w_img = resolve_profile_weights(by_slug[img_slug].meta, p_img)
        assert w_img["weight_strategy"] == "draw-things-ckpt"
        assert w_img["ckpt_file"] == ckpt

    # 24GB Qwen-Image-2.1 Turbo must point to Qwen/Qwen-Image-2.1-Turbo
    p_qimg = by_slug["qwen-image-2.1"].recommended_profiles(ram_gb=24, chip_family="m4-pro")[0]
    w_qimg = resolve_profile_weights(by_slug["qwen-image-2.1"].meta, p_qimg)
    assert w_qimg["hf_repo"] == "Qwen/Qwen-Image-2.1-Turbo"

    # 16GB Gemma-4 llama.cpp profile must resolve exact Unsloth GGUF repo & allow_patterns
    p_g4_16 = by_slug["gemma-4-26b-a4b"].recommended_profiles(ram_gb=16, chip_family="m4")[0]
    w_g4_16 = resolve_profile_weights(by_slug["gemma-4-26b-a4b"].meta, p_g4_16)
    assert w_g4_16["hf_repo"] == "unsloth/gemma-4-26B-A4B-it-GGUF"
    assert w_g4_16["allow_patterns"] == ["*UD-IQ2_XXS*"]

    # Splash macOS < 26.4 version warning
    g_old = resolve_install_guide("splash", q4_24, macos_version="26.3.1")
    g_new = resolve_install_guide("splash", q4_24, macos_version="27.2.1")
    assert "splash_macos26_3_build.patch" in g_old["macos_warning"]
    assert g_new["macos_warning"] == ""


def test_hardware_aware_recommendations_zero_oom_across_tiers() -> None:
    records = load_registry()

    # 1. M4 Pro 24GB: all 10 runnable models safe, zero M5 Ultra profiles leak, exact M4 Pro tier_recommended selected
    m4p_picks = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m4-pro")
    assert len(m4p_picks) == 4
    assert m4p_picks[0]["slug"] == "qwen4-35b-a3b"
    assert m4p_picks[0]["profile_id"] == "m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4"
    assert m4p_picks[1]["slug"] == "qwen3.6-35b-a3b"
    assert m4p_picks[1]["profile_id"] == "m4-pro-24g-splash-ud-iq3-xxs"
    assert m4p_picks[2]["slug"] == "flux2-klein-4b"
    assert m4p_picks[3]["slug"] == "wan2.2-t2v-a14b"
    assert m4p_picks[3]["profile_id"] == "m4-pro-24g-mlx4-seq-480p-49f"
    assert m4p_picks[3]["usability_tier"] == "usable"

    for r in records:
        if r.min_ram_gb <= 24:
            profs = r.recommended_profiles(ram_gb=24, chip_family="m4-pro")
            assert profs, r.slug
            top = profs[0]
            assert is_profile_safe_for_ram(top, 24)
            assert int(top["ram_gb"]) == 24
            if r.slug not in ("minimax-h3-image", "minimax-h3"):
                assert normalize_chip_family(top["chip"]) == "m4-pro"
            assert top.get("tier_recommended") is True, (r.slug, top["profile_id"])
            assert "m5-ultra" not in top["profile_id"]

    # 1b. Apple M6 24GB (E-014): full 170 GB/s ceiling, 12 verified models incl. MiniMax H3-Image & H3 24GB unlocks
    from model2metal.roofline import resolve_chip_ceilings
    assert resolve_chip_ceilings("Apple M6 (12-core GPU)", ram_gb=24) == (170.0, 20.5)
    m6_24_picks = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m6")
    assert [c["slug"] for c in m6_24_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b", "wan2.2-t2v-a14b"]
    assert all(c["ram_gb"] == 24 and c["zero_sudo"] is True and c["profile_id"].startswith("m6-24g-") for c in m6_24_picks)
    for r in records:
        if r.min_ram_gb <= 24:
            profs = r.recommended_profiles(ram_gb=24, chip_family="m6")
            assert profs and normalize_chip_family(profs[0]["chip"]) == "m6" and int(profs[0]["ram_gb"]) == 24, r.slug

    # 2. Base M4 24GB: picks m4-24g tier_recommended profiles and excludes experimental-only Wan2.2 (21.1 min)
    m4_picks = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m4")
    assert [c["slug"] for c in m4_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b"]
    assert m4_picks[0]["profile_id"] == "m4-24g-splash-ud-iq3-xxs-ctx16k"
    assert m4_picks[1]["profile_id"] == "m4-24g-splash-ud-q2-k-xl-bf16state"
    assert all(c["usability_tier"] in ("smooth", "usable") for c in m4_picks)

    # 2b. Base M4 16GB: returns 3 zero-swap picks (exact-host guard still excludes experimental wan2.2 on M4 16GB)
    m4_16_picks = recommend_top_picks_for_host(records, ram_gb=16, chip_family="m4")
    assert [c["slug"] for c in m4_16_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b"]
    assert all(c["ram_gb"] == 16 and c["zero_sudo"] is True for c in m4_16_picks)

    # 2c. Apple M6 16GB: unlocks all 4 Best Picks (including Usable Wan2.2 378.6s) and uses 153 GB/s SKU ceiling
    from model2metal.roofline import resolve_chip_ceilings
    assert resolve_chip_ceilings("Apple M6 (12-core GPU)", ram_gb=16) == (153.0, 20.5)
    assert resolve_chip_ceilings("Apple M6 (12-core GPU)", ram_gb=32) == (170.0, 20.5)
    m6_16_picks = recommend_top_picks_for_host(records, ram_gb=16, chip_family="m6")
    assert [c["slug"] for c in m6_16_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b", "wan2.2-t2v-a14b"]
    assert all(c["ram_gb"] == 16 and c["zero_sudo"] is True and c["profile_id"].startswith("m6-16g-") for c in m6_16_picks)

    # 2d. Apple M4 Max 36GB (32-core GPU): 410 GB/s SKU ceiling (vs 40C 546 GB/s), 4 Best Picks + MiniMax H3-Image 36G unlock
    assert resolve_chip_ceilings("Apple M4 Max (32-core GPU)", ram_gb=36) == (410.0, 29.3)
    assert resolve_chip_ceilings("Apple M4 Max (40-core GPU)", ram_gb=128) == (546.0, 36.6)
    m4max_36_picks = recommend_top_picks_for_host(records, ram_gb=36, chip_family="m4-max")
    assert [c["slug"] for c in m4max_36_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b", "wan2.2-t2v-a14b"]
    assert all(c["ram_gb"] == 36 and c["zero_sudo"] is True and c["profile_id"].startswith("m4-max-36g-") for c in m4max_36_picks)

    # 2e. Apple M1 Max 64GB (24-core GPU): 15.6 TFLOPS 24C ceiling (vs 32C 20.8), 4 Best Picks + 180B & MiniMax H3 64G unlocks
    assert resolve_chip_ceilings("Apple M1 Max (24-core GPU)", ram_gb=64) == (400.0, 15.6)
    assert resolve_chip_ceilings("Apple M1 Max (32-core GPU)", ram_gb=64) == (400.0, 20.8)
    m1max_64_picks = recommend_top_picks_for_host(records, ram_gb=64, chip_family="m1-max")
    assert [c["slug"] for c in m1max_64_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b", "wan2.2-t2v-a14b"]
    assert all(c["ram_gb"] == 64 and c["zero_sudo"] is True and c["profile_id"].startswith("m1-max-64g-") for c in m1max_64_picks)

    # 2f. Apple M2 Max 32GB (30-core GPU): 21.5 TFLOPS 30C ceiling (vs 38C 27.2), 4 Best Picks + H3-Image & MiniMax H3 32G unlocks
    assert resolve_chip_ceilings("Apple M2 Max (30-core GPU)", ram_gb=32) == (400.0, 21.5)
    assert resolve_chip_ceilings("Apple M2 Max (38-core GPU)", ram_gb=32) == (400.0, 27.2)
    m2max_32_picks = recommend_top_picks_for_host(records, ram_gb=32, chip_family="m2-max")
    assert [c["slug"] for c in m2max_32_picks] == ["qwen4-35b-a3b", "qwen3.6-35b-a3b", "flux2-klein-4b", "wan2.2-t2v-a14b"]
    assert all(c["ram_gb"] == 32 and c["zero_sudo"] is True and c["profile_id"].startswith("m2-max-32g-") for c in m2max_32_picks)

    # 3. Generic --ram 24 (no chip): prefers M4 Pro 24G over alphabetical M4 24G, zero OOM
    by_slug = {r.slug: r for r in records}
    assert by_slug["qwen4-35b-a3b"].recommended_profiles(ram_gb=24)[0]["profile_id"].startswith("m4-pro-24g-")
    assert by_slug["gemma-4-26b-a4b"].recommended_profiles(ram_gb=24)[0]["profile_id"] == "m4-pro-24g-4bit-dflash-q4-tq4"
    assert by_slug["minimax-h3-image"].recommended_profiles(ram_gb=32, chip_family="m2-max")[0]["profile_id"] == "m2-max-32g-draw-things-i4x-1k"
    assert by_slug["minimax-h3-image"].recommended_profiles(ram_gb=36, chip_family="m4-max")[0]["profile_id"] == "m4-max-36g-draw-things-i4x-2k"
    assert by_slug["qwen3.8-flash-next"].recommended_profiles(ram_gb=64, chip_family="m1-max")[0]["profile_id"] == "m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2"
    assert by_slug["minimax-h3"].recommended_profiles(ram_gb=32, chip_family="m2-max")[0]["profile_id"] == "m2-max-32g-draw-things-fasth3-i4x-448p-73f"
    assert by_slug["minimax-h3"].recommended_profiles(ram_gb=64, chip_family="m1-max")[0]["profile_id"] == "m1-max-64g-draw-things-fasth3-i4x-448p-73f"

    # 4. Simulated unverified chip M6 24GB falls back cleanly to 24GB safe profiles
    m6_q4 = by_slug["qwen4-35b-a3b"].recommended_profiles(ram_gb=24, chip_family="m6")[0]
    assert int(m6_q4["ram_gb"]) == 24

    # 5. Simulated M4 Max 128GB unlocks MiniMax-H3 / H3-Image (64G/36G Draw Things + 128G TE-offload) without 145+ GB OOM
    h3_128 = by_slug["minimax-h3"].recommended_profiles(ram_gb=128, chip_family="m4-max")
    assert "m5-ultra-256g-pih3-2step-dwd-5s-te-offload" in {p["profile_id"] for p in h3_128}
    assert "m1-max-64g-draw-things-fasth3-i4x-448p-73f" in {p["profile_id"] for p in h3_128}
    h3i_128 = by_slug["minimax-h3-image"].recommended_profiles(ram_gb=128, chip_family="m4-max")
    h3i_128_ids = {p["profile_id"] for p in h3i_128}
    assert {
        "m4-max-36g-draw-things-i4x-2k",
        "m1-max-64g-draw-things-i4x-1k",
        "m1-max-64g-draw-things-i8x-2k",
        "m5-ultra-256g-mps-bf16-2k-te-offload",
    }.issubset(h3i_128_ids)
    assert all(float(p.get("peak_ram_gb", 0) or 0) <= 128.0 for p in h3i_128)

    # 6. Flagship M5 Ultra 256GB picks 256GB recommended profiles (including GLM-5.3 @ 252.8 GB)
    m5_picks = recommend_top_picks_for_host(records, ram_gb=256, chip_family="m5-ultra")
    assert m5_picks[0]["slug"] == "deepseek-v4.1-flash"
    assert by_slug["glm-5.3"].recommended_profiles(ram_gb=256, chip_family="m5-ultra")[0]["profile_id"] == "m5-ultra-256g-ud-iq2-m-mtp-llamacpp"


def test_deploy_and_setup_runner_for_splash_omlx_and_mflux_2stage(tmp_path: Path, capsys, recipe_service) -> None:
    # 1. Qwen4 24GB dry-run via CLI locks Splash GGUF + hf-mirror, never 36GB oQ4e-mtp
    rc = cli.main(["deploy", "qwen4-35b-a3b", "--chip", "m4-pro", "--ram", "24", "--cn", "--dry-run"])
    assert rc == 0
    dp_data = json.loads(capsys.readouterr().out)
    assert dp_data["profile_id"] == "m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4"
    assert dp_data["weight_strategy"] == "native-auto-pull"
    assert "hf-mirror.com" in dp_data["download_command"]
    assert "oQ4e-mtp" not in json.dumps(dp_data)

    # 2. Gemma-4 24GB setup runner injects flags into m2m_omlx_settings.json + m2m_omlx_recipe.txt + kv_roll fix, zero /path/to/
    gemma_dir = tmp_path / "gemma-4-26b-a4b"
    setup_gemma = call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "gemma-4-26b-a4b",
            "model_dir": str(gemma_dir),
            "chip": "m4-pro",
            "ram_gb": 24,
            "use_cn_mirror": True,
        },
    )
    assert setup_gemma["profile_id"] == "m4-pro-24g-4bit-dflash-q4-tq4"
    assert setup_gemma["zero_sudo"] is True
    settings_file = gemma_dir / "m2m_omlx_settings.json"
    recipe_file = gemma_dir / "m2m_omlx_recipe.txt"
    runner_sh = gemma_dir / "run_m2m_optimized.sh"
    assert settings_file.is_file() and recipe_file.is_file() and runner_sh.is_file()
    settings_json = json.loads(settings_file.read_text(encoding="utf-8"))
    assert settings_json["dflash_draft_quant_bits"] == 4
    assert settings_json["turboquant_kv_enabled"] is True
    assert settings_json["turboquant_kv_bits"] == 4.0
    assert recipe_file.read_text(encoding="utf-8").startswith("omlx-recipe:1:")
    sh_txt = runner_sh.read_text(encoding="utf-8")
    assert "patch_omlx_kv_roll_reserve_room" in sh_txt
    assert "/path/to/" not in sh_txt
    assert str(gemma_dir) in sh_txt

    # 3. FLUX.2-klein-9B 24GB uses packaged `python3 -m model2metal.runners.dit_2stage`, zero /path/to/
    flux_dir = tmp_path / "flux2-klein-9b"
    setup_flux = call_tool_impl(
        "m2m_setup_optimized_runner",
        {"slug": "flux2-klein-9b", "model_dir": str(flux_dir), "chip": "m4-pro", "ram_gb": 24},
    )
    assert setup_flux["profile_id"] == "m4-pro-24g-mflux-2stage-4bit"
    flux_sh = (flux_dir / "run_m2m_optimized.sh").read_text(encoding="utf-8")
    assert "python3 -m model2metal.runners.dit_2stage" in flux_sh
    assert "scripts/m2m_dit_24gb.py" not in flux_sh
    assert "/path/to/" not in flux_sh

    # 4. Every profile's personalized launch_cmd has zero leftover /path/to/ placeholders
    for rec in load_registry():
        for p in rec.profiles:
            cmd = build_personalized_launch_cmd(rec, p, tmp_path / rec.slug)
            assert "/path/to/" not in cmd, (rec.slug, p["profile_id"], cmd)


def test_quickstart_interactive_wizard_simulated_m4_pro_24gb(tmp_path: Path, monkeypatch, capsys, recipe_service) -> None:
    fake_hw = HostHardware(
        os_name="Darwin",
        arch="arm64",
        chip="Apple M4 Pro (16-core GPU)",
        ram_gb=24,
        macos_version="26.4.0",
        wired_limit_mb=None,
        wired_lwm_mb=None,
        free_disk_gb=250.0,
        gpu_cores=16,
    )
    monkeypatch.setattr(cli, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr("model2metal.mcp_server.detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(cli, "detect_installed_engines", lambda: {"splash": False, "omlx": False})
    monkeypatch.setattr("model2metal.mcp_server._detect_installed_engines", lambda: {"splash": False, "omlx": False})

    # Answers: pick [1] Qwen4 -> [n] skip auto-install engine -> [y] generate runner
    answers = iter(["1", "n", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    rc = cli.main(["quickstart", "--cn", "--dest-root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Qwen4-35B-A3B" in out
    assert "brew install incoai/tap/splash" in out
    assert "http://127.0.0.1:8000/v1" in out
    assert "m2m verify qwen4-35b-a3b" in out
    runner = tmp_path / "qwen4-35b-a3b" / "run_m2m_optimized.sh"
    assert runner.is_file()
    assert "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS" in runner.read_text(encoding="utf-8")


def test_verify_against_local_mock_openai_sse_server(capsys) -> None:
    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen4-35b-a3b-mock"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("def ", "merge_sort", "(arr):", "\n    return ", "sorted(arr)"):
                    chunk = json.dumps({"choices": [{"delta": {"content": tok}}]})
                    self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.01)
                usage = json.dumps({"choices": [], "usage": {"completion_tokens": 20}})
                self.wfile.write(f"data: {usage}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rc = cli.main(["verify", "qwen4-35b-a3b", "--url", f"http://127.0.0.1:{port}/v1", "--chip", "m4-pro", "--ram", "24"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Live Decode:" in out
        assert "qwen4-35b-a3b-mock" in out
        assert "Out-of-Box Base" in out
        assert "Pomavia Target" in out
    finally:
        srv.shutdown()
        srv.server_close()


def test_dit_2stage_packaged_cli_and_docs_links_and_cleanliness() -> None:
    from model2metal.runners import dit_2stage

    parser = dit_2stage.build_arg_parser()
    parsed = parser.parse_args(["--arch", "flux2-9b", "--model-dir", "/tmp/m", "--prompt", "hi", "--out-png", "x.png"])
    assert parsed.out_png == "x.png"

    repo = find_repo_root()
    matrix_txt = (repo / "MATRIX.md").read_text(encoding="utf-8")
    assert "M4 · 24G" in matrix_txt
    assert "M4 Pro / M5 / M6 · 24–32G" in matrix_txt
    assert "### 4.1b LLM / VLM — Mainstream 24 GB" in matrix_txt
    assert "### 4.2b Image & Video — Mainstream 24 GB" in matrix_txt

    # Verify relative markdown links and zero forbidden terms across root & Quickstart docs
    forbidden = (*FORBIDDEN_INTERNAL_TERMS, "闲鱼", "淘宝", "向日葵", "报销")
    doc_paths = [
        repo / "README.md",
        repo / "README.zh-CN.md",
        repo / "MATRIX.md",
        repo / "docs" / "QUICKSTART.md",
        repo / "docs" / "QUICKSTART.zh-CN.md",
        *(repo / "models" / rel / "README.md" for rel in (
            "llm/qwen4-35b-a3b",
            "llm/qwen3.6-35b-a3b",
            "llm/inkling-2-mini",
            "llm/gemma-4-26b-a4b",
            "llm/qwen3.8-27b",
            "image/flux2-klein-4b",
            "image/z-image-turbo",
            "image/flux2-klein-9b",
            "image/qwen-image-2.1",
            "video/wan2.2-t2v-a14b",
        )),
    ]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for dp in doc_paths:
        txt = dp.read_text(encoding="utf-8")
        low = txt.lower()
        for term in forbidden:
            assert term not in low, f"{dp} contains forbidden term '{term}'"
        for raw_target in link_re.findall(txt):
            target = raw_target.split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (dp.parent / target).resolve()
            assert resolved.exists(), f"Broken relative link '{raw_target}' in {dp.relative_to(repo)}"
