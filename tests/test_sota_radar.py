"""Unit tests for scripts/sota_radar.py (deduplication, noise filtering & architecture re-test judge)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from model2metal.registry import load_registry  # noqa: E402
import sota_radar  # type: ignore  # noqa: E402


def test_sota_radar_family_matching_and_speed_comparison() -> None:
    baselines, _ = sota_radar.build_local_baselines(REPO_ROOT)
    assert "glm-5.3" in baselines
    assert "gemma-4-26b-a4b" in baselines
    assert "flux2-klein-4b" in baselines
    assert len(sota_radar.ENGINE_WATCHLIST) == 8
    watched_repos = {e["repo"] for e in sota_radar.ENGINE_WATCHLIST}
    assert "incoai/splash" in watched_repos
    assert "drawthingsai/draw-things-community" in watched_repos

    assert sota_radar.match_model_family("mlx-community/GLM-5.3-oQ2.5e-mtp") == "glm-5.3"
    assert sota_radar.match_model_family("unsloth/Muse-Spark-Open-816B-UD-IQ2_M-GGUF") == "muse-spark-open-816b"
    assert sota_radar.match_model_family("mlx-community/FLUX.2-klein-4B-4bit") == "flux2-klein-4b"

    slower_txt = "On Apple M5 Ultra 256GB, GLM-5.3 achieves 31.5 tok/s decode."
    assert sota_radar.evaluate_speed_claims_in_text(slower_txt, "https://example.com/1", "Bench 1", baselines) == []

    prefill_txt = "On M5 Ultra, GLM-5.3 reaches pp4096 387.2 tok/s prefill."
    assert sota_radar.evaluate_speed_claims_in_text(prefill_txt, "https://example.com/2", "Bench 2", baselines) == []

    faster_txt = "New kernel on M5 Ultra 256GB pushes GLM-5.3 to 58.4 tok/s decode!"
    alerts = sota_radar.evaluate_speed_claims_in_text(faster_txt, "https://example.com/3", "Bench 3", baselines)
    assert len(alerts) == 1
    assert alerts[0]["slug"] == "glm-5.3"
    assert alerts[0]["claimed_val"] == 58.4
    assert alerts[0]["delta_pct"] > 20.0

    faster_img = "M5 Ultra warm FLUX.2-klein-4B generated 1024x1024 in 1.65 seconds."
    img_alerts = sota_radar.evaluate_speed_claims_in_text(faster_img, "https://example.com/4", "Bench 4", baselines)
    assert len(img_alerts) == 1
    assert img_alerts[0]["slug"] == "flux2-klein-4b"
    assert img_alerts[0]["claimed_val"] == 1.65


def test_deduplication_and_anti_spam_filters() -> None:
    # 1. Reject CUDA-only / hobbyist uncensored re-uploads
    assert not sota_radar.is_apple_silicon_hf_candidate("TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm", downloads=5000)
    assert not sota_radar.is_apple_silicon_hf_candidate("Tyne-kor/Qwen4-35B-A3B-NVFP4-Heretic-Basalt", downloads=25000)
    assert not sota_radar.is_apple_silicon_hf_candidate("hxyulin/Qwen4-35B-A3B-NVFP4-RCO-Down8", downloads=0)
    assert not sota_radar.is_apple_silicon_hf_candidate("unsloth/Mistral-Large-4-1T-A52B-NVFP4", downloads=1000)

    # 2. Accept trusted Apple Silicon formats (including incoai & RadixArk DFlash2)
    assert sota_radar.is_apple_silicon_hf_candidate("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", downloads=10)
    assert sota_radar.is_apple_silicon_hf_candidate("unsloth/Qwen4-35B-A3B-GGUF", downloads=10)
    assert sota_radar.is_apple_silicon_hf_candidate("incoai/GLM-5.3-DFlash2", downloads=10)
    assert not sota_radar.is_apple_silicon_hf_candidate("incoai/GLM-5.3-NVFP4", downloads=5000)
    assert sota_radar.is_apple_silicon_hf_candidate("RadixArk/Qwen4-35B-A3B-Dflash2", downloads=10)
    assert not sota_radar.is_apple_silicon_hf_candidate("RadixArk/Qwen4-35B-A3B-NVFP4", downloads=50000)

    # 3. Collapse sibling bit-widths into identical topic bucket
    t1 = sota_radar.hf_topic_bucket("qwen4-35b-a3b (new)", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", ["oq4e", "mtp"])
    t2 = sota_radar.hf_topic_bucket("qwen4-35b-a3b (new)", "mlx-community/Qwen4-35B-A3B-oQ8e-mtp", ["oq8e", "mtp"])
    assert t1 == t2 == "hf_topic:qwen4-35b-a3b (new):mlx-community:oq-mtp"
    assert sota_radar.hf_topic_bucket("glm-5.3", "incoai/GLM-5.3-DFlash2", ["dflash2"]) == "hf_topic:glm-5.3:incoai:dflash"

    # 4. Reject non-inference commit noise & short-acronym false substring hits
    omlx_kw = ("dflash", "q4a8", "qwen", "ple", "ane")
    assert sota_radar.is_high_signal_commit("feat: add an HTTPS listener with TLS settings", omlx_kw) == []
    assert sota_radar.is_high_signal_commit("fix(cuda-helper): register qwen4_moe in helper", omlx_kw) == []
    assert sota_radar.is_high_signal_commit("feat(api): accept GBNF grammar on /v1/completions (#6289)", omlx_kw) == []
    assert sota_radar.is_high_signal_commit("Read a decode lane's rows cleanly", omlx_kw) == []
    assert sota_radar.is_high_signal_commit("Read an MLX table's PLE rows with ANE offload", omlx_kw) == ["ple", "ane"]
    assert sota_radar.is_high_signal_commit("perf(dflash): keep nucleus verify on predrafted steps", omlx_kw) == ["dflash"]


def test_architecture_retest_judge_and_state_dedup() -> None:
    records = load_registry(REPO_ROOT)
    fake_eng = [
        {"repo": "ml-explore/mlx", "sha": "7666ea571897", "message": "[Metal] Faster gated_delta_fused_nax kernel (#5074)"},
        {"repo": "jundot/omlx", "sha": "4fb81c921ea5", "message": "perf(dflash): keep the nucleus verify on predrafted sampled steps (#6074)"},
        {"repo": "ggml-org/llama.cpp", "sha": "c8abb2d842ab", "message": "metal : fix FA kv_rows extra buffer sizing for quantized KV (#33887)"},
        {"repo": "ggml-org/llama.cpp", "sha": "a0292428f74e", "message": "metal : add native F8_E4M3 support (#33533)"},
    ]
    latest_rel = {"jundot/omlx": "v0.8.5"}
    empty_state = {"pushed_retest_keys": [], "seen_hf_repos": ["mlx-community/qwen4-35b-a3b-oq4e-mtp"]}

    plan1 = sota_radar.evaluate_architecture_retests(records, fake_eng, [], [], latest_rel, empty_state, force_audit=False)
    must_slugs = {x["slug"] for x in plan1["must_retest"]}
    rec_slugs = {x["slug"] for x in plan1["recommended_retest"]}
    skip_slugs = {x["slug"] for x in plan1["skip_roofline"]}

    assert {"qwen3.6-35b-a3b", "qwen3.8-flash-next", "inkling-2-mini", "glm-5.3"}.issubset(must_slugs)
    assert {"qwen3.8-27b", "gemma-4-26b-a4b", "muse-spark-open-816b", "deepseek-v4.1-flash"}.issubset(rec_slugs)
    assert {"glm-5.3-flash", "minimax-h3-image", "qwen-image-2.1", "minimax-h3"}.issubset(skip_slugs)

    # Second run with pushed_retest_keys populated MUST suppress all already-pushed retest items!
    pushed = [
        r["retest_key"]
        for k in ("must_retest", "recommended_retest", "new_arch_onboard")
        for r in plan1[k]
    ]
    state2 = {"pushed_retest_keys": pushed, "seen_hf_repos": []}
    plan2 = sota_radar.evaluate_architecture_retests(records, fake_eng, [], [], latest_rel, state2, force_audit=False)
    assert plan2["must_retest"] == []
    assert plan2["recommended_retest"] == []
    assert plan2["new_arch_onboard"] == []


def test_version_parsers_and_multi_tier_speed_claims() -> None:
    # Semver with pre-release ordering
    assert sota_radar._parse_semver_tuple("v0.8.5") < sota_radar._parse_semver_tuple("v0.8.6rc1")
    assert sota_radar._parse_semver_tuple("v0.8.6rc1") < sota_radar._parse_semver_tuple("v0.8.6rc2")
    assert sota_radar._parse_semver_tuple("v0.8.6rc2") < sota_radar._parse_semver_tuple("v0.8.6")
    assert sota_radar._parse_semver_tuple("1.7.8") < sota_radar._parse_semver_tuple("1.8.0") < sota_radar._parse_semver_tuple("1.9.0")
    assert sota_radar._parse_semver_tuple("v.0.24.0") == sota_radar._parse_semver_tuple("v0.24.0")

    # Draw Things CalVer normalization across Homebrew CLI & GitHub Releases
    assert sota_radar._parse_drawthings_calver("Draw Things CLI v1.20260430") == (2026, 4, 30, 0)
    assert sota_radar._parse_drawthings_calver("v26.1128.0") == (2026, 11, 28, 0)
    assert (
        sota_radar._parse_drawthings_calver("Draw Things CLI v1.20260430")
        < sota_radar._parse_drawthings_calver("v26.1023.0")
        < sota_radar._parse_drawthings_calver("v26.1128.0")
    )

    baselines, _ = sota_radar.build_local_baselines(REPO_ROOT)

    # Apple-to-apple M4 Pro 24GB beat alert (current peak ~119.5 tok/s)
    m4pro_fast = "On Mac mini M4 Pro 24GB, Splash pushes Qwen4-35B-A3B to 145.0 tok/s decode!"
    al_m4pro = sota_radar.evaluate_speed_claims_in_text(m4pro_fast, "https://example.com/m4p", "Splash Bench", baselines)
    assert len(al_m4pro) == 1
    assert al_m4pro[0]["slug"] == "qwen4-35b-a3b"
    assert al_m4pro[0]["hardware_tier"] == "M4 Pro 24GB"

    # Slower M4 Pro 24GB claim & C=4 batch claim must NOT fire
    m4pro_slow = "On Mac mini M4 Pro 24GB, Qwen4-35B-A3B gets 105.0 tok/s single stream and C=4 185.0 tok/s."
    assert sota_radar.evaluate_speed_claims_in_text(m4pro_slow, "https://example.com/m4p2", "Bench", baselines) == []

    # M4 16GB Z-Image-Turbo beat alert (current best 74.41s)
    m4_16g_img = "M4 16GB Draw Things Z-Image-Turbo generated 1024x1024 in 60.50 seconds."
    al_16g = sota_radar.evaluate_speed_claims_in_text(m4_16g_img, "https://example.com/16g", "DT Bench", baselines)
    assert len(al_16g) == 1
    assert al_16g[0]["slug"] == "z-image-turbo"
    assert al_16g[0]["hardware_tier"] == "M4 16GB"

    # Unverified tier (M4 Max 128GB) must NEVER cross-compare against 16GB/24GB/256GB baselines
    unverified_tier = "On M4 Max 128GB, Qwen4-35B-A3B reaches 210.0 tok/s decode."
    assert sota_radar.evaluate_speed_claims_in_text(unverified_tier, "https://example.com/128g", "Bench", baselines) == []


def test_splash_release_commit_and_unlock_evaluation() -> None:
    records = load_registry(REPO_ROOT)
    empty_state: dict[str, list[str]] = {"pushed_retest_keys": [], "seen_hf_repos": []}

    # 1. Pre-1.8.0 commit on already-verified Splash 1.8.0 must NOT spam verified models
    pre_release_signals = [
        {
            "type": "engine_release",
            "repo": "incoai/splash",
            "label": "Splash",
            "tag": "1.8.0",
            "date": "2026-12-09T07:53:58Z",
            "title": "Splash 1.8.0",
            "summary": "16.5% faster Qwen4 agent decode and 4-bit KV.",
            "is_new": False,
        },
        {
            "type": "engine_commit",
            "repo": "incoai/splash",
            "label": "Splash",
            "sha": "46b4cbcf1234",
            "date": "2026-12-09T06:48:38Z",
            "message": "Read an MLX table's PLE rows as aligned blocks while draft verifies",
            "is_new": False,
        },
    ]
    plan_same = sota_radar.evaluate_architecture_retests(
        records, pre_release_signals, [], [], {"incoai/splash": "1.8.0"}, empty_state, force_audit=True
    )
    assert plan_same["must_retest"] == []
    assert plan_same["recommended_retest"] == []

    # 1b. Already-verified oMLX v0.8.6rc1 release must NOT falsely re-trigger DFlash on 0.8.6rc1 models
    omlx_same_signals = [
        {
            "type": "engine_release",
            "repo": "jundot/omlx",
            "label": "oMLX",
            "tag": "v0.8.6rc1",
            "date": "2026-12-07T02:30:28Z",
            "title": "0.8.6rc1",
            "summary": "oMLX 0.8.6rc1 adds DFlash for Qwen4-35B-A3B.",
            "is_new": False,
        },
    ]
    plan_omlx_same = sota_radar.evaluate_architecture_retests(
        records, omlx_same_signals, [], [], {"jundot/omlx": "v0.8.6rc1"}, empty_state, force_audit=True
    )
    assert plan_omlx_same["must_retest"] == []
    assert plan_omlx_same["recommended_retest"] == []

    # 2. Brand-new future Splash 1.9.9 release + Gemma-4 unlock must fire across verified tiers & candidate unlock
    splash_199_signals = [
        {
            "type": "engine_release",
            "repo": "incoai/splash",
            "label": "Splash",
            "tag": "1.9.9",
            "prev_tag": "1.9.0",
            "date": "2026-12-28T10:00:00Z",
            "title": "Splash 1.9.9",
            "summary": "Faster Qwen4 DFlash2 Metal kernel and initial Gemma-4-26B support!",
            "url": "https://github.com/incoai/splash/releases/tag/1.9.9",
            "is_new": True,
        },
    ]
    plan_new = sota_radar.evaluate_architecture_retests(
        records, splash_199_signals, [], [], {"incoai/splash": "1.9.9"}, empty_state, force_audit=False
    )
    must_by_slug = {x["slug"]: x for x in plan_new["must_retest"]}
    all_retest_slugs = set(must_by_slug) | {x["slug"] for x in plan_new["recommended_retest"]}

    assert {"qwen4-35b-a3b", "qwen3.6-35b-a3b", "qwen3.8-27b", "inkling-2-mini"}.issubset(all_retest_slugs)
    assert "gemma-4-26b-a4b" in must_by_slug
    assert {"M4 16GB", "M4 24GB", "M4 Pro 24GB"}.issubset(set(must_by_slug["qwen4-35b-a3b"]["affected_tiers"]))

    # Dedup suppresses identical keys on second run
    pushed = [r["retest_key"] for k in ("must_retest", "recommended_retest") for r in plan_new[k]]
    plan_dup = sota_radar.evaluate_architecture_retests(
        records, splash_199_signals, [], [], {"incoai/splash": "1.9.9"}, {"pushed_retest_keys": pushed}, force_audit=False
    )
    assert plan_dup["must_retest"] == []
    assert plan_dup["recommended_retest"] == []


def test_drawthings_release_evaluation_and_lark_card() -> None:
    records = load_registry(REPO_ROOT)
    empty_state: dict[str, list[str]] = {"pushed_retest_keys": [], "seen_hf_repos": []}

    dt_signals = [
        {
            "type": "engine_release",
            "repo": "drawthingsai/draw-things-community",
            "label": "Draw Things",
            "tag": "v26.1215.0",
            "prev_tag": "v26.1128.0",
            "date": "2026-12-15T12:00:00Z",
            "title": "v26.1215.0",
            "summary": "* Support MiniMax H3 Image series models and faster i8x Metal FlashAttention for draw-things-cli.",
            "url": "https://github.com/drawthingsai/draw-things-community/releases/tag/v26.1215.0",
            "is_new": True,
        },
    ]
    plan = sota_radar.evaluate_architecture_retests(
        records,
        dt_signals,
        [],
        [],
        {"drawthingsai/draw-things-community": "v26.1215.0"},
        empty_state,
        force_audit=False,
    )
    all_items = {x["slug"]: x for x in (plan["must_retest"] + plan["recommended_retest"])}
    skip_slugs = {x["slug"] for x in plan["skip_roofline"]}

    assert {"flux2-klein-4b", "z-image-turbo", "qwen-image-2.1", "minimax-h3-image", "minimax-h3"}.issubset(set(all_items))
    assert {"M4 16GB", "M4 24GB", "M4 Pro 24GB", "M4 Max 36GB"}.issubset(set(all_items["z-image-turbo"]["affected_tiers"]))
    assert "v26.1128.0 → v26.1215.0" in " ".join(all_items["z-image-turbo"]["reasons"])
    assert "deepseek-v4.1-flash" in skip_slugs

    # Verify Lark markdown rendering works cleanly for 8 engines & includes keyword + affected_tiers
    report = {
        "scanned_at": "2026-12-11 12:00:00 +0800",
        "digest_hash": "abcdef1234567890",
        "tracked_models": len(records),
        "tracked_profiles": sum(len(r.profiles) for r in records),
        "speed_alerts": [],
        "hf_new_weights": [],
        "engine_signals": dt_signals,
        "retest_plan": plan,
        "opened_issues": [],
    }
    hdr, md = sota_radar.format_lark_markdown(report, is_retest_audit=False)
    assert "8 大引擎" in md
    assert "M4 Pro 24GB" in md
    assert "Draw Things v26.1215.0" in md
    assert "model2metal" in (hdr + md).lower() or "pomavia" in (hdr + md).lower()
