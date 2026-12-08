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
    assert len(sota_radar.ENGINE_WATCHLIST) == 6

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

    # 2. Accept trusted Apple Silicon formats
    assert sota_radar.is_apple_silicon_hf_candidate("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", downloads=10)
    assert sota_radar.is_apple_silicon_hf_candidate("unsloth/Qwen4-35B-A3B-GGUF", downloads=10)

    # 3. Collapse sibling bit-widths into identical topic bucket
    t1 = sota_radar.hf_topic_bucket("qwen4-35b-a3b (new)", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", ["oq4e", "mtp"])
    t2 = sota_radar.hf_topic_bucket("qwen4-35b-a3b (new)", "mlx-community/Qwen4-35B-A3B-oQ8e-mtp", ["oq8e", "mtp"])
    assert t1 == t2 == "hf_topic:qwen4-35b-a3b (new):mlx-community:oq-mtp"

    # 4. Reject non-inference commit noise
    omlx_kw = ("dflash", "q4a8", "qwen")
    assert sota_radar.is_high_signal_commit("feat: add an HTTPS listener with TLS settings", omlx_kw) == []
    assert sota_radar.is_high_signal_commit("fix(cuda-helper): register qwen4_moe in helper", omlx_kw) == []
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

    assert {"qwen3.6-35b-a3b", "qwen3.8-flash-next", "gemma-4-26b-a4b", "glm-5.3"}.issubset(must_slugs)
    assert {"qwen3.8-27b", "muse-spark-open-816b", "deepseek-v4.1-flash"}.issubset(rec_slugs)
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
