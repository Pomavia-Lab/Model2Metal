"""Unit tests for scripts/sota_radar.py (offline deterministic tests, zero network required)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sota_radar  # type: ignore


def test_sota_radar_family_matching_and_speed_comparison() -> None:
    baselines, known = sota_radar.build_local_baselines(REPO_ROOT)
    assert "glm-5.3" in baselines
    assert "gemma-4-26b-a4b" in baselines
    assert "flux2-klein-4b" in baselines
    assert len(sota_radar.ENGINE_WATCHLIST) == 6

    assert sota_radar.match_model_family("mlx-community/GLM-5.3-oQ2.5e-mtp") == "glm-5.3"
    assert sota_radar.match_model_family("unsloth/Muse-Spark-Open-816B-UD-IQ2_M-GGUF") == "muse-spark-open-816b"
    assert sota_radar.match_model_family("mlx-community/FLUX.2-klein-4B-4bit") == "flux2-klein-4b"

    # External claim slower than our 43.2 tok/s should NOT trigger an alert
    slower_txt = "On Apple M5 Ultra 256GB, GLM-5.3 achieves 31.5 tok/s decode."
    assert sota_radar.evaluate_speed_claims_in_text(slower_txt, "https://example.com/1", "Bench 1", baselines) == []

    # Prefill tok/s line should NOT be mistaken for decode tok/s
    prefill_txt = "On M5 Ultra, GLM-5.3 reaches pp4096 387.2 tok/s prefill."
    assert sota_radar.evaluate_speed_claims_in_text(prefill_txt, "https://example.com/2", "Bench 2", baselines) == []

    # External claim faster than our 43.2 tok/s MUST trigger an alert
    faster_txt = "New kernel on M5 Ultra 256GB pushes GLM-5.3 to 58.4 tok/s decode!"
    alerts = sota_radar.evaluate_speed_claims_in_text(faster_txt, "https://example.com/3", "Bench 3", baselines)
    assert len(alerts) == 1
    assert alerts[0]["slug"] == "glm-5.3"
    assert alerts[0]["claimed_val"] == 58.4
    assert alerts[0]["delta_pct"] > 30.0

    # Image claim faster (lower seconds) than FLUX.2-klein-4B (2.04s) MUST trigger an alert
    faster_img = "M5 Ultra warm FLUX.2-klein-4B generated 1024x1024 in 1.65 seconds."
    img_alerts = sota_radar.evaluate_speed_claims_in_text(faster_img, "https://example.com/4", "Bench 4", baselines)
    assert len(img_alerts) == 1
    assert img_alerts[0]["slug"] == "flux2-klein-4b"
    assert img_alerts[0]["claimed_val"] == 1.65
