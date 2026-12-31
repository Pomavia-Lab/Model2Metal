"""Unit & integration tests for the 8 machine ledgers and `scripts/backfill_v1_1.py`."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import certify_all_machines, certify_machine
from model2metal.schema import (
    PUBLIC_STAGE_KEYS,
    validate_machine_ledger,
    validate_ocp_gates,
    validate_profile,
)

EXPECTED_MACHINES = (
    "m5-ultra-256g",
    "m5-ultra-96g",
    "m4-pro-24g",
    "m4-24g",
    "m4-16g",
    "m6-16g",
    "m6-24g",
    "m6-32g",
    "m4-max-36g",
    "m4-max-128g",
    "m1-max-64g",
    "m2-max-32g",
    "m1-pro-16g",
)


def _load_backfill_module():
    script_path = REPO_ROOT / "scripts" / "backfill_v1_1.py"
    spec = importlib.util.spec_from_file_location("backfill_v1_1", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_8_machine_ledgers_calibrated_and_grand_slam_certified() -> None:
    machines_dir = REPO_ROOT / "machines"
    present = sorted(p.stem for p in machines_dir.glob("*.yaml"))
    assert present == sorted(EXPECTED_MACHINES)

    for mid in EXPECTED_MACHINES:
        lpath = machines_dir / f"{mid}.yaml"
        doc = yaml.safe_load(lpath.read_text(encoding="utf-8"))
        assert validate_machine_ledger(doc, lpath) == []

        cal = doc["calibration"]
        assert float(cal["dram_bw_gbs"]) > 50.0
        assert int(cal["zero_sudo_wired_limit_mb"]) > 8000
        assert int(cal["sudo_wired_limit_mb"]) >= int(cal["zero_sudo_wired_limit_mb"])
        assert int(doc["gpu_cores"]) > 0
        tflops = (
            cal.get("fp16_tflops")
            or cal.get("bf16_tflops")
            or cal.get("peak_tflops")
            or 0.0
        )
        assert float(tflops) > 1.0

        res = certify_machine(lpath, repo_root=REPO_ROOT)
        assert res["passed"] is True, f"{mid} failed certify_machine: {res['errors']}"
        assert res["coverage_pct"] == 100.0
        assert res["missing_models"] == []
        assert res["counts"]["missing"] == 0

    fleet = certify_all_machines(repo_root=REPO_ROOT)
    assert fleet["passed"] is True
    assert fleet["grand_slam_complete"] is True
    assert len(fleet["machines"]) == len(EXPECTED_MACHINES)


def test_dry_run_is_strictly_non_destructive_on_repo(tmp_path: Path) -> None:
    mod = _load_backfill_module()
    profile_paths = sorted((REPO_ROOT / "models").glob("*/*/profiles/*.yaml"))
    assert len(profile_paths) >= 245
    before_hashes = {p: _sha256_file(p) for p in profile_paths}

    out_dir = tmp_path / "audit_out"
    rc = mod.main(
        [
            "--dry-run",
            "--repo-root",
            str(REPO_ROOT),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "backfill_audit_report.md").is_file()
    assert (out_dir / "backfill_audit_report.json").is_file()

    after_hashes = {p: _sha256_file(p) for p in profile_paths}
    assert before_hashes == after_hashes, "dry-run MUST NOT mutate any profile YAML on disk"

    report = json.loads((out_dir / "backfill_audit_report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "dry-run"
    assert report["summary"]["e007_fabricated_ttft_count"] == 0
    assert report["summary"]["validation_error_count"] == 0


def test_ngram_cross_request_cache_sample_exclusion() -> None:
    mod = _load_backfill_module()
    ngram_row = {
        "tag": "llamacpp_iq2_xxs_ngram",
        "c1": [34.4, 41.91],  # run-2 hit cross-request output ngram cache
        "contexts": {
            "1024": {"tg_tok_s": 35.98},
            "4096": {"tg_tok_s": 35.29},
        },
    }
    samples = mod._compute_row_llm_samples(ngram_row, is_ngram_mod=True)
    assert samples == [34.4, 35.98, 35.29]

    normal_row = {
        "tag": "omlx_4bit_fp16_dflash2",
        "c1": [64.0, 68.2],
        "contexts": {"4096": {"tg_tok_s": 61.5}},
    }
    assert mod._compute_row_llm_samples(normal_row) == [64.0, 68.2]


def test_apply_v1_1_backfill_e007_null_ttft_gate4_and_unusable_exclusion(tmp_path: Path) -> None:
    mod = _load_backfill_module()
    repo = tmp_path / "synthetic_repo"
    releases = tmp_path / "releases"

    # 1. Create synthetic sanitized release bundles (E-007 summary + E-008 JSONL)
    e007_dir = releases / "evidence-e007"
    e008_dir = releases / "evidence-e008"
    e007_dir.mkdir(parents=True)
    e008_dir.mkdir(parents=True)

    e007_txt = e007_dir / "e007_parsed_summary.sanitized.txt"
    e007_txt.write_text(
        "\n".join(
            [
                "=== e007_wave1_llm.jsonl ===",
                "[01] qwen4-35b-a3b | llamacpp_iq1m | W=11.00G sw=0 | C1=[52.4, 52.4] | C4=96.0 | ctx=[1024:1100.0/50.0, 4096:1250.0/48.0]",
                "[02] qwen4-35b-a3b | splash_iq2xxs_auto | W=10.80G sw=0 | C1=[57.0, 58.0] | C4=140.0 | ctx=[1024:1300.0/55.0, 4096:1450.0/56.0]",
                "[03] qwen4-35b-a3b | splash_iq2xxs_ctx32k_nvfp4 | W=11.20G sw=0 | C1=[88.0, 90.8] | C4=210.0 | ctx=[1024:1400.0/85.0, 4096:1516.3/86.0]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    e008_llm = e008_dir / "e008_wave1_llm.sanitized.jsonl"
    e008_records = [
        # Model 1 (`qwen4-35b-a3b`) on M4 Max 36GB: <3-bit claiming daily-best while 4-bit peer is smooth -> Gate 4 swap!
        {
            "slug": "qwen4-35b-a3b",
            "tag": "ollama_stock_q4_k_m",
            "engine": "Ollama 0.40.22",
            "quant": "Q4_K_M",
            "c1": [62.0, 62.0],
            "peak_wired_gb": 23.4,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 820.0, "tg_tok_s": 61.5, "ttft_s": 4.98}},
        },
        {
            "slug": "qwen4-35b-a3b",
            "tag": "splash_q4kxl_auto",
            "engine": "Splash v1.8.0",
            "quant": "GGUF UD-Q4_K_XL",
            "c1": [100.0, 102.0],
            "peak_wired_gb": 25.1,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 1480.0, "tg_tok_s": 99.5, "ttft_s": 2.75}},
        },
        {
            "slug": "qwen4-35b-a3b",
            "tag": "splash_iq2xxs_fast",
            "engine": "Splash v1.8.0",
            "quant": "GGUF UD-IQ2_XXS",
            "c1": [140.0, 150.0],
            "peak_wired_gb": 16.0,
            "swapouts_delta": 0,
            "contexts": {
                "1024": {"pp_tok_s": 1350.0, "tg_tok_s": 144.0, "ttft_s": 0.76},
                "4096": {"pp_tok_s": 1520.0, "tg_tok_s": 142.0, "ttft_s": 2.69},
            },
        },
        {
            "slug": "qwen4-35b-a3b",
            "tag": "splash_q4kxl_27800m",
            "engine": "Splash v1.8.0",
            "quant": "GGUF UD-Q4_K_XL",
            "c1": [134.0, 137.8],
            "peak_wired_gb": 26.8,
            "swapouts_delta": 0,
            "contexts": {
                "1024": {"pp_tok_s": 1345.0, "tg_tok_s": 135.0, "ttft_s": 0.76},
                "4096": {"pp_tok_s": 1526.0, "tg_tok_s": 134.2, "ttft_s": 2.68},
            },
        },
        # Model 2 (`slow-test-llm`) on M4 Max 36GB: Peak was 9.5 tok/s, multi-prompt avg drops to 6.5 (<8.0 unusable!)
        {
            "slug": "slow-test-llm",
            "tag": "llamacpp_q4_slow",
            "engine": "llama.cpp b13170",
            "quant": "GGUF Q4_K_M",
            "c1": [9.5, 3.5],
            "peak_wired_gb": 22.0,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 120.0, "tg_tok_s": 6.0, "ttft_s": 34.1}},
        },
    ]
    e008_llm.write_text("\n".join(json.dumps(r) for r in e008_records) + "\n", encoding="utf-8")

    e007_sha = _sha256_file(e007_txt)
    e008_sha = _sha256_file(e008_llm)
    manifest = {
        "schema_version": "1.0",
        "experiments": {
            "E-007": {
                "release_tag": "evidence-e007",
                "files": {
                    "e007_parsed_summary.txt": {
                        "release_tag": "evidence-e007",
                        "sanitized_file": e007_txt.name,
                        "format": "txt",
                        "sha256": e007_sha,
                        "evidence_ref": f"evidence-e007:{e007_txt.name}",
                    }
                },
            },
            "E-008": {
                "release_tag": "evidence-e008",
                "files": {
                    "e008_wave1_llm.jsonl": {
                        "release_tag": "evidence-e008",
                        "sanitized_file": e008_llm.name,
                        "format": "jsonl",
                        "sha256": e008_sha,
                        "evidence_ref": f"evidence-e008:{e008_llm.name}",
                    }
                },
            },
        },
    }
    manifest_path = releases / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. Build minimal synthetic repo with 2 models, 5 profiles (m6-16g, m4-max-36g, m5-ultra-256g) & 1 machine ledger
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'm2m-synthetic'\nversion = '0.1.0'\n", encoding="utf-8")
    _write_yaml(
        repo / "models/llm/qwen4-35b-a3b/meta.yaml",
        {
            "slug": "qwen4-35b-a3b",
            "name": "Qwen4-35B-A3B",
            "category": "llm",
            "architecture": "Sparse MoE (35B total, 3.0B active)",
            "total_params_b": 35.0,
            "active_params_b": 3.0,
            "hf_repo": "Qwen/Qwen4-35B-A3B",
        },
    )
    _write_yaml(
        repo / "models/llm/slow-test-llm/meta.yaml",
        {
            "slug": "slow-test-llm",
            "name": "Slow-Test-LLM-32B",
            "category": "llm",
            "architecture": "Dense Transformer (32B)",
            "total_params_b": 32.0,
            "active_params_b": 32.0,
            "hf_repo": "test/Slow-Test-LLM-32B",
        },
    )

    # E-007 profile (with an accidental pre-existing ttft_1k_s that MUST be stripped so 0 fabricated TTFT remain)
    _write_yaml(
        repo / "models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml",
        {
            "profile_id": "m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4",
            "chip": "Apple M6 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "macos": "27.4",
            "min_macos": "15.0",
            "min_chip": "m4",
            "requires_sudo": False,
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ2_XXS (NVFP4 KV)",
            "disk_gb": 11.5,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-12",
            "metrics": {
                "pp_4k_tok_s": 1516.3,
                "tg_peak_tok_s": 90.8,
                "tg_4k_tok_s": 86.0,
                "ttft_1k_s": 0.99,
                "peak_wired_gb": 11.2,
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "splash serve --ctx-size 32768 --kv-quant nvfp4"},
        },
    )

    # E-008 profiles: 2-bit claiming daily-best while 4-bit sibling is smooth -> triggers Gate 4 reassignment
    _write_yaml(
        repo / "models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-iq2xxs-fast.yaml",
        {
            "profile_id": "m4-max-36g-splash-iq2xxs-fast",
            "chip": "Apple M4 Max (32-core GPU)",
            "ram_gb": 36,
            "min_ram_gb": 24,
            "macos": "27.2.1",
            "min_macos": "15.0",
            "min_chip": "m4",
            "requires_sudo": False,
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ2_XXS",
            "disk_gb": 11.5,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-13",
            "metrics": {
                "pp_4k_tok_s": 1520.0,
                "tg_peak_tok_s": 150.0,
                "tg_16k_tok_s": 138.0,
                "peak_wired_gb": 16.0,
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "splash serve --ctx-size 32768"},
        },
    )
    _write_yaml(
        repo / "models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml",
        {
            "profile_id": "m4-max-36g-splash-ud-q4-k-xl-27800m",
            "chip": "Apple M4 Max (32-core GPU)",
            "ram_gb": 36,
            "min_ram_gb": 36,
            "macos": "27.2.1",
            "min_macos": "15.0",
            "min_chip": "m4",
            "requires_sudo": False,
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-Q4_K_XL",
            "disk_gb": 20.6,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": False,
            "role_tag": "high-precision",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-13",
            "metrics": {
                "pp_4k_tok_s": 1526.0,
                "tg_peak_tok_s": 137.8,
                "tg_16k_tok_s": 130.0,
                "peak_wired_gb": 26.8,
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "splash serve --ctx-size 32768 --weights 27800M"},
        },
    )

    # E-008 profile that drops below 8.0 tok/s when switching Peak (9.5) -> Avg (6.5) -> unusable exclusion!
    _write_yaml(
        repo / "models/llm/slow-test-llm/profiles/m4-max-36g-llamacpp-q4-slow.yaml",
        {
            "profile_id": "m4-max-36g-llamacpp-q4-slow",
            "chip": "Apple M4 Max (32-core GPU)",
            "ram_gb": 36,
            "min_ram_gb": 36,
            "macos": "27.2.1",
            "min_macos": "15.0",
            "min_chip": "m1",
            "requires_sudo": False,
            "engine": "llama.cpp b13170",
            "quantization": "GGUF Q4_K_M",
            "disk_gb": 19.2,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": False,
            "role_tag": "experimental",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-13",
            "metrics": {
                "pp_4k_tok_s": 120.0,
                "tg_peak_tok_s": 9.5,
                "peak_wired_gb": 22.0,
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "llama-server -c 16384"},
        },
    )

    # E-001 (v1.0) profile on M5 Ultra 256GB: must remain bench_spec_version == "1.0"
    _write_yaml(
        repo / "models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-bf16-mtp.yaml",
        {
            "profile_id": "m5-ultra-256g-bf16-mtp",
            "chip": "Apple M5 Ultra (80-core GPU)",
            "ram_gb": 256,
            "min_ram_gb": 96,
            "macos": "27.2",
            "min_macos": "15.0",
            "min_chip": "m1",
            "requires_sudo": False,
            "engine": "oMLX 0.2.14",
            "quantization": "BF16 + MTP",
            "disk_gb": 70.0,
            "mode": "pure-ram",
            "recommended": True,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-07",
            "metrics": {
                "pp_4k_tok_s": 2800.0,
                "tg_peak_tok_s": 165.0,
                "tg_16k_tok_s": 158.0,
                "peak_wired_gb": 74.2,
            },
            "baseline": {
                "tg_tok_s": 95.0,
                "pp_tok_s": 2650.0,
                "pp_context": "4K",
                "peak_wired_gb": 73.5,
                "source": "mlx-lm single-step BF16 baseline on same M5 Ultra 256GB",
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "omlx serve --max-model-len 32768"},
        },
    )

    _write_yaml(
        repo / "machines/m4-max-36g.yaml",
        {
            "machine_id": "m4-max-36g",
            "chip": "Apple M4 Max (32-core GPU)",
            "chip_family": "m4-max",
            "gpu_cores": 32,
            "ram_gb": 36,
            "macos_version": "27.2.1",
            "calibrated_date": "2026-12-13",
            "calibration": {
                "dram_bw_gbs": 410.0,
                "fp16_tflops": 18.0,
                "zero_sudo_wired_limit_mb": 28753,
                "sudo_wired_limit_mb": 32768,
            },
            "models": {
                "admitted": {
                    "qwen4-35b-a3b": [
                        "m4-max-36g-splash-iq2xxs-fast",
                        "m4-max-36g-splash-ud-q4-k-xl-27800m",
                    ],
                    "slow-test-llm": ["m4-max-36g-llamacpp-q4-slow"],
                },
                "measured_rejected": {},
                "physically_infeasible": {},
            },
        },
    )

    report = mod.run_backfill(repo, manifest_path=manifest_path, apply_changes=True)
    assert report["summary"]["validation_error_count"] == 0, report["validation_errors"]
    assert report["summary"]["e007_fabricated_ttft_count"] == 0
    assert report["summary"]["unusable_exclusions_count"] == 1
    assert report["summary"]["gate4_adjustments_count"] == 1

    # Verify E-007 null TTFT & true C1 mean
    p_e007 = yaml.safe_load(
        (repo / "models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml").read_text(encoding="utf-8")
    )
    assert p_e007["bench_spec_version"] == "1.1"
    assert p_e007["metrics"]["tg_avg_tok_s"] == pytest.approx(89.4, abs=0.1)
    assert not any(k.startswith("ttft_") for k in p_e007["metrics"])
    assert p_e007["bench_env"]["evidence_ref"].startswith("evidence-e007:")
    assert len(p_e007["bench_env"]["evidence_sha256"]) == 64

    # Verify Gate 4 <3-bit reassignment on M4 Max 36GB
    p_2bit = yaml.safe_load(
        (repo / "models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-iq2xxs-fast.yaml").read_text(encoding="utf-8")
    )
    p_4bit = yaml.safe_load(
        (repo / "models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml").read_text(encoding="utf-8")
    )
    assert p_2bit["tier_recommended"] is False
    assert p_2bit["role_tag"] == "speed-max"
    assert p_4bit["tier_recommended"] is True
    assert p_4bit["role_tag"] == "daily-best"
    assert p_4bit["metrics"]["tg_avg_tok_s"] == pytest.approx(135.9, abs=0.1)
    assert p_4bit["metrics"]["ttft_4k_s"] == pytest.approx(2.68, abs=0.01)
    assert len(p_4bit["ablation_steps"]) >= 2
    assert all(s["public_stage_key"] in PUBLIC_STAGE_KEYS for s in p_4bit["ablation_steps"])
    assert p_4bit["ablation_steps"][-1]["swapouts"] == 0
    assert "bottleneck_audit" in p_4bit  # 135.9 tok/s * ~2.2GB << 60% of 410 GB/s -> Gate 3 populated!

    # Verify v1.0 retention on M5 Ultra 256GB
    p_v10_path = repo / "models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-bf16-mtp.yaml"
    p_v10 = yaml.safe_load(p_v10_path.read_text(encoding="utf-8"))
    assert p_v10["bench_spec_version"] == "1.0"
    assert p_v10["precision_tier"] == "lossless"
    assert p_v10["gpu_cores"] == 80
    assert len(p_v10["ablation_steps"]) == 2
    assert validate_profile(p_v10, "llm", p_v10_path) == []

    # Verify unusable profile was unlinked and shifted into measured_rejected in machines/m4-max-36g.yaml
    assert not (repo / "models/llm/slow-test-llm/profiles/m4-max-36g-llamacpp-q4-slow.yaml").exists()
    m4max_ledger = yaml.safe_load((repo / "machines/m4-max-36g.yaml").read_text(encoding="utf-8"))
    assert "slow-test-llm" not in m4max_ledger["models"]["admitted"]
    assert "slow-test-llm" in m4max_ledger["models"]["measured_rejected"]

    cert = certify_machine(repo / "machines/m4-max-36g.yaml", repo_root=repo)
    assert cert["passed"] is True, cert["errors"]
    p_4bit_path = repo / "models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml"
    assert validate_ocp_gates(p_4bit, "llm", p_4bit_path, peer_profiles=[p_2bit, p_4bit]) == []


def test_gate4_16gb_context_reassignment_usability_shift_and_media_timing(tmp_path: Path) -> None:
    mod = _load_backfill_module()
    repo = tmp_path / "synthetic_repo2"
    releases = tmp_path / "releases2"
    e006_dir = releases / "evidence-e006"
    e009_dir = releases / "evidence-e009"
    e006_dir.mkdir(parents=True)
    e009_dir.mkdir(parents=True)

    e006_jsonl = e006_dir / "e006_wave1_and_media.sanitized.jsonl"
    e006_records = [
        {
            "slug": "qwen3.8-27b",
            "tag": "ollama_stock_iq2s",
            "engine": "Ollama 0.40.21",
            "quant": "UD-IQ2_S",
            "c1": [8.2, 8.2],
            "peak_wired_gb": 11.4,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 59.1, "tg_tok_s": 8.1, "ttft_s": 70.1}},
        },
        {
            "slug": "qwen3.8-27b",
            "tag": "splash_iq2xxs_ane_4k",
            "engine": "Splash v1.8.0",
            "quant": "GGUF UD-IQ2_XXS",
            "c1": [17.1, 17.1],
            "peak_wired_gb": 10.9,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 145.6, "tg_tok_s": 17.1, "ttft_s": 28.09}},
        },
        {
            "slug": "qwen3.8-27b",
            "tag": "splash_iq2xxs_noane_16k",
            "engine": "Splash v1.8.0",
            "quant": "GGUF UD-IQ2_XXS",
            "c1": [17.1, 17.1],
            "peak_wired_gb": 11.2,
            "swapouts_delta": 0,
            "contexts": {
                "4096": {"pp_tok_s": 61.2, "tg_tok_s": 17.1, "ttft_s": 71.28},
                "16384": {"pp_tok_s": 60.5, "tg_tok_s": 16.8, "ttft_s": 270.0},
            },
        },
        {
            "slug": "flux2-klein-4b",
            "tag": "mps_bf16_offload",
            "engine": "PyTorch 2.15 MPS",
            "quant": "BF16",
            "ok": True,
            "cold_total_s": 78.5,
            "gen_s": 78.5,
            "peak_wired_gb": 10.8,
            "swapouts_delta": 2119657,
        },
        {
            "slug": "flux2-klein-4b",
            "tag": "mflux_2stage_bf16",
            "engine": "mflux 0.24.0 2-Stage",
            "quant": "BF16",
            "ok": True,
            "cold_total_s": 19.8,
            "warm_s": 12.4,
            "gen_s": 12.4,
            "peak_wired_gb": 9.1,
            "swapouts_delta": 0,
        },
    ]
    e006_jsonl.write_text("\n".join(json.dumps(r) for r in e006_records) + "\n", encoding="utf-8")

    e009_jsonl = e009_dir / "e009_flash.sanitized.jsonl"
    e009_records = [
        {
            "slug": "qwen3.8-flash-next",
            "tag": "llamacpp_q2_0_ple",
            "engine": "llama.cpp b13171",
            "quant": "UD-Q2_0",
            "c1": [22.6, 22.6],
            "peak_wired_gb": 43.0,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 225.0, "tg_tok_s": 22.5, "ttft_s": 19.08}},
        },
        {
            "slug": "qwen3.8-flash-next",
            "tag": "llamacpp_q2kxl_ple_dflash2",
            "engine": "llama.cpp b13171",
            "quant": "UD-Q2_K_XL",
            "c1": [32.6, 16.2],
            "peak_wired_gb": 47.5,
            "swapouts_delta": 0,
            "contexts": {"4096": {"pp_tok_s": 226.0, "tg_tok_s": 24.1, "ttft_s": 18.71}},
        },
    ]
    e009_jsonl.write_text("\n".join(json.dumps(r) for r in e009_records) + "\n", encoding="utf-8")

    manifest_path = releases / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "experiments": {
                    "E-006": {
                        "release_tag": "evidence-e006",
                        "files": {
                            "e006_wave1.jsonl": {
                                "release_tag": "evidence-e006",
                                "sanitized_file": e006_jsonl.name,
                                "format": "jsonl",
                                "sha256": _sha256_file(e006_jsonl),
                                "evidence_ref": f"evidence-e006:{e006_jsonl.name}",
                            }
                        },
                    },
                    "E-009": {
                        "release_tag": "evidence-e009",
                        "files": {
                            "e009_flash.jsonl": {
                                "release_tag": "evidence-e009",
                                "sanitized_file": e009_jsonl.name,
                                "format": "jsonl",
                                "sha256": _sha256_file(e009_jsonl),
                                "evidence_ref": f"evidence-e009:{e009_jsonl.name}",
                            }
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'm2m-synthetic2'\nversion = '0.1.0'\n", encoding="utf-8")
    _write_yaml(
        repo / "models/llm/qwen3.8-27b/meta.yaml",
        {
            "slug": "qwen3.8-27b",
            "name": "Qwen3.8-27B",
            "category": "llm",
            "architecture": "Dense Transformer (27B)",
            "total_params_b": 27.0,
            "active_params_b": 27.0,
            "hf_repo": "Qwen/Qwen3.8-27B",
        },
    )
    _write_yaml(
        repo / "models/llm/qwen3.8-flash-next/meta.yaml",
        {
            "slug": "qwen3.8-flash-next",
            "name": "Qwen3.8-Flash-Next",
            "category": "llm",
            "architecture": "Sparse MoE (80B total, 3B active)",
            "total_params_b": 80.0,
            "active_params_b": 3.0,
            "hf_repo": "Qwen/Qwen3.8-Flash-Next",
        },
    )
    _write_yaml(
        repo / "models/image/flux2-klein-4b/meta.yaml",
        {
            "slug": "flux2-klein-4b",
            "name": "FLUX.2-klein-4B",
            "category": "image",
            "architecture": "DiT (4B)",
            "total_params_b": 4.0,
            "active_params_b": 4.0,
            "hf_repo": "black-forest-labs/FLUX.2-klein-4B",
        },
    )

    # 4K-only ANE profile on M4 16GB initially claiming daily-best (< 8192 Gate 4 threshold)
    _write_yaml(
        repo / "models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml",
        {
            "profile_id": "m4-16g-splash-ud-iq2-xxs-ane-bf16state",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "macos": "27.4",
            "min_macos": "15.0",
            "min_chip": "m4",
            "requires_sudo": False,
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ2_XXS",
            "disk_gb": 8.4,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-11",
            "metrics": {"pp_4k_tok_s": 145.6, "tg_peak_tok_s": 27.0, "tg_4k_tok_s": 17.1, "peak_wired_gb": 10.9},
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "splash serve --ctx-size 4096"},
        },
    )
    _write_yaml(
        repo / "models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xxs-noane-16k.yaml",
        {
            "profile_id": "m4-16g-splash-ud-iq2-xxs-noane-16k",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "macos": "27.4",
            "min_macos": "15.0",
            "min_chip": "m4",
            "requires_sudo": False,
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ2_XXS",
            "disk_gb": 8.4,
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": False,
            "role_tag": "long-context",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-11",
            "metrics": {
                "pp_4k_tok_s": 61.2,
                "tg_peak_tok_s": 26.8,
                "tg_4k_tok_s": 17.1,
                "tg_16k_tok_s": 16.8,
                "peak_wired_gb": 11.2,
            },
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "splash serve --ctx-size 16384 --no-ane"},
        },
    )

    # Profile shifting smooth (32.6 peak) -> usable (24.4 avg)
    _write_yaml(
        repo / "models/llm/qwen3.8-flash-next/profiles/m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml",
        {
            "profile_id": "m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2",
            "chip": "Apple M1 Max (24-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "macos": "27.3.1",
            "min_macos": "15.0",
            "min_chip": "m1",
            "requires_sudo": False,
            "engine": "llama.cpp b13171",
            "quantization": "GGUF UD-Q2_K_XL",
            "disk_gb": 31.0,
            "mode": "table-offload",
            "recommended": False,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-14",
            "metrics": {"pp_4k_tok_s": 226.0, "tg_peak_tok_s": 32.6, "tg_16k_tok_s": 22.8, "peak_wired_gb": 47.5},
            "quality_check": {"passed": True, "summary": "3/3 exact pass"},
            "recipe": {"launch_cmd": "llama-server -c 16384"},
        },
    )

    # Resident-warm 2-stage image profile on M4 16GB
    _write_yaml(
        repo / "models/image/flux2-klein-4b/profiles/m4-16g-mflux-2stage-bf16.yaml",
        {
            "profile_id": "m4-16g-mflux-2stage-bf16",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "macos": "27.4",
            "min_macos": "15.0",
            "min_chip": "m1",
            "requires_sudo": False,
            "engine": "mflux 0.24.0 2-Stage Resident",
            "quantization": "BF16",
            "disk_gb": 8.2,
            "mode": "two-stage" if False else "double-hybrid",
            "recommended": False,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@tester",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-11",
            "metrics": {
                "resolution": "1024x1024",
                "steps": 4,
                "cold_total_s": 19.8,
                "gen_s": 12.4,
                "peak_wired_gb": 9.1,
            },
            "quality_check": {"passed": True, "summary": "zero NaN"},
            "recipe": {"launch_cmd": "python run_2stage_resident.py"},
        },
    )

    report = mod.run_backfill(repo, manifest_path=manifest_path, apply_changes=True)
    assert report["summary"]["validation_error_count"] == 0, report["validation_errors"]
    assert report["summary"]["usability_tier_shifts_count"] == 1
    assert report["usability_tier_shifts"][0]["before_tier"] == "smooth"
    assert report["usability_tier_shifts"][0]["after_tier"] == "usable"
    assert report["summary"]["gate4_adjustments_count"] == 1
    assert report["gate4_adjustments"][0]["promoted_sibling_id"] == "m4-16g-splash-ud-iq2-xxs-noane-16k"

    p_4k = yaml.safe_load(
        (repo / "models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml").read_text(encoding="utf-8")
    )
    p_16k = yaml.safe_load(
        (repo / "models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xxs-noane-16k.yaml").read_text(encoding="utf-8")
    )
    assert p_4k["tier_recommended"] is False
    assert p_4k["role_tag"] == "speed-max"
    assert p_16k["tier_recommended"] is True
    assert p_16k["role_tag"] == "daily-best"

    p_img = yaml.safe_load(
        (repo / "models/image/flux2-klein-4b/profiles/m4-16g-mflux-2stage-bf16.yaml").read_text(encoding="utf-8")
    )
    assert p_img["timing_mode"] == "resident_warm"
    assert p_img["metrics"]["cold_e2e_s"] == pytest.approx(19.8, abs=0.01)
    assert p_img["metrics"]["warm_gen_s"] == pytest.approx(12.4, abs=0.01)


def test_same_machine_legacy_source_and_same_quant_llm_baselines() -> None:
    mod = _load_backfill_module()
    m4_16 = {"chip": "Apple M4 (10-core GPU)", "ram_gb": 16}
    m6_16 = {"chip": "Apple M6 (10-core GPU)", "ram_gb": 16}
    m4_24 = {"chip": "Apple M4 (10-core GPU)", "ram_gb": 24}
    m2_max_32 = {"chip": "Apple M2 Max (30-core GPU)", "ram_gb": 32}

    assert mod._is_same_machine_legacy_source(m4_16, "Ollama 0.40.21 GGUF UD-IQ3_S on same M4 16GB (19,220 swaps)") is True
    assert mod._is_same_machine_legacy_source(m6_16, "Stock Splash v1.8.0 auto INT8 GGUF UD-Q2_K_XL on same M6 16GB") is True
    assert mod._is_same_machine_legacy_source(m4_24, "Ollama 0.40.21 GGUF UD-Q4_K_XL on same M4 24GB") is True
    # Cross-machine rejections (including same-RAM M6 16GB vs M4 16GB!)
    assert mod._is_same_machine_legacy_source(m6_16, "Same mflux CLI --low-ram 8-bit recipe on M4 16GB (194.94s)") is False
    assert mod._is_same_machine_legacy_source(m2_max_32, "Draw Things i4x 2K on 64GB M1 Max 24-core (195.41s)") is False

    # Parenthetical "(Ollama UD-Q2_K_XL ...)" must NOT hijack a 3-bit "llama.cpp ... UD-IQ3_S" legacy baseline
    prof_iq3 = {
        "profile_id": "m6-16g-llamacpp-ud-iq3-s-q4kv",
        "chip": "Apple M6 (10-core GPU)",
        "ram_gb": 16,
        "engine": "llama.cpp b13170",
        "quantization": "GGUF UD-IQ3_S",
        "baseline": {
            "tg_tok_s": 45.9,
            "source": "llama.cpp b13170 Q8 KV single-slot baseline on same M6 16GB (Ollama UD-Q2_K_XL swaps 31,560 pages)",
        },
    }
    exp_rows = [
        {"slug": "gemma-4-26b-a4b", "tag": "ollama_stock_GGUF_UD-Q2_K_XL", "quant": "UD-Q2_K_XL", "c1": [50.7, 50.6], "swapouts_delta": 31560, "contexts": {}},
        {"slug": "gemma-4-26b-a4b", "tag": "llamacpp_ud_iq3_s_q8kv", "quant": "UD-IQ3_S", "c1": [46.0, 45.9], "swapouts_delta": 0, "contexts": {}},
        {"slug": "gemma-4-26b-a4b", "tag": "llamacpp_ud_iq3_s_q4kv_c4", "quant": "UD-IQ3_S", "c1": [45.8, 45.8], "swapouts_delta": 0, "contexts": {}},
    ]
    b_iq3 = mod._resolve_v1_1_llm_baselines("gemma-4-26b-a4b", prof_iq3, exp_rows[2], exp_rows, 45.8)
    assert b_iq3["stock"]["tg_avg_tok_s"] == pytest.approx(46.0, abs=0.15)


def test_video_frame_count_and_resolution_baseline_isolation() -> None:
    mod = _load_backfill_module()
    exp_video_rows = [
        {"slug": "wan2.2-t2v-a14b", "tag": "mps_seq_offload_480p_49f", "frames": 49, "gen_s": 644.83, "swapouts_delta": 13936959},
        {"slug": "wan2.2-t2v-a14b", "tag": "mlx4_seq_480p_81f", "frames": 81, "gen_s": 762.51, "swapouts_delta": 0},
        {"slug": "wan2.2-t2v-a14b", "tag": "dt_i8x_832x512_81f", "frames": 81, "gen_s": 650.33, "swapouts_delta": 0},
        {"slug": "wan2.2-t2v-a14b", "tag": "dt_i8x_1280x704_49f", "frames": 49, "gen_s": 1011.94, "swapouts_delta": 59752},
        {"slug": "wan2.2-t2v-a14b", "tag": "mlx8_seq_480p_49f", "frames": 49, "gen_s": 385.92, "swapouts_delta": 0},
    ]

    # 81-frame profile MUST NOT match 49-frame mps_seq_offload_480p_49f (644.83s)
    prof_81f = {
        "profile_id": "m4-max-36g-draw-things-i8x-512p-81f",
        "chip": "Apple M4 Max (32-core GPU)",
        "ram_gb": 36,
        "metrics": {"resolution": "832x512", "frames": 81, "gen_s": 650.33},
    }
    b_81f = mod._resolve_v1_1_media_baselines(
        "video", "wan2.2-t2v-a14b", prof_81f, "resident_warm", exp_video_rows[2], exp_video_rows, 650.33
    )
    assert b_81f["stock"]["gen_s"] == pytest.approx(762.51, abs=0.01)

    # 480p 49-frame profile MUST NOT match 81-frame rows OR 1280x704 (720p-class) 49-frame row as controlled
    prof_49f = {
        "profile_id": "m4-max-36g-mlx8-seq-480p-49f",
        "chip": "Apple M4 Max (32-core GPU)",
        "ram_gb": 36,
        "metrics": {"resolution": "832x480", "frames": 49, "gen_s": 385.92},
        "baseline": {
            "gen_s": 644.83,
            "source": "PyTorch 2.15 MPS Diffusers sequential CPU offload on same M4 Max 36GB",
        },
    }
    b_49f = mod._resolve_v1_1_media_baselines(
        "video", "wan2.2-t2v-a14b", prof_49f, "cold_e2e", exp_video_rows[4], exp_video_rows, 385.92
    )
    assert b_49f["stock"]["gen_s"] == pytest.approx(644.83, abs=0.01)
    assert "controlled" not in b_49f


def test_nonfinal_ablation_steps_do_not_trigger_gate2_surgery_or_lossy_kv_regex() -> None:
    from model2metal.certify import _LOSSY_KV_RE, _WEIGHT_SURGERY_RE

    mod = _load_backfill_module()
    sample = "MLX 4-bit FP16 cast controlled comparison with TQ8 / Q4KV / NVFP4 and bf16_to_fp16 AdaLN"
    cleaned = mod._sanitize_nonfinal_ablation_text(sample)
    assert _WEIGHT_SURGERY_RE.search(cleaned) is None
    assert _LOSSY_KV_RE.search(cleaned) is None

    for key in ("minimax-h3-image:m5-ultra-256g-mps-bf16-2k", "qwen3.8-flash-next:m5-ultra-256g-oq8e-mtp"):
        steps = mod.AUDITED_V1_INTERMEDIATES[key]["steps"]
        blob = json.dumps(steps)
        assert _WEIGHT_SURGERY_RE.search(blob) is None, f"Unexpected surgery regex hit in {key}"
        assert _LOSSY_KV_RE.search(blob) is None, f"Unexpected lossy KV regex hit in {key}"



