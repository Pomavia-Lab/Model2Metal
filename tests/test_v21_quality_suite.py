"""Comprehensive, adversarial, CI-minimal test suite for Model2Metal Quality Eval v2.1 (Phase 1).

Pure Python stdlib + `pyyaml` + `pytest` ONLY — zero network calls, zero heavy ML packages,
and zero hardcoded host paths so GitHub Actions CI and local worktrees both pass 100%.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import struct
import sys
import threading
import time
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import certify_profile  # noqa: E402
from model2metal.registry import (  # noqa: E402
    ModelRecord,
    load_registry,
    resolve_profile_quant_quality,
)
from model2metal.schema import (  # noqa: E402
    FIDELITY_GRADE_META,
    FORBIDDEN_INTERNAL_TERMS,
    V21_MODIFIER_FLOORS,
    VALID_EVAL_MODES,
    VALID_FIDELITY_GRADES,
    VALID_QUALITY_EVAL_VERSIONS,
    VALID_REF_KINDS,
    compute_fidelity_grade,
    evaluate_v21_fidelity,
    validate_meta,
)
from scripts.quality_eval.apply_and_audit import (  # noqa: E402
    apply_results_to_repo,
    assert_clean_public_payload,
    audit_repo_quant_quality_coverage,
    compute_dim_recovery,
    compute_recovery_ci95_pct,
    compute_v21_variant_entry,
    sanitize_telemetry_obj,
    wilson_ci95_half_width,
)
from scripts.quality_eval.kld_engine import (  # noqa: E402
    aggregate_4domain_kld,
    check_cross_format_kld_alignment,
    collect_api_top_logprobs,
    compute_kld_and_top1_against_compact_ref,
    compute_kld_and_top1_from_logits,
    compute_kld_and_top1_from_logits_files,
    compute_streaming_kld_and_top1,
    compute_topk_logprobs_kld_and_top1,
    eval_api_logprobs_kld_delta,
    eval_bf16_to_fp16_numeric_delta,
    eval_gguf_4domain_kld,
    extract_compact_ref_dist,
    parse_llama_logits_file,
    parse_llama_perplexity_output,
    write_llama_logits_file,
)
from scripts.quality_eval.manifest import (  # noqa: E402
    EXPECTED_ITEM_COUNTS,
    FROZEN_FILE_SHA256,
    FROZEN_MANIFEST_SHA256,
    SUITE_VERSION,
    load_benchmark_items,
    load_kld_corpus,
    load_media_prompts,
    verify_suite_dir,
)
from scripts.quality_eval.media_eval import (  # noqa: E402
    evaluate_media_suite,
    write_rgb_png_stdlib,
)
from scripts.quality_eval.runner_api import (  # noqa: E402
    build_chat_payload,
    run_benchmark_suite,
    run_layer2_long_context_audit,
    run_loop_rate_probes,
    strip_thinking,
)
from scripts.quality_eval.scorers import (  # noqa: E402
    IFEVAL_CHECKERS,
    extract_boxed,
    extract_gpqa_choice,
    extract_lcb_code,
    extract_tool_calls,
    math_answers_equivalent,
    score_bfcl_item,
    score_ifeval_item,
    score_jsonl_predictions,
    score_lcb_item,
    score_math_gpqa_item,
)

# ---------------------------------------------------------------------------
# Shared fixtures & helpers
# ---------------------------------------------------------------------------

EXPECTED_MANIFEST_SHA256 = "e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8"
EXPECTED_13_SHA256: dict[str, str] = {
    "benchmarks/benchmarks_meta.json": "dd9c85cb3feb71c625d561dd1e34656209fe7c3c29d5996e311921ae013d0585",
    "benchmarks/bfcl_140.jsonl": "6e771d9a2acb159efc62d056300de83cb9dba4bde65930783419a85d5a7f3446",
    "benchmarks/ifeval_541.jsonl": "ea5afd5e04c16032272cf3358aa0845bc1e51df2b4b4924730d3b1e5087b9010",
    "benchmarks/lcb_60.jsonl": "50d7fbd33a0f1643813f078250a3324cfba1a1212dadbcfb1e2357c6ccc6b60c",
    "benchmarks/math_gpqa_100.jsonl": "1331d7ecd05503f23f91eb5b371cd9898e6f38cbccbe8a14ea093d0eca670108",
    "dataset_manifest.json": EXPECTED_MANIFEST_SHA256,
    "kld_corpus/kld_code.txt": "1b77eeedf17c6e37fe84cfaf52453d1d9091a281534e300e48e20dde6961c101",
    "kld_corpus/kld_corpus_meta.json": "4539cd91e1f247c87f30740bf1f37f036ea2769b650b3130ee9a55e81ae27b88",
    "kld_corpus/kld_en.txt": "456db66ee06bbbb013054e7a5fd76ebe585f9ff4a807ac88dfcfd3dbcb432223",
    "kld_corpus/kld_tool.txt": "ec99826ab65db5e70773444713183b7e3566c61e22155ef0931842c7c9cbadbe",
    "kld_corpus/kld_zh.txt": "fc0ccf193993e39b1abecf82ea0d0b5582d7e5de715fcf0663e4cdc8bd018006",
    "media_prompts/image_10_prompts.jsonl": "37cdf9952c375301a1d3f7df129f1c562fa4122a13bbe46d982c2d39233006ab",
    "media_prompts/video_5_prompts.jsonl": "8b67e81c9151f752e5786d33eab02ef7910a821512f35f4b79036d20957c2a81",
}


def _find_local_qsuite_dir() -> Path | None:
    env_dir = os.environ.get("M2M_QSUITE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if (p / "dataset_manifest.json").is_file():
            return p
    for anc in (REPO_ROOT, *REPO_ROOT.parents):
        cand = anc / "tools" / "m2m_qsuite_v21"
        if (cand / "dataset_manifest.json").is_file():
            return cand
        cand2 = anc / "code" / "tools" / "m2m_qsuite_v21"
        if (cand2 / "dataset_manifest.json").is_file():
            return cand2
    cache_cand = Path.home() / ".cache" / "model2metal" / "datasets" / "m2m_qsuite_v21"
    if (cache_cand / "dataset_manifest.json").is_file():
        return cache_cand
    return None


LOCAL_QSUITE_DIR = _find_local_qsuite_dir()


def _load_script_module(name: str, rel_path: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _base_v21_llm_variant(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "quality_eval_version": "2.1",
        "precision_tier": "2bit",
        "quantization": "GGUF UD-IQ2_XXS",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "eval_engine": "llama.cpp",
        "ref_kind": "local_q8",
        "ref_label": "mlx-community/Qwen4-35B-A3B-oQ8h",
        "eval_mode": "full",
        "eval_sampling": "temp=0.0, seed=42",
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "recovery_pct": 86.4,
        "min_dim_recovery_pct": 79.2,
        "recovery_ci95_pct": 1.5,
        "lcb_pass_pct": 48.3,
        "lcb_recovery_pct": 82.1,
        "lcb_recovery_raw_pct": 82.1,
        "bfcl_pass_pct": 71.4,
        "bfcl_recovery_pct": 79.2,
        "bfcl_recovery_raw_pct": 79.2,
        "reason_pass_pct": 61.0,
        "reason_recovery_pct": 88.4,
        "reason_recovery_raw_pct": 88.4,
        "ifeval_pass_pct": 84.7,
        "ifeval_recovery_pct": 95.8,
        "ifeval_recovery_raw_pct": 95.8,
        "truncation_rate_pct": 0.4,
        "kld_4domain": 0.0942,
        "kld_en": 0.1021,
        "kld_zh": 0.0985,
        "kld_code": 0.0714,
        "kld_tool": 0.1048,
        "top1_agreement_pct": 86.8,
        "ngram_loop_rate": 0.0,
        "fidelity_grade": 3,
        "passed": True,
        "summary": "Real GGUF UD-IQ2_XXS measured on M5 Ultra 256GB vs oQ8h reference (M2M-QSuite v2.1, N=841).",
    }
    entry.update(overrides)
    return entry


def _base_meta(category: str = "llm", slug: str = "demo-v21", quant_quality: dict[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "slug": slug,
        "name": "Demo v2.1 Model",
        "category": category,
        "family": "Demo",
        "params": "35B MoE (3B active)" if category == "llm" else "4B DiT",
        "source_repo": "demo-org/Demo-v21",
        "alt_repos": ["unsloth/Demo-v21-GGUF"],
        "license": "Apache-2.0",
        "min_ram_gb": 16,
        "summary": "Synthetic model metadata for v2.1 unit tests.",
    }
    if quant_quality is not None:
        meta["quant_quality"] = quant_quality
    return meta


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _init_v21_certify_repo(
    tmp_path: Path,
    *,
    variants: dict[str, Any],
    runtime_modifiers: dict[str, Any] | None = None,
    category: str = "llm",
    slug: str = "qwen4-35b-a3b",
) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "model2metal"\nversion = "0.3.0"\n', encoding="utf-8")
    qq: dict[str, Any] = {"variants": variants}
    if runtime_modifiers is not None:
        qq["runtime_modifiers"] = runtime_modifiers
    meta = _base_meta(category=category, slug=slug, quant_quality=qq)
    meta["source_repo"] = "Qwen/Qwen4-35B-A3B" if category == "llm" else "black-forest-labs/FLUX.2-klein-4B"
    meta["alt_repos"] = ["unsloth/Qwen4-35B-A3B-GGUF"]
    _write_yaml(repo / "models" / category / slug / "meta.yaml", meta)
    (repo / "models" / category / slug / "README.md").write_text(f"# {slug}\n", encoding="utf-8")
    return repo


def _v2_llm_profile(profile_id: str = "m4-24g-v21-test", **overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "profile_id": profile_id,
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "requires_sudo": False,
        "engine": "Splash v1.8.0",
        "quantization": "GGUF UD-IQ2_XXS",
        "precision_tier": "2bit",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "hf_revision": "abcdef0123456789abcdef0123456789abcdef01",
        "max_zero_swap_ctx": 32768,
        "mode": "pure-ram",
        "tier_recommended": False,
        "role_tag": "speed-max",
        "contributor": "@tester",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-22",
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0 (greedy)",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 1.0,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "n_gram_loop_rate": 0.0,
            "deterministic": True,
            "evidence_ref": "release:evidence-v21/m4-24g.sanitized.jsonl",
            "evidence_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        },
        "metrics": {
            "tg_avg_tok_s": 96.0,
            "tg_median_tok_s": 95.2,
            "tg_peak_tok_s": 104.0,
            "tg_peak_task": "code_py",
            "tg_by_task": {
                "code_py": 104.0,
                "code_rust": 99.0,
                "math_reason": 100.0,
                "structured_json": 95.0,
                "prose_en": 82.0,
            },
            "pp_4k_tok_s": 510.0,
            "tg_4k_tok_s": 92.0,
            "tg_16k_tok_s": 88.0,
            "ttft_4k_s": 7.8,
            "ttft_warm_reuse_ms": 380.0,
            "tg_batch4_tok_s": 128.0,
            "peak_wired_gb": 16.5,
            "speedup_vs_stock": 2.00,
            "speedup_vs_controlled": 1.50,
        },
        "baselines": {
            "stock": {
                "tg_avg_tok_s": 48.0,
                "pp_4k_tok_s": 340.0,
                "peak_wired_gb": 19.0,
                "source": "llama.cpp stock on same M4 24GB",
            },
            "controlled": {
                "tg_avg_tok_s": 64.0,
                "pp_4k_tok_s": 490.0,
                "peak_wired_gb": 17.5,
                "source": "Splash single-step on same M4 24GB",
            },
        },
        "quality_check": {"passed": True, "summary": "5-task deterministic + 0% n-gram loop"},
        "recipe": {"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS --max-context 32768"},
    }
    doc.update(overrides)
    return doc


# ===========================================================================
# 1. Schema & Conservative Bucket-Floor Grading
# ===========================================================================


def test_v21_schema_constants_and_valid_meta_entries() -> None:
    assert VALID_QUALITY_EVAL_VERSIONS == ("2.0", "2.1")
    assert VALID_REF_KINDS == ("local_bf16", "local_q8", "official_api", "none_absolute_only")
    assert VALID_EVAL_MODES == ("full", "kld_fastpass", "absolute_only")
    assert VALID_FIDELITY_GRADES == (1, 2, 3, 4)
    assert set(FIDELITY_GRADE_META.keys()) == {1, 2, 3, 4}
    assert FIDELITY_GRADE_META[1]["label_en"] == "Near-Lossless"
    assert FIDELITY_GRADE_META[2]["label_en"] == "High Fidelity"
    assert FIDELITY_GRADE_META[3]["label_en"] == "Moderate Loss"
    assert FIDELITY_GRADE_META[4]["label_en"] == "Noticeable Loss"

    expected_mod_keys = {
        "splash_weights_auto",
        "nvfp4_kv",
        "tq4_kv",
        "q4_0_kv",
        "int8_kv",
        "q8_0_kv",
        "tq8_kv",
        "bf16_to_fp16",
    }
    assert set(V21_MODIFIER_FLOORS.keys()) == expected_mod_keys
    assert V21_MODIFIER_FLOORS["splash_weights_auto"] == {"max_kld_delta": 0.05, "max_capability_drop_pp": 1.5}
    assert V21_MODIFIER_FLOORS["bf16_to_fp16"]["require_zero_clamped"] is True

    meta = _base_meta(
        category="llm",
        slug="demo-v21",
        quant_quality={
            "variants": {
                "ud-iq2-xxs": _base_v21_llm_variant(low_baseline_dims=["reason"]),
                "q8-fastpass": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "8bit",
                    "quantization": "GGUF Q8_0",
                    "eval_engine": "llama.cpp",
                    "ref_kind": "local_bf16",
                    "eval_mode": "kld_fastpass",
                    "kld_4domain": 0.0024,
                    "top1_agreement_pct": 99.2,
                    "bfcl_pass_pct": 84.3,
                    "bfcl_recovery_pct": 99.6,
                    "ifeval_pass_pct": 91.5,
                    "ifeval_recovery_pct": 99.8,
                    "truncation_rate_pct": 0.0,
                    "ngram_loop_rate": 0.0,
                    "fidelity_grade": 1,
                    "passed": True,
                },
                "giant-abs-only": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "2bit",
                    "quantization": "GGUF UD-IQ2_XXS",
                    "eval_engine": "llama.cpp",
                    "ref_kind": "none_absolute_only",
                    "eval_mode": "absolute_only",
                    "abs_score_pct": 74.2,
                    "lcb_pass_pct": 55.0,
                    "bfcl_pass_pct": 79.3,
                    "reason_pass_pct": 73.0,
                    "ifeval_pass_pct": 89.5,
                    "truncation_rate_pct": 0.6,
                    "ngram_loop_rate": 0.0,
                    "passed": True,
                },
                "api-ref-variant": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "2bit",
                    "quantization": "oQ2.5e-MTP",
                    "eval_engine": "oMLX",
                    "ref_kind": "official_api",
                    "ref_api_model": "deepseek/deepseek-v4.1-flash-1017",
                    "ref_provider": "DeepInfra",
                    "ref_date": "2026-12-22",
                    "recovery_pct": 94.1,
                    "min_dim_recovery_pct": 89.0,
                    "truncation_rate_pct": 0.5,
                    "ngram_loop_rate": 0.0,
                    "fidelity_grade": 2,
                    "passed": True,
                },
            },
            "runtime_modifiers": {
                "splash_weights_auto": {
                    "quality_eval_version": "2.1",
                    "kind": "splash_weights_auto",
                    "logit_kld_delta": 0.012,
                    "capability_delta_pp": -0.4,
                    "passed": True,
                },
                "bf16_to_fp16": {
                    "quality_eval_version": "2.1",
                    "kind": "bf16_to_fp16",
                    "logit_kld_delta": 0.008,
                    "clamped_count": 0,
                    "needle_16k_pct": 100.0,
                    "needle_32k_pct": 100.0,
                    "passed": True,
                },
            },
        },
    )
    assert validate_meta(meta, Path("models/llm/demo-v21/meta.yaml")) == []


@pytest.mark.parametrize(
    ("rec", "kld", "expected_grade", "g_rec", "g_kld"),
    [
        (98.0, 0.030, 1, 1, 1),
        (97.99, 0.030, 2, 2, 1),
        (93.0, 0.080, 2, 2, 2),
        (92.99, 0.080, 3, 3, 2),
        (83.0, 0.180, 3, 3, 3),
        (82.99, 0.180, 4, 4, 3),
        (72.0, 0.350, 4, 4, 4),
        # Bucket-floor conservative downgrade (worst track wins!)
        (99.0, 0.120, 3, 1, 3),
        (99.5, 0.250, 4, 1, 4),
        (78.0, 0.010, 4, 4, 1),
        (94.5, 0.081, 3, 2, 3),
        # Single-track
        (95.0, None, 2, 2, None),
        (None, 0.004, 1, None, 1),
    ],
)
def test_v21_llm_bucket_floor_grading_boundaries(
    rec: float | None,
    kld: float | None,
    expected_grade: int,
    g_rec: int | None,
    g_kld: int | None,
) -> None:
    entry: dict[str, Any] = {"quality_eval_version": "2.1", "ngram_loop_rate": 0.0, "truncation_rate_pct": 0.0}
    if rec is not None:
        entry["recovery_pct"] = rec
        entry["min_dim_recovery_pct"] = max(55.0, rec - 5.0)
    if kld is not None:
        entry["kld_4domain"] = kld

    ev = evaluate_v21_fidelity(entry, category="llm")
    assert ev["passed"] is True
    assert ev["grade"] == expected_grade
    assert ev["grade_from_recovery"] == g_rec
    assert ev["grade_from_kld"] == g_kld
    assert compute_fidelity_grade(entry, category="llm") == expected_grade


@pytest.mark.parametrize(
    ("overrides", "reason_substr"),
    [
        ({"recovery_pct": 71.9}, "recovery_pct"),
        ({"min_dim_recovery_pct": 54.9}, "min_dim_recovery_pct"),
        ({"kld_4domain": 0.351}, "kld_4domain"),
        ({"truncation_rate_pct": 2.01}, "truncation_rate_pct"),
        ({"ngram_loop_rate": 2.01}, "ngram_loop_rate"),
        ({"loop_rate_pct": 2.5}, "loop_rate_pct"),
        ({"min_dim_recovery_pct": None, "bfcl_recovery_pct": 54.0}, "bfcl_recovery_pct"),
    ],
)
def test_v21_llm_gate2_fail_triggers(overrides: dict[str, Any], reason_substr: str) -> None:
    entry = _base_v21_llm_variant(**overrides)
    entry.pop("fidelity_grade", None)
    ev = evaluate_v21_fidelity(entry, category="llm")
    assert ev["passed"] is False
    assert ev["grade"] is None
    assert any(reason_substr in r for r in ev["reasons"]), ev["reasons"]


def test_v21_schema_rejects_inflation_proxy_and_bad_types() -> None:
    meta_path = Path("models/llm/demo-v21/meta.yaml")

    # 1. Manual grade inflation (Recovery 99% + KLD 0.12 -> computed Grade 3, claiming Grade 1 -> REJECT!)
    inflated = _base_v21_llm_variant(recovery_pct=99.0, min_dim_recovery_pct=98.0, kld_4domain=0.12, fidelity_grade=1)
    errs = validate_meta(_base_meta(quant_quality={"variants": {"v1": inflated}}), meta_path)
    assert any("disagrees with bucket-floor" in e for e in errs), errs

    # 2. Claiming any grade when metrics fail Gate 2 -> REJECT!
    failed_with_grade = _base_v21_llm_variant(recovery_pct=68.0, fidelity_grade=4)
    errs = validate_meta(_base_meta(quant_quality={"variants": {"v1": failed_with_grade}}), meta_path)
    assert any("fail Gate 2" in e or "fails Gate 2" in e for e in errs), errs

    # 3. Proxy eval_engine rejected on v2.1
    proxy_entry = _base_v21_llm_variant(eval_engine="in-memory dynamic Proxy")
    errs = validate_meta(_base_meta(quant_quality={"variants": {"v1": proxy_entry}}), meta_path)
    assert any("proxy" in e.lower() for e in errs), errs

    # 4. none_absolute_only cannot claim fidelity_grade without kld_4domain
    abs_graded = {
        "quality_eval_version": "2.1",
        "eval_engine": "llama.cpp",
        "ref_kind": "none_absolute_only",
        "eval_mode": "absolute_only",
        "abs_score_pct": 80.0,
        "fidelity_grade": 2,
        "passed": True,
    }
    errs = validate_meta(_base_meta(quant_quality={"variants": {"v1": abs_graded}}), meta_path)
    assert any("none_absolute_only" in e for e in errs), errs

    # 5. Bool rejected for int fields & invalid enums
    bad_types = _base_v21_llm_variant(
        fidelity_grade=True,
        clamped_count=False,
        prompt_count=True,
        ref_kind="invalid_ref",
        eval_mode="invalid_mode",
        manifest_sha256="short",
        low_baseline_dims=["unknown_dim"],
    )
    errs = validate_meta(_base_meta(quant_quality={"variants": {"v1": bad_types}}), meta_path)
    joined = "\n".join(errs)
    for token in ("fidelity_grade", "clamped_count", "prompt_count", "ref_kind", "eval_mode", "manifest_sha256", "low_baseline_dims"):
        assert token in joined, f"Expected validation error for {token} in:\n{joined}"


@pytest.mark.parametrize(
    ("ssim", "lpips", "expected_passed", "expected_grade"),
    [
        (0.98, 0.02, True, 1),
        (0.97, 0.04, True, 1),
        (0.98, 0.08, True, 2),
        (0.90, 0.10, True, 2),
        (0.98, 0.15, True, 3),
        (0.84, 0.18, True, 3),
        (0.80, 0.25, True, 4),
        (0.799, 0.05, False, None),
        (0.95, 0.251, False, None),
    ],
)
def test_v21_media_grading_and_schema_validation(
    ssim: float,
    lpips: float,
    expected_passed: bool,
    expected_grade: int | None,
) -> None:
    entry: dict[str, Any] = {
        "quality_eval_version": "2.1",
        "precision_tier": "4bit",
        "quantization": "MLX 4-bit",
        "eval_engine": "mflux",
        "prompt_count": 10,
        "ssim": ssim,
        "lpips": lpips,
    }
    ev = evaluate_v21_fidelity(entry, category="image")
    assert ev["passed"] is expected_passed
    assert ev["grade"] == expected_grade

    meta_path = Path("models/image/demo-img/meta.yaml")
    if expected_passed:
        entry["fidelity_grade"] = expected_grade
        entry["passed"] = True
        assert validate_meta(_base_meta(category="image", slug="demo-img", quant_quality={"variants": {"v": entry}}), meta_path) == []
        if expected_grade and expected_grade > 1:
            bad = dict(entry, fidelity_grade=1)
            errs = validate_meta(_base_meta(category="image", slug="demo-img", quant_quality={"variants": {"v": bad}}), meta_path)
            assert any("disagrees with bucket-floor" in e for e in errs)
    else:
        entry["passed"] = True
        errs = validate_meta(_base_meta(category="image", slug="demo-img", quant_quality={"variants": {"v": entry}}), meta_path)
        assert errs


def test_v20_backward_compatibility_across_all_live_meta_files() -> None:
    meta_files = sorted(REPO_ROOT.glob("models/*/*/meta.yaml"))
    assert len(meta_files) >= 18
    for mf in meta_files:
        meta = yaml.safe_load(mf.read_text(encoding="utf-8"))
        assert validate_meta(meta, mf) == [], f"Regression on v2.0 meta {mf}"


# ===========================================================================
# 2. Certify Gate 2 (v2.1 Variants, Grade 4 Exemption, All 6 Modifiers)
# ===========================================================================


def test_certify_gate2_v21_grade4_not_rejected_by_v20_85pct_floor(tmp_path: Path) -> None:
    g4_variant = _base_v21_llm_variant(
        precision_tier="sub2bit",
        quantization="GGUF UD-IQ1_M",
        recovery_pct=76.0,
        retention_pct=76.0,
        min_dim_recovery_pct=62.0,
        lcb_recovery_pct=62.0,
        bfcl_recovery_pct=70.0,
        reason_recovery_pct=82.0,
        ifeval_recovery_pct=90.0,
        kld_4domain=0.22,
        top1_agreement_pct=78.5,
        fidelity_grade=4,
        passed=True,
    )
    repo = _init_v21_certify_repo(tmp_path, variants={"ud-iq1-m": g4_variant})
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    prof = _v2_llm_profile(
        "m4-24g-ud-iq1-m",
        quantization="GGUF UD-IQ1_M",
        precision_tier="sub2bit",
        recipe={"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_M --max-context 32768"},
    )
    p_path = _write_yaml(pdir / "m4-24g-ud-iq1-m.yaml", prof)
    rep = certify_profile(p_path, repo_root=repo)
    assert rep["passed"] is True, rep["errors"]
    assert rep["gates"]["gate_2"]["passed"] is True

    # Contrast: legacy v2.0 variant with retention_pct=76.0 STILL fails v2.0 85% floor!
    repo_v20 = _init_v21_certify_repo(
        tmp_path / "v20",
        variants={
            "ud-iq1-m": {
                "precision_tier": "sub2bit",
                "quantization": "GGUF UD-IQ1_M",
                "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
                "kld": 0.22,
                "retention_pct": 76.0,
                "ngram_loop_rate": 0.0,
                "passed": True,
            }
        },
    )
    p_v20 = _write_yaml(repo_v20 / "models" / "llm" / "qwen4-35b-a3b" / "profiles" / "m4-24g-ud-iq1-m.yaml", prof)
    rep_v20 = certify_profile(p_v20, repo_root=repo_v20)
    assert rep_v20["gates"]["gate_2"]["passed"] is False
    assert any("85.0% retention floor" in e for e in rep_v20["gates"]["gate_2"]["errors"])


def test_certify_gate2_v21_variant_failures_and_inflation(tmp_path: Path) -> None:
    bad_variants = {
        "proxy-var": _base_v21_llm_variant(quantization="GGUF UD-IQ2_XXS", eval_engine="mlx-proxy"),
        "inflated-var": _base_v21_llm_variant(
            quantization="GGUF UD-IQ2_M",
            recovery_pct=99.0,
            min_dim_recovery_pct=98.0,
            kld_4domain=0.14,
            fidelity_grade=1,
        ),
        "low-rec-var": _base_v21_llm_variant(
            quantization="GGUF UD-IQ1_M",
            precision_tier="sub2bit",
            recovery_pct=68.0,
            min_dim_recovery_pct=60.0,
            kld_4domain=0.25,
            fidelity_grade=4,
        ),
        "high-trunc-var": _base_v21_llm_variant(
            quantization="GGUF Q2_ENCODE",
            truncation_rate_pct=3.5,
            fidelity_grade=3,
        ),
    }
    repo = _init_v21_certify_repo(tmp_path, variants=bad_variants)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    cases = [
        ("proxy-var", "GGUF UD-IQ2_XXS", "2bit", "proxy"),
        ("inflated-var", "GGUF UD-IQ2_M", "2bit", "disagrees with computed"),
        ("low-rec-var", "GGUF UD-IQ1_M", "sub2bit", "72.0%"),
        ("high-trunc-var", "GGUF Q2_ENCODE", "2bit", "truncation_rate_pct"),
    ]
    for vid, quant, ptier, expected_err in cases:
        prof = _v2_llm_profile(
            f"m4-24g-{vid}",
            quantization=quant,
            precision_tier=ptier,
            quant_quality_ref=vid,
        )
        p_path = _write_yaml(pdir / f"m4-24g-{vid}.yaml", prof)
        rep = certify_profile(p_path, repo_root=repo)
        assert rep["gates"]["gate_2"]["passed"] is False, f"{vid} should fail Gate 2"
        assert any(expected_err in e for e in rep["gates"]["gate_2"]["errors"]), rep["gates"]["gate_2"]["errors"]
        p_path.unlink()


@pytest.mark.parametrize(
    ("mod_id", "launch_flag", "good_mod", "bad_mod", "expected_err"),
    [
        (
            "splash_weights_auto",
            "--weights auto",
            {"quality_eval_version": "2.1", "kind": "splash_weights_auto", "logit_kld_delta": 0.04, "capability_delta_pp": -1.2, "passed": True},
            {"quality_eval_version": "2.1", "kind": "splash_weights_auto", "logit_kld_delta": 0.04, "capability_delta_pp": -1.8, "passed": True},
            "capability_delta_pp",
        ),
        (
            "splash_weights_auto",
            "--weights auto",
            {"quality_eval_version": "2.1", "kind": "splash_weights_auto", "logit_kld_delta": 0.05, "capability_delta_pp": -1.5, "passed": True},
            {"quality_eval_version": "2.1", "kind": "splash_weights_auto", "logit_kld_delta": 0.055, "capability_delta_pp": -0.5, "passed": True},
            "0.05",
        ),
        (
            "nvfp4_kv",
            "--kv-format nvfp4",
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["nvfp4"], "logit_kld_delta": 0.12, "needle_16k_pct": 90.0, "needle_32k_pct": 85.0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["nvfp4"], "logit_kld_delta": 0.12, "needle_16k_pct": 88.0, "needle_32k_pct": 85.0, "passed": True},
            "90%",
        ),
        (
            "tq4_kv",
            "--kv-format tq4",
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["tq4"], "logit_kld_delta": 0.14, "needle_16k_pct": 85.0, "needle_32k_pct": 75.0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["tq4"], "logit_kld_delta": 0.14, "needle_16k_pct": 85.0, "needle_32k_pct": 72.0, "passed": True},
            "75%",
        ),
        (
            "q4_0_kv",
            "-ctk q4_0 -ctv q4_0",
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["q4_0"], "logit_kld_delta": 0.15, "needle_16k_pct": 85.0, "needle_32k_pct": 75.0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["q4_0"], "logit_kld_delta": 0.17, "needle_16k_pct": 95.0, "needle_32k_pct": 90.0, "passed": True},
            "0.15",
        ),
        (
            "int8_kv",
            "--kv-format int8",
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["int8"], "logit_kld_delta": 0.03, "needle_16k_pct": 95.0, "needle_32k_pct": 95.0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["int8"], "logit_kld_delta": 0.04, "needle_16k_pct": 95.0, "needle_32k_pct": 95.0, "passed": True},
            "0.03",
        ),
        (
            "q8_0_kv",
            "-ctk q8_0 -ctv q8_0",
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["q8_0"], "logit_kld_delta": 0.02, "needle_16k_pct": 100.0, "needle_32k_pct": 95.0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "kv_quant", "match": ["q8_0"], "logit_kld_delta": 0.02, "needle_16k_pct": 92.0, "needle_32k_pct": 95.0, "passed": True},
            "95%",
        ),
        (
            "bf16_to_fp16",
            "convert_mlx_bf16_to_fp16",
            {"quality_eval_version": "2.1", "kind": "weight_surgery", "match": ["convert_mlx_bf16_to_fp16"], "logit_kld_delta": 0.02, "clamped_count": 0, "passed": True},
            {"quality_eval_version": "2.1", "kind": "weight_surgery", "match": ["convert_mlx_bf16_to_fp16"], "logit_kld_delta": 0.02, "clamped_count": 3, "passed": True},
            "clamped_count",
        ),
    ],
)
def test_certify_gate2_all_6_v21_runtime_modifiers(
    tmp_path: Path,
    mod_id: str,
    launch_flag: str,
    good_mod: dict[str, Any],
    bad_mod: dict[str, Any],
    expected_err: str,
) -> None:
    base_var = _base_v21_llm_variant()
    pid = f"m4-24g-{mod_id.replace('_', '-')}"
    prof = _v2_llm_profile(
        pid,
        recipe={"launch_cmd": f"splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS {launch_flag}"},
    )

    repo_good = _init_v21_certify_repo(tmp_path / "good", variants={"ud-iq2-xxs": base_var}, runtime_modifiers={mod_id: good_mod})
    p_good = _write_yaml(repo_good / "models" / "llm" / "qwen4-35b-a3b" / "profiles" / f"{pid}.yaml", prof)
    rep_good = certify_profile(p_good, repo_root=repo_good)
    assert rep_good["passed"] is True, f"{mod_id} good should pass: {rep_good['errors']}"
    assert rep_good["gates"]["gate_2"]["passed"] is True

    repo_bad = _init_v21_certify_repo(tmp_path / "bad", variants={"ud-iq2-xxs": base_var}, runtime_modifiers={mod_id: bad_mod})
    p_bad = _write_yaml(repo_bad / "models" / "llm" / "qwen4-35b-a3b" / "profiles" / f"{pid}.yaml", prof)
    rep_bad = certify_profile(p_bad, repo_root=repo_bad)
    assert rep_bad["gates"]["gate_2"]["passed"] is False, f"{mod_id} bad should fail Gate 2"
    assert any(expected_err in e for e in rep_bad["gates"]["gate_2"]["errors"]), rep_bad["gates"]["gate_2"]["errors"]


# ===========================================================================
# 3. Registry Resolution Specificity & Auto splash_weights_auto Matching
# ===========================================================================


def test_registry_gguf_file_level_specificity_zero_q2_collision() -> None:
    meta = _base_meta(
        slug="qwen4-35b-a3b",
        quant_quality={
            "variants": {
                "q2": {"precision_tier": "2bit", "quantization": "2-bit", "kld_wiki": 0.082, "passed": True},
                "ud-q2-k-xl": _base_v21_llm_variant(quantization="GGUF UD-Q2_K_XL", kld_4domain=0.072, fidelity_grade=2, recovery_pct=93.5),
                "ud-iq2-m": _base_v21_llm_variant(quantization="GGUF UD-IQ2_M", kld_4domain=0.088, fidelity_grade=3, recovery_pct=90.2),
                "ud-iq2-xxs": _base_v21_llm_variant(quantization="GGUF UD-IQ2_XXS", kld_4domain=0.115, fidelity_grade=3, recovery_pct=86.4),
                "q2-encode": _base_v21_llm_variant(quantization="GGUF Q2_ENCODE", kld_4domain=0.132, fidelity_grade=3, recovery_pct=84.1),
                "ud-iq1-m": _base_v21_llm_variant(precision_tier="sub2bit", quantization="GGUF UD-IQ1_M", kld_4domain=0.240, fidelity_grade=4, recovery_pct=76.5),
                "oq4h-mtp": _base_v21_llm_variant(precision_tier="4bit", hf_repo="mlx-community/Qwen4-35B-A3B-oQ4h-mtp", quantization="oQ4h-mtp", kld_4domain=0.025, fidelity_grade=1, recovery_pct=98.4),
                "oq4e-mtp": _base_v21_llm_variant(precision_tier="4bit", hf_repo="mlx-community/Qwen4-35B-A3B-oQ4e-mtp", quantization="oQ4e-mtp", kld_4domain=0.041, fidelity_grade=2, recovery_pct=96.2),
            },
            "runtime_modifiers": {
                "splash_weights_auto": {
                    "quality_eval_version": "2.1",
                    "kind": "splash_weights_auto",
                    "logit_kld_delta": 0.011,
                    "capability_delta_pp": -0.3,
                    "passed": True,
                }
            },
        },
    )

    pairs = [
        ("GGUF UD-Q2_K_XL + DFlash2 (32K)", "unsloth/Qwen4-35B-A3B-GGUF", "ud-q2-k-xl"),
        ("GGUF UD-IQ2_M + DFlash2 (--kv-format nvfp4)", "unsloth/Qwen4-35B-A3B-GGUF", "ud-iq2-m"),
        ("GGUF UD-IQ2_XXS + DFlash2", "unsloth/Qwen4-35B-A3B-GGUF", "ud-iq2-xxs"),
        ("GGUF Q2_ENCODE (2-bit)", "unsloth/Qwen4-35B-A3B-GGUF", "q2-encode"),
        ("GGUF UD-IQ1_M + DFlash2 (1.75-bit)", "unsloth/Qwen4-35B-A3B-GGUF", "ud-iq1-m"),
        ("oQ4h-mtp Trellis v2 + DFlash2", "mlx-community/Qwen4-35B-A3B-oQ4h-mtp", "oq4h-mtp"),
        ("oQ4e-mtp Trellis v2 + DFlash2", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "oq4e-mtp"),
    ]
    for q_str, hf_repo, expected_vid in pairs:
        prof = {"profile_id": f"test-{expected_vid}", "hf_repo": hf_repo, "quantization": q_str, "recipe": {}}
        res = resolve_profile_quant_quality(meta, prof)
        assert res is not None, f"Failed to resolve {q_str}"
        assert res["variant_id"] == expected_vid, f"{q_str} resolved to {res['variant_id']} != {expected_vid}"

    # When coarse `q2` is absent, an unmeasured token like `UD-IQ2_XS` must NOT falsely collide with `UD-IQ2_XXS`!
    meta_no_coarse = deepcopy(meta)
    del meta_no_coarse["quant_quality"]["variants"]["q2"]
    unmeasured_prof = {
        "profile_id": "test-ud-iq2-xs",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "quantization": "GGUF UD-IQ2_XS",
        "recipe": {},
    }
    res_none = resolve_profile_quant_quality(meta_no_coarse, unmeasured_prof)
    assert res_none is None or res_none.get("variant_id") is None

    # Automatic `splash_weights_auto` matching across CLI & config dict representations
    auto_recipes = [
        {"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS --weights auto"},
        {"omlx_recipe": "{'weights': 'auto', 'max_context': 32768}"},
        {"flags": {"weights": "auto"}},
        {"launch_cmd": "splash serve --weights=auto"},
    ]
    for recipe in auto_recipes:
        res = resolve_profile_quant_quality(
            meta,
            {"profile_id": "test-auto", "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF", "quantization": "GGUF UD-IQ2_XXS", "recipe": recipe},
        )
        assert res is not None
        mids = [m["id"] for m in (res.get("runtime_modifiers") or [])]
        assert "splash_weights_auto" in mids, f"Expected splash_weights_auto match for {recipe}"

    # Negative control: `--weights native` must NOT trigger `splash_weights_auto`
    res_native = resolve_profile_quant_quality(
        meta,
        {
            "profile_id": "test-native",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "quantization": "GGUF UD-IQ2_XXS",
            "recipe": {"launch_cmd": "splash serve --model demo --weights native"},
        },
    )
    assert res_native is not None
    assert not any(m["id"] == "splash_weights_auto" for m in (res_native.get("runtime_modifiers") or []))

    # Splash default `--kv-format int8` resolution: matches implicit Splash profiles (incl. --state-format bf16),
    # skips explicit --kv-format nvfp4 / bf16, and skips non-Splash engines.
    meta_int8 = deepcopy(meta)
    meta_int8["quant_quality"]["runtime_modifiers"]["int8_kv"] = {
        "quality_eval_version": "2.1",
        "kind": "kv_quant",
        "match": ["int8 kv", '"kv_format": "int8"', "--kv-format int8"],
        "logit_kld_delta": 0.004,
        "needle_16k_pct": 100.0,
        "needle_32k_pct": 100.0,
        "passed": True,
    }
    res_splash_default = resolve_profile_quant_quality(
        meta_int8,
        {
            "profile_id": "m4-pro-24g-splash-ud-q2-k-xl-ctx16k",
            "engine": "Splash v1.8.0 (Metal 4 MPP)",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "quantization": "GGUF Q8_0 + DFlash2 (--state-format bf16)",
            "recipe": {"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:Q8_0 --state-format bf16"},
        },
    )
    assert res_splash_default is not None
    assert "int8_kv" in [m["id"] for m in (res_splash_default.get("runtime_modifiers") or [])]

    res_splash_nvfp4 = resolve_profile_quant_quality(
        meta_int8,
        {
            "profile_id": "m4-pro-24g-splash-nvfp4",
            "engine": "Splash v1.8.0",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "quantization": "GGUF UD-Q2_K_XL (--kv-format nvfp4)",
            "recipe": {"launch_cmd": "splash serve --model demo --kv-format nvfp4"},
        },
    )
    assert res_splash_nvfp4 is not None
    assert "int8_kv" not in [m["id"] for m in (res_splash_nvfp4.get("runtime_modifiers") or [])]

    res_splash_bf16kv = resolve_profile_quant_quality(
        meta_int8,
        {
            "profile_id": "m4-pro-24g-splash-bf16kv",
            "engine": "Splash v1.8.0",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "quantization": "GGUF UD-Q2_K_XL",
            "recipe": {"flags": {"kv_format": "bf16"}},
        },
    )
    assert res_splash_bf16kv is not None
    assert "int8_kv" not in [m["id"] for m in (res_splash_bf16kv.get("runtime_modifiers") or [])]

    res_llama = resolve_profile_quant_quality(
        meta_int8,
        {
            "profile_id": "m4-pro-24g-llamacpp-ud-q2-k-xl",
            "engine": "llama.cpp b13056",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "quantization": "GGUF UD-Q2_K_XL",
            "recipe": {"launch_cmd": "llama-server -m model.gguf"},
        },
    )
    assert res_llama is not None
    assert "int8_kv" not in [m["id"] for m in (res_llama.get("runtime_modifiers") or [])]


def test_registry_existing_repo_profiles_regression() -> None:
    recs = load_registry(REPO_ROOT, include_superseded=True)
    assert len(recs) >= 18
    resolved_count = 0
    for rec in recs:
        for prof in rec.profiles:
            res = resolve_profile_quant_quality(rec.meta, prof)
            if res is not None:
                resolved_count += 1
    assert resolved_count >= 230


# ===========================================================================
# 4. Manifest Integrity & Anti-Contamination
# ===========================================================================


def test_manifest_constants_and_tamper_or_missing_detection(tmp_path: Path) -> None:
    assert SUITE_VERSION == "2.1"
    assert FROZEN_MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256
    assert FROZEN_FILE_SHA256 == EXPECTED_13_SHA256
    assert EXPECTED_ITEM_COUNTS == {
        "lcb_60": 60,
        "bfcl_140": 140,
        "math_gpqa_100": 100,
        "ifeval_541": 541,
        "image_10": 10,
        "video_5": 5,
    }

    # Empty dir -> all 13 files missing
    res_empty = verify_suite_dir(tmp_path)
    assert res_empty["ok"] is False
    assert res_empty["checked"] == 0
    assert len(res_empty["missing"]) == 13

    # Tampered file + missing remaining files
    (tmp_path / "kld_corpus").mkdir(parents=True)
    (tmp_path / "kld_corpus" / "kld_en.txt").write_text("tampered content\n", encoding="utf-8")
    res_tamper = verify_suite_dir(tmp_path)
    assert res_tamper["ok"] is False
    assert res_tamper["checked"] == 1
    assert len(res_tamper["missing"]) == 12
    assert any("kld_corpus/kld_en.txt" in m and "sha256 mismatch" in m for m in res_tamper["mismatches"])


@pytest.mark.skipif(LOCAL_QSUITE_DIR is None, reason="Local frozen M2M-QSuite v2.1 dir not present in GitHub CI")
def test_manifest_verifies_real_frozen_phase0_suite_and_zero_contamination() -> None:
    assert LOCAL_QSUITE_DIR is not None
    res = verify_suite_dir(LOCAL_QSUITE_DIR, strict=True)
    assert res["ok"] is True, res
    assert res["checked"] == 13
    assert res["missing"] == []
    assert res["mismatches"] == []
    assert res["manifest_sha256"] == EXPECTED_MANIFEST_SHA256

    b_items = load_benchmark_items(LOCAL_QSUITE_DIR)
    assert len(b_items["code"]) == 60
    assert len(b_items["tool"]) == 140
    assert len(b_items["reason"]) == 100
    assert len(b_items["instruct"]) == 541

    corpus = load_kld_corpus(LOCAL_QSUITE_DIR)
    assert set(corpus.keys()) == {"en", "zh", "code", "tool"}
    assert all(len(v.encode("utf-8")) > 10000 for v in corpus.values())

    assert len(load_media_prompts(LOCAL_QSUITE_DIR, "image")) == 10
    assert len(load_media_prompts(LOCAL_QSUITE_DIR, "video")) == 5

    # Anti-contamination: ZERO raw benchmark questions leaked into scripts/quality_eval/ or docs/
    raw_snippets: list[tuple[str, str]] = []
    for it in b_items["code"][:15]:
        txt = str(it.get("question_content") or "").strip()
        if len(txt) >= 60:
            raw_snippets.append((it["id"], txt[:60]))
    for it in b_items["reason"]:
        txt = str(it.get("problem") or "").strip()
        if len(txt) >= 60:
            raw_snippets.append((it["id"], txt[:60]))
    for it in b_items["instruct"][:25]:
        txt = str(it.get("prompt") or "").strip()
        if len(txt) >= 60:
            raw_snippets.append((it["id"], txt[:60]))

    public_files = list((REPO_ROOT / "scripts" / "quality_eval").rglob("*.py")) + [
        REPO_ROOT / "docs" / "QUALITY_METHODOLOGY.md",
        REPO_ROOT / "docs" / "QUALITY_METHODOLOGY.zh-CN.md",
    ]
    for pub_f in public_files:
        body = pub_f.read_text(encoding="utf-8")
        for pid, snip in raw_snippets:
            assert snip not in body, f"Raw benchmark text ({pid}) leaked into {pub_f.relative_to(REPO_ROOT)}"


def test_quality_eval_source_files_clean_of_leaks() -> None:
    host_path_re = re.compile(r"/(?:Users|home)/(?!<(?:user|username)>)[A-Za-z0-9._-]+")
    for py_f in sorted((REPO_ROOT / "scripts" / "quality_eval").rglob("*.py")):
        raw = py_f.read_text(encoding="utf-8")
        assert host_path_re.findall(raw) == [], f"Host path leaked in {py_f}"
        # Skip the sanitizer regex file itself when checking forbidden-term substrings
        if py_f.name == "apply_and_audit.py":
            continue
        low = raw.lower()
        for term in FORBIDDEN_INTERNAL_TERMS:
            assert term.lower() not in low, f"Forbidden term {term!r} in {py_f}"


# ===========================================================================
# 5. Runner API: Thinking Stripping, Crash-Resume, Truncation Retry & OpenRouter Guard
# ===========================================================================


def test_strip_thinking_and_openrouter_payload_guard() -> None:
    # Closed thinking blocks across formats
    ans, unc = strip_thinking("<think>step 1\nstep 2</think>\nFinal: 42")
    assert ans == "Final: 42" and unc is False

    ans2, unc2 = strip_thinking("<|thought|>deliberating<|answer|>\\boxed{B}")
    assert ans2 == "\\boxed{B}" and unc2 is False

    # Unclosed <think> detected as truncation!
    ans3, unc3 = strip_thinking("<think>still reasoning when max_tokens hit")
    assert ans3 == "" and unc3 is True

    # Separate reasoning_content: with final content -> OK; with empty content -> unclosed!
    ans4, unc4 = strip_thinking("42", reasoning_content="calculated 6*7=42")
    assert ans4 == "42" and unc4 is False
    ans5, unc5 = strip_thinking("", reasoning_content="ran out of budget while reasoning")
    assert ans5 == "" and unc5 is True

    # OpenRouter precision guardrail via base_url auto-detection AND explicit flag
    item_reason = {"id": "m1", "dimension": "reason", "sub_benchmark": "math500", "problem": "Find 1+1."}
    p_or = build_chat_payload(item_reason, model="deepseek/deepseek-v4.1-flash-1017", base_url="https://openrouter.ai/api/v1")
    assert p_or["max_tokens"] == 8192
    assert p_or["temperature"] == 0.0
    assert p_or["seed"] == 42
    assert p_or["provider"] == {"quantizations": ["bf16", "fp16", "fp8"], "allow_fallbacks": False}

    # BFCL schema sanitization (`dict` -> `object`, `float` -> `number`, `any` omitted, `.` -> `_`)
    item_tool = {
        "id": "t1",
        "dimension": "tool",
        "question": [[{"role": "user", "content": "Train model"}]],
        "function": [
            {
                "name": "rf.train",
                "description": "Train RF",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "lr": {"type": "float"},
                        "data": {"type": "any"},
                    },
                    "required": ["lr"],
                },
            }
        ],
    }
    p_tool = build_chat_payload(item_tool, model="local-model")
    assert p_tool["max_tokens"] == 4096
    assert "provider" not in p_tool
    fn_def = p_tool["tools"][0]["function"]
    assert fn_def["name"] == "rf_train"
    assert fn_def["parameters"]["type"] == "object"
    assert fn_def["parameters"]["properties"]["lr"]["type"] == "number"
    assert "type" not in fn_def["parameters"]["properties"]["data"]

    # Verify `disable_thinking_dims` injects `chat_template_kwargs.enable_thinking=False` ONLY on selected dims
    p_tool_nt = build_chat_payload(item_tool, model="local-model", disable_thinking_dims=["tool", "instruct"])
    assert p_tool_nt["chat_template_kwargs"] == {"enable_thinking": False}
    p_reason_nt = build_chat_payload(item_reason, model="local-model", disable_thinking_dims=["tool", "instruct"])
    assert "chat_template_kwargs" not in p_reason_nt
    p_inst_nt = build_chat_payload(
        {"id": "i1", "dimension": "instruct", "prompt": "Say hello."},
        model="local-model",
        disable_thinking_dims=["tool", "instruct"],
    )
    assert p_inst_nt["chat_template_kwargs"] == {"enable_thinking": False}


def test_runner_concurrent_crash_resume_truncation_retry_and_openrouter_stub(tmp_path: Path) -> None:
    lock = threading.Lock()
    received_bodies: list[dict[str, Any]] = []
    calls_by_prompt_tag: dict[str, int] = {}

    class _StubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = body["messages"][-1]["content"]
            m_tag = re.search(r"TAG:([A-Za-z0-9_-]+)", user_msg)
            tag = m_tag.group(1) if m_tag else "other"

            with lock:
                received_bodies.append(body)
                calls_by_prompt_tag[tag] = calls_by_prompt_tag.get(tag, 0) + 1

            max_tok = int(body.get("max_tokens") or 0)
            # Item `trunc_1` truncates on low budget, succeeds cleanly once bumped to 8192
            if tag == "trunc_1" and max_tok < 4096:
                resp_obj = {
                    "id": "chatcmpl-trunc",
                    "model": body["model"],
                    "provider": "DeepInfra",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "<think>long reasoning cut off"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": max_tok},
                }
            elif "Silicon Gate" in user_msg:
                needles = re.findall(r"M2M-\d+K-(?:ALPHA|BETA|GAMMA)-\d+", user_msg)
                resp_obj = {
                    "id": "chatcmpl-needle",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ", ".join(needles)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                }
            else:
                resp_obj = {
                    "id": f"chatcmpl-{tag}",
                    "model": body["model"],
                    "provider": "DeepInfra",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"<think>checked {tag}</think>\n\\boxed{{42}}",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                }

            encoded = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}/v1"

    try:
        items = [
            {"id": f"item_{i}", "dimension": "instruct", "prompt": f"Solve TAG:item_{i}"}
            for i in range(6)
        ]
        out_jsonl = tmp_path / "preds.jsonl"

        # 1. Run first half (3 items) with OpenRouter precision guard enabled
        s1 = run_benchmark_suite(
            base_url=base_url,
            model="deepseek/deepseek-v4.1-flash-1017",
            items=items[:3],
            output_jsonl=out_jsonl,
            concurrency=3,
            is_openrouter=True,
        )
        assert s1["completed"] == 3 and s1["api_calls_made"] == 3
        assert s1["providers_seen"] == ["DeepInfra"]
        for b in received_bodies:
            assert b["provider"] == {"quantizations": ["bf16", "fp16", "fp8"], "allow_fallbacks": False}

        # Simulate crash mid-write (truncated trailing JSON line) + previously errored item_3
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "item_3", "dimension": "instruct", "error": "HTTP 503"}) + "\n")
            fh.write('{"id": "item_4", "partial_corrupt')

        # 2. Resume over ALL 6 items -> EXACT 0 duplicate calls for item_0..2, runs item_3..5!
        s2 = run_benchmark_suite(
            base_url=base_url,
            model="deepseek/deepseek-v4.1-flash-1017",
            items=items,
            output_jsonl=out_jsonl,
            concurrency=3,
            resume=True,
            is_openrouter=True,
        )
        assert s2["resumed_skipped"] == 3
        assert s2["api_calls_made"] == 3
        assert s2["completed"] == 6
        assert s2["errors"] == 0
        for i in range(6):
            assert calls_by_prompt_tag[f"item_{i}"] == 1, f"Duplicate or missing call for item_{i}"

        # 3. High truncation rate (>2.0%) triggers automatic one-shot retry at max_tokens_hard=8192
        trunc_items = [
            {"id": "trunc_1", "dimension": "reason", "sub_benchmark": "math500", "problem": "TAG:trunc_1"},
            {"id": "ok_2", "dimension": "reason", "sub_benchmark": "math500", "problem": "TAG:ok_2"},
            {"id": "ok_3", "dimension": "reason", "sub_benchmark": "math500", "problem": "TAG:ok_3"},
            {"id": "ok_4", "dimension": "reason", "sub_benchmark": "math500", "problem": "TAG:ok_4"},
        ]
        trunc_jsonl = tmp_path / "trunc.jsonl"
        s3 = run_benchmark_suite(
            base_url=base_url,
            model="demo-reasoner",
            items=trunc_items,
            output_jsonl=trunc_jsonl,
            concurrency=2,
            max_tokens=256,
            max_tokens_hard=8192,
            auto_retry_truncated=True,
        )
        assert s3["retried_truncated"] == 1
        assert s3["truncation_rate_pct"] == 0.0
        assert calls_by_prompt_tag["trunc_1"] == 2
        assert calls_by_prompt_tag["ok_2"] == 1

        # 3b. Upgrading max_tokens_hard on resume cleanly retries previously attempt=2 truncated items ONLY
        up_jsonl = tmp_path / "upgrade_cap.jsonl"
        up_rows = [
            {
                "id": "trunc_1",
                "dimension": "reason",
                "final_answer": "",
                "truncated": True,
                "max_tokens_used": 256,
                "attempt": 2,
                "error": None,
            },
            {
                "id": "ok_2",
                "dimension": "reason",
                "final_answer": r"\boxed{42}",
                "truncated": False,
                "max_tokens_used": 256,
                "attempt": 1,
                "error": None,
            },
        ]
        up_jsonl.write_text("\n".join(json.dumps(r) for r in up_rows) + "\n", encoding="utf-8")
        s3b = run_benchmark_suite(
            base_url=base_url,
            model="demo-reasoner",
            items=trunc_items[:2],
            output_jsonl=up_jsonl,
            concurrency=2,
            max_tokens=256,
            max_tokens_hard=8192,
            resume=True,
            auto_retry_truncated=True,
        )
        assert s3b["resumed_skipped"] == 2
        assert s3b["retried_truncated"] == 1
        assert s3b["api_calls_made"] == 1
        assert s3b["truncation_rate_pct"] == 0.0

        # 3c. Low single-bucket truncation (< 2.0%, e.g. 1/60 instruct = 1.67%) STILL retries up to 8192 cap
        low_rate_items = [
            {"id": "trunc_1", "dimension": "instruct", "prompt": "TAG:trunc_1"},
            *[
                {"id": f"inst_ok_{i}", "dimension": "instruct", "prompt": f"TAG:inst_ok_{i}"}
                for i in range(59)
            ],
        ]
        low_jsonl = tmp_path / "low_rate_trunc.jsonl"
        low_rows = [
            {
                "id": "trunc_1",
                "dimension": "instruct",
                "final_answer": "",
                "truncated": True,
                "max_tokens_used": 256,
                "attempt": 1,
                "error": None,
            },
            *[
                {
                    "id": f"inst_ok_{i}",
                    "dimension": "instruct",
                    "final_answer": "ok",
                    "truncated": False,
                    "max_tokens_used": 4096,
                    "attempt": 1,
                    "error": None,
                }
                for i in range(59)
            ],
        ]
        low_jsonl.write_text("\n".join(json.dumps(r) for r in low_rows) + "\n", encoding="utf-8")
        s3c = run_benchmark_suite(
            base_url=base_url,
            model="demo-reasoner",
            items=low_rate_items,
            output_jsonl=low_jsonl,
            concurrency=2,
            max_tokens_hard=32768,
            disable_thinking_dims=["tool", "instruct"],
            resume=True,
            auto_retry_truncated=True,
        )
        assert s3c["resumed_skipped"] == 60
        assert s3c["retried_truncated"] == 1
        assert s3c["truncation_rate_pct"] == 0.0

        # 4. Layer 2 3-Needle + loop-rate probes smoke test against stub server
        l2 = run_layer2_long_context_audit(
            base_url=base_url,
            model="demo",
            needle_contexts=(2048,),
            ifeval_items=[],
        )
        assert l2["needle_2k_pct"] == 100.0

        loop_res = run_loop_rate_probes(
            base_url=base_url,
            model="demo",
            prompts=["TAG:lp1", "TAG:lp2"],
            concurrency=2,
        )
        assert loop_res["loop_prompts_total"] == 2
        assert loop_res["ngram_loop_rate"] == 0.0
    finally:
        server.shutdown()
        server.server_close()


# ===========================================================================
# 6. Deterministic Scorers: LCB Sandbox, BFCL, MATH+GPQA, IFEval
# ===========================================================================


def test_lcb_sandbox_stdin_functional_timeout_and_security_isolation(tmp_path: Path) -> None:
    stdin_item = {
        "id": "lcb_stdin_1",
        "testtype": "stdin",
        "public_test_cases": [
            {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
            {"input": "10 25\n", "output": "35\n", "testtype": "stdin"},
        ],
        "private_test_cases": [{"input": "-4 9\n", "output": "5\n", "testtype": "stdin"}],
    }
    good_stdin = "<think>read a b and print sum</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    r_ok = score_lcb_item(stdin_item, good_stdin)
    assert r_ok["passed"] is True and r_ok["passed_tests"] == 3 and r_ok["status"] == "passed"

    wrong_stdin = "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
    r_bad = score_lcb_item(stdin_item, wrong_stdin)
    assert r_bad["passed"] is False and r_bad["status"] == "wrong_answer"

    # Functional (`class Solution`) test
    func_item = {
        "id": "lcb_func_1",
        "testtype": "functional",
        "metadata": {"func_name": "twoSum"},
        "starter_code": "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        pass",
        "public_test_cases": [{"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]", "testtype": "functional"}],
        "private_test_cases": [{"input": "[3, 2, 4]\n6", "output": "[1, 2]", "testtype": "functional"}],
    }
    good_func = (
        "```python\n"
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        seen = {}\n"
        "        for i, v in enumerate(nums):\n"
        "            if target - v in seen:\n"
        "                return [seen[target - v], i]\n"
        "            seen[v] = i\n"
        "        return []\n"
        "```"
    )
    r_func = score_lcb_item(func_item, good_func)
    assert r_func["passed"] is True and r_func["passed_tests"] == 2

    # Infinite loop cleanly killed by wall-clock timeout without hanging
    t0 = time.monotonic()
    r_to = score_lcb_item(stdin_item, "```python\nwhile True:\n    pass\n```", timeout_s=1.2, cpu_limit_s=5.0)
    elapsed = time.monotonic() - t0
    assert r_to["passed"] is False and r_to["status"] == "timeout"
    assert elapsed < 5.0, f"Timeout reaping took too long: {elapsed:.2f}s"

    # Network access blocked (`socket.socket` and `urllib`)
    r_net = score_lcb_item(stdin_item, "```python\nimport socket\ns = socket.socket()\nprint(5)\n```")
    assert r_net["passed"] is False and r_net["status"] == "security_violation"

    # Writing outside sandbox blocked (both `open` and `pathlib.Path.write_text`)
    escape_file = tmp_path / "should_not_exist.txt"
    r_fs = score_lcb_item(
        stdin_item,
        f"```python\nwith open({str(escape_file)!r}, 'w') as f:\n    f.write('pwned')\nprint(5)\n```",
    )
    assert r_fs["passed"] is False and r_fs["status"] == "security_violation"
    assert not escape_file.exists()

    escape_file2 = tmp_path / "should_not_exist_pathlib.txt"
    r_fs2 = score_lcb_item(
        stdin_item,
        f"```python\nfrom pathlib import Path\nPath({str(escape_file2)!r}).write_text('pwned')\nprint(5)\n```",
    )
    assert r_fs2["passed"] is False and r_fs2["status"] == "security_violation"
    assert not escape_file2.exists()

    assert "def solve" in extract_lcb_code("<think>draft</think>\n```python\ndef solve():\n    return 1\n```")


def test_bfcl_scorer_all_5_categories_and_strict_schema_checks() -> None:
    # 1. simple (OpenAI tool_calls + dot/underscore normalization + text fallbacks)
    simple_item = {
        "id": "simple_1",
        "category": "simple",
        "expect_no_call": False,
        "function": [
            {
                "name": "random_forest.train",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "n_estimators": {"type": "integer"},
                        "max_depth": {"type": "integer"},
                        "lr": {"type": "float"},
                    },
                    "required": ["n_estimators", "max_depth"],
                },
            }
        ],
        "possible_answer": [{"random_forest.train": {"n_estimators": [100], "max_depth": [5], "lr": [0.1, ""]}}],
    }
    oai_tc = [{"type": "function", "function": {"name": "random_forest_train", "arguments": '{"n_estimators": 100, "max_depth": 5}'}}]
    assert score_bfcl_item(simple_item, "", tool_calls=oai_tc)["passed"] is True
    assert score_bfcl_item(simple_item, '<tool_call>{"name": "random_forest.train", "arguments": {"n_estimators": 100, "max_depth": 5, "lr": 0.1}}</tool_call>')["passed"] is True
    assert score_bfcl_item(simple_item, "[random_forest.train(n_estimators=100, max_depth=5)]")["passed"] is True

    # Wrong arg type (string or bool for integer) & wrong arg name -> FAIL
    bad_type = [{"type": "function", "function": {"name": "random_forest_train", "arguments": '{"n_estimators": "100", "max_depth": 5}'}}]
    assert score_bfcl_item(simple_item, "", tool_calls=bad_type)["passed"] is False
    bad_bool = [{"type": "function", "function": {"name": "random_forest_train", "arguments": '{"n_estimators": true, "max_depth": 5}'}}]
    assert score_bfcl_item(simple_item, "", tool_calls=bad_bool)["passed"] is False
    bad_arg = [{"type": "function", "function": {"name": "random_forest_train", "arguments": '{"trees": 100, "max_depth": 5}'}}]
    assert score_bfcl_item(simple_item, "", tool_calls=bad_arg)["passed"] is False

    # 2. multiple
    mult_item = {
        "id": "mult_1",
        "category": "multiple",
        "expect_no_call": False,
        "function": [
            {"name": "calc.area", "parameters": {"type": "dict", "properties": {"r": {"type": "float"}}, "required": ["r"]}},
            {"name": "calc.volume", "parameters": {"type": "dict", "properties": {"r": {"type": "float"}}, "required": ["r"]}},
        ],
        "possible_answer": [{"calc.area": {"r": [3, 3.0]}}],
    }
    assert score_bfcl_item(mult_item, "", tool_calls=[{"function": {"name": "calc_area", "arguments": '{"r": 3}'}}])["passed"] is True
    assert score_bfcl_item(mult_item, "", tool_calls=[{"function": {"name": "calc_volume", "arguments": '{"r": 3}'}}])["passed"] is False

    # 3. parallel (order-insensitive matching!)
    par_item = {
        "id": "par_1",
        "category": "parallel",
        "expect_no_call": False,
        "function": [{"name": "weather.get", "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
        "possible_answer": [
            {"weather.get": {"city": ["Tokyo"]}},
            {"weather.get": {"city": ["Paris"]}},
        ],
    }
    reversed_calls = [
        {"function": {"name": "weather_get", "arguments": '{"city": "Paris"}'}},
        {"function": {"name": "weather_get", "arguments": '{"city": "Tokyo"}'}},
    ]
    dup_calls = [
        {"function": {"name": "weather_get", "arguments": '{"city": "Tokyo"}'}},
        {"function": {"name": "weather_get", "arguments": '{"city": "Tokyo"}'}},
    ]
    assert score_bfcl_item(par_item, "", tool_calls=reversed_calls)["passed"] is True
    assert score_bfcl_item(par_item, "", tool_calls=dup_calls)["passed"] is False

    # 4. live (nested dict + optional None sentinel)
    live_item = {
        "id": "live_1",
        "category": "live",
        "expect_no_call": False,
        "function": [
            {
                "name": "api.search",
                "parameters": {
                    "type": "dict",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query"],
                },
            }
        ],
        "possible_answer": [{"api.search": {"query": ["apple silicon"], "limit": [10, None]}}],
    }
    assert score_bfcl_item(live_item, "", tool_calls=[{"function": {"name": "api_search", "arguments": '{"query": "Apple Silicon"}'}}])["passed"] is True

    # 5. irrelevance (refusal PASS / hallucinated tool call FAIL)
    irr_item = {
        "id": "irr_1",
        "category": "irrelevance",
        "expect_no_call": True,
        "function": [{"name": "stock.quote", "parameters": {"type": "dict", "properties": {"ticker": {"type": "string"}}}}],
        "possible_answer": [],
    }
    assert score_bfcl_item(irr_item, "None of the provided tools can bake a cake.", tool_calls=[])["passed"] is True
    assert score_bfcl_item(irr_item, "", tool_calls=[{"function": {"name": "stock_quote", "arguments": '{"ticker": "CAKE"}'}}])["passed"] is False
    assert score_bfcl_item(irr_item, '<tool_call>{"name": "stock.quote", "arguments": {"ticker": "AAPL"}}</tool_call>')["passed"] is False

    calls, err = extract_tool_calls("[foo(a=1, b='hi')]")
    assert err is None and calls == [{"name": "foo", "arguments": {"a": 1, "b": "hi"}}]

    # 6. Qwen3.5/3.8/4 XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>` format
    xml_single = (
        "<think>I should train the random forest with 100 estimators and depth 5.</think>\n"
        "<tool_call>\n"
        "<function=random_forest_train>\n"
        "<parameter=n_estimators>\n100\n</parameter>\n"
        "<parameter=max_depth>\n5\n</parameter>\n"
        "<parameter=lr>\n0.1\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    assert score_bfcl_item(simple_item, xml_single)["passed"] is True

    xml_parallel = (
        "<tool_call>\n<function=weather_get>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=weather_get>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
    )
    assert score_bfcl_item(par_item, xml_parallel)["passed"] is True

    # String-typed numeric parameter (e.g. BFCL account_id="987654") stays str under schema-aware XML parsing
    str_num_item = {
        "id": "str_num_1",
        "category": "simple",
        "expect_no_call": False,
        "function": [
            {
                "name": "banking_service",
                "parameters": {
                    "type": "dict",
                    "properties": {"account_id": {"type": "string"}, "amount": {"type": "integer"}},
                    "required": ["account_id", "amount"],
                },
            }
        ],
        "possible_answer": [{"banking_service": {"account_id": ["987654"], "amount": [250]}}],
    }
    xml_str_num = (
        "<tool_call>\n<function=banking_service>\n"
        "<parameter=account_id>\n987654\n</parameter>\n"
        "<parameter=amount>\n250\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert score_bfcl_item(str_num_item, xml_str_num)["passed"] is True

    # Hallucinated XML tool call on irrelevance item MUST fail
    xml_irr = "<tool_call>\n<function=stock_quote>\n<parameter=ticker>\nAAPL\n</parameter>\n</function>\n</tool_call>"
    assert score_bfcl_item(irr_item, xml_irr)["passed"] is False


def test_math_gpqa_scorer_boxed_intervals_algebra_and_gpqa() -> None:
    # Nested braces in \boxed{}
    assert extract_boxed(r"Step: \boxed{\frac{1}{2}}") == [r"\frac{1}{2}"]
    assert math_answers_equivalent(r"\frac{1}{2}", "0.5") is True
    assert math_answers_equivalent(r"\dfrac{2 + \frac{1}{2}}{5}", "0.5") is True
    assert math_answers_equivalent(r"\frac{1}{3}", "0.5") is False

    # Interval & inequality equivalence (preserves open vs closed brackets!)
    assert math_answers_equivalent(r"x \in [-2, 7]", "[-2,7]") is True
    assert math_answers_equivalent(r"-2 \le x \le 7", r"x \in [-2, 7]") is True
    assert math_answers_equivalent("(-2, 7]", "[-2, 7]") is False

    # Algebraic equivalence & ± set equivalence
    assert math_answers_equivalent("(x + 1)^2", "x^2 + 2x + 1") is True
    assert math_answers_equivalent("2x + 1", "2x + 2") is False
    assert math_answers_equivalent(r"1 + \sqrt{5}, 1 - \sqrt{5}", r"1 \pm \sqrt{5}") is True

    math_item = {"id": "m1", "sub_benchmark": "math500", "answer": r"\frac{1}{2}"}
    assert score_math_gpqa_item(math_item, r"<think>half is 0.5</think>So $\boxed{0.5}$")["passed"] is True
    assert score_math_gpqa_item(math_item, r"\boxed{\frac{2}{3}}")["passed"] is False

    # GPQA Diamond A/B/C/D extraction after <think>
    gpqa_item = {
        "id": "g1",
        "sub_benchmark": "gpqa_diamond",
        "choices": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"},
        "answer": "C",
    }
    assert score_math_gpqa_item(gpqa_item, "<think>Not A or B, definitely C.</think>\n\\boxed{C}")["passed"] is True
    assert score_math_gpqa_item(gpqa_item, "<think>thinking...</think>\nFinal Answer: (C)")["passed"] is True
    assert score_math_gpqa_item(gpqa_item, "<think>thinking...</think>\nAnswer: A")["passed"] is False
    assert extract_gpqa_choice("<think>unclosed thinking selecting C") is None


def test_ifeval_key_strict_checkers_and_full_541_id_coverage() -> None:
    assert len(IFEVAL_CHECKERS) == 25

    cases: list[tuple[str, dict[str, Any], str, str]] = [
        ("length_constraints:number_words", {"relation": "at least", "num_words": 5}, "one two three four five six", "one two"),
        ("punctuation:no_comma", {}, "Clean prose without punctuation pause.", "Oops, there is a comma."),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*Sec 1* text *Sec 2* more", "Only *one* here"),
        ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "not valid json {a: 1}"),
        ("keywords:forbidden_words", {"forbidden_words": ["banana", "mango"]}, "I prefer apples and pears.", "I ate a Banana today."),
        ("change_case:english_capital", {}, "THIS ENTIRE ENGLISH SENTENCE IS UPPERCASE.", "This sentence has lowercase."),
        ("change_case:english_lowercase", {}, "this entire english sentence is lowercase.", "This Sentence Has Capitals."),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "ALPHA and BETA work well.", "Only ALPHA here."),
        ("keywords:existence", {"keywords": ["metal", "silicon"]}, "Apple Silicon runs Metal kernels.", "Apple CPU runs OpenCL."),
        ("keywords:frequency", {"keyword": "metal", "frequency": 2, "relation": "at least"}, "Metal on metal.", "Only metal once."),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "jazz puzzle", "zero"),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First paragraph.\n***\nSecond paragraph.", "Only one paragraph."),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"}, "First para.\n\nSecond para.", "First para.\n\nWrong para."),
        ("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 2}, "First sentence. Second sentence!", "Only one sentence."),
        ("startend:end_checker", {"end_phrase": "Have a great day!"}, "Summary done. Have a great day!", "Summary done. Goodbye."),
        ("startend:quotation", {}, '"Quoted response."', "Unquoted response."),
        ("detectable_format:title", {}, "<<My Title>>\nBody text.", "No angle brackets title."),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "- Item one\n- Item two", "- Only one"),
        ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, "SECTION 1\nFoo\nSECTION 2\nBar", "SECTION 1\nOnly one"),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hello [name] from [city].", "Hello [name] only."),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. Don't forget!", "Body without postscript."),
        ("combination:two_responses", {}, "First answer.\n******\nSecond distinct answer.", "Only one answer."),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Write a poem."}, "Write a poem.\nRoses are red.", "Roses are red."),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Probably sure."),
    ]
    for iid, kw, good_txt, bad_txt in cases:
        it = {"id": f"if_{iid}", "instruction_id_list": [iid], "kwargs": [kw]}
        assert score_ifeval_item(it, good_txt)["passed"] is True, f"Expected PASS for {iid}"
        assert score_ifeval_item(it, bad_txt)["passed"] is False, f"Expected FAIL for {iid}"

    # If local frozen ifeval_541.jsonl is present, verify 100% of unique instruction IDs across all 541 items!
    if LOCAL_QSUITE_DIR is not None:
        ifeval_items = load_benchmark_items(LOCAL_QSUITE_DIR, dimensions=["instruct"])["instruct"]
        assert len(ifeval_items) == 541
        seen_ids: set[str] = set()
        for it in ifeval_items:
            for iid in it["instruction_id_list"]:
                seen_ids.add(iid)
                assert iid in IFEVAL_CHECKERS, f"Unregistered IFEval instruction ID: {iid}"
            res = score_ifeval_item(it, "Sample deterministic response text for verification.")
            assert "unknown_instruction_ids" not in res
            assert len(res["follow_list"]) == len(it["instruction_id_list"])
        assert len(seen_ids) == 25


def test_score_jsonl_predictions_end_to_end_synthetic_suite(tmp_path: Path) -> None:
    bdir = tmp_path / "suite" / "benchmarks"
    bdir.mkdir(parents=True)
    (bdir / "lcb_60.jsonl").write_text(
        json.dumps({"id": "c1", "dimension": "code", "testtype": "stdin", "public_test_cases": [{"input": "3\n", "output": "6\n", "testtype": "stdin"}], "private_test_cases": []}) + "\n",
        encoding="utf-8",
    )
    (bdir / "bfcl_140.jsonl").write_text(
        json.dumps({"id": "t1", "dimension": "tool", "category": "irrelevance", "expect_no_call": True, "function": [], "possible_answer": []}) + "\n",
        encoding="utf-8",
    )
    (bdir / "math_gpqa_100.jsonl").write_text(
        json.dumps({"id": "r1", "dimension": "reason", "sub_benchmark": "math500", "answer": "42"}) + "\n",
        encoding="utf-8",
    )
    (bdir / "ifeval_541.jsonl").write_text(
        json.dumps({"id": "i1", "dimension": "instruct", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}) + "\n",
        encoding="utf-8",
    )

    preds = tmp_path / "preds.jsonl"
    rows = [
        {"id": "c1", "dimension": "code", "final_answer": "```python\nprint(int(input()) * 2)\n```", "truncated": False, "error": None},
        {"id": "t1", "dimension": "tool", "final_answer": "Cannot call any tool.", "tool_calls": [], "truncated": False, "error": None},
        {"id": "r1", "dimension": "reason", "final_answer": r"\boxed{42}", "truncated": False, "error": None},
        {"id": "i1", "dimension": "instruct", "final_answer": "No commas here at all.", "truncated": False, "error": None},
    ]
    preds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    scored = score_jsonl_predictions(tmp_path / "suite", preds, workers=2)
    assert scored["lcb_pass_pct"] == 100.0
    assert scored["bfcl_pass_pct"] == 100.0
    assert scored["reason_pass_pct"] == 100.0
    assert scored["ifeval_pass_pct"] == 100.0
    assert scored["truncation_rate_pct"] == 0.0


# ===========================================================================
# 7. KLD Engine, Cross-Backend Equivalence & BF16 -> FP16 Overflow Detection
# ===========================================================================


def test_kld_exact_compact_cross_backend_equivalence_and_bf16_fp16(tmp_path: Path) -> None:
    rng = random.Random(2026)
    t_len, vocab = 24, 192
    ref_logits = [[rng.gauss(0.0, 2.3) for _ in range(vocab)] for _ in range(t_len)]
    targets = [max(range(vocab), key=lambda j: row[j]) for row in ref_logits]

    # 1. Exact KLD = 0.0 and Top-1 = 100.0% on identical logits
    ident = compute_kld_and_top1_from_logits(ref_logits, targets=targets, ref_logits=ref_logits)
    assert ident["kld"] == pytest.approx(0.0, abs=1e-6)
    assert ident["top1_agreement_pct"] == pytest.approx(100.0, abs=1e-4)

    # 2. Monotonic KLD increase and Top-1 drop under increasing Gaussian noise
    mild = [[v + rng.gauss(0.0, 0.25) for v in row] for row in ref_logits]
    heavy = [[v + rng.gauss(0.0, 1.8) for v in row] for row in ref_logits]
    r_mild = compute_kld_and_top1_from_logits(mild, targets=targets, ref_logits=ref_logits)
    r_heavy = compute_kld_and_top1_from_logits(heavy, targets=targets, ref_logits=ref_logits)
    assert 0.0 < float(r_mild["kld"]) < float(r_heavy["kld"])
    assert 100.0 >= float(r_mild["top1_agreement_pct"]) > float(r_heavy["top1_agreement_pct"])

    # 3. Compact-ref KLD + exact Top-1 agreement
    compact = extract_compact_ref_dist(ref_logits, top_k=64)
    c_mild = compute_kld_and_top1_against_compact_ref(mild, compact)
    assert c_mild["kld"] == pytest.approx(float(r_mild["kld"]), abs=3e-3)
    assert c_mild["top1_agreement_pct"] == pytest.approx(float(r_mild["top1_agreement_pct"]), abs=1e-4)

    # Streaming chunked accumulator matches single-pass exact result
    stream_res = compute_streaming_kld_and_top1([ref_logits[:12], ref_logits[12:]], [mild[:12], mild[12:]])
    assert stream_res["kld"] == pytest.approx(float(r_mild["kld"]), abs=1e-5)
    assert stream_res["top1_agreement_pct"] == pytest.approx(float(r_mild["top1_agreement_pct"]), abs=1e-4)

    # 4. Cross-backend equivalence (< 1e-3): binary logits file formats vs direct tensor path
    for fmt in ("m2m_bin", "raw_2int", "llama_chunked", "json"):
        ref_p = write_llama_logits_file(tmp_path / f"ref_{fmt}.bin", ref_logits, targets=targets, fmt=fmt)
        cand_p = write_llama_logits_file(tmp_path / f"cand_{fmt}.bin", mild, targets=targets, fmt=fmt)
        f_res = compute_kld_and_top1_from_logits_files(ref_p, cand_p)
        assert abs(float(f_res["kld"]) - float(r_mild["kld"])) < 1e-3
        assert abs(float(f_res["top1_agreement_pct"]) - float(r_mild["top1_agreement_pct"])) < 1e-3

    # Also test synthetic llama-perplexity half-context binary format (`llama_perplexity_halfctx`)
    n_chunks, n_ctx = 2, 24  # first = 12, n_scored = 12 per chunk -> 24 total rows
    half_ref = tmp_path / "half_ref.bin"
    half_cand = tmp_path / "half_cand.bin"
    for out_p, rows in ((half_ref, ref_logits), (half_cand, mild)):
        with out_p.open("wb") as fh:
            fh.write(struct.pack("<III", n_chunks, n_ctx, vocab))
            for ch_i in range(n_chunks):
                chunk_toks = [0] * (n_ctx // 2) + targets[ch_i * 12 : (ch_i + 1) * 12]
                fh.write(struct.pack(f"<{n_ctx}i", *chunk_toks))
                for r in rows[ch_i * 12 : (ch_i + 1) * 12]:
                    fh.write(struct.pack(f"<{vocab}f", *r))
    parsed_half = parse_llama_logits_file(half_ref)
    assert parsed_half["format"] == "llama_perplexity_halfctx"
    assert parsed_half["n_positions"] == 24
    assert len(parsed_half["chunk_tokens"]) == 2
    assert len(parsed_half["chunk_tokens"][0]) == n_ctx
    half_res = compute_kld_and_top1_from_logits_files(half_ref, half_cand)
    assert abs(float(half_res["kld"]) - float(r_mild["kld"])) < 1e-3
    assert abs(float(half_res["top1_agreement_pct"]) - float(r_mild["top1_agreement_pct"])) < 1e-3

    # Verify new CLI subcommands (`eval-loop`, `eval-layer2`, `eval-cross-kld`, `--max-tokens-hard`) parse cleanly
    eqq_cli = _load_script_module("eval_quant_quality", "scripts/eval_quant_quality.py")
    cli_parser = eqq_cli.build_arg_parser()
    suite_ns = cli_parser.parse_args(
        [
            "eval-suite",
            "--base-url",
            "http://127.0.0.1:18081/v1",
            "--model",
            "m",
            "--output-jsonl",
            "out.jsonl",
            "--max-tokens-hard",
            "32768",
            "--disable-thinking-dims",
            "tool",
            "instruct",
        ]
    )
    assert suite_ns.max_tokens_hard == 32768 and suite_ns.disable_thinking_dims == ["tool", "instruct"]
    assert cli_parser.parse_args(
        ["eval-loop", "--base-url", "http://127.0.0.1:18081/v1", "--model", "m", "--output-jsonl", "loop.jsonl"]
    ).cmd == "eval-loop"
    assert cli_parser.parse_args(
        ["eval-layer2", "--base-url", "http://127.0.0.1:18081/v1", "--model", "m", "--needle-contexts", "16384", "32768"]
    ).cmd == "eval-layer2"
    assert cli_parser.parse_args(
        ["eval-cross-kld", "--mlx-ref-model", "/tmp/mlx", "--gguf-logits-dir", "/tmp/gguf", "--gguf-logits-prefix", "q8_0"]
    ).cmd == "eval-cross-kld"
    akld_ns = cli_parser.parse_args(
        [
            "eval-api-kld",
            "--base-url",
            "http://127.0.0.1:18081/v1",
            "--model",
            "local/ud-q4-k-xl",
            "--mode",
            "judgments",
            "--context-tokens",
            "16384",
            "--probes-per-domain",
            "8",
        ]
    )
    assert akld_ns.cmd == "eval-api-kld" and akld_ns.mode == "judgments" and akld_ns.context_tokens == 16384
    kld_ns = cli_parser.parse_args(
        [
            "eval-kld",
            "--backend",
            "gguf",
            "--model",
            "/tmp/m.gguf",
            "--llama-bin-dir",
            "/tmp/bin",
            "--chunks",
            "-1",
            "--extra-arg=--ple",
            "--extra-arg=/tmp/engram.gguf",
        ]
    )
    assert kld_ns.chunks == -1 and kld_ns.extra_arg == ["--ple", "/tmp/engram.gguf"]

    # Parse llama-perplexity stdout with Top-1 agreement
    ppl_out = "Final estimate: PPL = 5.4321 +/- 0.11\nFinal estimate: KLD = 0.04125 +/- 0.002\nTop-1 agreement: 93.45%\n"
    p_parsed = parse_llama_perplexity_output(ppl_out)
    assert p_parsed["ppl"] == pytest.approx(5.4321)
    assert p_parsed["kld"] == pytest.approx(0.04125)
    assert p_parsed["top1_agreement_pct"] == pytest.approx(93.45)

    # 5. 4-domain aggregation & cross-format alignment
    agg = aggregate_4domain_kld(
        {
            "en": {"kld": 0.04, "top1_agreement_pct": 94.0, "n_positions": 4000},
            "zh": {"kld": 0.06, "top1_agreement_pct": 92.0, "n_positions": 4000},
            "code": {"kld": 0.02, "top1_agreement_pct": 96.0, "n_positions": 4000},
            "tool": {"kld": 0.08, "top1_agreement_pct": 90.0, "n_positions": 4000},
        }
    )
    assert agg["kld_4domain"] == pytest.approx(0.05, abs=1e-6)
    assert agg["top1_agreement_pct"] == pytest.approx(93.0, abs=1e-4)
    assert agg["total_positions"] == 16000
    assert check_cross_format_kld_alignment(0.004) is True
    assert check_cross_format_kld_alignment(0.006) is False
    with pytest.raises(ValueError, match="Missing required KLD domain"):
        aggregate_4domain_kld({"en": {"kld": 0.04}})

    # 6. BF16 -> FP16 numeric delta & overflow clamping detection
    safe_delta = eval_bf16_to_fp16_numeric_delta(ref_logits, weights={"attn.o_proj": [0.5, -1.25, 128.0]})
    assert safe_delta["clamped_count"] == 0
    assert safe_delta["logit_kld_delta"] < 0.005
    assert safe_delta["passed"] is True

    overflow_logits = deepcopy(ref_logits)
    overflow_logits[0][0] = 75000.0
    ov_delta = eval_bf16_to_fp16_numeric_delta(overflow_logits, weights={"mlp.down_proj": [1.0, -80000.0]})
    assert ov_delta["clamped_count"] == 2
    assert ov_delta["passed"] is False
    assert "logits" in ov_delta["overflow_tensors"]
    assert "mlp.down_proj" in ov_delta["overflow_tensors"]


def test_eval_gguf_4domain_kld_no_alias_collision_and_extra_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `eval_gguf_4domain_kld` never passes `--save-all-logits` + `--kl-divergence-base` together and forwards `--ple`."""
    import scripts.quality_eval.kld_engine as ke

    rng = random.Random(77)
    ref_mat = [[rng.gauss(0.0, 2.0) for _ in range(32)] for _ in range(8)]
    cand_mat = [[v + rng.gauss(0.0, 0.2) for v in r] for r in ref_mat]
    targets = [max(range(32), key=lambda j: r[j]) for r in ref_mat]

    seen_cmds: list[list[str]] = []

    class _DummyProc:
        returncode = 0
        stdout = "Final estimate: PPL = 4.25 +/- 0.1\n"
        stderr = ""

    def _fake_run(cmd: list[str], **kwargs: Any) -> _DummyProc:
        seen_cmds.append(list(cmd))
        assert not ("--save-all-logits" in cmd and "--kl-divergence-base" in cmd), f"Alias collision in {cmd}"
        if "--save-all-logits" in cmd:
            out_p = Path(cmd[cmd.index("--save-all-logits") + 1])
            mat = ref_mat if out_p.name.startswith("q8_0_") else cand_mat
            write_llama_logits_file(out_p, mat, targets=targets, fmt="m2m_bin")
        return _DummyProc()

    monkeypatch.setattr(ke.subprocess, "run", _fake_run)
    texts = {d: f"Sample domain {d} text " * 60 for d in ("en", "zh", "code", "tool")}
    wdir = tmp_path / "kld_work"

    # Reference pass (saves logits)
    r_ref = eval_gguf_4domain_kld(
        tmp_path,
        tmp_path / "q8.gguf",
        wdir,
        domain_texts=texts,
        ctx_size=1024,
        chunks=-1,
        save_logits_prefix="q8_0",
    )
    assert len(seen_cmds) == 4
    assert all("--chunks" in c and c[c.index("--chunks") + 1] == "-1" for c in seen_cmds)
    assert all("--save-all-logits" in c and "--kl-divergence-base" not in c for c in seen_cmds)
    assert r_ref["ppl_en"] == pytest.approx(4.25)

    # Candidate pass with `--ple` extra_args and exact logits KLD against `q8_0`
    seen_cmds.clear()
    r_cand = eval_gguf_4domain_kld(
        tmp_path,
        tmp_path / "q2_encode.gguf",
        wdir,
        domain_texts=texts,
        ctx_size=1024,
        chunks=-1,
        save_logits_prefix="q2-encode",
        ref_logits_prefix="q8_0",
        extra_args=["--ple", "/tmp/engram.gguf"],
    )
    assert len(seen_cmds) == 4
    assert all("--ple" in c and "/tmp/engram.gguf" in c for c in seen_cmds)
    assert all("--save-all-logits" in c and "--kl-divergence-base" not in c for c in seen_cmds)
    assert r_cand["kld_4domain"] > 0.0
    assert 0.0 < float(r_cand["top1_agreement_pct"]) <= 100.0


def test_llama_b_logits_streaming_parser_and_clamped_tail_kld_accuracy(tmp_path: Path) -> None:
    """Verify exact `llama-perplexity b13056` `b"_logits_"` layout, streaming KLD/Top-1/PPL, and zero fake clamped-tail KLD."""
    from scripts.quality_eval.kld_engine import _compute_ref_logits_vs_cand_logprobs, _read_llama_b_logits_header

    rng = random.Random(2027)
    n_chunks, n_ctx, vocab = 2, 16, 4096
    n_scored = n_ctx - (n_ctx // 2) - 1  # 7 scored positions per chunk -> 14 total
    n_pos = n_chunks * n_scored

    # Peaked logits over large vocab (V=4096) so >95% of entries clamp at -16.0 (u16 == 0)
    ref_logits: list[list[float]] = []
    cand_logits: list[list[float]] = []
    targets: list[int] = []
    for _ in range(n_pos):
        r_row = [-22.0 + rng.gauss(0.0, 0.5) for _ in range(vocab)]
        for k in range(12):
            r_row[k] = rng.gauss(0.0, 3.0)
        c_row = [v + (rng.gauss(0.0, 0.25) if j < 16 else 0.0) for j, v in enumerate(r_row)]
        ref_logits.append(r_row)
        cand_logits.append(c_row)
        targets.append(max(range(12), key=lambda j: r_row[j]))

    chunk_tokens = [
        [1] * (n_ctx - n_scored) + targets[ci * n_scored : (ci + 1) * n_scored]
        for ci in range(n_chunks)
    ]

    ref_p = write_llama_logits_file(tmp_path / "q8_en.logits", ref_logits, targets=targets, fmt="llama_b_logits", chunk_tokens=chunk_tokens)
    cand_p = write_llama_logits_file(tmp_path / "q4_en.logits", cand_logits, targets=targets, fmt="llama_b_logits", chunk_tokens=chunk_tokens)

    # Exact byte size: 20 + n_chunks*n_ctx*4 + n_pos*(8 + vocab*2)
    expected_bytes = 20 + n_chunks * n_ctx * 4 + n_pos * (8 + vocab * 2)
    assert ref_p.stat().st_size == expected_bytes
    meta = _read_llama_b_logits_header(ref_p)
    assert meta["n_ctx"] == n_ctx and meta["vocab_size"] == vocab and meta["n_chunks"] == n_chunks
    assert meta["n_scored_per_chunk"] == n_scored and meta["n_positions"] == n_pos

    # 1. Identical b"_logits_" files -> exact KLD == 0.0 and Top-1 == 100.0%
    ident = compute_kld_and_top1_from_logits_files(ref_p, ref_p)
    assert ident["kld"] == pytest.approx(0.0, abs=1e-6)
    assert ident["top1_agreement_pct"] == pytest.approx(100.0)

    # 2. Streaming b"_logits_" vs exact ground-truth KLD/Top-1/PPL (zero +0.028 clamped-tail inflation!)
    gt = compute_kld_and_top1_from_logits(cand_logits, targets=targets, ref_logits=ref_logits)
    stream = compute_kld_and_top1_from_logits_files(ref_p, cand_p)
    assert abs(float(stream["kld"]) - float(gt["kld"])) < 1e-3, f"stream={stream['kld']} vs gt={gt['kld']}"
    assert abs(float(stream["ppl"]) - float(gt["ppl"])) < 1e-2, f"stream_ppl={stream['ppl']} vs gt_ppl={gt['ppl']}"
    assert abs(float(stream["top1_agreement_pct"]) - float(gt["top1_agreement_pct"])) < 1e-3

    # 3. Cross-format MLX raw logits vs b"_logits_" normalized log-probs (no fake re-log_softmax)
    parsed_cand = parse_llama_logits_file(cand_p)
    assert parsed_cand["format"] == "llama_b_logits" and parsed_cand["is_log_probs"] is True
    cross = _compute_ref_logits_vs_cand_logprobs(ref_logits, parsed_cand["logits"], targets)
    assert abs(float(cross["kld"]) - float(gt["kld"])) < 1e-3
    assert abs(float(cross["top1_agreement_pct"]) - float(gt["top1_agreement_pct"])) < 1e-3


def test_eval_api_kld_splash_judgments_and_openai_logprobs_stub() -> None:
    """Verify Layer 2 API KLD delta via Splash `POST /v1/judgments` (short & 16K ctx) and OpenAI `/v1/completions`."""
    domain_texts = {
        "en": "Apple Silicon unified memory architecture enables zero-copy Metal compute across GPU cores. " * 40,
        "zh": "统一内存架构让苹果芯片在本地大模型推理时实现极低延迟与高带宽协同计算。 " * 40,
        "code": "def kernel_matmul(a, b, tile_size=32):\n    return sum(x * y for x, y in zip(a, b))\n" * 40,
        "tool": '{"tool": "search_docs", "arguments": {"query": "metal4 mpp", "limit": 10}}\n' * 40,
    }
    noise_scale = {"val": 0.0}

    class _ApiKldHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path.endswith("/judgments"):
                opts = body["options"]
                assert isinstance(opts, list) and 2 <= len(opts) <= 16
                assert all(isinstance(o, dict) and "id" in o and "description" in o for o in opts)
                pid = str(body.get("id") or "0")
                seed_i = int(hashlib.sha256(pid.encode("utf-8")).hexdigest()[:8], 16)
                rng = random.Random(seed_i)
                logits = [rng.gauss(0.0, 2.5) for _ in opts]
                if noise_scale["val"] > 0.0:
                    rng2 = random.Random(seed_i + 999)
                    logits = [v + rng2.gauss(0.0, noise_scale["val"]) for v in logits]
                resp = {"id": pid, "option_logits": logits}
            elif self.path.endswith("/completions"):
                prompt = str(body.get("prompt") or "")
                seed_i = int(hashlib.sha256(prompt[:64].encode("utf-8")).hexdigest()[:8], 16)
                rng = random.Random(seed_i)
                raw_lps = [rng.gauss(0.0, 2.0) for _ in range(8)]
                if noise_scale["val"] > 0.0:
                    rng2 = random.Random(seed_i + 999)
                    raw_lps = [v + rng2.gauss(0.0, noise_scale["val"]) for v in raw_lps]
                m_v = max(raw_lps)
                lz = math.log(sum(math.exp(v - m_v) for v in raw_lps))
                top_lp = {f"tok_{i}": (v - m_v) - lz for i, v in enumerate(raw_lps)}
                resp = {"choices": [{"text": "tok_0", "logprobs": {"top_logprobs": [top_lp]}}]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            enc = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(enc)))
            self.end_headers()
            self.wfile.write(enc)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ApiKldHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        # 1. Splash native /v1/judgments (short-ctx & long-ctx)
        noise_scale["val"] = 0.0
        ref_j = collect_api_top_logprobs(
            base_url, "local/ud-q4-k-xl", domain_texts=domain_texts, probes_per_domain=4, mode="auto"
        )
        assert ref_j["endpoint_mode"] == "judgments" and ref_j["n_probes"] == 16
        ident_j = eval_api_logprobs_kld_delta(ref_j, ref_j)
        assert ident_j["method"] == "splash_judgments_4domain"
        assert ident_j["logit_kld_delta"] == pytest.approx(0.0, abs=1e-6)
        assert ident_j["top1_agreement_pct"] == pytest.approx(100.0)

        noise_scale["val"] = 0.35
        cand_j = collect_api_top_logprobs(
            base_url, "local/ud-q4-k-xl", domain_texts=domain_texts, probes_per_domain=4, mode="judgments"
        )
        diff_j = eval_api_logprobs_kld_delta(ref_j, cand_j)
        assert diff_j["logit_kld_delta"] > 0.0
        assert set(diff_j["domains"].keys()) == {"en", "zh", "code", "tool"}

        # Long-context 16K judgments mode
        noise_scale["val"] = 0.0
        ref_j16 = collect_api_top_logprobs(
            base_url,
            "local/ud-q4-k-xl",
            domain_texts=domain_texts,
            probes_per_domain=2,
            context_tokens=2048,
            mode="judgments",
        )
        assert ref_j16["context_tokens"] == 2048 and ref_j16["n_probes"] == 8

        # 2. OpenAI /v1/completions logprobs fallback
        noise_scale["val"] = 0.0
        ref_lp = collect_api_top_logprobs(
            base_url, "local-model", domain_texts=domain_texts, probes_per_domain=2, mode="logprobs"
        )
        assert ref_lp["endpoint_mode"] == "completions" and ref_lp["n_probes"] == 8
        noise_scale["val"] = 0.4
        cand_lp = collect_api_top_logprobs(
            base_url, "local-model", domain_texts=domain_texts, probes_per_domain=2, mode="logprobs"
        )
        diff_lp = eval_api_logprobs_kld_delta(ref_lp, cand_lp)
        assert diff_lp["method"] == "api_topk_logprobs_4domain"
        assert diff_lp["logit_kld_delta"] > 0.0
        assert compute_topk_logprobs_kld_and_top1([{"a": -0.1, "b": -2.3}], [{"a": -0.1, "b": -2.3}])["logit_kld_delta"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()


# ===========================================================================
# 8. Media Eval v2.1, Recovery/CI Aggregation, Sanitization & Atomic Apply
# ===========================================================================


def test_media_eval_v21_10_prompt_image_and_5_prompt_video(tmp_path: Path) -> None:
    rng = random.Random(123)
    h, w = 24, 24

    # 10-prompt Image suite using pure-stdlib PNG writer/reader
    img_ref_dir = tmp_path / "img_ref"
    img_good_dir = tmp_path / "img_good"
    img_bad_dir = tmp_path / "img_bad"
    for i in range(1, 11):
        pid = f"img_{i:02d}"
        base = [[[rng.uniform(40, 215) for _ in range(3)] for _ in range(w)] for _ in range(h)]
        mild = [[[max(0, min(255, px[c] + rng.gauss(0, 2.0))) for c in range(3)] for px in row] for row in base]
        corrupt = [[[255.0 - px[c] for c in range(3)] for px in row] for row in base]
        write_rgb_png_stdlib(img_ref_dir / f"{pid}.png", base)
        write_rgb_png_stdlib(img_good_dir / f"{pid}.png", mild)
        write_rgb_png_stdlib(img_bad_dir / f"{pid}.png", corrupt)

    res_img_good = evaluate_media_suite(img_ref_dir, img_good_dir, kind="image", allow_lpips_fallback=True)
    assert res_img_good["quality_eval_version"] == "2.1"
    assert res_img_good["prompt_count"] == 10
    assert res_img_good["passed"] is True
    assert res_img_good["fidelity_grade"] in (1, 2)
    assert res_img_good["ssim"] > 0.95

    res_img_bad = evaluate_media_suite(img_ref_dir, img_bad_dir, kind="image", allow_lpips_fallback=True)
    assert res_img_bad["prompt_count"] == 10
    assert res_img_bad["passed"] is False
    assert res_img_bad["fidelity_grade"] is None

    # 5-prompt Video suite using frame-tensor JSON files (CI-minimal, zero PyAV required)
    vid_ref_dir = tmp_path / "vid_ref"
    vid_cand_dir = tmp_path / "vid_cand"
    vid_ref_dir.mkdir()
    vid_cand_dir.mkdir()
    for i in range(1, 6):
        pid = f"vid_{i:02d}"
        frame = [[[rng.uniform(50, 200) for _ in range(3)] for _ in range(16)] for _ in range(16)]
        frames_ref = [frame, frame]
        frames_cand = [
            [[[max(0, min(255, px[c] + rng.gauss(0, 1.5))) for c in range(3)] for px in row] for row in frame]
            for _ in range(2)
        ]
        (vid_ref_dir / f"{pid}.json").write_text(json.dumps(frames_ref), encoding="utf-8")
        (vid_cand_dir / f"{pid}.json").write_text(json.dumps(frames_cand), encoding="utf-8")

    res_vid = evaluate_media_suite(vid_ref_dir, vid_cand_dir, kind="video", allow_lpips_fallback=True)
    assert res_vid["prompt_count"] == 5
    assert res_vid["passed"] is True
    assert res_vid["fidelity_grade"] == 1


def test_v21_recovery_math_wilson_ci_fastpass_abs_only_and_atomic_apply(tmp_path: Path) -> None:
    # 1. Normal clamped recovery vs raw > 100%
    r_over = compute_dim_recovery(82.0, 80.0)
    assert r_over["recovery_pct"] == 100.0
    assert r_over["raw_recovery_pct"] == 102.5
    assert r_over["low_baseline_guarded"] is False

    # 2. Low-baseline < 15% guard (§2.2.3)
    r_low = compute_dim_recovery(8.0, 10.0)
    assert r_low["low_baseline_guarded"] is True
    assert r_low["recovery_pct"] == pytest.approx(95.0)

    # 3. 95% Wilson CI calculation
    hw = wilson_ci95_half_width(450, 541)
    assert 2.5 < hw < 3.6
    ci = compute_recovery_ci95_pct(
        {"code": (40, 60), "tool": (110, 140), "reason": (70, 100), "instruct": (470, 541)},
        ref_scores={"code": 70.0, "tool": 85.0, "reason": 75.0, "instruct": 90.0},
    )
    assert 2.0 < ci < 6.0

    # 4. kld_fastpass: rejects bad KLD/Top-1; valid case NEVER fabricates unmeasured dims or 4-dim recovery_pct
    with pytest.raises(ValueError, match="kld_4domain"):
        compute_v21_variant_entry(
            {"tool": {"pass_pct": 85.0}},
            {"tool": {"pass_pct": 85.0}},
            variant_meta={"eval_mode": "kld_fastpass", "eval_engine": "llama.cpp", "ref_kind": "local_bf16"},
            kld_result={"kld_4domain": 0.008, "top1_agreement_pct": 99.0},
        )
    fp = compute_v21_variant_entry(
        {"tool": {"passed": 119, "total": 140}, "instruct": {"passed": 500, "total": 541}},
        {"tool": {"pass_pct": 85.0}, "instruct": {"pass_pct": 92.6}, "code": {"pass_pct": 60.0}, "reason": {"pass_pct": 70.0}},
        variant_meta={"eval_mode": "kld_fastpass", "eval_engine": "llama.cpp", "ref_kind": "local_bf16", "precision_tier": "8bit", "quantization": "GGUF Q8_0"},
        kld_result={"kld_4domain": 0.0021, "top1_agreement_pct": 99.2},
        loop_rate_pct=0.0,
    )
    assert fp["eval_mode"] == "kld_fastpass"
    assert fp["fidelity_grade"] == 1 and fp["passed"] is True
    assert "bfcl_recovery_pct" in fp and "ifeval_recovery_pct" in fp
    for forbidden_key in ("lcb_pass_pct", "lcb_recovery_pct", "reason_pass_pct", "reason_recovery_pct", "recovery_pct"):
        assert forbidden_key not in fp, f"kld_fastpass must not fabricate {forbidden_key}"

    # 5. none_absolute_only: NEVER fabricates recovery_pct or fidelity_grade
    abs_entry = compute_v21_variant_entry(
        {"code": 55.0, "tool": 78.0, "reason": 72.0, "instruct": 91.0, "truncation_rate_pct": 0.5},
        None,
        variant_meta={"ref_kind": "none_absolute_only", "eval_engine": "llama.cpp", "precision_tier": "2bit", "quantization": "GGUF UD-IQ2_XXS"},
        loop_rate_pct=0.0,
    )
    assert abs_entry["abs_score_pct"] == pytest.approx(74.0)
    assert abs_entry["passed"] is True
    assert "recovery_pct" not in abs_entry
    assert "fidelity_grade" not in abs_entry

    # 6. assert_clean_public_payload rejects host paths, private LAN IPs, and forbidden internal terms
    with pytest.raises(ValueError, match="host path"):
        assert_clean_public_payload({"note": "/Users/alice/weights.gguf"})
    with pytest.raises(ValueError, match="private LAN IP"):
        assert_clean_public_payload({"url": "http://192.168.1.50:8080/v1"})
    with pytest.raises(ValueError, match="forbidden internal"):
        assert_clean_public_payload({"host": FORBIDDEN_INTERNAL_TERMS[0]})
    assert "<M2M_LAN_IP>" in sanitize_telemetry_obj({"url": "http://10.0.1.9:8000"})["url"]

    # 7. Atomic apply_results_to_repo round-trip in tmp_path
    full_entry = compute_v21_variant_entry(
        {
            "code": {"passed": 30, "total": 60},
            "tool": {"passed": 112, "total": 140},
            "reason": {"passed": 60, "total": 100},
            "instruct": {"passed": 470, "total": 541},
            "truncation_rate_pct": 0.4,
        },
        {"code": 60.0, "tool": 90.0, "reason": 68.0, "instruct": 90.0},
        variant_meta={
            "precision_tier": "2bit",
            "quantization": "GGUF UD-IQ2_XXS",
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "eval_engine": "llama.cpp",
            "ref_kind": "local_q8",
            "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        },
        kld_result={"kld_4domain": 0.095, "kld_en": 0.10, "kld_zh": 0.10, "kld_code": 0.08, "kld_tool": 0.10, "top1_agreement_pct": 87.2},
        loop_rate_pct=0.0,
    )
    assert full_entry["fidelity_grade"] == 3 and full_entry["passed"] is True

    repo = _init_v21_certify_repo(tmp_path / "apply_repo", variants={"placeholder": _base_v21_llm_variant()})
    _write_yaml(
        repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles" / "m4-24g-v21-test.yaml",
        _v2_llm_profile("m4-24g-v21-test"),
    )
    res_json = tmp_path / "results.json"
    res_json.write_text(
        json.dumps(
            {
                "quality_eval_version": "2.1",
                "models": {
                    "qwen4-35b-a3b": {
                        "category": "llm",
                        "variants": {"ud-iq2-xxs": full_entry},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    applied = apply_results_to_repo(res_json, repo, strict_v21=True)
    assert applied["updated_models"] == 1
    assert applied["validation_errors"] == []
    assert applied["coverage"]["floor_errors"] == []
    assert applied["coverage"]["v21_noncompliant"] == []

    # Verify zero stray temp files left after atomic os.replace
    model_dir = repo / "models" / "llm" / "qwen4-35b-a3b"
    assert list(model_dir.glob("*.tmp")) == []
    cov = audit_repo_quant_quality_coverage(repo, strict_v21=True)
    assert cov["v21_models"] == 1 and cov["v21_noncompliant"] == []


# ===========================================================================
# 9. Leaderboard Rendering & Methodology Documentation Contracts
# ===========================================================================


def test_build_leaderboard_v21_rendering_and_v20_unchanged() -> None:
    bl = _load_script_module("build_leaderboard", "scripts/build_leaderboard.py")

    llm_meta = _base_meta(
        category="llm",
        slug="demo-v21-llm",
        quant_quality={
            "variants": {
                "ud-iq2-xxs": _base_v21_llm_variant(),
                "q8-fp": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "8bit",
                    "quantization": "GGUF Q8_0",
                    "eval_engine": "llama.cpp",
                    "ref_kind": "local_bf16",
                    "eval_mode": "kld_fastpass",
                    "kld_4domain": 0.0021,
                    "top1_agreement_pct": 99.1,
                    "bfcl_recovery_pct": 99.3,
                    "ifeval_recovery_pct": 99.6,
                    "ngram_loop_rate": 0.0,
                    "fidelity_grade": 1,
                    "passed": True,
                },
                "abs-giant": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "2bit",
                    "quantization": "GGUF UD-IQ2_XXS",
                    "eval_engine": "llama.cpp",
                    "ref_kind": "none_absolute_only",
                    "eval_mode": "absolute_only",
                    "abs_score_pct": 74.2,
                    "lcb_pass_pct": 55.0,
                    "bfcl_pass_pct": 78.0,
                    "reason_pass_pct": 72.0,
                    "ifeval_pass_pct": 91.8,
                    "ngram_loop_rate": 0.0,
                    "passed": True,
                },
                "broken-iq1": _base_v21_llm_variant(
                    precision_tier="sub2bit",
                    quantization="GGUF BROKEN",
                    recovery_pct=60.0,
                    passed=False,
                ),
            },
            "runtime_modifiers": {
                "splash_weights_auto": {
                    "quality_eval_version": "2.1",
                    "kind": "splash_weights_auto",
                    "logit_kld_delta": 0.014,
                    "capability_delta_pp": -0.6,
                    "passed": True,
                    "summary": "Splash --weights auto Q8_0 non-expert layers.",
                },
                "bf16_to_fp16": {
                    "quality_eval_version": "2.1",
                    "kind": "weight_surgery",
                    "logit_kld_delta": 0.009,
                    "clamped_count": 0,
                    "needle_16k_pct": 100.0,
                    "needle_32k_pct": 100.0,
                    "passed": True,
                    "summary": "Zero FP16 overflow clamping.",
                },
            },
        },
    )
    llm_rec = ModelRecord(slug="demo-v21-llm", category="llm", path=REPO_ROOT / "models" / "llm" / "demo-v21-llm", meta=llm_meta, profiles=[])
    llm_md = "\n".join(bl._render_quant_quality_tables(llm_rec))
    assert "docs/QUALITY_METHODOLOGY.md" in llm_md
    assert "| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |" in llm_md
    assert "**86.4%** (±1.5%)" in llm_md
    assert "C 82.1% · T 79.2% · R 88.4% · I 95.8%" in llm_md
    assert "`0.0942`" in llm_md
    assert "`86.8%`" in llm_md
    assert "🟡 Moderate Loss" in llm_md
    assert "**FastPass** *(KLD<0.005)*" in llm_md
    assert "C — · T 99.3% · R — · I 99.6%" in llm_md
    assert "🟢 Near-Lossless" in llm_md
    assert "**Abs 74.2%** *(no ref)*" in llm_md
    assert "❌ FAIL" in llm_md
    assert "`-0.6 pp`" in llm_md
    assert "`0 clamped`" in llm_md

    img_meta = _base_meta(
        category="image",
        slug="demo-v21-img",
        quant_quality={
            "variants": {
                "mlx-4bit": {
                    "quality_eval_version": "2.1",
                    "precision_tier": "4bit",
                    "quantization": "MLX 4-bit",
                    "prompt_count": 10,
                    "ssim": 0.9312,
                    "lpips": 0.0641,
                    "fidelity_grade": 2,
                    "passed": True,
                }
            }
        },
    )
    img_rec = ModelRecord(slug="demo-v21-img", category="image", path=REPO_ROOT / "models" / "image" / "demo-v21-img", meta=img_meta, profiles=[])
    img_md = "\n".join(bl._render_quant_quality_tables(img_rec))
    assert "| Variant | Precision Tier | Quantization | Prompts | SSIM | LPIPS | Grade |" in img_md
    assert "`10`" in img_md and "`0.9312`" in img_md and "🟢 High Fidelity" in img_md

    # Existing v2.0 live repo models retain exact legacy v2.0 headers; Batch 2A models render v2.1 headers
    live_recs = {r.slug: r for r in load_registry(REPO_ROOT)}
    gemma_md = "\n".join(bl._render_quant_quality_tables(live_recs["gemma-4-26b-a4b"]))
    assert "| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |" in gemma_md
    assert "QUALITY_METHODOLOGY.md" not in gemma_md

    qwen4_md = "\n".join(bl._render_quant_quality_tables(live_recs["qwen4-35b-a3b"]))
    assert "| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |" in qwen4_md
    assert "QUALITY_METHODOLOGY.md" in qwen4_md
    assert "*(cross-base)*" in qwen4_md and "*(derivative)*" in qwen4_md

    qwen38_md = "\n".join(bl._render_quant_quality_tables(live_recs["qwen3.8-27b"]))
    assert "| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |" in qwen38_md
    assert "QUALITY_METHODOLOGY.md" in qwen38_md


def test_v21_deep_cot_dual_truncation_gate_and_fine_tune_derivative(tmp_path: Path) -> None:
    meta_path = Path("models/llm/demo-v21/meta.yaml")
    think_sampling = "temp=0.0, seed=42, think=code+reason(cap32k), nothink=tool+instruct"

    # 1. Deep-CoT dual truncation gate: passes healthy 32K baselines & 2-bit peers
    healthy_8bit = _base_v21_llm_variant(
        precision_tier="8bit",
        quantization="MLX 8-bit",
        eval_sampling=think_sampling,
        recovery_pct=100.0,
        min_dim_recovery_pct=100.0,
        kld_4domain=0.0,
        truncation_rate_pct=3.33,
        non_thinking_truncation_rate_pct=0.15,
        fidelity_grade=1,
    )
    ev_h = evaluate_v21_fidelity(healthy_8bit, category="llm")
    assert ev_h["passed"] is True and ev_h["grade"] == 1
    assert validate_meta(_base_meta(quant_quality={"variants": {"mlx-8bit": healthy_8bit}}), meta_path) == []

    # Boundary pass: non_think=2.0%, overall=6.0%
    border_pass = _base_v21_llm_variant(
        eval_sampling=think_sampling,
        truncation_rate_pct=6.0,
        non_thinking_truncation_rate_pct=2.0,
        fidelity_grade=3,
    )
    assert evaluate_v21_fidelity(border_pass, category="llm")["passed"] is True

    # Fail on non_think > 2.0% even when overall <= 6.0%
    bad_nt = _base_v21_llm_variant(
        eval_sampling=think_sampling,
        truncation_rate_pct=4.5,
        non_thinking_truncation_rate_pct=2.01,
    )
    ev_nt = evaluate_v21_fidelity(bad_nt, category="llm")
    assert ev_nt["passed"] is False and any("non_thinking_truncation_rate_pct" in r for r in ev_nt["reasons"])

    # Fail on overall > 6.0% even when non_think <= 2.0%
    bad_ov = _base_v21_llm_variant(
        eval_sampling=think_sampling,
        truncation_rate_pct=6.01,
        non_thinking_truncation_rate_pct=1.0,
    )
    ev_ov = evaluate_v21_fidelity(bad_ov, category="llm")
    assert ev_ov["passed"] is False and any("6.0%" in r for r in ev_ov["reasons"])

    # Anti-bypass: setting "think=" without non_thinking_truncation_rate_pct is rejected
    spoof_think = _base_v21_llm_variant(eval_sampling=think_sampling, truncation_rate_pct=3.5)
    ev_sp = evaluate_v21_fidelity(spoof_think, category="llm")
    assert ev_sp["passed"] is False and any("non_thinking_truncation_rate_pct" in r for r in ev_sp["reasons"])

    # Non-thinking runs retain strict <= 2.0% ceiling unchanged
    non_think_run = _base_v21_llm_variant(eval_sampling="temp=0.0, seed=42", truncation_rate_pct=2.01)
    assert evaluate_v21_fidelity(non_think_run, category="llm")["passed"] is False

    # 2. Community fine-tune derivative rules & conservative Grade >= 3 cap
    deriv_ok = _base_v21_llm_variant(
        quantization="GGUF Q2_ENCODE",
        eval_sampling=think_sampling,
        recovery_pct=93.38,
        min_dim_recovery_pct=85.71,
        kld_4domain=0.3586,
        ngram_loop_rate=0.0,
        truncation_rate_pct=2.97,
        non_thinking_truncation_rate_pct=2.35,
        fine_tune_derivative=True,
        derivative_base="Qwen4-35B-A3B-Unbound-v1.4",
        fidelity_grade=3,
        summary="Community fine-tune derivative with cross-base KLD disclosure.",
    )
    ev_d = evaluate_v21_fidelity(deriv_ok, category="llm")
    assert ev_d["passed"] is True
    assert ev_d["grade"] == 3  # Conservatively capped >= 3 despite Track A 93.38% (g_rec=2)
    assert validate_meta(_base_meta(quant_quality={"variants": {"q2-encode": deriv_ok}}), meta_path) == []

    # Trying to claim Grade 2 on a fine_tune_derivative must be rejected!
    deriv_inflated = dict(deriv_ok, fidelity_grade=2)
    errs_inf = validate_meta(_base_meta(quant_quality={"variants": {"q2-encode": deriv_inflated}}), meta_path)
    assert any("disagrees with bucket-floor" in e for e in errs_inf), errs_inf

    # Derivative with Track A < 83% still drops to Grade 4
    deriv_g4 = dict(deriv_ok, recovery_pct=79.5, fidelity_grade=4)
    ev_g4 = evaluate_v21_fidelity(deriv_g4, category="llm")
    assert ev_g4["passed"] is True and ev_g4["grade"] == 4

    # Derivative with non-zero ngram_loop_rate loses the <= 3.0% relaxation and fails at 2.35%
    deriv_loop = dict(deriv_ok, ngram_loop_rate=0.5)
    deriv_loop.pop("fidelity_grade", None)
    ev_dl = evaluate_v21_fidelity(deriv_loop, category="llm")
    assert ev_dl["passed"] is False and any("2.0%" in r for r in ev_dl["reasons"])

    # Derivative without derivative_base or summary is rejected
    deriv_no_base = dict(deriv_ok)
    deriv_no_base.pop("derivative_base")
    errs_nb = validate_meta(_base_meta(quant_quality={"variants": {"q2-encode": deriv_no_base}}), meta_path)
    assert any("derivative_base" in e for e in errs_nb), errs_nb

    # Vanilla variant CANNOT bypass <= 0.350 KLD or <= 2.0% non-think truncation or set derivative_base
    vanilla_high_kld = dict(deriv_ok, fine_tune_derivative=False)
    vanilla_high_kld.pop("derivative_base")
    vanilla_high_kld.pop("fidelity_grade")
    ev_vk = evaluate_v21_fidelity(vanilla_high_kld, category="llm")
    assert ev_vk["passed"] is False
    assert any("0.350" in r for r in ev_vk["reasons"])
    assert any("2.0%" in r for r in ev_vk["reasons"])

    vanilla_bad_db = _base_v21_llm_variant(derivative_base="should-not-be-allowed")
    errs_vdb = validate_meta(_base_meta(quant_quality={"variants": {"v1": vanilla_bad_db}}), meta_path)
    assert any("derivative_base" in e for e in errs_vdb), errs_vdb


def test_v21_audit_coverage_active_only_floors_and_superseded_failed_variants(tmp_path: Path) -> None:
    good_var = _base_v21_llm_variant(quantization="GGUF UD-IQ2_XS", fidelity_grade=3, passed=True)
    failed_var = _base_v21_llm_variant(
        precision_tier="3bit",
        quantization="MLX 3-bit",
        recovery_pct=43.0,
        min_dim_recovery_pct=5.71,
        kld_4domain=1.1308,
        truncation_rate_pct=30.44,
        passed=False,
    )
    failed_var.pop("fidelity_grade", None)
    failed_mod = {
        "quality_eval_version": "2.1",
        "kind": "splash_weights_auto",
        "logit_kld_delta": 0.3586,
        "capability_delta_pp": 2.75,
        "passed": False,
        "summary": "Failed Splash --weights auto on Qwen4 MoE.",
    }
    repo = _init_v21_certify_repo(
        tmp_path / "sup_cov",
        variants={"ud-iq2-xs": good_var, "mlx-3bit": failed_var},
        runtime_modifiers={"splash_weights_auto": failed_mod},
    )
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    _write_yaml(
        pdir / "m4-24g-ud-iq2-xs.yaml",
        _v2_llm_profile(
            "m4-24g-ud-iq2-xs",
            quantization="GGUF UD-IQ2_XS",
            precision_tier="2bit",
            recipe={"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XS"},
        ),
    )
    _write_yaml(
        pdir / "m2-max-32g-mlx-3bit.yaml",
        _v2_llm_profile(
            "m2-max-32g-mlx-3bit",
            status="superseded",
            superseded_by="m4-24g-ud-iq2-xs",
            quantization="MLX 3-bit",
            precision_tier="3bit",
            recipe={"launch_cmd": "omlx serve --model-dir /path/to/Qwen4-35B-A3B-3bit"},
        ),
    )
    cov_ok = audit_repo_quant_quality_coverage(repo, strict_v21=True)
    assert cov_ok["floor_errors"] == []
    assert cov_ok["gate2_missing"] == []
    assert cov_ok["v21_noncompliant"] == []

    # Active profile binding to failed modifier MUST still fail floor_errors!
    _write_yaml(
        pdir / "m4-24g-bad-auto.yaml",
        _v2_llm_profile(
            "m4-24g-bad-auto",
            quantization="GGUF UD-IQ2_XS",
            precision_tier="2bit",
            recipe={"launch_cmd": "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XS --weights auto"},
        ),
    )
    cov_bad = audit_repo_quant_quality_coverage(repo, strict_v21=True)
    assert any("splash_weights_auto" in e for e in cov_bad["floor_errors"]), cov_bad["floor_errors"]


def test_quality_methodology_docs_en_zh_and_cli_contract_parity() -> None:
    eqq = _load_script_module("eval_quant_quality", "scripts/eval_quant_quality.py")
    parser = eqq.build_arg_parser()

    en_doc = REPO_ROOT / "docs" / "QUALITY_METHODOLOGY.md"
    zh_doc = REPO_ROOT / "docs" / "QUALITY_METHODOLOGY.zh-CN.md"
    assert en_doc.is_file() and zh_doc.is_file()

    host_path_re = re.compile(r"/(?:Users|home)/(?!<(?:user|username)>)[A-Za-z0-9._-]+")
    lan_ip_re = re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")
    md_link_re = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")

    for doc_path, other_name in ((en_doc, "QUALITY_METHODOLOGY.zh-CN.md"), (zh_doc, "QUALITY_METHODOLOGY.md")):
        raw = doc_path.read_text(encoding="utf-8")
        lowered = raw.lower()

        assert other_name in raw, f"{doc_path.name} missing language cross-link to {other_name}"
        assert EXPECTED_MANIFEST_SHA256 in raw
        for rel, digest in EXPECTED_13_SHA256.items():
            assert digest in raw, f"{doc_path.name} missing SHA-256 for {rel}"
        assert "841" in raw
        assert "16,509" in raw
        for key_tok in ("splash_weights_auto", "bf16_to_fp16", "kld_fastpass", "none_absolute_only", "allow_fallbacks"):
            assert key_tok in raw

        for term in FORBIDDEN_INTERNAL_TERMS:
            assert term.lower() not in lowered, f"{doc_path.name} leaked forbidden term {term!r}"
        assert host_path_re.findall(raw) == [], f"{doc_path.name} leaked host path"
        assert lan_ip_re.findall(raw) == [], f"{doc_path.name} leaked private LAN IP"

        for target in md_link_re.findall(raw):
            tgt = target.strip().split()[0]
            if tgt.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_part = tgt.split("#", 1)[0]
            resolved = (doc_path.parent / rel_part).resolve()
            assert resolved.exists(), f"{doc_path.name} broken link: {target!r} -> {resolved}"

        # Every documented `scripts/eval_quant_quality.py` CLI invocation must parse cleanly against live argparse
        bash_blocks = re.findall(r"```bash\n(.*?)```", raw, flags=re.S)
        cli_cmds = 0
        for blk in bash_blocks:
            buf = ""
            for ln in blk.splitlines():
                s = ln.strip()
                if not buf and (not s or s.startswith("#")):
                    continue
                if s.endswith("\\"):
                    buf += s[:-1] + " "
                else:
                    buf += s
                    if buf.startswith("python3 scripts/eval_quant_quality.py "):
                        argv = shlex.split(buf)[2:]
                        ns = parser.parse_args(argv)
                        assert ns.cmd
                        cli_cmds += 1
                    buf = ""
        assert cli_cmds >= 8, f"Expected >= 8 eval_quant_quality.py CLI examples in {doc_path.name}, got {cli_cmds}"


def test_thinking_eval_regex_word_boundary_does_not_match_nothink() -> None:
    """`nothink=all` must NOT match `\\bthink=` and relax the 2.0% truncation ceiling to 6.0%."""
    from model2metal.schema import evaluate_v21_fidelity

    base_entry = {
        "quality_eval_version": "2.1",
        "precision_tier": "4bit",
        "quantization": "GGUF UD-Q4_K_XL",
        "eval_engine": "llama.cpp",
        "ref_kind": "local_q8",
        "recovery_pct": 98.5,
        "min_dim_recovery_pct": 96.0,
        "kld_4domain": 0.025,
        "top1_agreement_pct": 95.0,
        "ngram_loop_rate": 0.0,
        "truncation_rate_pct": 3.5,
        "eval_sampling": "temp=0.0, seed=42, nothink=all",
    }
    res_nothink = evaluate_v21_fidelity(base_entry, category="llm")
    assert res_nothink["passed"] is False
    assert any("truncation_rate_pct" in r and "2.0%" in r for r in res_nothink["reasons"]), res_nothink

    thinking_entry = {
        **base_entry,
        "eval_sampling": "temp=0.0, seed=42, think=code+reason(cap32k), nothink=tool+instruct",
        "non_thinking_truncation_rate_pct": 0.15,
    }
    res_think = evaluate_v21_fidelity(thinking_entry, category="llm")
    assert res_think["passed"] is True
    assert res_think["grade"] == 1


def test_gemma4_and_inkling_thinking_stripping_and_tool_call_parsing() -> None:
    # 1. Gemma 4 closed & unclosed `<|channel>thought...<channel|>` blocks
    ans_g4, unc_g4 = strip_thinking("<|channel>thought\nStep 1: 2+2=4\n<channel|>\\boxed{4}")
    assert ans_g4 == "\\boxed{4}" and unc_g4 is False

    ans_g4_u, unc_g4_u = strip_thinking("<|channel>thought\nStill reasoning forever...")
    assert ans_g4_u == "" and unc_g4_u is True

    ans_g4_stray, unc_g4_stray = strip_thinking("reasoning text<channel|>Final answer")
    assert ans_g4_stray == "Final answer" and unc_g4_stray is False

    # 2. Inkling-2-Mini `<|content_thinking|>...<|end_message|>` & wrapper tokens
    ans_ink, unc_ink = strip_thinking(
        "<|message_model|><|content_thinking|>Analyze request<|end_message|>"
        "<|message_model|><|content_text|>42<|end_message|><|content_model_end_sampling|>"
    )
    assert ans_ink == "42" and unc_ink is False

    ans_ink_u, unc_ink_u = strip_thinking("<|message_model|><|content_thinking|>Cut off mid-thought")
    assert ans_ink_u == "" and unc_ink_u is True

    # 3. Gemma 4 native `<|tool_call>call:name{...}<tool_call|>` parser (parallel + nested + commas inside strings)
    g4_raw = (
        '<|channel>thought\nNeed two calls<channel|>'
        '<|tool_call>call:weather_get{city:<|"|>San Francisco, CA<|"|>,days:3,meta:{unit:<|"|>metric<|"|>,flags:[true,false,null]}}<tool_call|>'
        '<|tool_call>call:time_now{tz:<|"|>America/Los_Angeles<|"|>}<tool_call|>'
    )
    g4_calls, g4_err = extract_tool_calls(g4_raw)
    assert g4_err is None
    assert g4_calls == [
        {
            "name": "weather_get",
            "arguments": {"city": "San Francisco, CA", "days": 3, "meta": {"unit": "metric", "flags": [True, False, None]}},
        },
        {"name": "time_now", "arguments": {"tz": "America/Los_Angeles"}},
    ]

    # 4. Inkling native `<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>` parser
    ink_raw = (
        '<|message_model|><|content_thinking|>Call calc<|end_message|>'
        '<|message_model|>calc_sum<|content_invoke_tool_json|>{"name":"calc_sum","args":{"a":10,"b":20}}<|end_message|>'
        '<|content_model_end_sampling|>'
    )
    ink_calls, ink_err = extract_tool_calls(ink_raw)
    assert ink_err is None
    assert ink_calls == [{"name": "calc_sum", "arguments": {"a": 10, "b": 20}}]

    # 5. Per-dimension `enable_thinking_dims` & `dim_extra_body` payload wiring
    p_code = build_chat_payload(
        {"id": "c1", "dimension": "code", "question_content": "solve"},
        model="gemma4",
        enable_thinking_dims=["code", "reason"],
        disable_thinking_dims=["tool", "instruct"],
    )
    assert p_code["chat_template_kwargs"] == {"enable_thinking": True}

    p_tool = build_chat_payload(
        {"id": "t1", "dimension": "tool", "question": "hi"},
        model="gemma4",
        enable_thinking_dims=["code", "reason"],
        disable_thinking_dims=["tool", "instruct"],
    )
    assert p_tool["chat_template_kwargs"] == {"enable_thinking": False}

    p_ink = build_chat_payload(
        {"id": "r1", "dimension": "reason", "problem": "1+1"},
        model="inkling",
        dim_extra_body={"reason": {"chat_template_kwargs": {"reasoning_effort": "high"}}},
    )
    assert p_ink["chat_template_kwargs"] == {"reasoning_effort": "high"}

    # 6. Non-overlapping n-gram loop check: ASCII float bit diagram must not false-positive
    from scripts.quality_eval.apply_and_audit import detect_ngram_loop as audit_detect_loop
    from scripts.quality_eval.runner_api import detect_ngram_loop as runner_detect_loop

    bit_diagram = (
        "IEEE 754 Float16 Layout:\n"
        "Bit: 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0\n"
        "     S  E  E  E  E  E  M M M M M M M M M M\n"
        "BFloat16 Layout:\n"
        "Bit: 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0\n"
        "     S  E  E  E  E  E  E E E M M M M M M M\n"
    )
    assert audit_detect_loop(bit_diagram) is False
    assert runner_detect_loop(bit_diagram) is False
    real_loop = "the server failed to allocate memory cleanly " * 10
    assert audit_detect_loop(real_loop) is True
    assert runner_detect_loop(real_loop) is True

    # 7. Mandatory always-thinking FSM (`think=all`) gate: requires `ngram_loop_rate <= 2.0%` & `trunc <= 6.0%`
    at_ok = _base_v21_llm_variant(
        eval_sampling="temp=0.0, seed=42, think=all(code=minimal/16k,reason+tool+instruct=low/16k-8k)",
        truncation_rate_pct=4.5,
        ngram_loop_rate=0.0,
    )
    res_at_ok = evaluate_v21_fidelity(at_ok)
    assert res_at_ok["passed"] is True and res_at_ok["grade"] == 3

    at_fail_trunc = dict(at_ok, truncation_rate_pct=6.1)
    assert evaluate_v21_fidelity(at_fail_trunc)["passed"] is False

    at_fail_noloop = {k: v for k, v in at_ok.items() if k != "ngram_loop_rate"}
    assert evaluate_v21_fidelity(at_fail_noloop)["passed"] is False


def test_kld_opt_in_chat_prefix_and_nseq1_batch_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify opt-in `--chat-prefix` & `-b <ctx_size>` (`n_seq=1`) across MLX windowing, GGUF merging, and CLI."""
    import scripts.quality_eval.kld_engine as ke

    # 1. MLX prefixed sliding window excludes prefix tokens from scored positions
    prefix_ids = [2, 105, 2364, 106, 105, 4368]
    body_ids = list(range(1000, 1025))
    wins = ke._iter_prefixed_sliding_windows(body_ids, prefix_ids, window_size=16, stride=16)
    assert len(wins) >= 2
    scored_targets: list[int] = []
    for win_ids, score_start in wins:
        assert win_ids[: len(prefix_ids)] == prefix_ids
        assert score_start >= len(prefix_ids)
        targets = win_ids[1:]
        scored_targets.extend(targets[score_start:])
    assert scored_targets and all(t >= 1000 for t in scored_targets), "Prefix tokens must never be scored"

    # Empty prefix preserves identical `_iter_sliding_windows` output
    assert ke._iter_prefixed_sliding_windows(body_ids, [], window_size=16, stride=16) == ke._iter_sliding_windows(
        body_ids, window_size=16, stride=16
    )

    # 2. GGUF chat-prefixed per-window `--chunks 1`, `-b <ctx>`, leading `<bos>` strip, and `b"_logits_"` merge
    rng = random.Random(2028)
    n_ctx, vocab = 16, 64
    n_scored = n_ctx - (n_ctx // 2) - 1  # 7 per window
    ref_rows = [[rng.gauss(0.0, 2.0) for _ in range(vocab)] for _ in range(n_scored)]
    cand_rows = [[v + rng.gauss(0.0, 0.15) for v in r] for r in ref_rows]
    targets = [max(range(vocab), key=lambda j: r[j]) for r in ref_rows]
    chunk_tok = [[2] + [10] * (n_ctx - 1 - n_scored) + targets]

    seen_cmds: list[list[str]] = []
    seen_texts: list[str] = []

    class _DummyProc:
        returncode = 0
        stdout = "Final estimate: PPL = 3.50 +/- 0.1\n"
        stderr = ""

    def _fake_run(cmd: list[str], **kwargs: Any) -> _DummyProc:
        seen_cmds.append(list(cmd))
        corpus_p = Path(cmd[cmd.index("-f") + 1])
        seen_texts.append(corpus_p.read_text(encoding="utf-8"))
        out_p = Path(cmd[cmd.index("--save-all-logits") + 1])
        rows = ref_rows if out_p.name.startswith("q8_0_") else cand_rows
        write_llama_logits_file(out_p, rows, targets=targets, fmt="llama_b_logits", chunk_tokens=chunk_tok)
        return _DummyProc()

    monkeypatch.setattr(ke.subprocess, "run", _fake_run)
    texts = {d: ("\n".join(f"Line {i} of {d} technical corpus." for i in range(40))) for d in ("en", "zh", "code", "tool")}
    prefix = "<bos><|turn>user\nContinue.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    wdir = tmp_path / "g4_chat_kld"

    r_ref = eval_gguf_4domain_kld(
        tmp_path,
        tmp_path / "q8.gguf",
        wdir,
        domain_texts=texts,
        ctx_size=n_ctx,
        chunks=-1,
        batch_size=n_ctx,
        chat_prefix=prefix,
        chat_prefix_windows=2,
        save_logits_prefix="q8_0",
    )
    assert len(seen_cmds) == 8  # 4 domains x 2 windows
    assert all(c[c.index("-b") + 1] == str(n_ctx) for c in seen_cmds)
    assert all(c[c.index("--chunks") + 1] == "1" for c in seen_cmds)
    assert all(t.startswith("<|turn>user\n") and not t.startswith("<bos>") for t in seen_texts)
    assert r_ref["chat_prefix_applied"] is True and r_ref["batch_size"] == n_ctx
    merged_meta = ke._read_llama_b_logits_header(wdir / "q8_0_en.logits")
    assert merged_meta["n_chunks"] == 2 and merged_meta["n_positions"] == 2 * n_scored

    seen_cmds.clear()
    r_cand = eval_gguf_4domain_kld(
        tmp_path,
        tmp_path / "q4.gguf",
        wdir,
        domain_texts=texts,
        ctx_size=n_ctx,
        chunks=-1,
        batch_size=n_ctx,
        chat_prefix=prefix,
        chat_prefix_windows=2,
        save_logits_prefix="q4",
        ref_logits_prefix="q8_0",
    )
    assert r_cand["kld_4domain"] > 0.0
    assert r_cand["total_positions"] == 4 * 2 * n_scored
    assert 0.0 < float(r_cand["top1_agreement_pct"]) <= 100.0

    # 3. CLI flag parsing on `eval-kld` and `eval-cross-kld`
    eqq_cli = _load_script_module("eval_quant_quality", "scripts/eval_quant_quality.py")
    cli_parser = eqq_cli.build_arg_parser()
    ns_kld = cli_parser.parse_args(
        [
            "eval-kld",
            "--backend",
            "gguf",
            "--model",
            "/tmp/m.gguf",
            "--llama-bin-dir",
            "/tmp/bin",
            "--ctx-size",
            "1024",
            "--batch-size",
            "1024",
            "--chat-prefix",
            prefix,
            "--chat-prefix-windows",
            "4",
        ]
    )
    assert ns_kld.batch_size == 1024 and ns_kld.chat_prefix == prefix and ns_kld.chat_prefix_windows == 4
    ns_xkld = cli_parser.parse_args(
        [
            "eval-cross-kld",
            "--mlx-ref-model",
            "/tmp/bf16",
            "--gguf-logits-dir",
            "/tmp/g",
            "--kld-chat-prefix",
            prefix,
        ]
    )
    assert ns_xkld.chat_prefix == prefix





