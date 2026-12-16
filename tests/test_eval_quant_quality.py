"""Unit and integration tests for `scripts/eval_quant_quality.py` (`D-20261216-03` §4 P1-2).

Pure stdlib + `pyyaml` + `pytest` so minimal CI environments pass with zero heavy ML packages.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import resolve_profile_quant_quality  # noqa: E402
from model2metal.schema import validate_meta  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "eval_quant_quality", str(REPO_ROOT / "scripts" / "eval_quant_quality.py")
)
assert _SPEC is not None and _SPEC.loader is not None
eqq = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_quant_quality"] = eqq
_SPEC.loader.exec_module(eqq)


def test_sanitization_and_public_payload_guard() -> None:
    dirty = {
        "model_path": "/Users/alice/.omlx/models/Qwen4-35B-A3B-oQ8h",
        "tmp_cache": "/private/Users/bob/gguf_models/test.gguf",
        "linux_home": "/home/runner/work/weights.safetensors",
        "host": "mac-studio.local-446a5d",
        "lan": "http://192.168.1.42:18089/v1",
    }
    clean = eqq.sanitize_telemetry_obj(dirty)
    assert clean["model_path"] == "<M2M_WORK>/.omlx/models/Qwen4-35B-A3B-oQ8h"
    assert clean["tmp_cache"] == "<M2M_WORK>/gguf_models/test.gguf"
    assert clean["linux_home"] == "<M2M_WORK>/work/weights.safetensors"
    assert clean["host"] == "<M2M_HOST>"
    assert clean["lan"] == "http://<M2M_LAN_IP>:18089/v1"
    eqq.assert_clean_public_payload(clean)

    with pytest.raises(ValueError, match="unsanitized host path"):
        eqq.assert_clean_public_payload({"leak": "/Users/alice/secret"})


def test_ppl_and_kld_exact_and_compact_reference() -> None:
    rng = random.Random(42)
    t_len, vocab = 20, 256
    ref_logits = [[rng.gauss(0.0, 2.2) for _ in range(vocab)] for _ in range(t_len)]
    targets = [ max(range(vocab), key=lambda j: row[j]) for row in ref_logits ]

    same = eqq.compute_ppl_and_kld_from_logits(ref_logits, targets, ref_logits=ref_logits)
    assert same["ppl"] is not None and same["ppl"] >= 1.0
    assert same["kld"] == pytest.approx(0.0, abs=1e-6)

    mild_noise = [[v + rng.gauss(0.0, 0.15) for v in row] for row in ref_logits]
    heavy_noise = [[v + rng.gauss(0.0, 0.85) for v in row] for row in ref_logits]
    res_mild = eqq.compute_ppl_and_kld_from_logits(mild_noise, targets, ref_logits=ref_logits)
    res_heavy = eqq.compute_ppl_and_kld_from_logits(heavy_noise, targets, ref_logits=ref_logits)
    assert 0.0 < float(res_mild["kld"]) < float(res_heavy["kld"])

    compact = eqq.extract_compact_ref_dist(ref_logits, top_k=64)
    kld_compact = eqq.compute_kld_against_compact_ref(mild_noise, compact)
    assert kld_compact == pytest.approx(float(res_mild["kld"]), abs=3e-3)


def test_parse_llama_perplexity_output() -> None:
    sample = (
        "[1]4.8123,[2]5.1044,[3]5.0219\n"
        "Final estimate: PPL = 5.0219 +/- 0.1421\n"
        "Final estimate: KLD = 0.031428 +/- 0.00210\n"
    )
    parsed = eqq.parse_llama_perplexity_output(sample)
    assert parsed["ppl"] == pytest.approx(5.0219)
    assert parsed["kld"] == pytest.approx(0.031428)

    table_sample = (
        "Mean PPL(Q)                   :   6.142500\n"
        "Mean PPL(base)                :   5.981200\n"
        "Mean    KLD:   0.041825\n"
        "Maximum KLD:   0.812300\n"
    )
    parsed_tbl = eqq.parse_llama_perplexity_output(table_sample)
    assert parsed_tbl["ppl"] == pytest.approx(6.1425)
    assert parsed_tbl["kld"] == pytest.approx(0.041825)


def test_ngram_loop_detector() -> None:
    assert eqq.detect_ngram_loop(eqq.FROZEN_WIKI_CORPUS) is False
    assert eqq.detect_ngram_loop(eqq.FROZEN_CODE_CORPUS) is False

    looped = (
        "The quantized model begins normally and then degrades into a loop. "
        + "Therefore the gradient vanishes in layer twelve. " * 9
    )
    assert eqq.detect_ngram_loop(looped) is True
    rate = eqq.compute_corpus_loop_rate(
        [eqq.FROZEN_WIKI_CORPUS, eqq.FROZEN_CODE_CORPUS, looped, "Short normal reply."]
    )
    assert rate == pytest.approx(25.0)


def test_humaneval_and_gsm8k_evaluators() -> None:
    probe_he = eqq.FROZEN_HUMANEVAL_PROBES[0]  # has_close_elements
    good_solution = (
        "<think>Sort numbers first and check adjacent differences.</think>\n"
        "```python\n"
        "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n"
        "    s = sorted(numbers)\n"
        "    return any(abs(s[i + 1] - s[i]) < threshold for i in range(len(s) - 1))\n"
        "```\n"
    )
    bad_solution = "```python\ndef has_close_elements(numbers, threshold):\n    return False\n```"
    assert eqq.evaluate_humaneval_completion(probe_he, good_solution) is True
    assert eqq.evaluate_humaneval_completion(probe_he, bad_solution) is False

    probe_gsm = eqq.FROZEN_GSM8K_PROBES[0]  # ans = 72
    assert eqq.evaluate_gsm8k_completion(probe_gsm, "<think>48 + 24 = 72</think>\nTotal clips: #### 72") is True
    assert eqq.evaluate_gsm8k_completion(probe_gsm, "The final answer is \\boxed{72}.") is True
    assert eqq.evaluate_gsm8k_completion(probe_gsm, "#### 70") is False
    assert eqq.compute_retention_pct(90.0, 95.0) == pytest.approx(94.7)


def test_three_needle_builder_and_evaluator() -> None:
    prompt_16k, needles = eqq.build_three_needle_prompt(16384)
    assert len(needles) == 3
    for n in needles:
        assert n in prompt_16k
    full = eqq.evaluate_three_needle_response(needles, f"Codes: {needles[0]}, {needles[1]}, {needles[2]}")
    assert full["hits"] == 3 and full["pct"] == 100.0
    partial = eqq.evaluate_three_needle_response(needles, f"Found {needles[0]} and {needles[2]} only.")
    assert partial["hits"] == 2 and partial["pct"] == pytest.approx(66.7)


def test_ssim_and_lpips_image_and_video() -> None:
    rng = random.Random(7)
    h, w = 28, 28
    base_img = [[[rng.uniform(30.0, 225.0) for _ in range(3)] for _ in range(w)] for _ in range(h)]
    assert eqq.compute_ssim(base_img, base_img) == pytest.approx(1.0, abs=1e-4)
    assert eqq.compute_lpips(base_img, base_img, allow_fallback=True) == pytest.approx(0.0, abs=1e-4)

    q8_like = [
        [[max(0.0, min(255.0, px[c] + rng.gauss(0.0, 2.0))) for c in range(3)] for px in row]
        for row in base_img
    ]
    q4_like = [
        [[max(0.0, min(255.0, px[c] + rng.gauss(0.0, 15.0))) for c in range(3)] for px in row]
        for row in base_img
    ]
    assert eqq.compute_ssim(base_img, q8_like) > eqq.compute_ssim(base_img, q4_like) > 0.80
    assert eqq.compute_lpips(base_img, q8_like, allow_fallback=True) < eqq.compute_lpips(
        base_img, q4_like, allow_fallback=True
    )

    vid_ref = [base_img, base_img]
    vid_cand = [q8_like, q8_like]
    assert 0.95 < eqq.compute_ssim(vid_ref, vid_cand) <= 1.0


def test_non_destructive_meta_update_and_resolution(tmp_path: Path) -> None:
    mdir = tmp_path / "models" / "llm" / "demo-moe"
    mdir.mkdir(parents=True)
    meta_file = mdir / "meta.yaml"
    orig_meta = {
        "slug": "demo-moe",
        "name": "Demo MoE 35B",
        "category": "llm",
        "family": "Demo",
        "params": "35B MoE",
        "source_repo": "mlx-community/Demo-MoE-4bit",
        "alt_repos": ["unsloth/Demo-MoE-GGUF"],
        "license": "Apache-2.0",
        "min_ram_gb": 16,
        "summary": "Demo model summary preserved bit-for-bit.",
        "aa_score": 25,
    }
    meta_file.write_text(yaml.safe_dump(orig_meta, sort_keys=False), encoding="utf-8")

    qq_blk = eqq.build_quant_quality_block(
        {
            "slug": "demo-moe",
            "variants": {
                "ud-iq2-xxs": {
                    "precision_tier": "2bit",
                    "hf_repo": "unsloth/Demo-MoE-GGUF",
                    "quantization": "UD-IQ2_XXS",
                    "ppl_wiki": 6.42,
                    "ppl_code": 4.18,
                    "kld_wiki": 0.142,
                    "kld_code": 0.118,
                    "humaneval_retention_pct": 93.8,
                    "gsm8k_retention_pct": 94.7,
                    "ngram_loop_rate": 0.0,
                    "passed": True,
                    "summary": "Measured on M5 Ultra 256GB (/Users/alice/cache stripped) vs 4-bit reference.",
                }
            },
            "runtime_modifiers": {
                "nvfp4_kv": {
                    "kind": "kv_quant",
                    "match": ["nvfp4", "--kv-format nvfp4"],
                    "logit_kld_delta": 0.024,
                    "needle_16k_pct": 100.0,
                    "needle_32k_pct": 100.0,
                    "passed": True,
                    "summary": "4-bit NVFP4 KV cache 3-Needle retrieval @ 16K/32K.",
                }
            },
        }
    )
    errs = eqq.update_meta_yaml_quant_quality(meta_file, qq_blk)
    assert errs == []

    loaded = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
    for k, v in orig_meta.items():
        assert loaded[k] == v
    assert validate_meta(loaded, meta_file) == []
    assert "<M2M_WORK>" in loaded["quant_quality"]["variants"]["ud-iq2-xxs"]["summary"]

    sample_prof = {
        "profile_id": "m4-16g-splash-ud-iq2-xxs-nvfp4",
        "engine": "Splash v1.7.8",
        "quantization": "GGUF UD-IQ2_XXS + DFlash2 (--kv-format nvfp4)",
        "recipe": {"launch_cmd": "splash serve --model unsloth/Demo-MoE-GGUF:UD-IQ2_XXS --kv-format nvfp4"},
    }
    resolved = resolve_profile_quant_quality(loaded, sample_prof)
    assert resolved is not None
    assert resolved["variant_id"] == "ud-iq2-xxs"
    assert len(resolved.get("runtime_modifiers") or []) == 1
    assert resolved["runtime_modifiers"][0]["id"] == "nvfp4_kv"


def test_thought_tag_stripping_and_markdown_table_loop_guard() -> None:
    probe = eqq.FROZEN_HUMANEVAL_PROBES[0]
    inkling_out = (
        "<|thought|>\nWe should sort the list and check adjacent differences.\n<|answer|>\n"
        "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n"
        "    s = sorted(numbers)\n"
        "    return any(abs(s[i+1] - s[i]) < threshold for i in range(len(s) - 1))\n"
    )
    assert eqq.evaluate_humaneval_completion(probe, inkling_out) is True

    md_table = (
        "| Feature | MLA | GQA | MQA | MHA |\n"
        "|--------------------|--------------------|--------------------|--------------------|--------------------|\n"
        "| KV Cache Footprint | Compressed Latent  | Grouped Heads      | Single KV Head     | Full Per-Head KV   |\n"
    )
    assert eqq.detect_ngram_loop(md_table) is False


def test_live_repository_quant_quality_coverage_when_populated() -> None:
    from model2metal.registry import infer_precision_tier, load_registry

    repo = REPO_ROOT
    cov = eqq.audit_repo_quant_quality_coverage(repo)
    assert cov["total_models"] == 18
    assert cov["floor_errors"] == []
    assert cov["tier_mismatches"] == []
    assert cov["cross_engine_modifier_collisions"] == []
    if cov["models_with_quant_quality"] == 18:
        assert cov["gate2_missing"] == []
        assert cov["gate2_satisfied_profiles"] == cov["gate2_required_profiles"]
        assert cov["resolved_profiles"] >= 200

        by_slug = {r.slug: r for r in load_registry(repo, include_superseded=True)}
        # 1. minimax-h3-image: 4-bit i4x (+ i8x TE) must NOT resolve to 8-bit draw-things-i8x
        for p in by_slug["minimax-h3-image"].profiles:
            res = resolve_profile_quant_quality(by_slug["minimax-h3-image"].meta, p)
            if infer_precision_tier(p) == "4bit":
                assert res is None or res.get("variant_id") is None
            elif infer_precision_tier(p) == "8bit":
                assert res is not None and res.get("variant_id") == "draw-things-i8x"

        # 2. minimax-h3: 4-bit i4x FastH3 must NOT resolve to lossless bf16-pih3
        for p in by_slug["minimax-h3"].profiles:
            res = resolve_profile_quant_quality(by_slug["minimax-h3"].meta, p)
            if infer_precision_tier(p) == "4bit":
                assert res is None or res.get("variant_id") is None
            elif infer_precision_tier(p) == "lossless":
                assert res is not None and res.get("variant_id") == "bf16-pih3"

        # 3. z-image-turbo: 8-bit "MLX 8-bit / BF16" must NOT resolve to lossless bf16 ssim=1.0
        for p in by_slug["z-image-turbo"].profiles:
            res = resolve_profile_quant_quality(by_slug["z-image-turbo"].meta, p)
            if res is not None and res.get("variant") is not None:
                assert res["variant"]["precision_tier"] == infer_precision_tier(p)

        # 4. gemma-4-26b-a4b: oMLX TQ4/TQ8 must not match llama.cpp q4_0_kv/q8_0_kv
        for p in by_slug["gemma-4-26b-a4b"].profiles:
            res = resolve_profile_quant_quality(by_slug["gemma-4-26b-a4b"].meta, p)
            if res is not None:
                mids = {m["id"] for m in (res.get("runtime_modifiers") or [])}
                if "omlx" in str(p.get("engine", "")).lower():
                    assert not (mids & {"q4_0_kv", "q8_0_kv"})
                if "llama.cpp" in str(p.get("engine", "")).lower():
                    assert not (mids & {"tq4_kv", "tq8_kv"})
