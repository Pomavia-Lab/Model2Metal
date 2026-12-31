"""Unit tests for Phase I Batch 1 v2 registry & consumer convergence (`registry`, `cli`, `mcp_server`, `verify`)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from model2metal import cli, engines, mcp_server, recipe_api, registry, verify
from model2metal.hardware import HostHardware


def _make_v2_llm_profile(
    profile_id: str,
    *,
    tg_avg: float = 66.1,
    tg_peak: float = 74.2,
    pp_4k: float = 694.0,
    pp_32k: float = 680.6,
    quantization: str = "oQ4h-mtp",
    precision_tier: str = "4bit",
    role_tag: str = "daily-best",
    tier_recommended: bool = True,
    requires_sudo: bool = False,
    status: str = "active",
    superseded_by: str | None = None,
    bottleneck_audit: Any = "Compared oMLX 0.8.6rc2, Splash 1.8.0, and llama.cpp b13171 on same M4 Pro 24GB; ALU LUT unpack bound.",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stock_tg = round(tg_avg / 1.75, 2)
    ctrl_tg = round(tg_avg / 1.49, 2)
    doc: dict[str, Any] = {
        "profile_id": profile_id,
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": status,
        "superseded_by": superseded_by,
        "chip": "Apple M4 Pro (16-core GPU)",
        "gpu_cores": 16,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "macos": "27.2.1",
        "min_macos": "15.0",
        "min_chip": "m1",
        "requires_sudo": requires_sudo,
        "engine": "oMLX 0.8.6rc2",
        "quantization": quantization,
        "precision_tier": precision_tier,
        "max_zero_swap_ctx": 32768,
        "disk_gb": 21.0,
        "mode": "pure-ram",
        "recommended": False,
        "tier_recommended": tier_recommended,
        "role_tag": role_tag,
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-16",
        "bottleneck_audit": bottleneck_audit,
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 1.2,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
        },
        "metrics": {
            "tg_avg_tok_s": tg_avg,
            "tg_median_tok_s": round(tg_avg - 0.5, 1),
            "tg_peak_tok_s": tg_peak,
            "tg_peak_task": "code_py",
            "tg_by_task": {
                "code_py": tg_peak,
                "code_rust": round(tg_avg + 2.0, 1),
                "math_reason": round(tg_avg + 1.0, 1),
                "structured_json": tg_avg,
                "prose_en": round(max(10.0, tg_avg - 8.0), 1),
            },
            "pp_4k_tok_s": pp_4k,
            "pp_16k_tok_s": round(pp_4k * 0.98, 1),
            "pp_32k_tok_s": pp_32k,
            "tg_4k_tok_s": round(tg_avg * 0.95, 1),
            "tg_16k_tok_s": round(tg_avg * 0.90, 1),
            "tg_32k_tok_s": round(tg_avg * 0.85, 1),
            "ttft_4k_s": 5.9,
            "tg_batch4_tok_s": round(tg_avg * 1.3, 1),
            "peak_wired_gb": 17.8,
            "speedup_vs_stock": round(tg_avg / stock_tg, 2),
            "speedup_vs_controlled": round(tg_avg / ctrl_tg, 2),
        },
        "baselines": {
            "stock": {
                "tg_avg_tok_s": stock_tg,
                "pp_4k_tok_s": 420.0,
                "peak_wired_gb": 18.4,
                "source": "llama.cpp b13171 stock UD-Q4_K_XL on same M4 Pro 24GB",
            },
            "controlled": {
                "tg_avg_tok_s": ctrl_tg,
                "pp_4k_tok_s": 480.0,
                "peak_wired_gb": 18.9,
                "source": "oMLX 0.8.6rc2 same weights without speculative decoding",
            },
        },
        "quality_check": {
            "passed": True,
            "summary": "5-task deterministic & zero-loop checks passed with swapouts_delta=0.",
        },
        "recipe": {
            "launch_cmd": "omlx serve --model mlx-community/Demo-35B-oQ4h --port 8000",
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _write_mini_repo(root: Path, *, meta_extra: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname = "model2metal"\nversion = "0.3.0"\n', encoding="utf-8")
    mdir = root / "models" / "llm" / "demo-35b"
    (mdir / "profiles").mkdir(parents=True, exist_ok=True)
    (mdir / "README.md").write_text("# Demo 35B\n", encoding="utf-8")
    meta = {
        "slug": "demo-35b",
        "name": "Demo-35B-A3B",
        "category": "llm",
        "family": "Demo",
        "params": "35B MoE (3B active)",
        "source_repo": "mlx-community/Demo-35B-oQ4h",
        "license": "Apache-2.0",
        "min_ram_gb": 24,
        "summary": "Synthetic test model for v2 registry & consumer tests.",
        "aa_score": 26,
    }
    if meta_extra:
        meta.update(meta_extra)
    (mdir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return mdir


def test_superseded_filtering_and_dangling_cycle_detection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    mdir = _write_mini_repo(repo)
    pdir = mdir / "profiles"

    active_prof = _make_v2_llm_profile("m4-pro-24g-v2-champ", tg_avg=68.4, tg_peak=76.0)
    sup_prof = _make_v2_llm_profile(
        "m4-pro-24g-v1-old",
        tg_avg=54.0,
        tg_peak=88.0,
        tier_recommended=False,
        role_tag="compat",
        status="superseded",
        superseded_by="m4-pro-24g-v2-champ",
    )
    (pdir / "m4-pro-24g-v2-champ.yaml").write_text(yaml.safe_dump(active_prof, sort_keys=False), encoding="utf-8")
    (pdir / "m4-pro-24g-v1-old.yaml").write_text(yaml.safe_dump(sup_prof, sort_keys=False), encoding="utf-8")

    # Default load_registry excludes superseded profiles
    active_recs = registry.load_registry(repo)
    assert len(active_recs) == 1
    assert [p["profile_id"] for p in active_recs[0].profiles] == ["m4-pro-24g-v2-champ"]

    # Explicit include_superseded=True loads both, while recommended_profiles still excludes superseded
    all_recs = registry.load_registry(repo, include_superseded=True)
    assert {p["profile_id"] for p in all_recs[0].profiles} == {"m4-pro-24g-v2-champ", "m4-pro-24g-v1-old"}
    rec_profs = all_recs[0].recommended_profiles(ram_gb=24, chip_family="m4-pro")
    assert [p["profile_id"] for p in rec_profs] == ["m4-pro-24g-v2-champ"]

    # validate_repository validates BOTH active & superseded profiles with 0 errors
    v_recs, errs = registry.validate_repository(repo)
    assert errs == [], f"Unexpected errors: {errs}"
    assert len(v_recs[0].profiles) == 2

    # Dangling superseded_by target must be caught by validate_repository
    dangling = dict(sup_prof, superseded_by="m4-pro-24g-nonexistent")
    (pdir / "m4-pro-24g-v1-old.yaml").write_text(yaml.safe_dump(dangling, sort_keys=False), encoding="utf-8")
    _, errs_dangling = registry.validate_repository(repo)
    assert any("superseded_by" in e and "m4-pro-24g-nonexistent" in e for e in errs_dangling), errs_dangling

    # Self-cycle superseded_by must be caught
    self_cycle = dict(sup_prof, superseded_by="m4-pro-24g-v1-old")
    (pdir / "m4-pro-24g-v1-old.yaml").write_text(yaml.safe_dump(self_cycle, sort_keys=False), encoding="utf-8")
    _, errs_self = registry.validate_repository(repo)
    assert any("cannot reference itself" in e or "cycle" in e for e in errs_self), errs_self

    # 2-hop cycle (old-a -> old-b -> old-a) must be caught
    sup_a = _make_v2_llm_profile(
        "m4-pro-24g-old-a",
        tg_avg=50.0,
        tg_peak=55.0,
        tier_recommended=False,
        role_tag="compat",
        status="superseded",
        superseded_by="m4-pro-24g-old-b",
    )
    sup_b = _make_v2_llm_profile(
        "m4-pro-24g-old-b",
        tg_avg=52.0,
        tg_peak=58.0,
        tier_recommended=False,
        role_tag="compat",
        status="superseded",
        superseded_by="m4-pro-24g-old-a",
    )
    (pdir / "m4-pro-24g-v1-old.yaml").unlink()
    (pdir / "m4-pro-24g-old-a.yaml").write_text(yaml.safe_dump(sup_a, sort_keys=False), encoding="utf-8")
    (pdir / "m4-pro-24g-old-b.yaml").write_text(yaml.safe_dump(sup_b, sort_keys=False), encoding="utf-8")
    _, errs_cycle = registry.validate_repository(repo)
    assert any("cycle" in e for e in errs_cycle), errs_cycle


def test_automatic_quant_quality_linking_from_meta(tmp_path: Path) -> None:
    repo = tmp_path / "qq_repo"
    quant_quality = {
        "variants": {
            "oq4h-mlx": {
                "hf_repo": "mlx-community/Demo-35B-oQ4h",
                "quantization": "oQ4h-mtp",
                "precision_tier": "4bit",
                "kld": 0.019,
                "ppl_wikitext2": 5.42,
                "humaneval_pass_pct": 99.2,
            },
            "gguf-iq3-xxs": {
                "hf_repo": "unsloth/Demo-35B-GGUF",
                "quantization": "UD-IQ3_XXS",
                "precision_tier": "3bit",
                "kld": 0.041,
                "ppl_wikitext2": 5.68,
                "humaneval_pass_pct": 97.6,
            },
            "gguf-q4-k-m": {
                "hf_repo": "unsloth/Demo-35B-GGUF",
                "quantization": "UD-Q4_K_M",
                "precision_tier": "4bit",
                "kld": 0.021,
                "ppl_wikitext2": 5.45,
                "humaneval_pass_pct": 98.8,
            },
            "custom-override-q4": {
                "hf_repo": "custom/Demo-35B-Override",
                "quantization": "Custom-Q4",
                "precision_tier": "4bit",
                "kld": 0.012,
                "humaneval_pass_pct": 99.5,
            },
        },
        "runtime_modifiers": {
            "nvfp4-kv": {
                "match": "nvfp4",
                "needle_16k_pct": 100.0,
                "needle_32k_pct": 96.7,
                "kld_delta": 0.004,
            },
        },
    }
    mdir = _write_mini_repo(repo, meta_extra={"quant_quality": quant_quality})
    pdir = mdir / "profiles"

    # 1. Splash GGUF profile auto-resolved via launch_cmd `--model unsloth/Demo-35B-GGUF:UD-IQ3_XXS` + `--kv-format nvfp4`
    p_splash = _make_v2_llm_profile(
        "m4-pro-24g-splash-iq3",
        quantization="GGUF UD-IQ3_XXS + DFlash2 (--kv-format nvfp4)",
        precision_tier="3bit",
        tier_recommended=False,
        role_tag="speed-max",
        extra={
            "engine": "Splash v1.8.0",
            "min_macos": "26.4",
            "min_chip": "m3",
            "recipe": {
                "launch_cmd": "splash serve --model unsloth/Demo-35B-GGUF:UD-IQ3_XXS --kv-format nvfp4 --port 8000",
            },
        },
    )
    # 2. Explicit hf_repo + quantization disambiguating same GGUF repo
    p_gguf_q4 = _make_v2_llm_profile(
        "m4-pro-24g-llamacpp-q4km",
        quantization="GGUF UD-Q4_K_M",
        precision_tier="4bit",
        extra={
            "engine": "llama.cpp b13171",
            "hf_repo": "unsloth/Demo-35B-GGUF",
            "recipe": {"launch_cmd": "llama-server -m Demo-UD-Q4_K_M.gguf --port 18080"},
        },
    )
    # 3. Explicit quant_quality_ref override
    p_override = _make_v2_llm_profile(
        "m4-pro-24g-override",
        quantization="oQ4h-mtp",
        precision_tier="4bit",
        tier_recommended=False,
        role_tag="high-precision",
        extra={"quant_quality_ref": "custom-override-q4"},
    )
    for prof in (p_splash, p_gguf_q4, p_override):
        (pdir / f"{prof['profile_id']}.yaml").write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")

    recs = registry.load_registry(repo)
    by_id = {p["profile_id"]: p for p in recs[0].profiles}

    qq_splash = by_id["m4-pro-24g-splash-iq3"]["_quant_quality"]
    assert by_id["m4-pro-24g-splash-iq3"]["quant_quality"] == qq_splash
    assert qq_splash["variant_id"] == "gguf-iq3-xxs"
    assert qq_splash["match_source"] == "hf_repo+quantization"
    assert qq_splash["kld"] == 0.041
    assert [m["id"] for m in qq_splash["runtime_modifiers"]] == ["nvfp4-kv"]

    qq_q4 = by_id["m4-pro-24g-llamacpp-q4km"]["_quant_quality"]
    assert qq_q4["variant_id"] == "gguf-q4-k-m"
    assert qq_q4["kld"] == 0.021
    assert "runtime_modifiers" not in qq_q4

    qq_ov = by_id["m4-pro-24g-override"]["_quant_quality"]
    assert qq_ov["variant_id"] == "custom-override-q4"
    assert qq_ov["match_source"] == "quant_quality_ref"
    assert qq_ov["kld"] == 0.012

    _, errs = registry.validate_repository(repo)
    assert errs == [], errs

    # Dangling quant_quality_ref must fail validate_repository
    bad_ref = dict(p_override, quant_quality_ref="missing-variant-id")
    (pdir / "m4-pro-24g-override.yaml").write_text(yaml.safe_dump(bad_ref, sort_keys=False), encoding="utf-8")
    _, errs_bad = registry.validate_repository(repo)
    assert any("quant_quality_ref" in e and "missing-variant-id" in e for e in errs_bad), errs_bad


def test_v2_tg_avg_priority_across_registry_cli_mcp_and_verify(tmp_path: Path, monkeypatch, capsys) -> None:
    repo = tmp_path / "v2_repo"
    mdir = _write_mini_repo(repo)
    pdir = mdir / "profiles"

    # Profile A has HIGHER tg_peak_tok_s (96.0) & HIGHER pp_32k_tok_s (920.0), but LOWER tg_avg_tok_s (56.0)
    p_bursty = _make_v2_llm_profile(
        "m4-pro-24g-bursty-peak",
        tg_avg=56.0,
        tg_peak=96.0,
        pp_4k=640.0,
        pp_32k=920.0,
        quantization="UD-Q3_K_XL",
        precision_tier="3bit",
        tier_recommended=False,
        role_tag="speed-max",
    )
    # Profile B has HIGHER tg_avg_tok_s (66.1) despite lower single-task tg_peak_tok_s (74.2)
    p_steady = _make_v2_llm_profile(
        "m4-pro-24g-steady-avg",
        tg_avg=66.1,
        tg_peak=74.2,
        pp_4k=694.0,
        pp_32k=680.6,
        quantization="oQ4h-mtp",
        precision_tier="4bit",
        tier_recommended=True,
        role_tag="daily-best",
    )
    # Profile C is high-precision 8-bit companion (tg_avg=41.5, tg_peak=49.8)
    p_hp = _make_v2_llm_profile(
        "m4-pro-24g-oq8h-hp",
        tg_avg=41.5,
        tg_peak=49.8,
        pp_4k=610.0,
        pp_32k=590.0,
        quantization="oQ8h-mtp",
        precision_tier="8bit",
        tier_recommended=False,
        role_tag="high-precision",
    )
    # Profile D is superseded historical v1 record with huge peak 120.0 tok/s (must be ignored!)
    p_sup = _make_v2_llm_profile(
        "m4-pro-24g-superseded-old",
        tg_avg=110.0,
        tg_peak=120.0,
        tier_recommended=False,
        role_tag="compat",
        status="superseded",
        superseded_by="m4-pro-24g-steady-avg",
    )
    for prof in (p_bursty, p_steady, p_hp, p_sup):
        (pdir / f"{prof['profile_id']}.yaml").write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")

    # 1. Registry convergence: _primary_perf_score, speed ranking, and Best Picks use tg_avg_tok_s (66.1 > 56.0)
    recs = registry.load_registry(repo)
    rec = recs[0]
    assert len(rec.profiles) == 3  # superseded filtered out
    assert registry._primary_perf_score("llm", p_steady) == 66.1
    assert registry._primary_perf_score("llm", p_bursty) == 56.0
    speed_ranked = rec.recommended_profiles(ram_gb=24, chip_family="m4-pro", priority="speed")
    assert speed_ranked[0]["profile_id"] == "m4-pro-24g-steady-avg"

    picks = registry.recommend_top_picks_for_host(recs, ram_gb=24, chip_family="m4-pro")
    assert len(picks) == 1
    assert picks[0]["profile_id"] == "m4-pro-24g-steady-avg"
    assert picks[0]["headline_metric"] == "66.1 tok/s"
    assert picks[0]["alt_quality_profile_id"] == "m4-pro-24g-oq8h-hp"
    assert picks[0]["alt_quality_metric"] == "41.5 tok/s"  # uses tg_avg_tok_s (41.5), NOT tg_peak_tok_s (49.8)
    assert picks[0]["bench_spec_version"] == "2.0"
    assert picks[0]["precision_tier"] == "4bit"
    assert picks[0]["speedup_vs_stock"] == p_steady["metrics"]["speedup_vs_stock"]
    assert picks[0]["speedup_vs_controlled"] == p_steady["metrics"]["speedup_vs_controlled"]

    # Monkeypatch find_repo_root & load_registry so CLI, MCP, and verify operate against our synthetic v2 repo
    fake_hw = HostHardware("Darwin", "arm64", "Apple M4 Pro (16-core GPU)", 24, "27.2.1", 0, 0, 250.0, 16, 18186)
    monkeypatch.setattr(cli, "find_repo_root", lambda start=None: repo)
    monkeypatch.setattr(registry, "find_repo_root", lambda start=None: repo)
    monkeypatch.setattr(cli, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(mcp_server, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(verify, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(cli, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: fake_hw)

    # Mock authenticated recipe service for `show` and `m2m_get_model_recipe`
    monkeypatch.setenv(recipe_api.KEY_ENV, "offline-v2-test-key")
    monkeypatch.setattr(
        mcp_server,
        "fetch_profile",
        lambda slug, pid, ram=None: next(
            p for p in rec.profiles if p["profile_id"] == (pid or "m4-pro-24g-steady-avg")
        ),
    )

    # 2. CLI convergence: list, recommend, show, challenge
    assert cli.main(["list", "--json"]) == 0
    ls_data = json.loads(capsys.readouterr().out)
    assert ls_data[0]["profiles"] == 3
    assert ls_data[0]["top_perf"] == 66.1
    assert "4bit" in ls_data[0]["precision_tiers"]

    assert cli.main(["list", "--json", "--include-superseded"]) == 0
    ls_all = json.loads(capsys.readouterr().out)
    assert ls_all[0]["profiles"] == 4

    assert cli.main(["recommend", "--chip", "m4-pro", "--ram", "24"]) == 0
    rec_out = capsys.readouterr().out
    assert "66.1 tok/s" in rec_out
    assert "PP@4K 694.0 tok/s" in rec_out
    assert "PP@32K" not in rec_out  # anchored strictly to PP@4K when present!
    assert "74.2" not in rec_out

    assert cli.main(["show", "demo-35b", "--profile", "m4-pro-24g-steady-avg", "--chip", "m4-pro", "--ram", "24"]) == 0
    show_out = capsys.readouterr().out
    assert "TG 66.1 tok/s" in show_out
    assert "PP@4K 694.0 tok/s" in show_out
    assert "vs Controlled" in show_out

    # Challenge: 70.0 tok/s beats reigning v2 tg_avg_tok_s (66.1) even though 70.0 < legacy tg_peak_tok_s (74.2)!
    assert cli.main([
        "challenge", "demo-35b", "--by", "@challenger", "--chip", "Apple M4 Pro (16-core GPU)",
        "--ram", "24", "--quant", "MLX 4-bit", "--tg", "70.0", "--pp", "710.0",
    ]) == 0
    ch_out = capsys.readouterr().out
    assert "Current Record : 66.1 tok/s" in ch_out
    assert "ELIGIBLE TO CLAIM RECORD" in ch_out

    # 3. MCP convergence: m2m_recommend_models & m2m_get_model_recipe
    assert len(mcp_server.TOOLS_SCHEMA) == 7
    mcp_rec = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 24, "chip": "m4-pro"})
    assert mcp_rec["top_picks"][0]["headline_metric"] == "66.1 tok/s"
    assert mcp_rec["top_picks"][0]["bench_spec_version"] == "2.0"
    assert mcp_rec["top_picks"][0]["precision_tier"] == "4bit"
    m_item = mcp_rec["models"][0]
    assert m_item["profile_id"] == "m4-pro-24g-steady-avg"
    assert m_item["headline_perf"] == 66.1
    assert m_item["headline_metric_key"] == "tg_avg_tok_s"
    assert m_item["bench_spec_version"] == "2.0"
    assert m_item["precision_tier"] == "4bit"
    assert m_item["speedup_vs_stock"] == p_steady["metrics"]["speedup_vs_stock"]
    assert m_item["speedup_vs_controlled"] == p_steady["metrics"]["speedup_vs_controlled"]
    private_keys = {"recipe", "flags", "notes", "launch_cmd", "deploy_cmd", "engine", "quantization", "recommended_quant"}
    for entry in mcp_rec["top_picks"] + mcp_rec["models"] + m_item["available_profiles"]:
        assert private_keys.isdisjoint(entry)

    mcp_recipe = mcp_server.call_tool_impl(
        "m2m_get_model_recipe",
        {"slug": "demo-35b", "profile_id": "m4-pro-24g-steady-avg", "ram_gb": 24, "chip": "m4-pro"},
    )
    r_prof = mcp_recipe["profiles"][0]
    assert r_prof["headline_perf"] == 66.1
    assert r_prof["bench_spec_version"] == "2.0"
    assert r_prof["precision_tier"] == "4bit"
    assert r_prof["speedup_vs_controlled"] == p_steady["metrics"]["speedup_vs_controlled"]

    # 4. Verify convergence: lab_target_tok_s extracts tg_avg_tok_s (66.1) instead of tg_peak_tok_s (74.2)
    def fake_open(request, timeout):
        if request.full_url.endswith("/models"):
            return io.BytesIO(json.dumps({"data": [{"id": "demo-35b"}]}).encode("utf-8"))
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"def f():"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" return 1"}}]}\n\n'
            b'data: {"choices":[],"usage":{"completion_tokens":20}}\n\n'
            b'data: [DONE]\n\n'
        )

    monkeypatch.setattr(verify, "_opener", lambda _: SimpleNamespace(open=fake_open))
    vres = verify.verify_local_endpoint(
        "demo-35b",
        profile_id="m4-pro-24g-steady-avg",
        ram_gb=24,
        chip_family="m4-pro",
    )
    assert vres["ok"] is True
    assert vres["lab_target_tok_s"] == 66.1
    assert vres["reference_metric_key"] == "tg_avg_tok_s"
    assert vres["reference_spec_version"] == "2.0"
    assert vres["baseline_tok_s"] == round(p_steady["baselines"]["stock"]["tg_avg_tok_s"], 1)


def test_validate_repository_enforces_ocp_gates_and_machines_ledger_hook(tmp_path: Path) -> None:
    repo = tmp_path / "ocp_repo"
    mdir = _write_mini_repo(repo)
    pdir = mdir / "profiles"

    # Gate 4 violation: v2.0 tier_recommended / daily-best cannot set requires_sudo=True
    bad_sudo_daily = _make_v2_llm_profile(
        "m4-pro-24g-bad-sudo",
        requires_sudo=True,
        tier_recommended=True,
        role_tag="daily-best",
    )
    (pdir / "m4-pro-24g-bad-sudo.yaml").write_text(yaml.safe_dump(bad_sudo_daily, sort_keys=False), encoding="utf-8")
    _, errs_sudo = registry.validate_repository(repo)
    assert any("sudo" in e.lower() for e in errs_sudo), errs_sudo

    # Fix profile, then test machines/*.yaml validation hook in validate_repository
    (pdir / "m4-pro-24g-bad-sudo.yaml").unlink()
    good_daily = _make_v2_llm_profile(
        "m4-pro-24g-good",
        requires_sudo=False,
        tier_recommended=True,
        role_tag="daily-best",
    )
    (pdir / "m4-pro-24g-good.yaml").write_text(yaml.safe_dump(good_daily, sort_keys=False), encoding="utf-8")
    _, errs_clean = registry.validate_repository(repo)
    assert errs_clean == [], errs_clean

    # Gate 3 violation: v2.0 profile with Roofline <60% and missing bottleneck_audit must fail
    bad_no_audit = _make_v2_llm_profile(
        "m4-pro-24g-no-audit",
        tg_avg=32.0,
        tg_peak=35.0,
        requires_sudo=False,
        tier_recommended=True,
        role_tag="daily-best",
        bottleneck_audit=None,
    )
    (pdir / "m4-pro-24g-good.yaml").unlink()
    (pdir / "m4-pro-24g-no-audit.yaml").write_text(yaml.safe_dump(bad_no_audit, sort_keys=False), encoding="utf-8")
    _, errs_audit = registry.validate_repository(repo)
    assert any("bottleneck_audit" in e for e in errs_audit), errs_audit
    (pdir / "m4-pro-24g-no-audit.yaml").unlink()
    (pdir / "m4-pro-24g-good.yaml").write_text(yaml.safe_dump(good_daily, sort_keys=False), encoding="utf-8")

    machines_dir = repo / "machines"
    machines_dir.mkdir(parents=True, exist_ok=True)
    # Invalid machine ledger must be flagged by validate_repository
    (machines_dir / "m4-pro-24g.yaml").write_text(
        yaml.safe_dump({"machine_id": "m4-pro-24g", "models": {"demo-35b": {"state": "invalid_state"}}}, sort_keys=False),
        encoding="utf-8",
    )
    _, errs_ledger = registry.validate_repository(repo)
    assert errs_ledger, "Expected validate_repository to flag invalid machines/*.yaml ledger"

    # Valid complete tri-state machine ledger passes validate_repository cleanly
    valid_ledger = {
        "machine_id": "m4-pro-24g",
        "chip": "Apple M4 Pro (16-core GPU)",
        "gpu_cores": 16,
        "ram_gb": 24,
        "macos_version": "27.2.1",
        "calibrated_date": "2026-12-16",
        "calibration": {
            "dram_bw_gbs": 251.4,
            "fp16_tflops": 18.1,
            "bf16_tflops": 18.0,
            "nvme_read_gbs": 6.4,
        },
        "models": {
            "demo-35b": {
                "state": "admitted",
                "profiles": ["m4-pro-24g-good"],
            }
        },
    }
    (machines_dir / "m4-pro-24g.yaml").write_text(yaml.safe_dump(valid_ledger, sort_keys=False), encoding="utf-8")
    _, errs_valid_ledger = registry.validate_repository(repo)
    assert errs_valid_ledger == [], errs_valid_ledger


def test_v1_1_and_fluent_threshold_use_tg_avg_not_peak(tmp_path: Path) -> None:
    repo = tmp_path / "fluent_repo"
    mdir1 = _write_mini_repo(repo)
    p1 = _make_v2_llm_profile(
        "m4-pro-24g-fluent-v11",
        tg_avg=62.5,
        tg_peak=70.0,
        extra={"bench_spec_version": "1.1"},
    )
    p1["metrics"].pop("tg_by_task", None)
    (mdir1 / "profiles" / "m4-pro-24g-fluent-v11.yaml").write_text(yaml.safe_dump(p1, sort_keys=False), encoding="utf-8")

    # Second model has HIGHER AA score (30 > 26) and tg_peak_tok_s >= 35 (44.0),
    # MUST NOT qualify for the >=35.0 fluent Best Overall pool because v1.1 tg_avg_tok_s is 31.2 (<35.0)!
    mdir2 = repo / "models" / "llm" / "higher-aa-slow"
    (mdir2 / "profiles").mkdir(parents=True, exist_ok=True)
    (mdir2 / "README.md").write_text("# Higher AA Slow\n", encoding="utf-8")
    meta2 = {
        "slug": "higher-aa-slow",
        "name": "Higher-AA-Slow-70B",
        "category": "llm",
        "family": "Demo",
        "params": "70B",
        "source_repo": "mlx-community/Higher-AA-Slow",
        "license": "Apache-2.0",
        "min_ram_gb": 24,
        "summary": "High AA model whose avg decode is below 35 tok/s despite peak > 35.",
        "aa_score": 30,
    }
    (mdir2 / "meta.yaml").write_text(yaml.safe_dump(meta2, sort_keys=False), encoding="utf-8")
    p2 = _make_v2_llm_profile(
        "m4-pro-24g-slow-avg",
        tg_avg=31.2,
        tg_peak=44.0,
        extra={"bench_spec_version": "1.1"},
    )
    p2["metrics"].pop("tg_by_task", None)
    (mdir2 / "profiles" / "m4-pro-24g-slow-avg.yaml").write_text(yaml.safe_dump(p2, sort_keys=False), encoding="utf-8")

    recs = registry.load_registry(repo)
    picks = registry.recommend_top_picks_for_host(recs, ram_gb=24, chip_family="m4-pro")
    best_overall = next(pk for pk in picks if pk["slot"] == "best_overall_llm")
    assert best_overall["slug"] == "demo-35b"
    assert best_overall["headline_metric"] == "62.5 tok/s"
    assert best_overall["bench_spec_version"] == "1.1"


def _write_v3_usage_mode_repo(root: Path) -> tuple[Path, str]:
    """Create a synthetic 64GB v3.0 repo with copilot, solo_desktop, and dedicated-max (sudo) oMLX profiles."""
    omlx_recipe_str = engines.encode_omlx_recipe({
        "max_context_window": 131072,
        "kv_cache_quant": "q8_0",
        "dflash_draft_quant_bits": 8,
        "dflash_block_size": 5,
        "custom_extra_tuning_key": "preserve-me",
    })
    mdir = _write_mini_repo(
        root,
        meta_extra={
            "min_ram_gb": 64,
            "aa_score": 32,
            "long_ctx_quality": {
                "verified_max_ctx": 65536,
                "suite_version": "1.0",
                "summary": "Verified 64K long-context pass.",
            },
            "quant_quality": {
                "variants": {
                    "oq4h-mlx": {
                        "hf_repo": "mlx-community/Demo-35B-oQ4h",
                        "quantization": "oQ4h-mtp",
                        "precision_tier": "4bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "recovery_pct": 98.5,
                        "min_dim_recovery_pct": 95.0,
                        "lcb_pass_pct": 82.0,
                        "bfcl_pass_pct": 85.0,
                        "kld_4domain": 0.018,
                        "ref_kind": "local_bf16",
                    },
                    "oq8h-mlx": {
                        "hf_repo": "mlx-community/Demo-35B-oQ4h",
                        "quantization": "oQ8h-mtp",
                        "precision_tier": "8bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "recovery_pct": 99.6,
                        "min_dim_recovery_pct": 98.5,
                        "lcb_pass_pct": 84.0,
                        "bfcl_pass_pct": 87.0,
                        "kld_4domain": 0.006,
                        "ref_kind": "local_bf16",
                    },
                }
            },
        },
    )
    pdir = mdir / "profiles"

    # 1. Copilot profile: WS 32.0 GiB (<= 64GB copilot cap 49.0 GiB), 32K ctx, zero-sudo
    # Moderate TG (32 tok/s) so it wins default strict copilot while solo_desktop (64 tok/s, 64K) wins when solo_desktop is authorized
    p_cop = _make_v2_llm_profile(
        "m1-max-64g-omlx-copilot-32k",
        tg_avg=32.0,
        tg_peak=36.0,
        pp_4k=900.0,
        pp_32k=820.0,
        quantization="oQ4h-mtp",
        precision_tier="4bit",
        role_tag="daily-best",
        tier_recommended=True,
        requires_sudo=False,
        extra={
            "bench_spec_version": "3.0",
            "chip": "Apple M1 Max (32-core GPU)",
            "gpu_cores": 32,
            "ram_gb": 64,
            "min_ram_gb": 64,
            "max_zero_swap_ctx": 32768,
            "quant_quality_ref": "oq4h-mlx",
            "recipe": {
                "launch_cmd": "omlx serve --model /path/to/model --port 8000",
                "omlx_recipe": omlx_recipe_str,
                "flags": {"dflash_draft_quant_bits": 8, "dflash_block_size": 5},
            },
        },
    )
    p_cop["metrics"].update({
        "ttft_4k_s": 4.5,
        "ttft_16k_s": 14.0,
        "ttft_32k_s": 24.0,
        "ws_stage1_gib": 30.0,
        "ws_4k_gib": 30.5,
        "ws_16k_gib": 31.2,
        "ws_32k_gib": 32.0,
        "effective_working_set_gib": 32.0,
        "peak_wired_gb": 34.5,
    })

    # 2. Solo-desktop profile: WS 49.8 GiB in (49.0, 50.6], 64K ctx, zero-sudo
    p_solo = _make_v2_llm_profile(
        "m1-max-64g-omlx-solo-64k",
        tg_avg=64.0,
        tg_peak=70.0,
        pp_4k=940.0,
        pp_32k=860.0,
        quantization="oQ4h-mtp",
        precision_tier="4bit",
        role_tag="long-ctx",
        tier_recommended=False,
        requires_sudo=False,
        extra={
            "bench_spec_version": "3.0",
            "chip": "Apple M1 Max (32-core GPU)",
            "gpu_cores": 32,
            "ram_gb": 64,
            "min_ram_gb": 64,
            "max_zero_swap_ctx": 65536,
            "quant_quality_ref": "oq4h-mlx",
            "recipe": {
                "launch_cmd": "omlx serve --model /path/to/model --port 8000",
                "omlx_recipe": omlx_recipe_str,
                "flags": {"dflash_draft_quant_bits": 8, "dflash_block_size": 5},
            },
        },
    )
    p_solo["metrics"].update({
        "pp_64k_tok_s": 800.0,
        "tg_64k_tok_s": 58.0,
        "ttft_4k_s": 4.2,
        "ttft_16k_s": 13.5,
        "ttft_32k_s": 22.0,
        "ttft_64k_s": 29.0,
        "ws_stage1_gib": 49.1,
        "ws_4k_gib": 49.2,
        "ws_16k_gib": 49.4,
        "ws_32k_gib": 49.6,
        "ws_64k_gib": 49.8,
        "effective_working_set_gib": 49.8,
        "peak_wired_gb": 50.2,
    })

    # 3. Dedicated-max profile: requires_sudo=True, WS 54.0 GiB (<= 56.6 GiB sudo cap), 64K ctx, highest fidelity & TG
    p_ded = _make_v2_llm_profile(
        "m1-max-64g-omlx-dedicated-sudo-64k",
        tg_avg=74.0,
        tg_peak=82.0,
        pp_4k=1020.0,
        pp_32k=950.0,
        quantization="oQ8h-mtp",
        precision_tier="8bit",
        role_tag="dedicated-max",
        tier_recommended=False,
        requires_sudo=True,
        extra={
            "bench_spec_version": "3.0",
            "chip": "Apple M1 Max (32-core GPU)",
            "gpu_cores": 32,
            "ram_gb": 64,
            "min_ram_gb": 64,
            "max_zero_swap_ctx": 65536,
            "quant_quality_ref": "oq8h-mlx",
            "recipe": {
                "launch_cmd": "omlx serve --model /path/to/model --port 8000",
                "omlx_recipe": omlx_recipe_str,
                "flags": {"dflash_draft_quant_bits": 8, "dflash_block_size": 5},
            },
        },
    )
    p_ded["metrics"].update({
        "pp_64k_tok_s": 900.0,
        "tg_64k_tok_s": 68.0,
        "ttft_4k_s": 3.9,
        "ttft_16k_s": 12.0,
        "ttft_32k_s": 20.0,
        "ttft_64k_s": 27.5,
        "ws_stage1_gib": 52.0,
        "ws_4k_gib": 52.4,
        "ws_16k_gib": 52.8,
        "ws_32k_gib": 53.2,
        "ws_64k_gib": 54.0,
        "effective_working_set_gib": 54.0,
        "peak_wired_gb": 56.2,
    })

    for prof in (p_cop, p_solo, p_ded):
        (pdir / f"{prof['profile_id']}.yaml").write_text(yaml.safe_dump(prof, sort_keys=False), encoding="utf-8")
    return root, omlx_recipe_str


def test_v3_cli_usage_mode_headroom_tier_and_coding_agent_propagation(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify CLI recommend/show/deploy/quickstart/challenge propagate usage_mode, headroom_tier, coding-agent & v3.0."""
    repo, _ = _write_v3_usage_mode_repo(tmp_path / "cli_v3_repo")
    recs = registry.load_registry(repo)
    rec = recs[0]
    fake_hw = HostHardware("Darwin", "arm64", "Apple M1 Max (32-core GPU)", 64, "27.2.1", 0, 0, 250.0, 32, 49152)

    monkeypatch.setattr(cli, "find_repo_root", lambda start=None: repo)
    monkeypatch.setattr(registry, "find_repo_root", lambda start=None: repo)
    monkeypatch.setattr(cli, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(mcp_server, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(cli, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(cli, "detect_installed_engines", lambda: {"omlx": True})
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {"omlx": True})
    monkeypatch.setenv(recipe_api.KEY_ENV, "offline-v3-cli-key")
    monkeypatch.setattr(
        mcp_server,
        "fetch_profile",
        lambda slug, pid, ram=None: next(
            p for p in rec.profiles if p["profile_id"] == (pid or "m1-max-64g-omlx-copilot-32k")
        ),
    )

    # 1. `recommend`: copilot -> zero-sudo copilot profile; solo_desktop -> 64K solo; dedicated -> sudo dedicated-max
    assert cli.main(["recommend", "--chip", "m1-max", "--ram", "64", "--usage-mode", "copilot"]) == 0
    out_cop = capsys.readouterr().out
    assert "· copilot" in out_cop
    assert "m1-max-64g-omlx-copilot-32k" in out_cop
    assert "m1-max-64g-omlx-dedicated-sudo-64k" not in out_cop

    assert cli.main([
        "recommend", "--chip", "m1-max", "--ram", "64",
        "--usage-mode", "copilot", "--headroom-tier", "solo_desktop",
    ]) == 0
    out_solo = capsys.readouterr().out
    assert "Profile: m1-max-64g-omlx-solo-64k" in out_solo

    assert cli.main(["recommend", "--chip", "m1-max", "--ram", "64", "--usage-mode", "dedicated"]) == 0
    out_ded = capsys.readouterr().out
    assert "· dedicated" in out_ded
    assert "m1-max-64g-omlx-dedicated-sudo-64k" in out_ded

    assert cli.main(["recommend", "--chip", "m1-max", "--ram", "64", "--priority", "coding-agent"]) == 0
    assert "m1-max-64g-omlx-copilot-32k" in capsys.readouterr().out

    # 2. `show`: propagates usage_mode & headroom_tier and prints execution line + warning
    assert cli.main([
        "show", "demo-35b", "--profile", "m1-max-64g-omlx-solo-64k",
        "--chip", "m1-max", "--ram", "64", "--usage-mode", "copilot", "--headroom-tier", "solo_desktop",
    ]) == 0
    show_out = capsys.readouterr().out
    assert "usage_mode=copilot | headroom=solo_desktop | effective_ctx=65536" in show_out
    assert "headroom_tier_fallback" in show_out

    # 3. `deploy --dry-run`: pure JSON stdout with usage_mode/headroom_tier + stderr warning
    assert cli.main([
        "deploy", "demo-35b", "--profile", "m1-max-64g-omlx-solo-64k",
        "--chip", "m1-max", "--ram", "64", "--usage-mode", "copilot", "--headroom-tier", "solo_desktop",
        "--dest", str(tmp_path / "dp_out"), "--dry-run",
    ]) == 0
    dp_cap = capsys.readouterr()
    dp_json = json.loads(dp_cap.out)
    assert dp_json["requested_usage_mode"] == "copilot"
    assert dp_json["headroom_tier"] == "solo_desktop"
    assert dp_json["effective_ctx"] == 65536
    assert dp_json["fallback_from_copilot"] is True
    assert "headroom_tier_fallback" in dp_cap.err

    # 4. `quickstart --dry-run`: propagates usage_mode/headroom_tier & surfaces headroom warning
    assert cli.main([
        "quickstart", "--slug", "demo-35b", "--profile", "m1-max-64g-omlx-solo-64k",
        "--chip", "m1-max", "--ram", "64", "--usage-mode", "copilot", "--headroom-tier", "solo_desktop",
        "--lang", "en", "--dest-root", str(tmp_path / "qs_out"), "--dry-run",
    ]) == 0
    qs_out = capsys.readouterr().out
    assert "m1-max-64g-omlx-solo-64k" in qs_out
    assert "headroom_tier_fallback" in qs_out

    # 5. `challenge --spec-version 3.0`: emits bench_spec_version: '3.0' with tg_avg_tok_s
    assert cli.main([
        "challenge", "demo-35b", "--by", "@v3challenger", "--chip", "Apple M1 Max (32-core GPU)",
        "--ram", "64", "--quant", "oQ4h-mtp", "--tg", "72.0", "--pp", "980.0", "--spec-version", "3.0",
    ]) == 0
    ch_out = capsys.readouterr().out
    assert "bench_spec_version: '3.0'" in ch_out
    assert "tg_avg_tok_s: 72.0" in ch_out


def test_v3_mcp_usage_mode_headroom_tier_selection_keys_and_omlx_propagation(tmp_path: Path, monkeypatch) -> None:
    """Verify MCP 9 public selection keys (zero deploy_cmd), usage_mode/headroom_tier propagation, and oMLX key preservation."""
    repo, _ = _write_v3_usage_mode_repo(tmp_path / "mcp_v3_repo")
    recs = registry.load_registry(repo)
    rec = recs[0]
    fake_hw = HostHardware("Darwin", "arm64", "Apple M1 Max (32-core GPU)", 64, "27.2.1", 0, 0, 250.0, 32, 49152)

    monkeypatch.setattr(mcp_server, "load_registry", lambda root=None, *, include_superseded=False: registry.load_registry(root or repo, include_superseded=include_superseded))
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: fake_hw)
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {"omlx": True})
    monkeypatch.setenv(recipe_api.KEY_ENV, "offline-v3-mcp-key")
    monkeypatch.setattr(
        mcp_server,
        "fetch_profile",
        lambda slug, pid, ram=None: next(
            p for p in rec.profiles if p["profile_id"] == (pid or "m1-max-64g-omlx-copilot-32k")
        ),
    )

    expected_selection_keys = {
        "requested_usage_mode",
        "headroom_tier",
        "effective_ctx",
        "usable_ctx",
        "copilot_usable_ctx",
        "fallback_from_copilot",
        "legacy_ctx_fallback",
        "fallback_tier",
        "quality_ctx_source",
    }
    forbidden_public_keys = {
        "deploy_cmd", "recipe", "flags", "notes", "launch_cmd", "engine", "quantization", "recommended_quant",
    }

    # 1. m2m_recommend_models: copilot vs dedicated, 9 public selection keys, zero deploy_cmd/private leaks
    rec_cop = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 64, "chip": "m1-max", "usage_mode": "copilot"})
    assert rec_cop["host_constraints"]["usage_mode"] == "copilot"
    pk_cop = rec_cop["top_picks"][0]
    assert expected_selection_keys.issubset(pk_cop.keys())
    assert pk_cop["profile_id"] == "m1-max-64g-omlx-copilot-32k"
    assert pk_cop["requested_usage_mode"] == "copilot"
    assert pk_cop["headroom_tier"] == "copilot"
    assert pk_cop["effective_ctx"] == 32768
    for entry in rec_cop["top_picks"] + rec_cop["models"] + rec_cop["models"][0]["available_profiles"]:
        assert forbidden_public_keys.isdisjoint(entry.keys()), entry.keys()

    rec_ded = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 64, "chip": "m1-max", "usage_mode": "dedicated"})
    assert rec_ded["host_constraints"]["usage_mode"] == "dedicated"
    pk_ded = rec_ded["top_picks"][0]
    assert expected_selection_keys.issubset(pk_ded.keys())
    assert pk_ded["profile_id"] == "m1-max-64g-omlx-dedicated-sudo-64k"
    assert pk_ded["requested_usage_mode"] == "dedicated"
    assert pk_ded["headroom_tier"] == "dedicated_server"
    assert pk_ded["effective_ctx"] == 65536
    assert "deploy_cmd" not in pk_ded

    # 2. m2m_get_model_recipe: propagates usage_mode/headroom_tier, clamps oMLX recipe ctx (131072 -> 65536), preserves extra keys
    recipe_solo = mcp_server.call_tool_impl(
        "m2m_get_model_recipe",
        {
            "slug": "demo-35b",
            "profile_id": "m1-max-64g-omlx-solo-64k",
            "ram_gb": 64,
            "chip": "m1-max",
            "usage_mode": "copilot",
            "headroom_tier": "solo_desktop",
        },
    )
    assert recipe_solo["requested_usage_mode"] == "copilot"
    assert recipe_solo["headroom_tier"] == "solo_desktop"
    assert recipe_solo["effective_ctx"] == 65536
    assert recipe_solo["fallback_from_copilot"] is True
    rp = recipe_solo["profiles"][0]
    dec_recipe = engines.decode_omlx_recipe(rp["recipe"]["omlx_recipe"])
    assert dec_recipe["max_context_window"] == 65536
    assert dec_recipe["custom_extra_tuning_key"] == "preserve-me"
    assert dec_recipe["kv_cache_quant"] == "q8_0"

    # Reject invalid headroom_tier combinations
    with pytest.raises(ValueError, match="only applies when usage_mode='copilot'"):
        mcp_server.call_tool_impl(
            "m2m_get_model_recipe",
            {
                "slug": "demo-35b",
                "profile_id": "m1-max-64g-omlx-solo-64k",
                "ram_gb": 64,
                "chip": "m1-max",
                "usage_mode": "dedicated",
                "headroom_tier": "solo_desktop",
            },
        )
    with pytest.raises(recipe_api.RecipeError) as exc_strict:
        mcp_server.call_tool_impl(
            "m2m_get_model_recipe",
            {
                "slug": "demo-35b",
                "profile_id": "m1-max-64g-omlx-solo-64k",
                "ram_gb": 64,
                "chip": "m1-max",
                "usage_mode": "copilot",
                "headroom_tier": "copilot",
            },
        )
    assert exc_strict.value.code == "incompatible_headroom_tier"

    # 3. m2m_download_model & m2m_setup_optimized_runner: propagate usage_mode/headroom_tier & write clamped oMLX settings/recipe
    model_dir = tmp_path / "demo_omlx_dir"
    dl_solo = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "demo-35b",
            "profile_id": "m1-max-64g-omlx-solo-64k",
            "dest_dir": str(model_dir),
            "ram_gb": 64,
            "chip": "m1-max",
            "usage_mode": "copilot",
            "execute": False,
        },
    )
    assert dl_solo["requested_usage_mode"] == "copilot"
    assert dl_solo["headroom_tier"] == "solo_desktop"
    assert dl_solo["effective_ctx"] == 65536
    assert dl_solo["fallback_from_copilot"] is True
    assert any(a.get("flag") == "headroom_tier_fallback" for a in dl_solo["runtime_adjustments"])

    setup_solo = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "demo-35b",
            "profile_id": "m1-max-64g-omlx-solo-64k",
            "model_dir": str(model_dir),
            "ram_gb": 64,
            "chip": "m1-max",
            "usage_mode": "copilot",
        },
    )
    assert setup_solo["requested_usage_mode"] == "copilot"
    assert setup_solo["headroom_tier"] == "solo_desktop"
    assert setup_solo["effective_ctx"] == 65536
    assert setup_solo["fallback_from_copilot"] is True

    settings_data = json.loads((model_dir / "m2m_omlx_settings.json").read_text(encoding="utf-8"))
    isolated_data = json.loads((model_dir / ".m2m-omlx" / "model_settings.json").read_text(encoding="utf-8"))
    recipe_txt = (model_dir / "m2m_omlx_recipe.txt").read_text(encoding="utf-8").strip()
    dec_written = engines.decode_omlx_recipe(recipe_txt)
    for cfg in (settings_data, isolated_data["models"][model_dir.name], dec_written):
        assert cfg["max_context_window"] == 65536
        assert cfg["custom_extra_tuning_key"] == "preserve-me"
        assert cfg["kv_cache_quant"] == "q8_0"

    runner_txt = Path(setup_solo["run_script"]).read_text(encoding="utf-8")
    assert "[Headroom Warning]" in runner_txt
    assert "[Auto-Clamp] Adjusted max_context_window from 131072 to 65536." in runner_txt


def test_b16_m4_24gb_video_isolation_across_cli_and_mcp(capsys) -> None:
    """B-16 consumer regression: verified M4 24GB video never falls back to M6 24GB reference across MCP and CLI."""
    # MCP single-category query on verified M4 24GB must return empty top_picks (zero M6 reference leak)
    m4_vid = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 24, "chip": "m4", "category": "video"})
    assert m4_vid["top_picks"] == []

    # MCP unfiltered query on verified M4 24GB must omit runnable_video and never emit reference cards
    m4_all = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 24, "chip": "m4"})
    assert all(pk["slot"] != "runnable_video" for pk in m4_all["top_picks"])
    assert all(pk["hardware_match"] != "reference" for pk in m4_all["top_picks"])
    assert all("deploy_cmd" not in pk for pk in m4_all["top_picks"])

    # Contrast: unverified M3 24GB video legally falls back to M6 24GB reference
    m3_vid = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 24, "chip": "m3", "category": "video"})
    assert len(m3_vid["top_picks"]) == 1
    assert m3_vid["top_picks"][0]["slot"] == "runnable_video"
    assert m3_vid["top_picks"][0]["hardware_match"] == "reference"
    assert "deploy_cmd" not in m3_vid["top_picks"][0]

    # CLI recommend on verified M4 24GB excludes wan2.2 / M6 reference from Best Picks
    assert cli.main(["recommend", "--chip", "m4", "--ram", "24"]) == 0
    cli_all_out = capsys.readouterr().out
    best_picks_section = cli_all_out.split("\n\n", 2)[1]
    assert "Best Picks" in best_picks_section
    assert "wan2.2-t2v-a14b" not in best_picks_section
    assert "m6-24g" not in best_picks_section

    assert cli.main(["recommend", "--chip", "m4", "--ram", "24", "--category", "video"]) == 0
    cli_vid_out = capsys.readouterr().out
    assert "Best Picks" not in cli_vid_out

