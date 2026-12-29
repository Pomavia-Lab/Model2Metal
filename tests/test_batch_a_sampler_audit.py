"""Batch A (P0) regression tests: sampler hardening, backfill honesty, Wan2.2 State 2,
23 fixed stock_baseline swapouts, 8 machine ledgers, and `scripts/audit_data_integrity.py`."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.bench import (
    WiredMemorySampler,
    apply_report_to_profile_yaml,
    cmd_bench,
    emit_candidate_profile_yaml,
    maybe_cooldown_if_throttled,
    parse_pmset_therm,
    parse_vm_stat,
    read_thermal_state,
    read_vm_stat,
    register_bench_subparser,
    run_media_benchmark,
)
from model2metal.bench.sampler import vm_wired_gb, worse_thermal_state
from model2metal.certify import certify_profile


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# 1. Sampler Silent-Zero & Thermal Hardening (v2.2 §2.2 #3 & T16)
# ==============================================================================


def test_parse_vm_stat_and_read_vm_stat_never_fabricate_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty / None / truncated / missing required counters MUST return valid=False and swapouts=None
    for bad_out in (
        "",
        "   \n\t ",
        None,
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\n",
        "Pages wired down: 500000.\nSwapouts: 0.\n",  # missing page size header
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down: 500000.\n",  # missing Swapouts
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 0.\n",  # missing Pages wired down
    ):
        res = parse_vm_stat(bad_out)  # type: ignore[arg-type]
        assert res["valid"] is False
        assert res["error"]
        if bad_out is None or "Swapouts:" not in (bad_out or ""):
            assert res["swapouts"] is None

    # Command failure / exception / non-zero exit code via read_vm_stat
    def _boom(_cmd: list[str]) -> str:
        raise OSError("vm_stat crashed")

    r_exc = read_vm_stat(runner=_boom)
    assert r_exc["valid"] is False
    assert r_exc["swapouts"] is None
    assert r_exc["wired_gb"] is None

    r_empty = read_vm_stat(runner=lambda _cmd: "")
    assert r_empty["valid"] is False
    assert r_empty["swapouts"] is None

    def _fail_proc(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["vm_stat"], returncode=1, stdout="", stderr="permission denied")

    monkeypatch.setattr(subprocess, "run", _fail_proc)
    r_rc1 = read_vm_stat()
    assert r_rc1["valid"] is False
    assert r_rc1["swapouts"] is None

    with pytest.raises(RuntimeError, match="vm_stat unavailable"):
        vm_wired_gb()


def test_parse_pmset_therm_and_read_thermal_state_never_fabricate_nominal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad_out in ("", "   ", None, "pmset: unable to read thermal state", "random garbage output"):
        res = parse_pmset_therm(bad_out)  # type: ignore[arg-type]
        assert res["valid"] is False
        assert res["thermal_state"] == "unknown"
        assert res["cpu_speed_limit"] is None
        assert res["throttled"] is None

    r_exc = read_thermal_state(runner=lambda _cmd: (_ for _ in ()).throw(RuntimeError("pmset failed")))
    assert r_exc["valid"] is False
    assert r_exc["thermal_state"] == "unknown"

    def _fail_proc(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["pmset", "-g", "therm"], returncode=1, stdout="", stderr="err")

    monkeypatch.setattr(subprocess, "run", _fail_proc)
    r_rc1 = read_thermal_state()
    assert r_rc1["valid"] is False
    assert r_rc1["thermal_state"] == "unknown"

    assert worse_thermal_state("nominal", "unknown") == "unknown"
    assert worse_thermal_state("fair", "unknown") == "unknown"
    assert worse_thermal_state("unknown", "nominal") == "unknown"

    # Cooldown MUST NOT spin-wait when thermal telemetry is unknown
    slept: list[float] = []
    cd = maybe_cooldown_if_throttled(
        max_wait_s=5.0,
        poll_interval_s=0.1,
        therm_fn=lambda: {"valid": False, "thermal_state": "unknown", "cpu_speed_limit": None},
        sleep_fn=lambda s: slept.append(s),
    )
    assert cd["initial_state"] == "unknown"
    assert cd["final_state"] == "unknown"
    assert cd["waited_s"] == 0.0
    assert slept == []


def test_wired_memory_sampler_flags_failures_and_counter_regressions() -> None:
    # Case 1: Initial vm_stat failure
    s_init_fail = WiredMemorySampler(
        vm_stat_fn=lambda: parse_vm_stat(""),
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
    )
    snap1 = s_init_fail.snapshot()
    assert snap1["valid"] is False
    assert snap1["vm_stat_valid"] is False
    assert snap1["swapouts_delta"] is None

    # Case 2: Mid-run swapouts counter regression (100 -> 80) MUST invalidate telemetry
    vm_seq = iter(
        [
            {"valid": True, "wired_gb": 10.0, "swapouts": 100, "pageouts": 10},
            {"valid": True, "wired_gb": 12.0, "swapouts": 100, "pageouts": 10},
            {"valid": True, "wired_gb": 12.5, "swapouts": 80, "pageouts": 10},  # regression!
        ]
    )
    last_vm = {"valid": True, "wired_gb": 12.5, "swapouts": 80, "pageouts": 10}
    s_reg = WiredMemorySampler(
        interval_s=0.05,
        vm_stat_fn=lambda: next(vm_seq, last_vm),
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
    )
    with s_reg:
        pass
    snap2 = s_reg.snapshot()
    assert snap2["valid"] is False
    assert snap2["vm_stat_valid"] is False
    assert snap2["swapouts_delta"] is None
    assert any("regressed" in e for e in snap2["errors"])

    # Case 3: Thermal probe failure mid-run -> thermal_state="unknown", valid=False
    th_seq = iter(
        [
            {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
            parse_pmset_therm(""),
        ]
    )
    s_th = WiredMemorySampler(
        interval_s=0.05,
        vm_stat_fn=lambda: {"valid": True, "wired_gb": 10.0, "swapouts": 5, "pageouts": 0},
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: next(th_seq, parse_pmset_therm("")),
    )
    with s_th:
        pass
    snap3 = s_th.snapshot()
    assert snap3["valid"] is False
    assert snap3["thermal_valid"] is False
    assert snap3["thermal_state"] == "unknown"


def test_bench_callers_report_and_certify_reject_invalid_sampler_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Media runner + emit_candidate_profile_yaml + cmd_bench with broken sampler
    gen_script = tmp_path / "gen_png.py"
    gen_script.write_text(
        "import pathlib, struct, sys, zlib\n"
        "out_p = pathlib.Path(sys.argv[1])\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I4s', len(d), t) + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)\n"
        "w, h = 16, 16\n"
        "rows = b''.join(b'\\x00' + bytes(((x * 19 + y * 29 + c * 41) & 0xFF) for x in range(w) for c in range(3)) for y in range(h))\n"
        "out_p.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )
    broken_sampler = WiredMemorySampler(
        vm_stat_fn=lambda: parse_vm_stat(""),
        rss_fn=lambda _p: 0.5,
        therm_fn=lambda: parse_pmset_therm(""),
    )
    cand_yaml = tmp_path / "m4-16g-broken-telemetry.yaml"
    rep = run_media_benchmark(
        "image",
        slug="flux2-klein-4b",
        cmd=f"{sys.executable} {gen_script} {{output}}",
        runs=1,
        output_image=tmp_path / "out.png",
        emit_yaml_path=cand_yaml,
        chip="Apple M4",
        ram_gb=16,
        sampler=broken_sampler,
    )
    assert rep["bench_env"]["swapouts_delta"] is None
    assert rep["bench_env"]["thermal_state"] == "unknown"
    assert rep["bench_env"]["telemetry_valid"] is False
    assert rep["quality_check"]["passed"] is False
    assert rep["emitted_yaml_validation_errors"], "Broken telemetry YAML must fail schema validation"

    # cmd_bench MUST exit 1 when bench_env has swapouts_delta=None or thermal_state='unknown'
    monkeypatch.setattr("model2metal.bench.run_media_benchmark", lambda **_kw: rep)
    ap = argparse.ArgumentParser(prog="m2m")
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_bench_subparser(sub)
    args = ap.parse_args(["bench", "image", "--slug", "flux2-klein-4b", "--cmd", "echo ok"])
    assert cmd_bench(args) == 1

    # 2. emit_candidate_profile_yaml with missing bench_env does NOT fabricate 0 / nominal
    doc_empty = emit_candidate_profile_yaml(
        {"slug": "flux2-klein-4b", "category": "image", "metrics": {"gen_s": 5.0}},
        tmp_path / "empty_env.yaml",
        write=False,
    )
    assert doc_empty["bench_env"]["swapouts_delta"] is None
    assert doc_empty["bench_env"]["thermal_state"] == "unknown"

    # 3. apply_report_to_profile_yaml with swapouts_delta=None does NOT write 0 into final ablation step
    existing = tmp_path / "existing.yaml"
    existing.write_text(
        yaml.safe_dump(
            {
                "profile_id": "existing",
                "chip": "Apple M4 (10-core GPU)",
                "ram_gb": 16,
                "engine": "mflux",
                "quantization": "4-bit",
                "mode": "pure-ram",
                "metrics": {"gen_s": 10.0, "peak_wired_gb": 8.0},
                "ablation_steps": [
                    {"step": "1. Stock", "layer": "stock", "public_stage_key": "stock_baseline", "gen_s": 20.0, "swapouts": 500},
                    {"step": "2. Opt", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "gen_s": 10.0, "swapouts": 0},
                ],
                "quality_check": {"passed": True, "summary": "ok"},
                "recipe": {"launch_cmd": "mflux"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    upd = apply_report_to_profile_yaml(
        {"category": "image", "bench_env": {"swapouts_delta": None, "thermal_state": "unknown", "telemetry_valid": False}},
        existing,
        in_place=False,
    )
    assert upd["ablation_steps"][-1]["swapouts"] is None

    # 4. certify_profile Gate 1 MUST reject telemetry_valid=False and thermal_state='unknown'
    cert = certify_profile(cand_yaml, repo_root=REPO_ROOT, slug="flux2-klein-4b", category="image")
    assert cert["passed"] is False
    assert cert["gates"]["gate_1"]["passed"] is False
    assert any("telemetry_valid" in e or "thermal_state" in e for e in cert["gates"]["gate_1"]["errors"])


# ==============================================================================
# 2. scripts/backfill_v1_1.py Regression Guards
# ==============================================================================


def test_backfill_v1_1_never_fabricates_zero_swap_or_peak_as_avg(tmp_path: Path) -> None:
    mod = _load_script("backfill_v1_1")

    # 1. _parse_e007_summary_text missing sw= -> None (NOT 0)
    e007_sample = (
        "=== e007_wave1_llm.jsonl ===\n"
        "[01] qwen4-35b-a3b | llamacpp_iq2 | W=11.00G | C1=[50.0, 52.0] | ctx=[4096:1000.0/48.0]\n"
        "=== e007_wave2_image.jsonl ===\n"
        "[01] flux2-klein-4b | mflux_2stage | cold=12.0 | warm=10.0 | W=6.0\n"
    )
    llm_rows, media_rows = mod._parse_e007_summary_text(e007_sample)
    assert len(llm_rows) == 1 and llm_rows[0]["swapouts_delta"] is None
    assert len(media_rows) == 1 and media_rows[0]["swapouts_delta"] is None

    # 2. _parse_jsonl_text missing swapouts_delta -> None (NOT 0) for nested & flat media/LLM
    jsonl_sample = "\n".join(
        [
            '{"slug": "flux2-klein-4b", "tag": "nested_media", "data": {"rc": 0, "gen_s": 12.0, "memory": {"peak_wired_gb": 7.0}}}',
            '{"slug": "flux2-klein-4b", "tag": "flat_media", "ok": true, "gen_s": 14.0, "peak_wired_gb": 7.5}',
            '{"slug": "qwen4-35b-a3b", "tag": "nested_llm", "data": {"code_c1": [{"tg_tok_s": 55.0}], "memory": {"peak_wired_gb": 11.0}}}',
            '{"slug": "qwen4-35b-a3b", "tag": "flat_llm", "c1": [54.0], "peak_wired_gb": 11.2}',
        ]
    )
    j_llm, j_media = mod._parse_jsonl_text("E-006", "sample.jsonl", jsonl_sample)
    assert all(r["swapouts_delta"] is None for r in j_llm)
    assert all(r["swapouts_delta"] is None for r in j_media)

    # 3. _parse_swaps_from_source extracts real non-zero counts and returns None when unstructured
    assert mod._parse_swaps_from_source("llama.cpp b13067 GGUF UD-IQ2_XXS on same M4 16GB (swap=3,300; stock Ollama fails)") == 3300
    assert mod._parse_swaps_from_source("PyTorch 2.15 MPS Diffusers BF16 CPU offload (swap=5.63M; stock mflux=58K)") == 5630000
    assert mod._parse_swaps_from_source("Ollama 0.40.21 GGUF UD-Q2_K_XL on same M6 16GB (triggers 31,560 swapouts; Splash unsupported)") == 31560
    assert mod._parse_swaps_from_source("PyTorch 2.15 MPS seq-offload on M2 Max 32GB (3.11M swaps; DT=43.95s)") == 3110886 or mod._parse_swaps_from_source("PyTorch 2.15 MPS seq-offload on M2 Max 32GB (3.11M swaps; DT=43.95s)") == 3110000
    assert mod._parse_swaps_from_source("llama.cpp b13171 single-step baseline on M4 Max 36GB") is None

    # 4. _resolve_v1_1_llm_baselines MUST NOT relabel legacy peak `tg_tok_s` as `tg_avg_tok_s`
    prof_legacy = {
        "profile_id": "m4-16g-test",
        "chip": "Apple M4 (10-core GPU)",
        "ram_gb": 16,
        "engine": "Splash v1.8.0",
        "quantization": "GGUF UD-IQ2_XXS",
        "baseline": {"tg_tok_s": 32.0, "source": "llama.cpp b13067 on same M4 16GB"},
    }
    b_res = mod._resolve_v1_1_llm_baselines("qwen4-35b-a3b", prof_legacy, None, [], 55.7)
    assert "tg_avg_tok_s" not in b_res["stock"]
    assert b_res["stock"]["tg_tok_s"] == 32.0

    # 5. run_backfill with missing raw samples MUST NOT backfill tg_avg_tok_s from tg_peak_tok_s or swapouts_delta to 0
    syn_repo = tmp_path / "syn_repo"
    pdir = syn_repo / "models/llm/qwen4-35b-a3b/profiles"
    pdir.mkdir(parents=True)
    (syn_repo / "pyproject.toml").write_text("[project]\nname='syn'\n", encoding="utf-8")
    (syn_repo / "models/llm/qwen4-35b-a3b/meta.yaml").write_text(
        yaml.safe_dump({"slug": "qwen4-35b-a3b", "name": "Qwen4", "category": "llm", "min_ram_gb": 16}),
        encoding="utf-8",
    )
    prof_path = pdir / "m4-16g-no-raw.yaml"
    prof_path.write_text(
        yaml.safe_dump(
            {
                "profile_id": "m4-16g-no-raw",
                "chip": "Apple M4 (10-core GPU)",
                "ram_gb": 16,
                "min_ram_gb": 16,
                "macos": "27.2.1",
                "min_macos": "26.4",
                "min_chip": "m4",
                "requires_sudo": False,
                "engine": "Splash v1.8.0",
                "quantization": "GGUF UD-IQ2_XXS",
                "mode": "pure-ram",
                "metrics": {"pp_4k_tok_s": 465.0, "tg_peak_tok_s": 58.3, "peak_wired_gb": 11.6},
                "quality_check": {"passed": True, "summary": "3/3"},
                "recipe": {"launch_cmd": "splash serve --ctx-size 16384"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    empty_tools = tmp_path / "empty_tools"
    empty_tools.mkdir()
    mod.run_backfill(syn_repo, tools_dir=empty_tools, apply_changes=True)
    after = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
    assert "tg_avg_tok_s" not in after["metrics"], "MUST NOT backfill tg_avg_tok_s from tg_peak_tok_s"
    assert after["bench_env"]["swapouts_delta"] is None, "MUST NOT default missing swapouts_delta to 0"


# ==============================================================================
# 3. Repository Data Fixes: Wan2.2 State 2, Stock Baseline Swaps, 8 Machines
# ==============================================================================


def test_wan22_m4_16g_state2_and_m6_16g_state1b_init_swap() -> None:
    m4_doc = yaml.safe_load(
        (REPO_ROOT / "models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml").read_text(encoding="utf-8")
    )
    assert m4_doc["usability_tier"] == "experimental"
    assert m4_doc["recommended"] is False
    assert m4_doc["tier_recommended"] is False
    assert m4_doc["bench_env"]["swapouts_delta"] == 11668
    assert m4_doc["bench_env"]["swap_scope"] == "stage1_umt5"

    m6_doc = yaml.safe_load(
        (REPO_ROOT / "models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml").read_text(encoding="utf-8")
    )
    assert m6_doc["bench_env"]["swapouts_delta"] == 44436
    assert m6_doc["bench_env"]["swap_scope"] == "stage1_umt5"
    assert m6_doc["bench_env"]["swap_phase"] == "init_only"
    assert m6_doc["ablation_steps"][-1]["swapouts"] == 44436
    assert m6_doc["tier_recommended"] is True


def test_stock_baseline_ablation_swapouts_fixed_across_profiles() -> None:
    expected_swaps: dict[str, int | None] = {
        "models/image/flux2-klein-4b/profiles/m4-16g-draw-things-i8x.yaml": 2119657,
        "models/image/flux2-klein-4b/profiles/m6-16g-mflux-2stage-bf16.yaml": 2367479,
        "models/image/flux2-klein-9b/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml": 3110886,
        "models/image/flux2-klein-9b/profiles/m4-16g-mflux-2stage-4bit.yaml": 5116434,
        "models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml": 5630539,
        "models/image/flux2-klein-9b/profiles/m6-16g-mflux-2stage-4bit.yaml": 5173592,
        "models/image/qwen-image-2.1/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml": 432,
        "models/image/qwen-image-2.1/profiles/m4-max-36g-draw-things-i8x.yaml": 252260,
        "models/image/z-image-turbo/profiles/m4-16g-draw-things-i8x.yaml": 6788320,
        "models/image/z-image-turbo/profiles/m4-max-36g-draw-things-i8x.yaml": 2061195,
        "models/image/z-image-turbo/profiles/m6-16g-mflux-2stage-4bit.yaml": 4788735,
        "models/llm/gemma-4-26b-a4b/profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml": 31560,
        "models/llm/qwen4-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml": 3300,
        "models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml": 22260,
        "models/video/wan2.2-t2v-a14b/profiles/m1-max-64g-draw-things-i8x-448p-49f.yaml": 11131508,
        "models/video/wan2.2-t2v-a14b/profiles/m2-max-32g-draw-things-i8x-448p-49f.yaml": 13940056,
        "models/video/wan2.2-t2v-a14b/profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml": 13936959,
        "models/image/flux2-klein-9b/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml": 20,
        "models/image/z-image-turbo/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml": 344,
        "models/llm/qwen3.6-35b-a3b/profiles/m2-max-32g-4bit-fp16-dflash2-q8.yaml": 40,
        "models/image/minimax-h3-image/profiles/m2-max-32g-draw-things-i4x-1k.yaml": None,
        "models/video/minimax-h3/profiles/m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml": None,
        "models/video/minimax-h3/profiles/m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml": None,
    }
    for rel, exp in expected_swaps.items():
        doc = yaml.safe_load((REPO_ROOT / rel).read_text(encoding="utf-8"))
        assert doc["ablation_steps"][0]["swapouts"] == exp, f"{rel}: expected {exp}, got {doc['ablation_steps'][0]['swapouts']}"


def test_all_8_lab_machine_ledgers_have_exact_chassis_mapping() -> None:
    expected = {
        "m4-16g": ("Mac mini", "mac-mini-m4-16gb", "Mac16,10"),
        "m6-16g": ("Mac mini", "mac-mini-m6-16gb", "Mac18,5"),
        "m4-24g": ("Mac mini", "mac-mini-m4-24gb", "Mac16,10"),
        "m4-pro-24g": ("Mac mini", "mac-mini-m4-pro-24gb", None),
        "m2-max-32g": ("Mac Studio", "mac-studio-m2-max-32gb", "Mac14,13"),
        "m4-max-36g": ("Mac Studio", "mac-studio-m4-max-36gb", "Mac16,9"),
        "m1-max-64g": ("Mac Studio", "mac-studio-m1-max-64gb", "Mac13,1"),
        "m5-ultra-256g": ("Mac Studio", "mac-studio-m5-ultra-256gb", None),
    }
    for mid, (chassis, slug, hw_model) in expected.items():
        doc = yaml.safe_load((REPO_ROOT / "machines" / f"{mid}.yaml").read_text(encoding="utf-8"))
        assert doc["chassis"] == chassis
        assert doc["mac_slug"] == slug
        assert doc.get("hw_model") == hw_model


# ==============================================================================
# 4. scripts/audit_data_integrity.py Live & Synthetic Failure Tests
# ==============================================================================


def test_audit_data_integrity_live_repo_clean_and_exact_counts() -> None:
    mod = _load_script("audit_data_integrity")
    rep = mod.audit_repository_integrity(REPO_ROOT)
    assert rep["passed"] is True, f"Integrity errors: {rep['errors']}"
    c = rep["counts"]
    assert c["active_profiles"] >= 245
    assert c["v1_0_profiles"] == 85
    # 142 active v1.1 profiles (6 Batch 2A + 2 qwen3.6 ud-iq1-m + 5 v1.1 gemma-4 mlx-4bit superseded under v2.1 Gate 2)
    assert c["v1_1_profiles"] == 142
    assert c["v1_0_profiles"] + c["v1_1_profiles"] + c["v2_0_profiles"] == c["active_profiles"]
    assert c["missing_bench_env_profiles"] == 85
    assert c["v1_0_recommendations_preserved"] == 34
    assert c["v1_0_recommendations_by_machine"] == {"m4-24g": 8, "m4-pro-24g": 9, "m5-ultra-256g": 17}
    assert c["v1_0_forged_zero_swap"] == 0
    assert c["swap_states"]["zero_swap"] == 140 + c["v2_0_profiles"]
    assert c["swap_states"]["scoped_init_swap"] == 1
    assert c["swap_states"]["scoped_experimental_swap"] == 1
    assert c["swap_states"]["legacy_unstructured"] == 85
    assert c["invalid_swap_profiles"] == 0
    assert c["llm_missing_tg_avg_tok_s"] == 44
    assert c["v1_1_or_v2_llm_missing_tg_avg"] == 0
    assert c["ablation_peak_only_profiles"] == 18
    assert c["ablation_peak_only_steps"] == 53
    assert c["ablation_mixed_metric_conflicts"] == 0
    assert c["ablation_swap_conflicts"] == 0
    assert c["machine_ledgers_total"] >= 8
    assert c["machine_chassis_covered"] == c["machine_ledgers_total"]
    assert c["m4_pro_24g_os_split"] == 14
    assert mod.main(["--repo", str(REPO_ROOT), "--check"]) == 0


def test_audit_data_integrity_catches_conflicts_on_synthetic_repo(tmp_path: Path) -> None:
    mod = _load_script("audit_data_integrity")
    repo = tmp_path / "dirty_repo"
    (repo / "models/llm/demo-llm/profiles").mkdir(parents=True)
    (repo / "machines").mkdir(parents=True)

    # Dirty profile 1: v1.0 with forged swapouts_delta: 0
    (repo / "models/llm/demo-llm/profiles/m4-24g-forged.yaml").write_text(
        yaml.safe_dump(
            {
                "profile_id": "m4-24g-forged",
                "bench_spec_version": "1.0",
                "chip": "Apple M4 (10-core GPU)",
                "ram_gb": 24,
                "bench_env": {"swapouts_delta": 0},
                "metrics": {"pp_4k_tok_s": 400.0, "tg_peak_tok_s": 50.0},
            }
        ),
        encoding="utf-8",
    )
    # Dirty profile 2: v1.1 with stock_baseline swapouts: 0 contradicting summary swap=3,300
    (repo / "models/llm/demo-llm/profiles/m4-16g-conflict.yaml").write_text(
        yaml.safe_dump(
            {
                "profile_id": "m4-16g-conflict",
                "bench_spec_version": "1.1",
                "chip": "Apple M4 (10-core GPU)",
                "ram_gb": 16,
                "bench_env": {"swapouts_delta": 0},
                "metrics": {"pp_4k_tok_s": 400.0, "tg_avg_tok_s": 50.0},
                "ablation_steps": [
                    {
                        "step": "1. Stock",
                        "layer": "stock",
                        "public_stage_key": "stock_baseline",
                        "summary": "llama.cpp baseline (swap=3,300; stock fails)",
                        "tg_avg_tok_s": 30.0,
                        "swapouts": 0,
                    },
                    {
                        "step": "2. Opt",
                        "layer": "m2m_opt",
                        "public_stage_key": "speculative_decoding",
                        "summary": "tuned",
                        "tg_avg_tok_s": 50.0,
                        "swapouts": 0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Dirty machine ledger missing chassis & mac_slug
    (repo / "machines/m4-16g.yaml").write_text(
        yaml.safe_dump({"machine_id": "m4-16g", "chip": "Apple M4", "ram_gb": 16}),
        encoding="utf-8",
    )

    rep = mod.audit_repository_integrity(repo)
    assert rep["passed"] is False
    assert rep["counts"]["v1_0_forged_zero_swap"] == 1
    assert rep["counts"]["ablation_swap_conflicts"] == 1
    assert rep["counts"]["machine_missing_chassis"] == 1
    assert mod.main(["--repo", str(repo), "--check"]) == 1


# ==============================================================================
# 4. XNU rusage_info_v6 Kernel Peak, Interval Reset, Compressor & DiskIO Audit
# ==============================================================================


def test_rusage_v6_kernel_peak_compressor_delta_and_diskio() -> None:
    import os
    import platform
    from model2metal.bench import list_process_tree_pids, read_pid_rusage_v6, reset_pid_footprint_interval

    # Invalid PID must never fabricate zero
    bad = read_pid_rusage_v6(-5)
    assert bad["valid"] is False
    assert bad["ri_phys_footprint"] is None

    # On Darwin, live syscalls on our own PID + a spawned child MUST succeed (P0-1 regression)
    if platform.system() == "Darwin":
        live = read_pid_rusage_v6(os.getpid())
        assert live["valid"] is True
        assert live["flavor"] in (4, 6)
        assert live["ri_phys_footprint"] > 0
        assert live["ri_lifetime_max_phys_footprint"] >= live["ri_phys_footprint"]
        assert reset_pid_footprint_interval(os.getpid()) is True
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2.0)"])
        try:
            tree_pids = list_process_tree_pids(os.getpid())
            assert os.getpid() in tree_pids
            assert child.pid in tree_pids, f"Child PID {child.pid} missing from {tree_pids}"
        finally:
            child.terminate()
            child.wait(timeout=3.0)

        # Verify wait_pid_without_reaping (siginfo_t.si_pid offset=12) captures zombie rusage in <1s
        import time as _t
        from model2metal.bench.sampler import wait_pid_without_reaping

        short_child = subprocess.Popen([sys.executable, "-c", "import time; a = bytearray(8*1024*1024); time.sleep(0.05)"])
        try:
            t0 = _t.monotonic()
            waited = wait_pid_without_reaping(short_child.pid, 3.0)
            elapsed = _t.monotonic() - t0
            assert waited is True and elapsed < 1.5, f"wait_pid_without_reaping failed: waited={waited}, elapsed={elapsed:.2f}s"
            zombie_ru = read_pid_rusage_v6(short_child.pid)
            assert zombie_ru["valid"] is True and zombie_ru["ri_lifetime_max_phys_footprint"] > 0
        finally:
            short_child.wait(timeout=3.0)

    # Sub-250ms spike caught by ri_interval_max_phys_footprint + compressor_delta_mb + diskio
    gib = 1024 ** 3
    vm_samples = iter(
        [
            {
                "valid": True,
                "page_size": 16384,
                "wired_bytes": 10_000_000_000,
                "wired_gb": 10.0,
                "swapouts": 0,
                "pageouts": 0,
                "compressed_bytes": 100 * 1024 * 1024,
            },
            {
                "valid": True,
                "page_size": 16384,
                "wired_bytes": 12_000_000_000,
                "wired_gb": 12.0,
                "swapouts": 0,
                "pageouts": 0,
                "compressed_bytes": 356 * 1024 * 1024,  # +256 MiB spike
            },
        ]
    )
    last_vm = {
        "valid": True,
        "page_size": 16384,
        "wired_bytes": 11_000_000_000,
        "wired_gb": 11.0,
        "swapouts": 0,
        "pageouts": 0,
        "compressed_bytes": 150 * 1024 * 1024,
    }
    reset_calls: list[int] = []
    call_idx = {"n": 0}

    def _rusage(pid: int) -> dict[str, Any]:
        call_idx["n"] += 1
        if pid == 100:
            # Parent has a short interval spike (9.5 GiB) higher than instantaneous tree sum (8.0 GiB)
            return {
                "valid": True,
                "pid": pid,
                "ri_phys_footprint": int(5.0 * gib),
                "ri_interval_max_phys_footprint": int(9.5 * gib) if call_idx["n"] > 2 else int(5.0 * gib),
                "ri_lifetime_max_phys_footprint": int(14.0 * gib),  # stale pre-reset lifetime must NOT dominate!
                "ri_diskio_bytesread": 200 * 1024 * 1024 if call_idx["n"] > 2 else 100 * 1024 * 1024,
            }
        # Child worker contributes 3.0 GiB instantaneous + 50 MiB read from baseline 0
        return {
            "valid": True,
            "pid": pid,
            "ri_phys_footprint": int(3.0 * gib),
            "ri_interval_max_phys_footprint": int(3.0 * gib),
            "ri_lifetime_max_phys_footprint": int(3.0 * gib),
            "ri_diskio_bytesread": 50 * 1024 * 1024,
        }

    s = WiredMemorySampler(
        pid=100,
        interval_s=0.05,
        rusage_interval_s=0.02,
        vm_stat_fn=lambda: next(vm_samples, last_vm),
        rss_fn=lambda _p: 2.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        rusage_fn=_rusage,
        tree_pids_fn=lambda root: [100] if call_idx["n"] == 0 else [100, 101],
        reset_interval_fn=lambda p: (reset_calls.append(p) or True),
    )
    with s:
        import time

        time.sleep(0.06)
    snap = s.snapshot()
    assert 100 in reset_calls
    assert snap["valid"] is True
    assert snap["rusage_valid"] is True
    assert snap["compressor_delta_mb"] == pytest.approx(256.0, abs=0.01)
    assert snap["base_wired_bytes"] == 10_000_000_000
    assert snap["peak_wired_bytes"] == 12_000_000_000
    # max(tree_sum=8.0 GiB, interval_max=9.5 GiB) == 9.5 GiB (NOT stale lifetime 14.0 GiB)
    assert snap["peak_true_footprint_bytes"] == int(9.5 * gib)
    assert snap["peak_true_footprint_gib"] == pytest.approx(9.5, abs=1e-3)
    assert snap["max_pid_lifetime_footprint_bytes"] == int(14.0 * gib)
    # Parent delta (200 - 100 = 100 MiB) + newly spawned child 101 (50 - 0 = 50 MiB) = 150 MiB
    assert snap["diskio_bytesread_delta"] == 150 * 1024 * 1024
    assert snap["gen_disk_read_mb_s"] > 0.0

    # reset_peak() clears previous peaks & triggers interval reset again
    reset_calls.clear()
    s.reset_peak()
    assert 100 in reset_calls
