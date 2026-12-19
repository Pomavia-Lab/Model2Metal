"""Tests for Model2Metal schema validation, registry loading, CLI commands, and quality utils."""
from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

from model2metal import cli
from model2metal.bench.quality import STANDARD_LLM_CHECKS, inspect_wav_stats
from model2metal.hardware import WIRED_TABLE_MB, recommend_wired_limits_mb
from model2metal.registry import find_repo_root, load_registry, validate_repository
from model2metal.roofline import compute_profile_roofline, compute_three_point_ruler
from model2metal.schema import classify_usability_tier, validate_meta, validate_profile


def test_repository_validates_cleanly() -> None:
    repo = find_repo_root()
    records, errs = validate_repository(repo)
    assert errs == [], f"Unexpected validation errors: {errs}"
    assert len(records) >= 16
    assert sum(len(r.profiles) for r in records) >= 25


def test_all_referenced_scripts_exist() -> None:
    repo = find_repo_root()
    for rec in load_registry(repo):
        for prof in rec.profiles:
            script_rel = prof.get("recipe", {}).get("script")
            if script_rel:
                assert (repo / script_rel).is_file(), f"Missing script {script_rel} in {prof['_file']}"


def test_schema_rejects_invalid_meta_and_profile() -> None:
    bad_meta = {
        "slug": "wrong-slug",
        "name": "Test Model",
        "category": "invalid-cat",
        "family": "Test",
        "source_repo": "org/model",
        "license": "Apache-2.0",
        "min_ram_gb": 4,
        "summary": "leaks z1_relpath internal field",
    }
    errs = validate_meta(bad_meta, Path("models/llm/demo-model/meta.yaml"))
    assert any("match directory name" in e for e in errs)
    assert any("invalid category" in e for e in errs)
    assert any("min_ram_gb" in e for e in errs)
    assert any("forbidden internal identifier" in e for e in errs)

    bad_profile = {
        "profile_id": "mismatch-id",
        "chip": "Apple M4 Max",
        "ram_gb": 128,
        "engine": "oMLX",
        "quantization": "4-bit",
        "mode": "unknown-mode",
        "verified_date": "2026/12/05",
        "metrics": {"peak_wired_gb": 50.0},
        "quality_check": {"passed": "yes", "summary": ""},
        "recipe": {},
        "notes": "connect to 10.61.12.2",
    }
    perrs = validate_profile(bad_profile, "llm", Path("models/llm/demo/profiles/m4-max-128g.yaml"))
    assert any("match filename stem" in e for e in perrs)
    assert any("invalid mode" in e for e in perrs)
    assert any("YYYY-MM-DD" in e for e in perrs)
    assert any("pp_*" in e for e in perrs)
    assert any("quality_check" in e for e in perrs)
    assert any("recipe must provide" in e for e in perrs)
    assert any("forbidden internal identifier" in e for e in perrs)


def test_hardware_wired_limits_table_and_fallback() -> None:
    for ram_gb, (lim, lwm) in WIRED_TABLE_MB.items():
        assert 0 < lwm < lim < ram_gb * 1024
        assert recommend_wired_limits_mb(ram_gb) == (lim, lwm)
    # Non-table RAM tier uses conservative fallback
    lim80, lwm80 = recommend_wired_limits_mb(80)
    assert 0 < lwm80 < lim80 < 80 * 1024


def test_cli_subcommands(capsys, recipe_service) -> None:
    assert cli.main(["validate"]) == 0
    assert "VALIDATION OK" in capsys.readouterr().out

    assert cli.main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) >= 16
    assert any(item["slug"] == "minimax-h3" for item in data)

    assert cli.main(["recommend", "--ram", "256"]) == 0
    rec_out = capsys.readouterr().out
    assert "deepseek-v4.1-flash" in rec_out

    assert cli.main(["recommend", "--ram", "32", "--show-all"]) == 0
    rec32_out = capsys.readouterr().out
    assert "Requires more Unified Memory" in rec32_out

    assert cli.main(["show", "minimax-h3", "--ram", "256"]) == 0
    show_out = capsys.readouterr().out
    assert "MiniMax-H3" in show_out
    assert "models/video/minimax-h3/run.py" in show_out

    assert cli.main(["show", "does-not-exist"]) == 1
    capsys.readouterr()

    assert cli.main(["sys-tune", "--ram", "256"]) == 0
    tune_out = capsys.readouterr().out
    assert "iogpu.wired_limit_mb=249036" in tune_out
    assert "iogpu.wired_lwm_mb=240844" in tune_out

    assert cli.main(["leaderboard", "--check"]) == 0
    capsys.readouterr()
    repo = find_repo_root()
    assert (repo / "CONTRIBUTORS.md").is_file()
    assert "Pomavia Lab" in (repo / "CONTRIBUTORS.md").read_text(encoding="utf-8")
    assert (repo / "MATRIX.md").is_file()
    matrix_txt = (repo / "MATRIX.md").read_text(encoding="utf-8")
    assert "M4/M5 Max · 128G" in matrix_txt
    assert "Qwen4-35B-A3B" in matrix_txt
    assert "Three-Point Baseline Ruler" in matrix_txt
    for rm_name, expected_badge in (("README.md", "_Configs-orange.svg"), ("README.zh-CN.md", "_套配置-orange.svg")):
        rm_txt = (repo / rm_name).read_text(encoding="utf-8")
        for key in ("BADGES", "WHATS_NEW", "HEADLINES", "HW_MATRIX_SUMMARY"):
            assert f"<!-- M2M:{key}:START -->" in rm_txt
            assert f"<!-- M2M:{key}:END -->" in rm_txt
        assert "Apple M4 Pro" in rm_txt
        assert "Apple M4 · 24 GB" in rm_txt
        assert expected_badge in rm_txt

    assert cli.main(["deploy", "qwen3.6-35b-a3b", "--cn", "--dry-run"]) == 0
    dp_out = capsys.readouterr().out
    assert "hf-mirror.com" in dp_out


def test_quality_checks_and_wav_inspector(tmp_path: Path) -> None:
    assert len(STANDARD_LLM_CHECKS) == 3

    clean_wav = tmp_path / "clean.wav"
    sr = 32000
    nframes = sr  # 1.0s stereo
    samples = []
    for i in range(nframes):
        val = int(round(0.2 * 32767 * math.sin(2.0 * math.pi * 440.0 * i / sr)))
        samples.extend((val, val))
    with wave.open(str(clean_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    stats = inspect_wav_stats(str(clean_wav))
    assert stats["sample_rate"] == 32000
    assert stats["channels"] == 2
    assert stats["duration_s"] == 1.0
    assert 0.10 < float(stats["rms"]) < 0.20
    assert stats["clipped"] is False

    clipped_wav = tmp_path / "clipped.wav"
    loud = [32767 if (i % 2 == 0) else -32767 for i in range(sr)]
    with wave.open(str(clipped_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(loud)}h", *loud))

    cstats = inspect_wav_stats(str(clipped_wav))
    assert cstats["clipped"] is True


def test_mcp_server_jsonrpc_and_tools(tmp_path: Path, recipe_service) -> None:
    from model2metal.mcp_server import handle_jsonrpc_message

    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "model2metal-mcp"
    guidance = init_resp["result"]["instructions"]
    assert "Pomavia Lab" in guidance and "once per conversation" in guidance
    assert "m2m_get_model_recipe" in guidance and "profile_id" in guidance
    assert "https://model2metal.dev/?utm_source=m2m_mcp&utm_medium=auth_prompt#account" in guidance

    tools_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp and len(tools_resp["result"]["tools"]) == 7
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert "m2m_verify_deployment" in tool_names

    rec_resp = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "m2m_recommend_models", "arguments": {"ram_gb": 128}},
    })
    assert rec_resp and rec_resp["result"]["isError"] is False
    rec_data = json.loads(rec_resp["result"]["content"][0]["text"])
    assert rec_data["runnable_count"] >= 8
    assert all(
        m["benchmark_url"] == f"https://model2metal.dev/models/{m['slug']}/?utm_source=m2m_mcp&utm_medium=mcp_link"
        for m in rec_data["models"]
    )
    assert any(m["verified_by"] == "Pomavia Lab" and m["verified_date"] for m in rec_data["models"])
    assert all(m["huggingface_url"].startswith("https://huggingface.co/") for m in rec_data["models"])

    dl_dry = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "m2m_download_model", "arguments": {"slug": "qwen3.6-35b-a3b", "dest_dir": str(tmp_path / "qwen"), "execute": False}},
    })
    assert dl_dry and dl_dry["result"]["isError"] is False

    setup_resp = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "m2m_setup_optimized_runner", "arguments": {"slug": "deepseek-v4.1-flash", "ram_gb": 256, "model_dir": str(tmp_path / "ds")}},
    })
    assert setup_resp and setup_resp["result"]["isError"] is False
    assert (tmp_path / "ds" / ".metadata_never_index").is_file()
    assert (tmp_path / "ds" / "m2m_omlx_recipe.txt").is_file()
    assert (tmp_path / "ds" / "run_m2m_optimized.sh").is_file()


def test_beat_this_speed_cli_and_pr_judge(capsys) -> None:
    import sys
    from model2metal.cli import main as cli_main

    rc = cli_main(["challenge", "glm-5.3", "--by", "@alice", "--ram", "256", "--tg", "52.8", "--pp", "420.0", "--wired", "248.0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ELIGIBLE TO CLAIM RECORD" in out
    assert "contributor: '@alice'" in out

    repo = find_repo_root()
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    import verify_challenge_pr  # type: ignore

    verdict = verify_challenge_pr.evaluate_candidate(
        repo,
        repo / "models" / "llm" / "glm-5.3" / "profiles" / "m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml",
    )
    assert verdict["schema_ok"] is True
    assert verdict["beats_record"] is True
    assert verdict["auto_merge_eligible"] is True
    assert verdict["delta_pct"] >= 100.0


def test_usability_tier_gate_and_experimental_isolation() -> None:
    def _mk_prof(cat: str, metrics: dict, **extra) -> dict:
        base = {
            "profile_id": "m4-16g-demo",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "engine": "Splash v1.8.0",
            "quantization": "UD-IQ2_XXS",
            "mode": "pure-ram",
            "recommended": False,
            "tier_recommended": False,
            "role_tag": "low-ram",
            "metrics": metrics,
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "splash serve --model demo"},
        }
        base.update(extra)
        return base

    # LLM thresholds: smooth / usable / experimental / unusable (both TG and PP@4K)
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 300.0, "tg_peak_tok_s": 45.0}))["tier"] == "smooth"
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 120.0, "tg_peak_tok_s": 22.0}))["tier"] == "usable"
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 120.0, "tg_peak_tok_s": 10.5}))["tier"] == "experimental"
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 40.0, "tg_peak_tok_s": 25.0}))["tier"] == "experimental"
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 200.0, "tg_peak_tok_s": 5.5}))["tier"] == "unusable"
    assert classify_usability_tier("llm", _mk_prof("llm", {"pp_4k_tok_s": 20.0, "tg_peak_tok_s": 18.0}))["tier"] == "unusable"

    # Image & Video thresholds
    assert classify_usability_tier("image", _mk_prof("image", {"gen_s": 30.0}))["tier"] == "smooth"
    assert classify_usability_tier("image", _mk_prof("image", {"gen_s": 120.0}))["tier"] == "usable"
    assert classify_usability_tier("image", _mk_prof("image", {"gen_s": 210.0}))["tier"] == "experimental"
    assert classify_usability_tier("image", _mk_prof("image", {"gen_s": 350.0}))["tier"] == "unusable"

    assert classify_usability_tier("video", _mk_prof("video", {"gen_s": 150.0}))["tier"] == "smooth"
    assert classify_usability_tier("video", _mk_prof("video", {"gen_s": 730.2}))["tier"] == "usable"
    assert classify_usability_tier("video", _mk_prof("video", {"gen_s": 1453.9}))["tier"] == "experimental"
    assert classify_usability_tier("video", _mk_prof("video", {"gen_s": 2512.3}))["tier"] == "unusable"

    # Schema hard rejects unusable profiles
    unusable_errs = validate_profile(
        _mk_prof("video", {"gen_s": 2500.0}),
        "video",
        Path("models/video/demo/profiles/m4-16g-demo.yaml"),
    )
    assert any("minimum usability gate" in e for e in unusable_errs)

    # Schema blocks experimental profiles from recommended / tier_recommended / daily-best
    bad_exp = _mk_prof(
        "image",
        {"gen_s": 195.0},
        recommended=True,
        tier_recommended=True,
        role_tag="daily-best",
    )
    exp_errs = validate_profile(bad_exp, "image", Path("models/image/demo/profiles/m4-16g-demo.yaml"))
    assert any("recommended=true" in e for e in exp_errs)
    assert any("tier_recommended=true" in e for e in exp_errs)
    assert any("daily-best" in e for e in exp_errs)

    # Properly isolated experimental profile passes validation
    good_exp = _mk_prof("image", {"gen_s": 195.0}, role_tag="experimental")
    assert validate_profile(good_exp, "image", Path("models/image/demo/profiles/m4-16g-demo.yaml")) == []


def test_baseline_schema_and_three_point_ruler() -> None:
    good_llm = {
        "profile_id": "m5-ultra-256g-demo",
        "chip": "Apple M5 Ultra (80-core GPU)",
        "ram_gb": 256,
        "engine": "oMLX 0.8.6rc1",
        "quantization": "4-bit",
        "mode": "pure-ram",
        "metrics": {"pp_4k_tok_s": 5000.0, "tg_peak_tok_s": 200.0},
        "baseline": {
            "tg_tok_s": 100.0,
            "pp_tok_s": 2500.0,
            "pp_context": "4K",
            "peak_wired_gb": 40.0,
            "source": "oMLX stock load",
        },
        "quality_check": {"passed": True, "summary": "3/3 pass"},
        "recipe": {"launch_cmd": "omlx serve"},
    }
    assert validate_profile(good_llm, "llm", Path("models/llm/demo/profiles/m5-ultra-256g-demo.yaml")) == []

    bad_llm = dict(good_llm, baseline={"tg_tok_s": -5.0, "source": ""})
    perrs = validate_profile(bad_llm, "llm", Path("models/llm/demo/profiles/m5-ultra-256g-demo.yaml"))
    assert any("baseline.source" in e for e in perrs)
    assert any("baseline.tg_tok_s" in e for e in perrs)

    bad_img = {
        "profile_id": "m5-ultra-256g-img",
        "chip": "Apple M5 Ultra (80-core GPU)",
        "ram_gb": 256,
        "engine": "mflux 0.24.0",
        "quantization": "8-bit",
        "mode": "pure-ram",
        "metrics": {"gen_s": 5.0},
        "baseline": {"gen_s": 0, "source": "stock"},
        "quality_check": {"passed": True, "summary": "visual pass"},
        "recipe": {"launch_cmd": "mflux"},
    }
    ierrs = validate_profile(bad_img, "image", Path("models/image/demo/profiles/m5-ultra-256g-img.yaml"))
    assert any("baseline.gen_s" in e for e in ierrs)

    repo = find_repo_root()
    with_baseline = 0
    for rec in load_registry(repo):
        for p in rec.profiles:
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            tp = compute_three_point_ruler(rec.category, p, rf, rec.meta)
            if tp["has_baseline"]:
                with_baseline += 1
            if rec.category in ("llm", "vlm"):
                assert tp["ceiling_val"] >= tp["tuned_val"], f"{rec.slug}/{p['profile_id']} ceiling < tuned"
            else:
                assert 0 < tp["ceiling_val"] <= tp["tuned_val"], f"{rec.slug}/{p['profile_id']} floor > tuned"
    assert with_baseline >= 30


def test_readme_marker_injection_and_drift_detection() -> None:
    import sys
    import pytest

    repo = find_repo_root()
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    import build_leaderboard  # type: ignore

    records = load_registry(repo)
    sections_en = build_leaderboard.build_readme_sections(records, "en")
    sections_zh = build_leaderboard.build_readme_sections(records, "zh")
    total_profiles = sum(len(r.profiles) for r in records)
    assert f"{total_profiles}_Configs" in sections_en["BADGES"]
    assert f"{total_profiles}_套配置" in sections_zh["BADGES"]

    readme_en = (repo / "README.md").read_text(encoding="utf-8")
    once = build_leaderboard.inject_readme_sections(readme_en, sections_en, "README.md")
    twice = build_leaderboard.inject_readme_sections(once, sections_en, "README.md")
    assert once == twice == readme_en.replace("\r\n", "\n")

    tampered = readme_en.replace(f"{total_profiles}_Configs", "1_Configs")
    assert tampered != once
    healed = build_leaderboard.inject_readme_sections(tampered, sections_en, "README.md")
    assert healed == once

    missing_marker = readme_en.replace("<!-- M2M:WHATS_NEW:START -->", "")
    with pytest.raises(ValueError, match="WHATS_NEW"):
        build_leaderboard.inject_readme_sections(missing_marker, sections_en, "README.md")


def test_community_base_ci_license_and_m1_m6_roofline() -> None:
    import sys
    from model2metal.roofline import CHIP_HARDWARE_CEILINGS, resolve_chip_ceilings

    repo = find_repo_root()
    # 1. Standard full Apache-2.0 LICENSE text so GitHub Licensee identifies Apache-2.0
    lic_txt = (repo / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic_txt and "Version 2.0, January 2004" in lic_txt
    assert "APPENDIX: How to apply the Apache License to your work." in lic_txt
    assert len(lic_txt.splitlines()) >= 195

    # 2. Active GitHub Actions CI & Hardware Request Issue Template
    assert (repo / ".github" / "workflows" / "ci.yml").is_file()
    assert not (repo / "scripts" / "ci-workflow.yml").exists()
    assert (repo / ".github" / "ISSUE_TEMPLATE" / "request-mac-hardware.yml").is_file()
    assert (repo / ".github" / "ISSUE_TEMPLATE" / "config.yml").is_file()
    assert "/discussions" not in (repo / ".github" / "ISSUE_TEMPLATE" / "config.yml").read_text(encoding="utf-8")

    # 3. Complete M1-M6 hardware ceilings (all 20 families)
    assert len(CHIP_HARDWARE_CEILINGS) == 20
    expected_bws = {
        "Apple M1 (8-core GPU)": 68.25,
        "Apple M2 (10-core GPU)": 100.0,
        "Apple M3 (10-core GPU)": 100.0,
        "Apple M4 (10-core GPU)": 120.0,
        "Apple M3 Pro (18-core GPU)": 150.0,
        "Apple M2 Pro (19-core GPU)": 200.0,
        "Apple M1 Pro (16-core GPU)": 200.0,
        "Apple M4 Pro (16-core GPU)": 273.0,
        "Apple M1 Max (32-core GPU)": 400.0,
        "Apple M2 Max (38-core GPU)": 400.0,
        "Apple M3 Max (40-core GPU)": 400.0,
        "Apple M1 Ultra (64-core GPU)": 800.0,
        "Apple M5 Ultra (80-core GPU)": 1228.0,
    }
    for chip_name, bw in expected_bws.items():
        got_bw, got_tf = resolve_chip_ceilings(chip_name)
        assert got_bw == bw and got_tf > 0, (chip_name, got_bw, got_tf)

    # 4. MATRIX.md 16-18G bracket routing & CI badge in README
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    import build_leaderboard  # type: ignore

    assert build_leaderboard._profile_bracket_id({"chip": "Apple M4 (10-core GPU)", "ram_gb": 16}) == "tier_16"
    assert build_leaderboard._profile_bracket_id({"chip": "Apple M3 Pro (14-core GPU)", "ram_gb": 18}) == "tier_16"
    assert "M1–M6 · 16–18G" in (repo / "MATRIX.md").read_text(encoding="utf-8")
    assert "actions/workflows/ci.yml/badge.svg" in (repo / "README.md").read_text(encoding="utf-8")
    assert "actions/workflows/ci.yml/badge.svg" in (repo / "README.zh-CN.md").read_text(encoding="utf-8")


def test_package_version_synced_across_pyproject_cli_and_mcp(capsys) -> None:
    import re
    import pytest
    import model2metal
    from model2metal import cli, mcp_server

    repo = find_repo_root()
    pyproject_txt = (repo / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_txt, re.M)
    assert m is not None
    pyproject_ver = m.group(1)

    assert pyproject_ver == "0.3.0"
    assert model2metal.__version__ == pyproject_ver

    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert f"m2m {pyproject_ver}" in capsys.readouterr().out

    init_resp = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["version"] == pyproject_ver

