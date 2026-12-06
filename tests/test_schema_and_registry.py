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
from model2metal.schema import validate_meta, validate_profile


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


def test_cli_subcommands(capsys) -> None:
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

    assert cli.main(["show", "minimax-h3"]) == 0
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


def test_multilingual_seo_site_builder(tmp_path: Path) -> None:
    import sys
    repo = find_repo_root()
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    import build_site  # type: ignore

    out = tmp_path / "site"
    build_site.build_site(out)

    assert (out / "index.html").is_file()
    assert (out / "models" / "index.html").is_file()
    assert (out / "mac" / "index.html").is_file()
    assert (out / "mcp" / "index.html").is_file()
    assert not (out / "curves" / "index.html").exists()
    assert not (out / "laws" / "index.html").exists()
    assert (out / "zh-cn" / "index.html").is_file()
    assert (out / "zh-cn" / "models" / "index.html").is_file()
    assert "WorkBuddy" in (out / "zh-cn" / "mcp" / "index.html").read_text(encoding="utf-8")
    assert (out / "ai").is_file()
    assert (out / "ja" / "index.html").is_file()
    assert (out / "ar" / "index.html").is_file()
    assert (out / "models" / "deepseek-v4.1-flash" / "index.html").is_file()
    assert (out / "mac" / "mac-studio-m5-ultra-256gb" / "index.html").is_file()
    models_html = (out / "models" / "index.html").read_text(encoding="utf-8")
    assert "https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp" in models_html
    assert 'id="bench-llm"' in models_html
    assert 'id="bench-image"' in models_html
    assert 'id="bench-video"' in models_html
    assert 'data-cat="all"' not in models_html
    assert 'data-sort="pp"' in models_html
    assert 'data-sort="tg"' in models_html
    assert 'data-sort="gens"' in models_html
    assert 'id="chipStrip"' in models_html
    assert 'id="variantStrip"' in models_html
    assert 'data-mchip="m5-ultra"' in models_html
    assert 'data-ram="36"' in models_html
    assert "enforceHwConstraints" in models_html

    mac_index_html = (out / "mac" / "index.html").read_text(encoding="utf-8")
    assert 'class="lab-badge"' in mac_index_html
    assert 'id="chipFilterRow"' in mac_index_html
    assert 'id="chipArchNote"' in mac_index_html

    from site_src.catalog_data import CHIP_SPECS
    spec_map = {v["id"]: v["valid_rams"] for c in CHIP_SPECS for v in c["variants"]}
    assert spec_map["m6-12c"] == [16, 24, 32]
    assert spec_map["m4max-32c"] == [36]
    assert spec_map["m5max-32c"] == [36]
    assert 512 not in spec_map["m5u-64c"] and 512 in spec_map["m5u-80c"]
    assert 512 not in spec_map["m3u-60c"] and 512 in spec_map["m3u-80c"]
    assert 32 not in spec_map["m4-8c"] and 32 in spec_map["m4-10c"]
    assert 192 in spec_map["m2u-76c"] and 192 not in spec_map["m5u-80c"]
    assert "Mac mini (M5)" not in mac_index_html
    assert "Mac mini (M6)" in mac_index_html

    mac_seo_html = (out / "mac" / "mac-studio-m5-ultra-256gb" / "index.html").read_text(encoding="utf-8")
    assert "Large Language Models (LLM)" in mac_seo_html
    assert "Image Generation" in mac_seo_html
    assert "Video Generation" in mac_seo_html
    assert 'data-sort="pp"' in mac_seo_html
    assert 'data-sort="tg"' in mac_seo_html
    assert 'class="lab-badge' in mac_seo_html
    assert (out / "api" / "registry.json").is_file()
    assert (out / "sitemap.xml").is_file()
    assert (out / "robots.txt").is_file()
    assert (out / "llms.txt").is_file()
    assert (out / "tune.sh").is_file()


def test_mcp_server_jsonrpc_and_tools(tmp_path: Path) -> None:
    from model2metal.mcp_server import handle_jsonrpc_message

    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "model2metal-mcp"

    tools_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp and len(tools_resp["result"]["tools"]) == 6

    rec_resp = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "m2m_recommend_models", "arguments": {"ram_gb": 128}},
    })
    assert rec_resp and rec_resp["result"]["isError"] is False
    rec_data = json.loads(rec_resp["result"]["content"][0]["text"])
    assert rec_data["runnable_count"] >= 8
    assert all(m["huggingface_url"].startswith("https://huggingface.co/") for m in rec_data["models"])

    dl_dry = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "m2m_download_model", "arguments": {"slug": "qwen3.6-35b-a3b", "dest_dir": str(tmp_path / "qwen"), "execute": False}},
    })
    assert dl_dry and dl_dry["result"]["isError"] is False

    setup_resp = handle_jsonrpc_message({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "m2m_setup_optimized_runner", "arguments": {"slug": "deepseek-v4.1-flash", "model_dir": str(tmp_path / "ds")}},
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
    assert verdict["delta_pct"] > 1000.0



