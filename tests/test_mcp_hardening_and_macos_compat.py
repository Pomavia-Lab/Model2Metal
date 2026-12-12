"""Regression tests for macOS/chip/disk/Metal constraints, multi-objective recommendation,
deferred auto-pull download status, zero-sudo sys-tune, m2m_verify_deployment, and wheel catalog packaging.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from model2metal import mcp_server
from model2metal.engines import clamp_splash_max_memory, infer_engine_id, resolve_profile_weights
from model2metal.hardware import HostHardware, chip_generation, is_chip_at_least, is_macos_at_least
from model2metal.registry import find_repo_root, load_registry


def test_version_and_chip_helpers() -> None:
    assert is_macos_at_least("26.4", "26.4") is True
    assert is_macos_at_least("27.2.1", "26.4") is True
    assert is_macos_at_least("26.3.1", "26.4") is False
    assert is_macos_at_least("15.5", "26.4") is False
    assert is_macos_at_least("15.0", "14.0") is True
    assert is_macos_at_least("unknown", "26.4") is None

    assert chip_generation("Apple M4 Pro (16-core GPU)") == 4
    assert chip_generation("m1-max") == 1
    assert chip_generation("m6") == 6
    assert is_chip_at_least("m2-max", "m3") is False
    assert is_chip_at_least("m3", "m3") is True
    assert is_chip_at_least("m4", "m3") is True


def test_all_148_profiles_have_explicit_os_chip_sudo_and_valid_weights() -> None:
    records = load_registry()
    total = 0
    for rec in records:
        for p in rec.profiles:
            total += 1
            assert p.get("min_macos"), (rec.slug, p["profile_id"])
            assert p.get("min_chip"), (rec.slug, p["profile_id"])
            assert isinstance(p.get("requires_sudo"), bool), (rec.slug, p["profile_id"])
            eid = infer_engine_id(p["engine"], p["recipe"])
            if eid == "splash":
                assert p["min_macos"] == "26.4"
                assert p["min_chip"] == "m3"
            elif eid == "llama.cpp":
                assert p["min_macos"] == "14.0"
                assert p["min_chip"] == "m1"
                # Every compat GGUF profile must narrow allow_patterns so download skips unrelated quants
                if p.get("role_tag") == "compat":
                    w = resolve_profile_weights(rec.meta, p)
                    assert w["hf_repo"].endswith("-GGUF"), (rec.slug, p["profile_id"], w)
                    assert w["allow_patterns"], (rec.slug, p["profile_id"], w)
    assert total >= 148


def test_macos15_and_m2_filter_out_splash_and_select_compat_profiles() -> None:
    # M4 24 GB on macOS 15.5 with 51 GB free disk: must NEVER recommend Splash; must pick llama.cpp compat / oMLX
    res15 = mcp_server.call_tool_impl(
        "m2m_recommend_models",
        {
            "ram_gb": 24,
            "chip": "m4",
            "macos_version": "15.5",
            "free_disk_gb": 51.0,
            "include_incompatible": True,
        },
    )
    by_slug = {m["slug"]: m for m in res15["models"]}
    assert "qwen4-35b-a3b" in by_slug
    assert by_slug["qwen4-35b-a3b"]["profile_id"] == "m4-24g-llamacpp-ud-q2-k-xl"
    assert by_slug["qwen4-35b-a3b"]["min_macos"] == "14.0"
    assert "splash" not in by_slug["qwen4-35b-a3b"]["profile_id"]
    assert by_slug["qwen3.6-35b-a3b"]["profile_id"] == "m4-24g-llamacpp-ud-q2-k-xl"
    assert by_slug["gemma-4-26b-a4b"]["min_macos"] == "15.0"
    # No returned profile anywhere may require macOS > 15.5
    for m in res15["models"]:
        assert is_macos_at_least("15.5", m["min_macos"]) is True, m
        for cand in m["available_profiles"]:
            assert is_macos_at_least("15.5", cand["min_macos"]) is True, cand
    assert res15["upgrade_hints"]
    assert res15["host_constraints"]["macos_version"] == "15.5"
    assert res15["host_constraints"]["free_disk_gb"] == 51.0

    # Apple M2 24 GB even on macOS 27.2 must NEVER get Splash (Splash requires M3+)
    res_m2 = mcp_server.call_tool_impl(
        "m2m_recommend_models",
        {"ram_gb": 24, "chip": "m2", "macos_version": "27.2.1"},
    )
    for m in res_m2["models"]:
        assert is_chip_at_least("m2", m["min_chip"]) is True, m
        assert "splash" not in m["profile_id"]


def test_multi_objective_recommendation_exposes_4bit_quality_and_keeps_privacy() -> None:
    # Balanced vs quality priority on M4 24 GB (macOS 27.2.1)
    bal = mcp_server.call_tool_impl(
        "m2m_recommend_models",
        {"ram_gb": 24, "chip": "m4", "macos_version": "27.2.1", "priority": "balanced"},
    )
    qual = mcp_server.call_tool_impl(
        "m2m_recommend_models",
        {"ram_gb": 24, "chip": "m4", "macos_version": "27.2.1", "priority": "quality"},
    )
    bal_q4 = next(m for m in bal["models"] if m["slug"] == "qwen4-35b-a3b")
    qual_q4 = next(m for m in qual["models"] if m["slug"] == "qwen4-35b-a3b")

    assert bal_q4["profile_id"] == "m4-24g-splash-ud-iq3-xxs-ctx16k"
    assert qual_q4["profile_id"] == "m4-24g-splash-ud-q4-k-m-ctx16k"
    assert qual_q4["role_tag"] == "high-precision"

    # Even in default balanced mode, available_profiles exposes 4-bit high-precision & compat profiles
    avail_ids = {p["profile_id"] for p in bal_q4["available_profiles"]}
    assert "m4-24g-splash-ud-q4-k-m-ctx16k" in avail_ids
    assert "m4-24g-llamacpp-ud-q2-k-xl" in avail_ids

    # Privacy guarantee: NO private recipe fields leak into top_picks, models, or available_profiles
    private = {"recipe", "flags", "notes", "launch_cmd", "deploy_cmd", "engine", "quantization", "recommended_quant"}
    for entry in bal["top_picks"] + bal["models"]:
        assert private.isdisjoint(entry)
    for m in bal["models"]:
        for ap in m["available_profiles"]:
            assert private.isdisjoint(ap)


def test_splash_deferred_download_status_and_disk_check(tmp_path: Path, monkeypatch, recipe_service) -> None:
    fake_hw = HostHardware(
        os_name="Darwin",
        arch="arm64",
        chip="Apple M4 (10-core GPU)",
        ram_gb=24,
        macos_version="27.2.1",
        wired_limit_mb=0,
        wired_lwm_mb=0,
        free_disk_gb=40.0,
        gpu_cores=10,
        metal_working_set_mb=18186,
    )
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: fake_hw)

    # Splash execute=true must explicitly report weights_downloaded=False / weights_on_disk=False / deferred
    res = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "qwen4-35b-a3b",
            "profile_id": "m4-24g-splash-ud-iq3-xxs-ctx16k",
            "dest_dir": str(tmp_path / "qwen4"),
            "execute": True,
        },
    )
    assert res["directory_prepared"] is True
    assert res["weights_downloaded"] is False
    assert res["weights_on_disk"] is False
    assert res["weights_status"] == "deferred_to_engine_launch"

    # Insufficient free disk on target mount blocks execute=true unless force=true
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 15.0)
    blocked = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "qwen4-35b-a3b",
            "profile_id": "m4-24g-splash-ud-q4-k-m-ctx16k",
            "dest_dir": str(tmp_path / "qwen4_q4"),
            "execute": True,
        },
    )
    assert blocked["executed"] is False
    assert blocked["weights_status"] == "blocked_insufficient_disk"
    assert blocked["disk_check"]["status"] == "insufficient"


def test_dynamic_splash_max_memory_clamping(tmp_path: Path, monkeypatch, recipe_service) -> None:
    # 1. Healthy macOS 27.2.1 M4 24GB (18,186 MiB working set): 18G stays untouched
    cmd_ok, adj_ok = clamp_splash_max_memory(
        "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS --max-memory 18G --port 8000",
        metal_working_set_mb=18186,
    )
    assert adj_ok is None
    assert "--max-memory 18G" in cmd_ok

    # 2. Tighter 24GB host (~16.8 GiB = 17,203 MiB working set): 18G auto-clamps safely
    cmd_clamped, adj = clamp_splash_max_memory(
        "splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS --max-memory 18G --port 8000",
        metal_working_set_mb=17203,
    )
    assert adj is not None
    assert adj["original"] == "18G"
    assert "--max-memory 18G" not in cmd_clamped
    assert "--max-memory 15872M" in cmd_clamped

    # 3. End-to-end via m2m_setup_optimized_runner on tight 16.8 GiB host
    tight_hw = HostHardware(
        os_name="Darwin",
        arch="arm64",
        chip="Apple M4 (10-core GPU)",
        ram_gb=24,
        macos_version="27.2.1",
        wired_limit_mb=0,
        wired_lwm_mb=0,
        free_disk_gb=120.0,
        gpu_cores=10,
        metal_working_set_mb=17203,
    )
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: tight_hw)
    setup_res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "profile_id": "m4-24g-splash-ud-iq3-xxs-ctx16k",
            "model_dir": str(tmp_path / "q4_tight"),
        },
    )
    assert setup_res["runtime_adjustments"]
    assert "--max-memory 15872M" in setup_res["launch_cmd"]
    runner_txt = (tmp_path / "q4_tight" / "run_m2m_optimized.sh").read_text(encoding="utf-8")
    assert "[Auto-Clamp]" in runner_txt
    assert "--max-memory 15872M" in runner_txt


def test_zero_sudo_sys_tune_commands_and_recipe_min_sysctl(recipe_service) -> None:
    t24 = mcp_server.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 24})
    assert t24["required"] is False
    assert t24["commands"] == []
    assert t24["optional_advanced_commands"] == []

    t24_opt = mcp_server.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 24, "include_optional": True})
    assert t24_opt["required"] is False
    assert t24_opt["commands"] == []
    assert len(t24_opt["optional_advanced_commands"]) == 3

    t256 = mcp_server.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 256})
    assert t256["required"] is True
    assert len(t256["commands"]) == 3

    rec24 = mcp_server.call_tool_impl(
        "m2m_get_model_recipe",
        {"slug": "qwen4-35b-a3b", "profile_id": "m4-24g-splash-ud-iq3-xxs-ctx16k", "ram_gb": 24, "chip": "m4"},
    )
    assert rec24["zero_sudo"] is True
    assert rec24["min_sysctl"] is None


def test_mcp_verify_deployment_tool_loopback_and_ssrf_guard() -> None:
    # SSRF guard: non-loopback host must be rejected
    with pytest.raises(ValueError, match="loopback"):
        mcp_server.call_tool_impl(
            "m2m_verify_deployment",
            {"slug": "qwen4-35b-a3b", "url": "https://example.invalid/v1"},
        )

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen4-mcp-mock"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("def ", "sort", "(a):", " return ", "sorted(a)"):
                    self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 24}})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = mcp_server.call_tool_impl(
            "m2m_verify_deployment",
            {
                "slug": "qwen4-35b-a3b",
                "url": f"http://127.0.0.1:{port}/v1",
                "chip": "m4-pro",
                "ram_gb": 24,
                "profile_id": "m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4",
            },
        )
        assert res["ok"] is True
        assert res["reachable"] is True
        assert res["model_id"] == "qwen4-mcp-mock"
        assert res["live_decode_tok_s"] > 0
        assert res["reference_profile_id"] == "m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4"
        assert res["verdict"] in ("on_target", "below_target", "degraded")
    finally:
        srv.shutdown()
        srv.server_close()


def test_wheel_build_embeds_public_catalog_with_os_constraints(tmp_path: Path) -> None:
    import shutil
    from model2metal.registry import build_public_catalog

    repo = find_repo_root()
    pkg_stage = tmp_path / "pkg_stage"
    shutil.copytree(repo / "model2metal", pkg_stage / "model2metal", ignore=shutil.ignore_patterns("__pycache__"))
    data = build_public_catalog(repo)
    catalog_file = pkg_stage / "model2metal" / "catalog.json"
    catalog_file.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")

    assert len(data) >= 18
    sample_profs = [p for rec in data for p in rec["profiles"]]
    assert len(sample_profs) >= 148
    private = {"recipe", "flags", "notes", "launch_cmd", "engine", "quantization"}
    for p in sample_profs:
        assert p.get("min_macos")
        assert p.get("min_chip")
        assert isinstance(p.get("requires_sudo"), bool)
        assert private.isdisjoint(p)

    # Run `m2m recommend` strictly from staged package in an empty directory (no repo/models/ available)
    empty_cwd = tmp_path / "isolated_cwd"
    empty_cwd.mkdir()
    out = subprocess.check_output(
        [sys.executable, "-m", "model2metal.cli", "recommend", "--ram", "24", "--chip", "m4", "--macos", "15.5"],
        cwd=str(empty_cwd),
        env={"PYTHONPATH": str(pkg_stage)},
        text=True,
    )
    assert "m4-24g-llamacpp-ud-q2-k-xl" in out
    assert "splash" not in out.lower()
