"""Offline regressions for choosing, preparing, using and revisiting a Mac plan."""
from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from model2metal import cli, engines, hardware, mcp_server as mcp, recipe_api, registry, verify

QWEN = "qwen4-35b-a3b"
SPLASH = "m4-24g-splash-ud-iq3-xxs-ctx16k"
DRAW = "m4-16g-draw-things-i8x"


@pytest.fixture
def mac(monkeypatch, tmp_path):
    host = hardware.HostHardware("Darwin", "arm64", "Apple M4", 24, "26.4", 0, 0, 400, 10)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "detect_hardware", lambda: host)
    monkeypatch.setattr(mcp, "detect_hardware", lambda: host)
    monkeypatch.setattr(mcp, "_detect_installed_engines", lambda: {})
    monkeypatch.setattr(mcp, "_free_disk_gb_for_path", lambda _: 400.0)
    return host


def test_gui_path_and_unknown_host(monkeypatch, mac, capsys):
    def output(cmd, **kwargs):
        assert cmd[0].endswith(("sysctl", "ioreg"))
        return "Apple M4" if cmd[0].endswith("sysctl") else '"gpu-core-count" = 10'

    monkeypatch.setattr(hardware.shutil, "which", lambda _: None)
    monkeypatch.setattr(hardware.subprocess, "check_output", output)
    assert hardware._sysctl("machdep.cpu.brand_string") == "Apple M4"
    assert hardware._detect_gpu_cores() == 10
    mac.ram_gb = 0
    assert cli.main(["recommend"]) == 1
    assert "256" not in capsys.readouterr().out
    with pytest.raises(recipe_api.RecipeError, match="memory"):
        mcp.call_tool_impl("m2m_recommend_models", {})


def test_no_misleading_fallback_or_experimental_recommendation(mac):
    for args in [{"free_disk_gb": 1}, {"chip": "m1", "ram_gb": 8},
                 {"category": "video", "chip": "m4", "ram_gb": 16, "macos_version": "26.4"}]:
        result = mcp.call_tool_impl("m2m_recommend_models", args)
        assert not result["top_picks"]
        assert result["runnable_count"] == 0
    result = mcp.call_tool_impl("m2m_recommend_models", {"chip": "m5", "ram_gb": 24, "macos_version": "27"})
    assert result["top_picks"] and all(p["hardware_match"] == "reference" for p in result["top_picks"])
    assert registry.hardware_match({"chip": "Apple M4 (10-core GPU)", "ram_gb": 24}, "m4", 24, 8) == "reference"
    assert registry.hardware_match({"chip": "Apple M4 (10-core GPU)", "ram_gb": 24}, "m4", 24, 10) == "same_tier"
    assert registry.public_plan_id("z-image-turbo", DRAW) != registry.public_plan_id("flux2-klein-4b", DRAW)


@pytest.mark.parametrize("override,reason", [
    ({"macos_version": "26.3.9"}, "incompatible_macos"),
    ({"chip": "m2"}, "incompatible_chip"),
    ({"ram_gb": 8}, "insufficient_memory"),
])
def test_selected_plan_fails_before_any_writes(mac, recipe_service, tmp_path, override, reason):
    dest = tmp_path / "not created"
    args = {"slug": QWEN, "profile_id": SPLASH, "model_dir": str(dest), **override}
    with pytest.raises(recipe_api.RecipeError) as error:
        mcp.call_tool_impl("m2m_setup_optimized_runner", args)
    assert error.value.code == reason
    assert not dest.exists()


def test_terminal_selection_and_preview_cannot_trigger_a_download(mac, monkeypatch, tmp_path, capsys, recipe_service):
    monkeypatch.setattr("builtins.input", lambda _: "1")
    assert cli.main(["quickstart", "--cn", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert SPLASH in out and "Dry-Run" in out
    assert not (tmp_path / "Models").exists()
    assert cli.main(["quickstart", "--slug", QWEN, "--profile", "wrong", "--dry-run"]) == 1
    assert "Unknown profile" in capsys.readouterr().err
    assert cli.main(["quickstart", "--slug", QWEN, "--profile", SPLASH, "--macos", "26.3", "--dry-run"]) == 1
    assert "26.4" in capsys.readouterr().err


def test_hidden_key_and_runner_generation(mac, monkeypatch, tmp_path, capsys, recipe_service):
    key = os.environ.pop(recipe_api.KEY_ENV)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _: key)
    monkeypatch.setattr(mcp, "_detect_installed_engines", lambda: {"splash": True})
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert cli.main(["quickstart", "--slug", QWEN, "--profile", SPLASH, "--cn"]) == 0
    runner = tmp_path / "Models" / QWEN / "run_m2m_optimized.sh"
    assert runner.is_file()
    assert recipe_api.KEY_ENV not in os.environ
    printed = capsys.readouterr()
    assert key not in printed.out + printed.err + runner.read_text()


def test_failed_download_never_creates_a_runner(mac, monkeypatch, tmp_path, recipe_service, capsys):
    def fail(**kwargs):
        raise OSError(f"disk full token={os.environ[recipe_api.KEY_ENV]}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fail))
    answers = iter(["n", "y", "y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert cli.main(["quickstart", "--cn", "--slug", "gemma-4-26b-a4b",
                     "--profile", "m6-24g-llamacpp-ud-iq4-nl-mtp-16k"]) == 1
    printed = capsys.readouterr()
    assert "Weight download failed" in printed.err and "disk full" in printed.err
    assert os.environ[recipe_api.KEY_ENV] not in printed.out + printed.err
    assert not list(tmp_path.rglob("run_m2m_optimized.sh"))


def test_external_cache_and_media_result(mac, recipe_service, tmp_path, monkeypatch):
    root = tmp_path / "外接 Mac's SSD $temp"
    for slug, profile, variable in [("flux2-klein-4b", DRAW, "DRAWTHINGS_MODELS_DIR"), (QWEN, SPLASH, "HF_HUB_CACHE")]:
        dest = root / slug
        pair = dict(slug=slug, profile_id=profile)
        plan = mcp.call_tool_impl("m2m_download_model", dict(pair, dest_dir=str(dest), execute=False))
        assert not dest.exists()
        cache = Path(plan["weights_path"])
        assert cache.is_relative_to(dest) and variable + "=" in plan["download_command"]
        setup = mcp.call_tool_impl("m2m_setup_optimized_runner", dict(pair, model_dir=str(dest)))
        runner = Path(setup["run_script"])
        assert "export " + variable + "=" in runner.read_text()
        subprocess.run(["bash", "-n", str(runner)], check=True)

    # Exercise the actual shell wrapper with a stand-in CLI and a prompt containing shell syntax.
    fake = tmp_path / "draw-things-cli"
    fake.write_text('#!/bin/sh\nwhile [ "$1" != "--prompt" ]; do shift; done\nprintf %s "$2" > out.png\n')
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    model = root / "flux2-klein-4b"
    prompt = "a $HOME 'quoted' prompt; $(echo hello) 你好"
    run = ["run", model.name, "--dest", str(model), "--prompt", prompt]
    assert cli.main(run) == cli.main(run) == 0
    assert [f.read_text() for f in model.glob("outputs/*/out.png")] == [prompt, prompt]
    fake.write_text("#!/bin/sh\nexit 0\n")
    assert cli.main(run) != 0  # an older image cannot make a new empty result look successful


def test_disk_space_cache_and_model_specific_prerequisites(mac, recipe_service, tmp_path):
    records = {r.slug: r for r in registry.load_registry()}
    wan = records["wan2.2-t2v-a14b"]
    profile = next(p for p in wan.profiles if p["profile_id"] == "m4-16g-mlx3-4stage-480p-49f")
    assert profile["disk_gb"] < 20 and profile["install_disk_gb"] >= 130
    assert registry.install_disk_gb(wan.slug, profile) == profile["install_disk_gb"]
    assert registry.check_profile_compatibility(profile, free_disk_gb=80)["disk_status"] == "insufficient"
    args = dict(slug="minimax-h3", ram_gb=256, chip="m5-ultra", macos_version="27")
    h3 = mcp.call_tool_impl("m2m_download_model", {**args, "execute": False})
    assert "--include " + engines.H3_AFFINE_PATH in h3["download_command"]
    assert "--affine" in h3["launch_cmd"] and "--no-deps" in h3["install_guide"]["install_cmd"]
    gated = mcp.call_tool_impl("m2m_download_model", {"slug": "flux2-klein-9b", "execute": False})
    assert gated["weight_access"] == "gated"
    assert "--warm-runs 0" in gated["launch_cmd"]
    assert mcp.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 24})["commands"] == []
    assert mcp.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 256})["commands"] != []
    assert mcp.call_tool_impl("m2m_sys_tune_commands", {"ram_gb": 256, "slug": QWEN, "profile_id": SPLASH})["commands"] == []


def test_gated_weights_use_origin_and_private_tokens_stay_off_mirrors(mac, recipe_service, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.invalid")
    preview = mcp.call_tool_impl("m2m_download_model", {"slug": "flux2-klein-9b", "use_cn_mirror": True})
    assert preview["endpoint"] == "https://huggingface.co" and "mirror.invalid" not in preview["download_command"]
    explicit = mcp.call_tool_impl("m2m_download_model", {"slug": "flux2-klein-9b", "hf_endpoint": "https://proxy.example.com"})
    assert explicit["endpoint"] == "https://proxy.example.com"
    req = dict(slug=QWEN, profile_id=SPLASH, model_dir=str(tmp_path / "model"))
    with pytest.raises(ValueError, match="without credentials"):
        mcp.call_tool_impl("m2m_setup_optimized_runner", dict(req, hf_endpoint="https://host.invalid/?session=example"))
    assert not Path(req["model_dir"]).exists()
    plan = mcp.call_tool_impl("m2m_setup_optimized_runner", req)
    script = Path(plan["run_script"]).read_text()
    assert "unset HF_TOKEN" in script and "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in script


def test_omlx_isolated_settings_and_real_port(mac, tmp_path, recipe_service):
    folder = tmp_path / "Models" / "gemma-4-26b-a4b"
    plan = mcp.call_tool_impl("m2m_setup_optimized_runner", dict(
        slug=folder.name, model_dir=str(folder), profile_id="m1-max-64g-8bit-tq4-64k-m1fix", ram_gb=64, chip="m1-max",
    ))
    doc = json.loads((folder / ".m2m-omlx" / "model_settings.json").read_text())
    assert doc["version"] == 3 and doc["models"][folder.name]["turboquant_kv_enabled"]
    assert "--base-path" in plan["launch_cmd"] and "cli_main" not in plan["launch_cmd"]
    assert not (tmp_path / ".omlx").exists()
    usage = plan["post_start_usage"]
    assert "--profile " + plan["profile_id"] in usage["verify_cmd"]
    args = shlex.split(plan["launch_cmd"])
    assert ":" + args[args.index("--port") + 1] + "/" in usage["api_base_url"]


def test_verify_refuses_wrong_model_and_supports_chunk_fallback(monkeypatch, capsys):
    with pytest.raises(ValueError, match="--model"):
        verify.choose_model([{"id": "llama-other"}], slug=QWEN)
    with pytest.raises(ValueError, match="--model"):
        verify.choose_model([{"id": "qwen4-70b"}], slug=QWEN)
    assert verify.choose_model([{"id": "default"}], slug=QWEN) == "default"
    with pytest.raises(ValueError, match="not loaded"):
        verify.choose_model([{"id": QWEN}], requested="missing")
    with pytest.raises(ValueError, match="profile"):
        verify.verify_local_endpoint(QWEN, profile_id="typo")
    with pytest.raises(ValueError, match="local"):
        verify.chat_local("https://example.invalid/v1", message="test")

    def fake_open(request, timeout):
        if request.full_url.endswith("/models"):
            return io.BytesIO(json.dumps({"data": [{"id": QWEN}]}).encode())
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
            b'data: [DONE]\n\n'
        )

    monkeypatch.setattr(verify, "_opener", lambda _: SimpleNamespace(open=fake_open))
    result = verify.verify_local_endpoint(QWEN, ram_gb=24, chip_family="m4")
    assert result["ok"] and result["tokens"] == 2 and result["live_decode_tok_s"] is not None
    assert cli.main(["chat", "--message", "hello"]) == 0
    assert "hello world" in capsys.readouterr().out
