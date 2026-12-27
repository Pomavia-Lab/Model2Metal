"""Tests for PR 1 CLI enhancements: deploy --local-weights/--skip-download,
--recipe-file/--recipe-stdin, --start, hidden API key prompt, and quickstart --local-weights/--dest.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from model2metal import cli, mcp_server, recipe_api
from model2metal.hardware import HostHardware


def _fake_hw(ram_gb: int = 24, free_disk_gb: float = 200.0) -> HostHardware:
    return HostHardware(
        os_name="Darwin",
        arch="arm64",
        chip="Apple M4 Pro (16-core GPU)",
        ram_gb=ram_gb,
        macos_version="26.4.0",
        wired_limit_mb=0,
        wired_lwm_mb=0,
        free_disk_gb=free_disk_gb,
        gpu_cores=16,
        metal_working_set_mb=18186,
    )


def _omlx_recipe_envelope(slug: str = "gemma-4-26b-a4b") -> dict:
    return {
        "slug": slug,
        "profiles": [
            {
                "profile_id": "m4-pro-24g-4bit-dflash-q4-tq4",
                "chip": "Apple M4 Pro (16-core GPU)",
                "ram_gb": 24,
                "engine": "oMLX 0.8.6rc1",
                "quantization": "MLX 4-bit",
                "min_macos": "15.0",
                "min_chip": "m1",
                "requires_sudo": False,
                "metrics": {"peak_wired_gb": 19.2, "pp_4k_tok_s": 400.0, "tg_peak_tok_s": 70.0},
                "recipe": {
                    "launch_cmd": "omlx serve --model-dir /path/to/model --host 127.0.0.1 --port 8000",
                    "flags": {"turboquant_kv": "tq4"},
                },
            }
        ],
    }


def test_deploy_local_weights_recipe_stdin_zero_key_cn_and_start(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _fake_hw(free_disk_gb=6.0)
    monkeypatch.setattr(cli, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 6.0)
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {"omlx": False})

    model_dir = tmp_path / "gemma-local"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"weights")

    envelope = _omlx_recipe_envelope()
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(json.dumps(envelope)))

    started: list[tuple[list[str], dict]] = []

    def fake_call(cmd, env=None, **_kwargs):
        started.append((cmd, dict(env or {})))
        return 0

    monkeypatch.setattr(cli.subprocess, "call", fake_call)

    with patch("model2metal.recipe_api.http.client.HTTPSConnection") as https:
        rc = cli.main([
            "deploy", "gemma-4-26b-a4b",
            "--dest", str(model_dir),
            "--local-weights",
            "--recipe-stdin",
            "--cn",
            "--start",
        ])
        assert rc == 0
        https.assert_not_called()

    runner = model_dir / "run_m2m_optimized.sh"
    assert runner.is_file()
    subprocess.run(["bash", "-n", str(runner)], check=True)
    script = runner.read_text(encoding="utf-8")
    assert "HF_ENDPOINT=https://hf-mirror.com" in script
    assert "pypi.tuna.tsinghua.edu.cn/simple" in script
    assert "M2M_SKIP_PREFLIGHT" in script
    assert "unset MODEL2METAL_API_KEY" in script
    assert len(started) == 1
    assert started[0][0] == ["bash", str(runner)]
    assert recipe_api.KEY_ENV not in started[0][1]

    # Verify --skip-download alias + --recipe-file works identically
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(envelope), encoding="utf-8")
    model_dir2 = tmp_path / "gemma-local-2"
    model_dir2.mkdir()
    (model_dir2 / "manifest.json").write_text("{}", encoding="utf-8")
    rc2 = cli.main([
        "deploy", "gemma-4-26b-a4b",
        "--dest", str(model_dir2),
        "--skip-download",
        "--recipe-file", str(recipe_path),
        "--cn",
    ])
    assert rc2 == 0
    assert (model_dir2 / "run_m2m_optimized.sh").is_file()


def test_deploy_install_engine_with_local_weights_cn_mirror_and_devnull_stdin(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _fake_hw(free_disk_gb=6.0)
    monkeypatch.setattr(cli, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 6.0)
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {"omlx": False})

    model_dir = tmp_path / "gemma-install"
    model_dir.mkdir()
    (model_dir / "weights.safetensors").write_bytes(b"w")

    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(json.dumps(_omlx_recipe_envelope())))
    installed_cmds: list[tuple[str, dict]] = []

    def fake_check_call(cmd, shell=False, env=None, stdin=None):
        assert shell is True
        assert stdin is subprocess.DEVNULL
        assert recipe_api.KEY_ENV not in (env or {})
        installed_cmds.append((cmd, dict(env or {})))
        return 0

    monkeypatch.setattr(cli.subprocess, "check_call", fake_check_call)

    rc = cli.main([
        "deploy", "gemma-4-26b-a4b",
        "--dest", str(model_dir),
        "--local-weights",
        "--recipe-stdin",
        "--install-engine",
        "--cn",
    ])
    assert rc == 0
    assert len(installed_cmds) == 1
    assert "pypi.tuna.tsinghua.edu.cn/simple" in installed_cmds[0][0]
    assert (model_dir / "run_m2m_optimized.sh").is_file()


def test_deploy_local_weights_empty_or_missing_dir_fails_cleanly(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _fake_hw()
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)

    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(_omlx_recipe_envelope()), encoding="utf-8")

    # Missing dir
    rc_missing = cli.main([
        "deploy", "gemma-4-26b-a4b",
        "--dest", str(tmp_path / "missing"),
        "--local-weights",
        "--recipe-file", str(recipe_path),
    ])
    assert rc_missing == 2
    out = json.loads(capsys.readouterr().out)
    assert out["weights_status"] == "missing_local_weights"
    assert not (tmp_path / "missing" / "run_m2m_optimized.sh").exists()

    # Empty dir
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    rc_empty = cli.main([
        "deploy", "gemma-4-26b-a4b",
        "--dest", str(empty_dir),
        "--local-weights",
        "--recipe-file", str(recipe_path),
    ])
    assert rc_empty == 2
    out2 = json.loads(capsys.readouterr().out)
    assert out2["weights_status"] == "missing_local_weights"
    assert not (empty_dir / "run_m2m_optimized.sh").exists()


def test_deploy_prompts_hidden_key_in_tty_and_is_safe_non_tty(tmp_path: Path, monkeypatch, capsys, recipe_service) -> None:
    key = os.environ.pop(recipe_api.KEY_ENV)
    hw = _fake_hw()
    monkeypatch.setattr(cli, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    # 1. Non-TTY without key: must NOT call getpass, returns error with ACCOUNT_URL
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _p: (_ for _ in ()).throw(AssertionError("getpass called in non-TTY")))
    rc_nontty = cli.main(["deploy", "qwen4-35b-a3b", "--chip", "m4-pro", "--ram", "24", "--dry-run"])
    assert rc_nontty == 1
    assert recipe_api.ACCOUNT_URL in capsys.readouterr().err

    # 2. TTY with empty Enter cancels cleanly with exit 0
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _p: "")
    rc_cancel = cli.main(["deploy", "qwen4-35b-a3b", "--chip", "m4-pro", "--ram", "24", "--dry-run"])
    assert rc_cancel == 0
    assert recipe_api.ACCOUNT_URL in capsys.readouterr().err
    assert recipe_api.KEY_ENV not in os.environ

    # 3. TTY with valid hidden key succeeds and removes temporary key from os.environ afterward
    monkeypatch.setattr(cli.getpass, "getpass", lambda _p: key)
    rc_ok = cli.main(["deploy", "qwen4-35b-a3b", "--chip", "m4-pro", "--ram", "24", "--dry-run"])
    assert rc_ok == 0
    out_ok = capsys.readouterr()
    assert key not in out_ok.out + out_ok.err
    assert recipe_api.KEY_ENV not in os.environ

    # 4. TTY with --recipe-file skips getpass completely
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(_omlx_recipe_envelope()), encoding="utf-8")
    monkeypatch.setattr(cli.getpass, "getpass", lambda _p: (_ for _ in ()).throw(AssertionError("getpass called with --recipe-file")))
    model_dir = tmp_path / "tty_local"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"ok")
    rc_rf = cli.main([
        "deploy", "gemma-4-26b-a4b",
        "--dest", str(model_dir),
        "--local-weights",
        "--recipe-file", str(recipe_path),
    ])
    assert rc_rf == 0
    assert (model_dir / "run_m2m_optimized.sh").is_file()


def test_quickstart_local_weights_and_explicit_dest(tmp_path: Path, monkeypatch, capsys, recipe_service) -> None:
    hw = _fake_hw(ram_gb=36, free_disk_gb=5.0)
    monkeypatch.setattr(cli, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 5.0)
    monkeypatch.setattr(cli, "detect_installed_engines", lambda: {"omlx": True})
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {"omlx": True})

    custom_dest = tmp_path / "custom_subdir" / "my-gemma"
    custom_dest.mkdir(parents=True)
    (custom_dest / "model.safetensors").write_bytes(b"weights")
    # Pre-populate the auxiliary DFlash draft model sibling dir so zero network access occurs
    draft_dir = custom_dest.parent / "gemma-4-26B-A4B-it-DFlash"
    draft_dir.mkdir(parents=True)
    (draft_dir / "model.safetensors").write_bytes(b"draft")

    # Only 1 prompt: confirm generating runner script (engine already installed, local weights skip download prompt!)
    answers = iter(["y"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))

    rc = cli.main([
        "quickstart",
        "--slug", "gemma-4-26b-a4b",
        "--profile", "m4-max-36g-6bit-dflash-q4-b5-bf16kv",
        "--dest", str(custom_dest),
        "--local-weights",
        "--cn",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "local-weights" in out
    runner = custom_dest / "run_m2m_optimized.sh"
    assert runner.is_file()
    subprocess.run(["bash", "-n", str(runner)], check=True)
    assert str(custom_dest) in runner.read_text(encoding="utf-8")

    # Empty --dest with --local-weights fails cleanly
    empty_dest = tmp_path / "empty_dest"
    empty_dest.mkdir()
    rc_fail = cli.main([
        "quickstart",
        "--slug", "gemma-4-26b-a4b",
        "--profile", "m4-max-36g-6bit-dflash-q4-b5-bf16kv",
        "--dest", str(empty_dest),
        "--local-weights",
        "--dry-run",
    ])
    assert rc_fail == 1
    assert "empty" in capsys.readouterr().err.lower() or "weight" in capsys.readouterr().err.lower()
