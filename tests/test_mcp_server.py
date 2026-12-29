"""Tests for PR 1 MCP server features: CN PyPI mirror, local-weights reuse,
zero-key profile_override, Defense 3 preflight, and zero-key engine bootstrap.
"""
from __future__ import annotations

import json
import os
import pty
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from model2metal import engines, mcp_server, recipe_api, schema
from model2metal.hardware import HostHardware
from model2metal.registry import load_registry


def _make_fake_hw(ram_gb: int = 24, chip: str = "Apple M4 Pro (16-core GPU)", macos: str = "26.4.0", free_disk_gb: float = 200.0) -> HostHardware:
    return HostHardware(
        os_name="Darwin",
        arch="arm64",
        chip=chip,
        ram_gb=ram_gb,
        macos_version=macos,
        wired_limit_mb=0,
        wired_lwm_mb=0,
        free_disk_gb=free_disk_gb,
        gpu_cores=16,
        metal_working_set_mb=18186,
    )


def _sample_omlx_envelope(slug: str = "gemma-4-26b-a4b", profile_id: str = "m4-pro-24g-4bit-dflash-q4-tq4") -> dict:
    return {
        "slug": slug,
        "profiles": [
            {
                "profile_id": profile_id,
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


def _sample_llamacpp_envelope(port: int, slug: str = "qwen4-35b-a3b") -> dict:
    return {
        "slug": slug,
        "profiles": [
            {
                "profile_id": "m4-24g-llamacpp-ud-q2-k-xl",
                "chip": "Apple M4 (10-core GPU)",
                "ram_gb": 24,
                "engine": "llama.cpp (Metal)",
                "quantization": "GGUF UD-Q2_K_XL",
                "min_macos": "14.0",
                "min_chip": "m1",
                "requires_sudo": False,
                "metrics": {"peak_wired_gb": 16.5, "pp_4k_tok_s": 300.0, "tg_peak_tok_s": 55.0},
                "recipe": {
                    "launch_cmd": f"llama-server -m /path/to/model.gguf --host 127.0.0.1 --port {port}",
                },
            }
        ],
    }


def test_resolve_install_guide_cn_pypi_mirror() -> None:
    expected_flag = f'-i "${{M2M_PYPI_MIRROR:-{engines.DEFAULT_CN_PYPI_MIRROR}}}"'

    # Default (use_cn=False) does not inject CN mirror
    g_omlx_default = engines.resolve_install_guide("omlx", {"engine": "oMLX 0.8.6rc1"})
    assert expected_flag not in g_omlx_default["install_cmd"]
    assert "pypi.tuna.tsinghua.edu.cn" not in g_omlx_default["install_cmd"]

    # Python engines inject CN mirror into both uv pip install and pip install without touching global pip config
    for eid, prof in [
        ("omlx", {"engine": "oMLX 0.8.6rc1"}),
        ("omlx", {"engine": "oMLX 0.8.3"}),
        ("mflux", {"engine": "mflux 0.24.0"}),
        ("mlx-video", {"engine": "mlx-video"}),
        ("diffusers-mps", {"engine": "PyTorch MPS + Diffusers"}),
        ("diffusers-mps", {"engine": "PyTorch MPS + Diffusers", "recipe": {"launch_cmd": "python3 minimax-h3/run.py"}}),
    ]:
        g_cn = engines.resolve_install_guide(eid, prof, use_cn=True)
        cmd = g_cn["install_cmd"]
        assert expected_flag in cmd, (eid, cmd)
        assert f"uv pip install --python \"$HOME/.model2metal/engines/{g_cn['runtime']}/bin/python\" {expected_flag}" in cmd
        assert f"-m pip install {expected_flag} -U pip" in cmd
        assert "pip config" not in cmd
        # Verify shell syntax passes bash -n
        subprocess.run(["bash", "-n", "-c", cmd], check=True)

    # Homebrew engines stay clean brew commands
    for eid in ("splash", "llama.cpp", "draw-things-cli"):
        g_brew = engines.resolve_install_guide(eid, use_cn=True)
        assert g_brew["install_cmd"].startswith("brew install ")
        assert "pypi.tuna.tsinghua.edu.cn" not in g_brew["install_cmd"]


def test_download_model_skip_main_download_validates_and_reuses_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(free_disk_gb=5.0)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 5.0)
    monkeypatch.setattr(mcp_server, "_detect_installed_engines", lambda: {})

    envelope = _sample_omlx_envelope()

    # 1. Nonexistent directory fails cleanly
    missing = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "gemma-4-26b-a4b",
            "dest_dir": str(tmp_path / "does-not-exist"),
            "skip_main_download": True,
            "profile_override": envelope,
            "execute": True,
        },
    )
    assert missing["executed"] is False
    assert missing["weights_status"] == "missing_local_weights"
    assert missing.get("error")

    # 2. Empty directory (or metadata-only directory) fails cleanly
    empty_dir = tmp_path / "empty_model"
    empty_dir.mkdir()
    (empty_dir / ".metadata_never_index").touch()
    (empty_dir / "README.txt").write_text("placeholder", encoding="utf-8")
    empty_res = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "gemma-4-26b-a4b",
            "dest_dir": str(empty_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "execute": True,
        },
    )
    assert empty_res["executed"] is False
    assert empty_res["weights_status"] == "missing_local_weights"
    assert empty_res.get("error")

    # 3. Valid directory with .safetensors bypasses low free_disk_gb (5 GB) and skips snapshot_download
    called = []

    def fail_if_called(**kwargs):
        called.append(kwargs)
        raise AssertionError("Main download should NOT run when skip_main_download=True")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fail_if_called))
    valid_dir = tmp_path / "preloaded_model"
    valid_dir.mkdir()
    (valid_dir / "model-00001-of-00002.safetensors").write_bytes(b"dummy")

    preview = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "gemma-4-26b-a4b",
            "dest_dir": str(valid_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "use_cn_mirror": True,
            "execute": False,
        },
    )
    assert preview["weights_status"] == "local_weights_ready"
    assert preview["disk_check"]["status"] == "skipped_local_weights"
    assert "pypi.tuna.tsinghua.edu.cn" in preview["install_guide"]["install_cmd"]

    res = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "gemma-4-26b-a4b",
            "dest_dir": str(valid_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "use_cn_mirror": True,
            "execute": True,
        },
    )
    assert res["executed"] is True
    assert res["weights_downloaded"] is False
    assert res["aux_downloaded"] is False
    assert res["weights_on_disk"] is True
    assert res["weights_status"] == "reused_local_weights"
    assert res["disk_check"]["status"] == "skipped_local_weights"
    assert (valid_dir / ".metadata_never_index").is_file()
    assert not called

    # 4. Also accepts manifest.json as valid local weights indicator
    manifest_dir = tmp_path / "manifest_only"
    manifest_dir.mkdir()
    (manifest_dir / "manifest.json").write_text('{"files": []}', encoding="utf-8")
    res_m = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "gemma-4-26b-a4b",
            "dest_dir": str(manifest_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "execute": True,
        },
    )
    assert res_m["executed"] is True
    assert res_m["weights_status"] == "reused_local_weights"


def test_download_model_skip_main_download_fetches_only_missing_aux(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=256, chip="Apple M5 Ultra (80-core GPU)", free_disk_gb=8.0)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 8.0)

    h3_rec = next(r for r in load_registry() if r.slug == "minimax-h3")
    h3_prof = next(p for p in h3_rec.profiles if "pih3" in p["profile_id"] or "adapter-dir" in str(p.get("recipe", {})))
    envelope = {"slug": "minimax-h3", "profiles": [h3_prof]}

    model_dir = tmp_path / "minimax-h3"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"main")
    # Pre-populate extra_repo (pi-H3) so only missing extra_files (adaln_affine.safetensors) gets fetched
    pih3_dir = tmp_path / "pi-H3"
    pih3_dir.mkdir()
    (pih3_dir / "adapter.safetensors").write_bytes(b"lora")

    downloads: list[tuple[str, str, list[str] | None]] = []

    def fake_snapshot_download(repo_id: str, local_dir: str, endpoint=None, allow_patterns=None, token=None):
        downloads.append((repo_id, local_dir, allow_patterns))
        for pat in allow_patterns or []:
            p = Path(local_dir) / pat
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"affine")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot_download))

    res = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "minimax-h3",
            "dest_dir": str(model_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "use_cn_mirror": True,
            "execute": True,
        },
    )
    assert res["executed"] is True
    assert res["weights_downloaded"] is False
    assert res["aux_downloaded"] is True
    assert res["weights_status"] == "reused_local_weights_with_aux"
    assert len(downloads) == 1
    assert downloads[0][0] == engines.H3_AFFINE_REPO
    assert downloads[0][2] == [engines.H3_AFFINE_PATH]

    # Re-running now that affine exists performs zero downloads
    downloads.clear()
    res2 = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "minimax-h3",
            "dest_dir": str(model_dir),
            "skip_main_download": True,
            "profile_override": envelope,
            "execute": True,
        },
    )
    assert res2["executed"] is True
    assert res2["aux_downloaded"] is False
    assert res2["weights_status"] == "reused_local_weights"
    assert not downloads


def test_setup_runner_with_profile_override_zero_key_and_bash_n(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw()
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    with patch("model2metal.recipe_api.http.client.HTTPSConnection") as https:
        # 1. Envelope format (/_auth/mcp response) for oMLX with --cn
        env_omlx = _sample_omlx_envelope()
        mdir = tmp_path / "omlx_model"
        res = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "gemma-4-26b-a4b",
                "model_dir": str(mdir),
                "use_cn_mirror": True,
                "profile_override": env_omlx,
            },
        )
        https.assert_not_called()
        runner_path = Path(res["run_script"])
        script = runner_path.read_text(encoding="utf-8")
        subprocess.run(["bash", "-n", str(runner_path)], check=True)
        assert "unset MODEL2METAL_API_KEY" in script
        assert "HF_ENDPOINT=https://hf-mirror.com" in script
        assert "pypi.tuna.tsinghua.edu.cn/simple" in script
        assert "M2M_PYPI_MIRROR" in script
        assert "M2M_SKIP_PREFLIGHT" in script
        assert "Ctrl+C" in script
        assert "M2M_AUTO_INSTALL_ENGINE" in script
        assert "vm_stat" in script

        # 2. Unwrapped single-profile dict format for llama.cpp
        unwrapped = _sample_llamacpp_envelope(18080)["profiles"][0]
        mdir2 = tmp_path / "llama_model"
        res2 = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "qwen4-35b-a3b",
                "model_dir": str(mdir2),
                "use_cn_mirror": True,
                "profile_override": unwrapped,
            },
        )
        https.assert_not_called()
        runner2 = Path(res2["run_script"])
        script2 = runner2.read_text(encoding="utf-8")
        subprocess.run(["bash", "-n", str(runner2)], check=True)
        assert "M2M_TARGET_PORT=18080" in script2
        assert "brew install llama.cpp" in script2


@pytest.mark.parametrize(
    "bad_override",
    [
        {},
        {"slug": "wrong-slug", "profiles": [_sample_omlx_envelope()["profiles"][0]]},
        {"slug": "gemma-4-26b-a4b", "profiles": []},
        {"slug": "gemma-4-26b-a4b", "profiles": [_sample_omlx_envelope()["profiles"][0], _sample_omlx_envelope()["profiles"][0]]},
        {"profile_id": "p1", "engine": "oMLX", "quantization": "4-bit", "recipe": {}},
        {"profile_id": "p1", "quantization": "4-bit", "recipe": {"launch_cmd": "omlx serve"}},
        {"profile_id": "p1", "engine": "oMLX", "recipe": {"launch_cmd": "omlx serve"}},
        "not-json{{{",
    ],
)
def test_profile_override_validation_fails_closed(tmp_path: Path, monkeypatch, bad_override) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    with pytest.raises(recipe_api.RecipeError) as err:
        mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "gemma-4-26b-a4b",
                "model_dir": str(tmp_path / "should_not_exist"),
                "profile_override": bad_override,
            },
        )
    assert err.value.code == "invalid_response"
    assert not (tmp_path / "should_not_exist").exists()


def test_defense3_preflight_blocks_port_and_process_and_allows_bypass(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw()
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    # Create a harmless fake `llama-server` binary in tmp_path/bin
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_llama = fake_bin / "llama-server"
    fake_llama.write_text("#!/bin/sh\necho MOCK_LLAMA_STARTED\n", encoding="utf-8")
    fake_llama.chmod(0o755)

    # Bind an ephemeral loopback port to simulate an already-running local model
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = sock.getsockname()[1]

    try:
        mdir = tmp_path / "qwen_llama"
        res = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "qwen4-35b-a3b",
                "model_dir": str(mdir),
                "profile_override": _sample_llamacpp_envelope(busy_port),
            },
        )
        runner = Path(res["run_script"])
        subprocess.run(["bash", "-n", str(runner)], check=True)

        run_env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
        run_env.pop("M2M_SKIP_PREFLIGHT", None)

        # 1. Port occupied -> blocked with friendly Chinese + English Ctrl+C message
        blocked = subprocess.run(["bash", str(runner)], env=run_env, capture_output=True, text=True)
        assert blocked.returncode != 0
        assert "MOCK_LLAMA_STARTED" not in blocked.stdout
        assert "Ctrl+C" in blocked.stderr
        assert "M2M_SKIP_PREFLIGHT=1" in blocked.stderr
        assert str(busy_port) in blocked.stderr

        # 2. Bypass with M2M_SKIP_PREFLIGHT=1 -> launches cleanly
        bypassed = subprocess.run(
            ["bash", str(runner)],
            env={**run_env, "M2M_SKIP_PREFLIGHT": "1"},
            capture_output=True,
            text=True,
        )
        assert bypassed.returncode == 0, bypassed.stderr
        assert "MOCK_LLAMA_STARTED" in bypassed.stdout
    finally:
        sock.close()

    # 3. Unoccupied port + active heavy inference process + available RAM below threshold -> blocked
    # Spawn a harmless dummy `llama-server` sleeper process
    sleeper_bin = tmp_path / "dummy_proc"
    sleeper_bin.mkdir()
    sleeper = sleeper_bin / "llama-server"
    sleeper.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    sleeper.chmod(0o755)
    proc = subprocess.Popen([str(sleeper)])
    try:
        time.sleep(0.15)
        # Pick a free port
        s_free = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s_free.bind(("127.0.0.1", 0))
        free_port = s_free.getsockname()[1]
        s_free.close()

        mdir2 = tmp_path / "qwen_llama_proc"
        res2 = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "qwen4-35b-a3b",
                "model_dir": str(mdir2),
                "profile_override": _sample_llamacpp_envelope(free_port),
            },
        )
        runner2 = Path(res2["run_script"])
        proc_env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "M2M_PREFLIGHT_MIN_AVAIL_MB": "9999999",
        }
        proc_env.pop("M2M_SKIP_PREFLIGHT", None)

        blocked_proc = subprocess.run(["bash", str(runner2)], env=proc_env, capture_output=True, text=True)
        assert blocked_proc.returncode != 0
        assert "MOCK_LLAMA_STARTED" not in blocked_proc.stdout
        assert "Ctrl+C" in blocked_proc.stderr
        assert "M2M_SKIP_PREFLIGHT=1" in blocked_proc.stderr

        # Bypass with M2M_SKIP_PREFLIGHT=1 succeeds even with active process
        ok_proc = subprocess.run(
            ["bash", str(runner2)],
            env={**proc_env, "M2M_SKIP_PREFLIGHT": "1"},
            capture_output=True,
            text=True,
        )
        assert ok_proc.returncode == 0, ok_proc.stderr
        assert "MOCK_LLAMA_STARTED" in ok_proc.stdout
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_build_personalized_launch_cmd_rewrites_omlx_env_prefix_and_tilde_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=128, chip="Apple M4 Max (40-core GPU)")
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 500.0)

    by_slug = {r.slug: r for r in load_registry()}

    # 1. `omlx serve --model-dir ~/Models/...` rewrites --model-dir to custom --dest
    dest_qwen = tmp_path / "mlx" / "qwen4-custom-subdir"
    omlx_prof = {
        "profile_id": "m4-max-128g-omlx-oq4h-dflash2-64k",
        "chip": "Apple M4 Max (40-core GPU)",
        "ram_gb": 128,
        "engine": "oMLX 0.8.8",
        "quantization": "MLX oQ4h-MTP",
        "min_macos": "15.0",
        "min_chip": "m1",
        "requires_sudo": False,
        "recipe": {
            "launch_cmd": "omlx serve --model-dir ~/Models/Qwen4-35B-A3B-oQ4h-mtp --paged-ssd-cache-max-size 1GB --host 127.0.0.1 --port 8000",
            "flags": {"dflash_enabled": True},
        },
    }
    cmd_qwen = engines.build_personalized_launch_cmd(by_slug["qwen4-35b-a3b"], omlx_prof, dest_qwen)
    assert "~/Models/" not in cmd_qwen
    assert str(dest_qwen) in cmd_qwen
    assert cmd_qwen.startswith("omlx serve --model-dir ")

    # End-to-end via m2m_setup_optimized_runner: runner script + .m2m-omlx settings align on dest_qwen.name
    setup_qwen = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(dest_qwen),
            "ram_gb": 128,
            "chip": "m4-max",
            "profile_override": {"slug": "qwen4-35b-a3b", "profiles": [omlx_prof]},
        },
    )
    runner_qwen = Path(setup_qwen["run_script"])
    subprocess.run(["bash", "-n", str(runner_qwen)], check=True)
    assert "~/Models/" not in runner_qwen.read_text(encoding="utf-8")
    assert str(dest_qwen) in setup_qwen["launch_cmd"]
    omlx_settings = json.loads((dest_qwen / ".m2m-omlx" / "model_settings.json").read_text(encoding="utf-8"))
    assert dest_qwen.name in omlx_settings["models"]

    # 2. Env-prefixed `MLX_ENABLE_INT8_QMM=1 python3 -m model2metal.runners.dit_2stage ... --model-dir ~/Models/...`
    dest_qimg = tmp_path / "mlx" / "qwen-image-custom"
    dit_prof = {
        "profile_id": "m6-32g-mflux-2stage-8bit-int8qmm",
        "chip": "Apple M6",
        "ram_gb": 32,
        "engine": "mflux 0.24.0",
        "quantization": "MLX 8-bit",
        "min_macos": "14.0",
        "min_chip": "m1",
        "requires_sudo": False,
        "recipe": {
            "launch_cmd": "MLX_ENABLE_INT8_QMM=1 python3 -m model2metal.runners.dit_2stage --arch qwen21 --model-dir ~/Models/qwen-image-2.1-turbo --steps 8 --width 1024 --height 1024",
        },
    }
    cmd_qimg = engines.build_personalized_launch_cmd(by_slug["qwen-image-2.1"], dit_prof, dest_qimg)
    assert cmd_qimg.startswith("MLX_ENABLE_INT8_QMM=1 python3 -m model2metal.runners.dit_2stage ")
    assert "~/Models/" not in cmd_qimg
    assert str(dest_qimg) in cmd_qimg
    assert "--warm-runs 0" in cmd_qimg
    assert "--out-png out.png" in cmd_qimg

    # 3. Env-prefixed video script with ~/Models/ for --model, --lora-dir (sibling), and --cache-dir (nested)
    dest_wan = tmp_path / "mlx" / "wan22-custom"
    wan_prof = {
        "profile_id": "m6-32g-mlx8-int8qmm-480p-81f",
        "chip": "Apple M6",
        "ram_gb": 32,
        "engine": "mlx-video",
        "quantization": "MLX 8-bit",
        "min_macos": "14.0",
        "min_chip": "m1",
        "requires_sudo": False,
        "recipe": {
            "launch_cmd": "MLX_ENABLE_INT8_QMM=1 python3 models/video/wan2.2-t2v-a14b/wan22_mlx_24gb.py --model ~/Models/Wan2.2-T2V-A14B-Diffusers --lora-dir ~/Models/Wan2.2-Distill-Loras --cache-dir ~/Models/wan22_mlx_cache --bits 8",
        },
    }
    cmd_wan = engines.build_personalized_launch_cmd(by_slug["wan2.2-t2v-a14b"], wan_prof, dest_wan)
    assert cmd_wan.startswith("MLX_ENABLE_INT8_QMM=1 python3 -m model2metal.runners.wan_mlx_24gb ")
    assert "~/Models/" not in cmd_wan
    assert f"--model {dest_wan}" in cmd_wan
    assert f"--lora-dir {dest_wan.parent / 'Wan2.2-Distill-Loras'}" in cmd_wan
    assert f"--cache-dir {dest_wan / 'wan22_mlx_cache'}" in cmd_wan

    # 4. Zero leftover /path/to/ or ~/Models/ across EVERY real profile in the registry when targeting custom dest
    for rec in load_registry():
        custom_dir = tmp_path / "custom" / rec.slug
        for p in rec.profiles:
            cmd = engines.build_personalized_launch_cmd(rec, p, custom_dir)
            assert "/path/to/" not in cmd, (rec.slug, p["profile_id"], cmd)
            assert "~/Models/" not in cmd, (rec.slug, p["profile_id"], cmd)


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _free_ephemeral_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _make_mock_darwin_mem_bins(
    fake_bin: Path,
    *,
    host_ram_gb: int,
    avail_mb: int,
    ps_extra_lines: list[str] | None = None,
    ollama_script: str | None = None,
) -> None:
    """Populate fake_bin with deterministic uname/sysctl/vm_stat/ps/ollama shims."""
    _write_exec(fake_bin / "uname", "#!/bin/sh\necho Darwin\n")
    _write_exec(
        fake_bin / "sysctl",
        f"#!/bin/sh\necho {host_ram_gb * (1024 ** 3)}\n",
    )
    # 16384-byte page size: 64 pages == 1 MB
    free_pages = avail_mb * 64
    _write_exec(
        fake_bin / "vm_stat",
        "#!/bin/sh\n"
        "cat <<'EOF'\n"
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        f"Pages free:                             {free_pages}.\n"
        "Pages inactive:                              0.\n"
        "Pages purgeable:                             0.\n"
        "EOF\n",
    )
    if ps_extra_lines is not None:
        real_ps = "/bin/ps" if Path("/bin/ps").exists() else "ps"
        lines_blob = "\n".join(ps_extra_lines)
        _write_exec(
            fake_bin / "ps",
            "#!/bin/sh\n"
            'if [ "$1" = "-axo" ]; then\n'
            "  cat <<'EOF'\n"
            f"{lines_blob}\n"
            "EOF\n"
            "  exit 0\n"
            "fi\n"
            f'exec {real_ps} "$@"\n',
        )
    if ollama_script is not None:
        _write_exec(fake_bin / "ollama", ollama_script)
    else:
        # Default empty `ollama ps` so any host-installed Ollama daemon never flakes unit tests
        _write_exec(
            fake_bin / "ollama",
            "#!/bin/sh\n"
            'if [ "$1" = "ps" ]; then\n'
            '  echo "NAME    ID    SIZE    PROCESSOR    UNTIL"\n'
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
        )


def _run_in_pty(
    cmd: list[str],
    env: dict[str, str],
    reply: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, str]:
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    chunks: list[bytes] = []
    sent_reply = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                raise TimeoutError(
                    f"PTY command timed out: {cmd!r}\nOutput:\n{b''.join(chunks).decode('utf-8', 'replace')}"
                )
            rlist, _, _ = select.select([master_fd], [], [], min(0.1, remaining))
            if rlist:
                try:
                    data = os.read(master_fd, 4096)
                except OSError:
                    data = b""
                if not data:
                    break
                chunks.append(data)
                if reply is not None and not sent_reply and b"[y/N]" in b"".join(chunks):
                    os.write(master_fd, reply.encode("utf-8"))
                    sent_reply = True
            elif proc.poll() is not None:
                while True:
                    r2, _, _ = select.select([master_fd], [], [], 0.05)
                    if not r2:
                        break
                    try:
                        data = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.append(data)
                break
        rc = proc.wait(timeout=5)
    finally:
        try:
            os.close(master_fd)
        except OSError:
            pass
    return rc, b"".join(chunks).decode("utf-8", "replace")


def test_preflight_base_need_gb_formula_and_host_cap_and_env_override(tmp_path: Path, monkeypatch) -> None:
    # 1. Pure formula verification across all 4 branches (including Counterexample 7 & disk_gb <= 0)
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": 31, "min_ram_gb": 16}) == 12
    assert mcp_server._compute_preflight_base_need_gb({"install_disk_gb": 31, "min_ram_gb": 16}) == 12
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": 27, "min_ram_gb": 24}) == 17
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": 2, "min_ram_gb": 16}) == 4
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": 5, "min_ram_gb": 16}) == 7
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": 0, "min_ram_gb": 24}) == 16
    assert mcp_server._compute_preflight_base_need_gb({"disk_gb": -3, "min_ram_gb": 24}) == 16
    assert mcp_server._compute_preflight_base_need_gb({"min_ram_gb": 24}) == 16
    assert mcp_server._compute_preflight_base_need_gb({"metrics": {"peak_wired_gb": 223}, "min_ram_gb": 256}) == 223
    assert mcp_server._compute_preflight_base_need_gb({"metrics": {"peak_mlx_gb": 1.2}, "min_ram_gb": 8}) == 2

    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=256, chip="Apple M5 Ultra (80-core GPU)")
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 500.0)

    uid = os.getuid()
    free_port = _free_ephemeral_port()

    # 2. Runtime 0.75x physical host cap: peak_wired_gb=223 on 256 GB host -> capped to 192 GB (196608 MB)
    env_223 = {
        "slug": "qwen4-35b-a3b",
        "profiles": [
            {
                "profile_id": "m5-ultra-256g-test-peak223",
                "chip": "Apple M5 Ultra (80-core GPU)",
                "ram_gb": 256,
                "engine": "llama.cpp (Metal)",
                "quantization": "GGUF Q4",
                "min_macos": "14.0",
                "min_chip": "m1",
                "requires_sudo": False,
                "metrics": {"peak_wired_gb": 223.0},
                "recipe": {
                    "launch_cmd": f"llama-server -m /path/to/model.gguf --host 127.0.0.1 --port {free_port}",
                },
            }
        ],
    }
    res_223 = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "peak223"),
            "ram_gb": 256,
            "chip": "m5-ultra",
            "profile_override": env_223,
        },
    )
    runner_223 = Path(res_223["run_script"])
    subprocess.run(["bash", "-n", str(runner_223)], check=True)

    # 2a. 200 GB available (< 223 GB raw peak, >= 192 GB capped) + active llama-server -> ALLOWED
    bin_200 = tmp_path / "bin_200"
    bin_200.mkdir()
    _write_exec(bin_200 / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        bin_200,
        host_ram_gb=256,
        avail_mb=200 * 1024,
        ps_extra_lines=[f"{uid} 999001 /opt/homebrew/bin/llama-server -m /tmp/other.gguf"],
    )
    env_ok = {**os.environ, "PATH": f"{bin_200}:{os.environ['PATH']}"}
    env_ok.pop("M2M_SKIP_PREFLIGHT", None)
    env_ok.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)
    r_ok = subprocess.run(["bash", str(runner_223)], env=env_ok, capture_output=True, text=True)
    assert r_ok.returncode == 0, r_ok.stderr
    assert "MOCK_LLAMA_STARTED" in r_ok.stdout

    # 2b. 180 GB available (< 192 GB capped = 196608 MB) + active llama-server -> BLOCKED with 196608 MB
    bin_180 = tmp_path / "bin_180"
    bin_180.mkdir()
    _write_exec(bin_180 / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        bin_180,
        host_ram_gb=256,
        avail_mb=180 * 1024,
        ps_extra_lines=[f"{uid} 999001 /opt/homebrew/bin/llama-server -m /tmp/other.gguf"],
    )
    env_blk = {**os.environ, "PATH": f"{bin_180}:{os.environ['PATH']}"}
    env_blk.pop("M2M_SKIP_PREFLIGHT", None)
    env_blk.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)
    r_blk = subprocess.run(["bash", str(runner_223)], env=env_blk, capture_output=True, text=True)
    assert r_blk.returncode == 1
    assert "196608 MB" in r_blk.stderr
    assert "Ctrl+C" in r_blk.stderr
    assert "M2M_SKIP_PREFLIGHT=1" in r_blk.stderr

    # 2c. M2M_PREFLIGHT_MIN_AVAIL_MB applied AFTER cap and NEVER capped (9999999 overrides 196608)
    r_override = subprocess.run(
        ["bash", str(runner_223)],
        env={**env_ok, "M2M_PREFLIGHT_MIN_AVAIL_MB": "9999999"},
        capture_output=True,
        text=True,
    )
    assert r_override.returncode == 1
    assert "9999999 MB" in r_override.stderr

    # 3. Counterexample 7 end-to-end: 31 GB disk / 16 GB min_ram_gb model -> 12 GB (12288 MB), NOT 31 GB
    hw24 = _make_fake_hw(ram_gb=24)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw24)
    env_offload = {
        "slug": "qwen4-35b-a3b",
        "profiles": [
            {
                "profile_id": "m4-24g-offload-31g-disk-16g-ram",
                "chip": "Apple M4 Pro (16-core GPU)",
                "ram_gb": 16,
                "min_ram_gb": 16,
                "disk_gb": 31,
                "engine": "llama.cpp (Metal)",
                "quantization": "GGUF Q4",
                "min_macos": "14.0",
                "min_chip": "m1",
                "requires_sudo": False,
                "recipe": {
                    "launch_cmd": f"llama-server -m /path/to/model.gguf --host 127.0.0.1 --port {free_port}",
                },
            }
        ],
    }
    res_off = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "offload31"),
            "ram_gb": 24,
            "profile_override": env_offload,
        },
    )
    runner_off = Path(res_off["run_script"])
    bin_15g = tmp_path / "bin_15g"
    bin_15g.mkdir()
    _write_exec(bin_15g / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        bin_15g,
        host_ram_gb=24,
        avail_mb=15 * 1024,
        ps_extra_lines=[f"{uid} 999002 /opt/homebrew/bin/llama-server -m /tmp/other.gguf"],
    )
    env_15g = {**os.environ, "PATH": f"{bin_15g}:{os.environ['PATH']}"}
    env_15g.pop("M2M_SKIP_PREFLIGHT", None)
    env_15g.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)
    r_off_ok = subprocess.run(["bash", str(runner_off)], env=env_15g, capture_output=True, text=True)
    assert r_off_ok.returncode == 0, r_off_ok.stderr
    assert "MOCK_LLAMA_STARTED" in r_off_ok.stdout

    bin_10g = tmp_path / "bin_10g"
    bin_10g.mkdir()
    _write_exec(bin_10g / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        bin_10g,
        host_ram_gb=24,
        avail_mb=10 * 1024,
        ps_extra_lines=[f"{uid} 999002 /opt/homebrew/bin/llama-server -m /tmp/other.gguf"],
    )
    env_10g = {**os.environ, "PATH": f"{bin_10g}:{os.environ['PATH']}"}
    env_10g.pop("M2M_SKIP_PREFLIGHT", None)
    env_10g.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)
    r_off_blk = subprocess.run(["bash", str(runner_off)], env=env_10g, capture_output=True, text=True)
    assert r_off_blk.returncode == 1
    assert "12288 MB" in r_off_blk.stderr


@pytest.mark.parametrize(
    "cmdline,expected_label",
    [
        ("/Users/x/.model2metal/engines/omlx/bin/omlx serve --port 8000", "omlx"),
        ("python3 -m omlx.cli serve --port 8000", "omlx"),
        ("/opt/homebrew/bin/llama-server -m /tmp/m.gguf --port 18080", "llama-server"),
        ("/opt/homebrew/bin/llama-cli -m /tmp/m.gguf -p hi", "llama-cli"),
        ("/Users/x/.splash/bin/splash serve --model foo", "splash"),
        ("/Users/x/.splash/bin/splash", "splash"),
        ("python3 -m mlx_lm.server --model foo", "mlx_lm"),
        ("/opt/homebrew/bin/mlx-lm server --model foo", "mlx_lm"),
        ("python3 -m mlx_vlm.server --model foo", "mlx_vlm"),
        ("python3 -m mlx_audio.server --port 8001", "mlx_audio"),
        ("/Users/x/.venv/bin/mlx-audio --model foo", "mlx_audio"),
        ("/Users/x/.model2metal/engines/mflux/bin/mflux-generate-flux2 --model dev", "mflux"),
        ("python3 -m mflux --model dev", "mflux"),
        ("/opt/homebrew/bin/draw-things-cli --model foo", "draw-things-cli"),
        ("python3 /Users/x/ComfyUI/main.py --listen 127.0.0.1", "ComfyUI"),
        ("/usr/local/bin/comfyui --port 8188", "ComfyUI"),
        ("python3 -m model2metal.runners.dit_2stage --arch qwen21", "model2metal.runners.dit_2stage"),
    ],
)
def test_preflight_detects_all_whitelisted_engines(tmp_path: Path, monkeypatch, cmdline: str, expected_label: str) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=24)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    free_port = _free_ephemeral_port()
    res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "m"),
            "profile_override": _sample_llamacpp_envelope(free_port),
        },
    )
    runner = Path(res["run_script"])

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_exec(fake_bin / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        fake_bin,
        host_ram_gb=24,
        avail_mb=4096,
        ps_extra_lines=[f"{os.getuid()} 888123 {cmdline}"],
    )
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    env.pop("M2M_SKIP_PREFLIGHT", None)
    env.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)

    proc = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "MOCK_LLAMA_STARTED" not in proc.stdout
    assert expected_label in proc.stderr
    assert "Ctrl+C" in proc.stderr
    assert "M2M_SKIP_PREFLIGHT=1" in proc.stderr


def test_preflight_ignores_non_inference_other_uid_and_warns_low_memory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=24)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    free_port = _free_ephemeral_port()
    res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "warn_model"),
            "profile_override": _sample_llamacpp_envelope(free_port),
        },
    )
    runner = Path(res["run_script"])

    uid = os.getuid()
    other_uid = uid + 1
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_exec(fake_bin / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        fake_bin,
        host_ram_gb=24,
        avail_mb=4096,
        ps_extra_lines=[
            f"{uid} 777001 python3 /Users/dev/app.py",
            f"{uid} 777002 node /Users/dev/server.js",
            f"{uid} 777003 python3 -m http.server 9000",
            f"{uid} 777004 /opt/homebrew/bin/ollama serve",
            f"{uid} 777005 bash /Users/dev/Models/foo/run_m2m_optimized.sh",
            f"{uid} 777006 bash /Users/dev/Models/foo/run_pomavia.sh",
            f"{uid} 777007 bash /Users/dev/Models/start.sh",
            f"{other_uid} 777008 /opt/homebrew/bin/omlx serve --port 8001",
        ],
    )
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    env.pop("M2M_SKIP_PREFLIGHT", None)
    env.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)

    # Low available RAM (4096 MB < 17408 MB) with ZERO active same-UID inference procs ->
    # MUST NOT block; MUST emit yellow low-memory warning to stderr and launch cleanly.
    res_warn = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True)
    assert res_warn.returncode == 0, res_warn.stderr
    assert "MOCK_LLAMA_STARTED" in res_warn.stdout
    assert "\033[33m" in res_warn.stderr
    assert "低内存预警" in res_warn.stderr
    assert "Low Memory Warning" in res_warn.stderr


def test_preflight_ollama_ps_detection_timeout_and_interactive_stop(tmp_path: Path, monkeypatch) -> None:
    """Covers Counterexample 6: Ollama resident model detection, 1.5s timeout, interactive `ollama stop`, non-interactive block."""
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=24)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    free_port = _free_ephemeral_port()
    res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "ollama_case"),
            "profile_override": _sample_llamacpp_envelope(free_port),
        },
    )
    runner = Path(res["run_script"])

    state_file = tmp_path / "ollama_loaded.txt"
    stop_log = tmp_path / "ollama_stop.log"
    state_file.write_text("qwen3.5:9b\n", encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_exec(fake_bin / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    ollama_shim = (
        "#!/bin/sh\n"
        'if [ "$1" = "ps" ]; then\n'
        '  echo "NAME              ID              SIZE      PROCESSOR    UNTIL"\n'
        f'  if [ -s "{state_file}" ]; then\n'
        f'    while IFS= read -r m; do\n'
        '      [ -n "$m" ] && printf "%-17s a1b2c3d4e5f6    7.0 GB    100%% GPU     4 minutes from now\\n" "$m"\n'
        f'    done < "{state_file}"\n'
        "  fi\n"
        "  exit 0\n"
        'elif [ "$1" = "stop" ]; then\n'
        f'  echo "$2" >> "{stop_log}"\n'
        f'  : > "{state_file}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    _make_mock_darwin_mem_bins(
        fake_bin,
        host_ram_gb=24,
        avail_mb=6000,
        ps_extra_lines=[f"{os.getuid()} 666001 /opt/homebrew/bin/ollama serve"],
        ollama_script=ollama_shim,
    )
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    env.pop("M2M_SKIP_PREFLIGHT", None)
    env.pop("M2M_PREFLIGHT_MIN_AVAIL_MB", None)
    env.pop("M2M_NONINTERACTIVE", None)

    # 1. Non-interactive mode -> blocked with exit 1 and ollama model in stderr
    non_int = subprocess.run(["bash", str(runner)], env=env, capture_output=True, text=True)
    assert non_int.returncode == 1
    assert "MOCK_LLAMA_STARTED" not in non_int.stdout
    assert "ollama: qwen3.5:9b (7.0 GB)" in non_int.stderr
    assert "Ctrl+C" in non_int.stderr
    assert "M2M_SKIP_PREFLIGHT=1" in non_int.stderr
    assert not stop_log.exists()

    # 2. Interactive PTY with M2M_NONINTERACTIVE=1 -> never prompts, exits 1 immediately
    rc_ni, out_ni = _run_in_pty(["bash", str(runner)], {**env, "M2M_NONINTERACTIVE": "1"}, reply=None)
    assert rc_ni == 1
    assert "[y/N]" not in out_ni
    assert "Ctrl+C" in out_ni

    # 3. Interactive PTY answering 'n' -> does not stop Ollama model, exits 1
    rc_no, out_no = _run_in_pty(["bash", str(runner)], env, reply="n\n")
    assert rc_no == 1
    assert "[y/N]" in out_no
    assert "MOCK_LLAMA_STARTED" not in out_no
    assert not stop_log.exists()

    # 4. Interactive PTY answering 'y' -> runs `ollama stop qwen3.5:9b` and launches target model
    rc_yes, out_yes = _run_in_pty(["bash", str(runner)], env, reply="y\n")
    assert rc_yes == 0, out_yes
    assert "[y/N]" in out_yes
    assert "MOCK_LLAMA_STARTED" in out_yes
    assert stop_log.read_text(encoding="utf-8").strip() == "qwen3.5:9b"

    # 5. Hanging `ollama ps` (5s) is bounded by 1.5s timeout and never stalls launch
    bin_slow = tmp_path / "bin_slow"
    bin_slow.mkdir()
    _write_exec(bin_slow / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    _make_mock_darwin_mem_bins(
        bin_slow,
        host_ram_gb=24,
        avail_mb=20000,
        ps_extra_lines=[],
        ollama_script="#!/bin/sh\nsleep 5\n",
    )
    env_slow = {**os.environ, "PATH": f"{bin_slow}:{os.environ['PATH']}"}
    env_slow.pop("M2M_SKIP_PREFLIGHT", None)
    t0 = time.monotonic()
    r_slow = subprocess.run(["bash", str(runner)], env=env_slow, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    assert r_slow.returncode == 0, r_slow.stderr
    assert "MOCK_LLAMA_STARTED" in r_slow.stdout
    assert elapsed < 4.0, f"ollama ps timeout did not trigger fast enough: {elapsed:.2f}s"


def test_preflight_interactive_graceful_stop_inference_and_refuse_non_inference_port(tmp_path: Path, monkeypatch) -> None:
    """Covers Counterexample 8 (non-inference port holder never prompted/killed) and interactive SIGTERM of whitelisted inference process."""
    monkeypatch.delenv(recipe_api.KEY_ENV, raising=False)
    hw = _make_fake_hw(ram_gb=24)
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _write_exec(fake_bin / "llama-server", "#!/bin/sh\necho MOCK_LLAMA_STARTED\n")
    # Empty ollama shim so local machine state doesn't interfere; keep real ps/lsof/sysctl/vm_stat
    _write_exec(
        fake_bin / "ollama",
        '#!/bin/sh\necho "NAME    ID    SIZE    PROCESSOR    UNTIL"\n',
    )

    def _spawn_listener(script_path: Path, port: int) -> subprocess.Popen:
        _write_exec(
            script_path,
            f"#!{sys.executable}\n"
            "import signal, socket, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            f"s.bind(('127.0.0.1', {port}))\n"
            "s.listen(1)\n"
            "print('READY', flush=True)\n"
            "while True:\n"
            "    time.sleep(0.5)\n",
        )
        p = subprocess.Popen([str(script_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p.stdout is not None
        assert p.stdout.readline().strip() == "READY"
        return p

    # 1. Counterexample 8: Ordinary non-inference Python web service holds port ->
    #    even inside an interactive PTY, NEVER prompts [y/N], NEVER kills it, exits 1 with port + Ctrl+C + M2M_SKIP_PREFLIGHT=1.
    port_web = _free_ephemeral_port()
    web_proc = _spawn_listener(tmp_path / "my_web_service.py", port_web)
    try:
        res_web = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "qwen4-35b-a3b",
                "model_dir": str(tmp_path / "m_web"),
                "profile_override": _sample_llamacpp_envelope(port_web),
            },
        )
        runner_web = Path(res_web["run_script"])
        env_pty = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
        env_pty.pop("M2M_SKIP_PREFLIGHT", None)
        env_pty.pop("M2M_NONINTERACTIVE", None)

        rc_web, out_web = _run_in_pty(["bash", str(runner_web)], env_pty, reply=None)
        assert rc_web == 1
        assert "[y/N]" not in out_web
        assert "MOCK_LLAMA_STARTED" not in out_web
        assert str(port_web) in out_web
        assert "Ctrl+C" in out_web
        assert "M2M_SKIP_PREFLIGHT=1" in out_web
        assert web_proc.poll() is None, "Non-inference process must NEVER be killed!"
    finally:
        web_proc.terminate()
        web_proc.wait(timeout=5)

    # 2. Whitelisted same-UID inference process (`omlx`) holds target port ->
    #    in interactive PTY, prompts [y/N], sends SIGTERM on 'y', waits for exit + port release, and starts cleanly.
    port_inf = _free_ephemeral_port()
    inf_proc = _spawn_listener(tmp_path / "omlx", port_inf)
    try:
        res_inf = mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": "qwen4-35b-a3b",
                "model_dir": str(tmp_path / "m_inf"),
                "profile_override": _sample_llamacpp_envelope(port_inf),
            },
        )
        runner_inf = Path(res_inf["run_script"])
        env_pty = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
        env_pty.pop("M2M_SKIP_PREFLIGHT", None)
        env_pty.pop("M2M_NONINTERACTIVE", None)

        rc_inf, out_inf = _run_in_pty(["bash", str(runner_inf)], env_pty, reply="y\n")
        assert rc_inf == 0, out_inf
        assert "[y/N]" in out_inf
        assert "omlx" in out_inf
        assert "MOCK_LLAMA_STARTED" in out_inf
        assert inf_proc.wait(timeout=5) in (0, -signal.SIGTERM)
    finally:
        if inf_proc.poll() is None:
            inf_proc.terminate()
            inf_proc.wait(timeout=5)


def test_preflight_generated_runner_zero_secret_leakage(tmp_path: Path, monkeypatch) -> None:
    """V06: Generated runner script never embeds API keys, HF tokens, or forbidden internal terms."""
    monkeypatch.setenv(recipe_api.KEY_ENV, "m2m_secret_test_value_999")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token_888")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_hub_secret_777")
    hw = _make_fake_hw()
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mcp_server, "_free_disk_gb_for_path", lambda _p: 200.0)

    res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "qwen4-35b-a3b",
            "model_dir": str(tmp_path / "secret_check"),
            "use_cn_mirror": True,
            "profile_override": _sample_llamacpp_envelope(18080),
        },
    )
    script = Path(res["run_script"]).read_text(encoding="utf-8")
    subprocess.run(["bash", "-n", res["run_script"]], check=True)
    assert "unset MODEL2METAL_API_KEY" in script
    assert "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN" in script
    for leaked in ("m2m_secret_test_value_999", "hf_secret_token_888", "hf_hub_secret_777"):
        assert leaked not in script
    low = script.lower()
    for term in schema.FORBIDDEN_INTERNAL_TERMS:
        assert term not in low

