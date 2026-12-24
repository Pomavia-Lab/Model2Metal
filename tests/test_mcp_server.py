"""Tests for PR 1 MCP server features: CN PyPI mirror, local-weights reuse,
zero-key profile_override, Defense 3 preflight, and zero-key engine bootstrap.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from model2metal import engines, mcp_server, recipe_api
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

