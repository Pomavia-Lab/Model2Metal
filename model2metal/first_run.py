"""Optional first-run verification for an explicitly approved local runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

from .recipe_api import child_env
from .verify import _opener, choose_model, chat_local, is_loopback_url


def decode_sample(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError("No new sample to verify.")
    if path.suffix == ".png" and shutil.which("sips"):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "frame.jpg"
            subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(out)],
                           check=True, env=child_env(), stdout=subprocess.DEVNULL)
            if out.is_file() and out.stat().st_size:
                return
    elif shutil.which("ffmpeg"):
        frame = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-protocol_whitelist",
                                "file,pipe", "-i", str(path), "-frames:v", "1", "-vf", "scale=16:16",
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                               check=True, env=child_env(), stdout=subprocess.PIPE)
        if len(frame.stdout) == 16 * 16 * 3:
            return
    else:
        raise ValueError(f"Sample saved at {path}. Install ffmpeg to verify decoding.")
    raise ValueError(f"No decodable frame in {path}.")


def first_run(script: Path, usage: dict, slug: str, zh: bool, timeout: int = 900) -> None:
    command = ["bash", str(script)]
    base = usage.get("api_base_url")
    if not base:
        root = Path(usage["output_directory"])
        before = set(root.glob("run.*"))
        subprocess.run(command, check=True, env=child_env())
        created = set(root.glob("run.*")) - before
        if len(created) != 1 or next(iter(created)).is_symlink():
            raise ValueError("Could not identify a unique new output directory.")
        sample = created.pop() / usage["output_file"]
        decode_sample(sample)
        print("已解码新样片" if zh else "Decoded new sample", sample)
        return

    if not is_loopback_url(base):
        raise ValueError("The runner must use a loopback endpoint.")
    url = urlsplit(base)
    with socket.socket(socket.AF_INET6 if url.hostname == "::1" else socket.AF_INET) as probe:
        probe.bind((url.hostname, url.port or (443 if url.scheme == "https" else 80)))
    client = _opener(base)
    with tempfile.NamedTemporaryFile(dir=script.parent, prefix="startup-", suffix=".log", delete=False) as log:
        print("启动日志" if zh else "Startup log", log.name, flush=True)
        proc = subprocess.Popen(command, env=child_env(), start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                raise ValueError("Timed out waiting for the model. Check the startup log.")
            try:
                with client.open(base.rstrip("/") + "/models", timeout=3) as response:
                    models = json.load(response).get("data")
            except OSError:
                models = None
            if models:
                model = choose_model(models, slug=slug)
                chat_local(base, model, "Reply with just the answer to 2 + 3.")
                if proc.poll() is None:
                    print("已收到回复，开始聊天" if zh else "Reply received. Start chatting", f"m2m chat --url {base}")
                    print("查看状态" if zh else "Status", f"ps -p {proc.pid}", usage["verify_cmd"])
                    return
            time.sleep(1)
        raise ValueError("Runner exited before verification. Check the startup log.")
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise
