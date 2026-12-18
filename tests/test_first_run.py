import base64
import shutil
from pathlib import Path

import pytest

from model2metal.first_run import first_run


def test_remote_or_in_use_never_runs_script(tmp_path):
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        for base, error in [("https://example.org", ValueError), (f"http://127.0.0.1:{sock.getsockname()[1]}", OSError)]:
            with pytest.raises(error):
                first_run(tmp_path / "missing", {"api_base_url": base}, "example", False)
    assert not list(tmp_path.iterdir())


def test_stale_artifact_cannot_pass(tmp_path):
    script = tmp_path / "test.sh"
    script.write_text("exit 0")
    (tmp_path / "run.old").mkdir()
    with pytest.raises(ValueError, match="unique new"):
        first_run(script, {"output_directory": str(tmp_path), "output_file": "out.png"}, "", False)


@pytest.mark.skipif(not (shutil.which("sips") or shutil.which("ffmpeg")), reason="no image decoder")
def test_decodes_fresh_png(tmp_path):
    raw = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    (tmp_path / "image.png").write_bytes(raw)
    script = tmp_path / "test.sh"
    script.write_text('cd "$(dirname "$0")" && mkdir run.new && cp image.png run.new/out.png')
    first_run(script, {"output_directory": str(tmp_path), "output_file": "out.png"}, "", False)


def test_public_result_links_and_chip_columns():
    import hashlib
    from model2metal.registry import load_registry, find_repo_root
    repo = find_repo_root()
    matrix = (repo / "MATRIX.md").read_text().split("<details>")[0]
    assert "M4 · 16 GB | M6 · 16 GB" in matrix
    header = next(line for line in matrix.splitlines() if "M4 · 16 GB | M6 · 16 GB" in line)
    cols = [c.strip() for c in header.split("|")]
    m4_idx = cols.index("M4 · 16 GB")
    m6_idx = cols.index("M6 · 16 GB")
    row = next(line for line in matrix.splitlines() if "qwen4-35b-a3b" in line)
    cells = row.split("|")
    assert "55.7" in cells[m4_idx] and "89.4" in cells[m6_idx]
    board = (repo / "LEADERBOARD.md").read_text()
    for rec in load_registry():
        page = (rec.path / "README.md").read_text()
        for p in rec.profiles:
            key = hashlib.sha256(f"{rec.slug}/{p['profile_id']}".encode()).hexdigest()[:24]
            assert f"#result-{key}" in board
            assert page.count(f'id="result-{key}"') == 1
