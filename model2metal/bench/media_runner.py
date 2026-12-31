"""Pure-stdlib v2 Image & Video benchmark runner with cold/warm timing split and binary artifact fidelity checks."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from typing import Any
import urllib.request
import zlib

from ..hardware import detect_hardware
from ..schema import OS_WIRED_BASE_GIB, interpolate_memory_budget_gib
from ..verify import _opener
from .report import (
    apply_report_to_profile_yaml,
    emit_candidate_profile_yaml,
    sanitize_telemetry_paths,
    serialize_sanitized_jsonl,
    stage_and_commit_bench_outputs,
    write_json_report,
)
from .sampler import WiredMemorySampler, capture_idle_base_wired_bytes, wait_pid_without_reaping

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"mvex", b"moof", b"traf"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sample_mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return mean, math.sqrt(max(0.0, var))


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _parse_png_stdlib(data: bytes) -> dict[str, Any] | None:
    """Pure-stdlib PNG IHDR + zlib IDAT scanline unfiltering & pixel mean/std extractor."""
    if len(data) < 33 or not data.startswith(_PNG_SIGNATURE):
        return None

    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace = 0
    palette: bytes = b""
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            break
        payload = data[pos : pos + length]
        pos += length + 4  # skip CRC

        if ctype == b"IHDR" and len(payload) >= 13:
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", payload[:13])
        elif ctype == b"PLTE":
            palette = payload
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0 or not idat_parts:
        return None
    if interlace != 0 or bit_depth not in (8, 16):
        return None

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        return None
    channels = channels_map[color_type]
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    row_bytes = width * bpp

    raw = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (1 + row_bytes)
    if len(raw) < expected_len:
        return None

    prev_row = bytearray(row_bytes)
    curr_row = bytearray(row_bytes)
    samples: list[float] = []
    # Subsample rows & columns on large images to keep pure-Python runtime <15ms
    row_stride = max(1, height // 256)
    col_stride = max(1, width // 256)

    offset = 0
    for y in range(height):
        ftype = raw[offset]
        offset += 1
        scan = raw[offset : offset + row_bytes]
        offset += row_bytes

        if ftype == 0:
            curr_row[:] = scan
        elif ftype == 1:
            for i in range(row_bytes):
                a = curr_row[i - bpp] if i >= bpp else 0
                curr_row[i] = (scan[i] + a) & 0xFF
        elif ftype == 2:
            for i in range(row_bytes):
                curr_row[i] = (scan[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(row_bytes):
                a = curr_row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                curr_row[i] = (scan[i] + ((a + b) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(row_bytes):
                a = curr_row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                curr_row[i] = (scan[i] + _paeth_predictor(a, b, c)) & 0xFF
        else:
            return None

        if y % row_stride == 0:
            for x in range(0, width, col_stride):
                px_off = x * bpp
                if color_type == 3 and palette:
                    idx = curr_row[px_off]
                    pal_off = idx * 3
                    if pal_off + 3 <= len(palette):
                        samples.extend((float(palette[pal_off]), float(palette[pal_off + 1]), float(palette[pal_off + 2])))
                    else:
                        samples.append(float(idx))
                elif bytes_per_sample == 1:
                    color_ch = 3 if color_type == 6 else (1 if color_type == 4 else channels)
                    for ch in range(color_ch):
                        samples.append(float(curr_row[px_off + ch]))
                else:
                    color_ch = 3 if color_type == 6 else (1 if color_type == 4 else channels)
                    for ch in range(color_ch):
                        hi = curr_row[px_off + ch * 2]
                        lo = curr_row[px_off + ch * 2 + 1]
                        samples.append(((hi << 8) | lo) / 257.0)

        prev_row, curr_row = curr_row, prev_row

    mean, std = _sample_mean_std(samples)
    return {
        "format": "png",
        "width": width,
        "height": height,
        "pixel_mean": round(mean, 2),
        "pixel_std": round(std, 2),
    }


def _parse_ppm_stdlib(data: bytes) -> dict[str, Any] | None:
    """Pure-stdlib Netpbm P5 (PGM) / P6 (PPM) binary parser."""
    if len(data) < 12 or data[:2] not in (b"P5", b"P6"):
        return None
    magic = data[:2].decode("ascii")
    channels = 3 if magic == "P6" else 1

    idx = 2
    tokens: list[bytes] = []
    n = len(data)
    while len(tokens) < 3 and idx < n:
        while idx < n and data[idx] in b" \t\r\n":
            idx += 1
        if idx < n and data[idx] == ord("#"):
            while idx < n and data[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and data[idx] not in b" \t\r\n#":
            idx += 1
        if idx > start:
            tokens.append(data[start:idx])

    if len(tokens) < 3 or idx >= n:
        return None
    # Consume single whitespace delimiter before binary raster
    if data[idx] in b" \t\r\n":
        idx += 1

    width = int(tokens[0])
    height = int(tokens[1])
    maxval = int(tokens[2])
    if width <= 0 or height <= 0 or maxval <= 0:
        return None

    bps = 1 if maxval < 256 else 2
    raster = data[idx : idx + width * height * channels * bps]
    if not raster:
        return None

    step = max(1, len(raster) // (65536 * bps))
    if bps == 1:
        scale = 255.0 / maxval
        samples = [raster[i] * scale for i in range(0, len(raster), step)]
    else:
        scale = 255.0 / maxval
        samples = [
            ((raster[i] << 8) | raster[i + 1]) * scale
            for i in range(0, len(raster) - 1, 2 * step)
        ]
    mean, std = _sample_mean_std(samples)
    return {
        "format": "ppm" if magic == "P6" else "pgm",
        "width": width,
        "height": height,
        "pixel_mean": round(mean, 2),
        "pixel_std": round(std, 2),
    }


def _parse_bmp_stdlib(data: bytes) -> dict[str, Any] | None:
    """Pure-stdlib uncompressed 8/24/32-bit BMP parser."""
    if len(data) < 54 or data[:2] != b"BM":
        return None
    pixel_offset = struct.unpack_from("<I", data, 10)[0]
    dib_size = struct.unpack_from("<I", data, 14)[0]
    if dib_size < 40 or pixel_offset >= len(data):
        return None
    width, raw_height, _planes, bpp, compression = struct.unpack_from("<iiHHI", data, 18)
    height = abs(raw_height)
    if width <= 0 or height <= 0 or bpp not in (8, 24, 32) or compression not in (0, 3):
        return None

    bytes_pp = bpp // 8
    row_padded = ((width * bytes_pp + 3) // 4) * 4
    row_stride = max(1, height // 256)
    col_stride = max(1, width // 256)
    samples: list[float] = []

    for y in range(0, height, row_stride):
        row_off = pixel_offset + y * row_padded
        if row_off + width * bytes_pp > len(data):
            break
        for x in range(0, width, col_stride):
            px_off = row_off + x * bytes_pp
            color_ch = 1 if bytes_pp == 1 else 3
            for ch in range(color_ch):
                samples.append(float(data[px_off + ch]))

    if not samples:
        return None
    mean, std = _sample_mean_std(samples)
    return {
        "format": "bmp",
        "width": width,
        "height": height,
        "pixel_mean": round(mean, 2),
        "pixel_std": round(std, 2),
    }


def inspect_image_artifact(path: Path) -> dict[str, Any]:
    """Verify image artifact existence, SHA256, dimensions, and non-blank pixel standard deviation (`std > 1.0`)."""
    if not path.is_file():
        raise FileNotFoundError(f"Generated image artifact not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Generated image artifact is empty (0 bytes): {path}")

    sha256 = _sha256_file(path)
    raw = path.read_bytes()

    parsed = _parse_png_stdlib(raw) or _parse_ppm_stdlib(raw) or _parse_bmp_stdlib(raw)
    if parsed is None and platform.system() == "Darwin":
        sips_bin = shutil.which("sips") or "/usr/bin/sips"
        if Path(sips_bin).is_file():
            with tempfile.TemporaryDirectory(prefix="m2m_img_probe_") as tmp_dir:
                tmp_bmp = Path(tmp_dir) / "converted.bmp"
                proc = subprocess.run(
                    [sips_bin, "-s", "format", "bmp", str(path), "--out", str(tmp_bmp)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=15.0,
                )
                if proc.returncode == 0 and tmp_bmp.is_file():
                    parsed = _parse_bmp_stdlib(tmp_bmp.read_bytes())
                    if parsed is not None:
                        parsed["format"] = path.suffix.lstrip(".").lower() or "image"

    if parsed is None:
        raise ValueError(f"Unsupported or corrupt image artifact '{path.name}' (unable to decode pixels).")

    pixel_std = float(parsed["pixel_std"])
    valid = bool(parsed["width"] > 0 and parsed["height"] > 0 and pixel_std > 1.0)
    return {
        "valid": valid,
        "format": parsed["format"],
        "width": parsed["width"],
        "height": parsed["height"],
        "resolution": f"{parsed['width']}x{parsed['height']}",
        "pixel_mean": parsed["pixel_mean"],
        "pixel_std": pixel_std,
        "size_bytes": size_bytes,
        "sha256": sha256,
    }


def _iter_mp4_boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size32, btype = struct.unpack_from(">I4s", data, pos)
        hdr = 8
        if size32 == 1:
            if pos + 16 > end:
                break
            box_size = struct.unpack_from(">Q", data, pos + 8)[0]
            hdr = 16
        elif size32 == 0:
            box_size = end - pos
        else:
            box_size = size32
        if box_size < hdr or pos + box_size > end:
            break
        yield btype, pos + hdr, pos + box_size
        pos += box_size


def _parse_mp4_track(data: bytes, start: int, end: int) -> dict[str, Any]:
    track: dict[str, Any] = {
        "handler": "",
        "width": 0,
        "height": 0,
        "timescale": 0,
        "duration": 0,
        "sample_sizes": [],
        "chunk_offsets": [],
        "stsc": [],
    }

    def _walk(s: int, e: int) -> None:
        for btype, p_start, p_end in _iter_mp4_boxes(data, s, e):
            plen = p_end - p_start
            if btype in _MP4_CONTAINERS:
                _walk(p_start, p_end)
            elif btype == b"tkhd" and plen >= 84:
                ver = data[p_start]
                wh_off = p_start + (88 if ver == 1 else 76)
                if wh_off + 8 <= p_end:
                    w_fp, h_fp = struct.unpack_from(">II", data, wh_off)
                    track["width"] = max(track["width"], w_fp >> 16)
                    track["height"] = max(track["height"], h_fp >> 16)
            elif btype == b"mdhd" and plen >= 20:
                ver = data[p_start]
                if ver == 1 and plen >= 32:
                    ts, dur = struct.unpack_from(">IQ", data, p_start + 20)
                else:
                    ts, dur = struct.unpack_from(">II", data, p_start + 12)
                track["timescale"] = ts
                track["duration"] = dur
            elif btype == b"hdlr" and plen >= 12:
                htype = data[p_start + 8 : p_start + 12].decode("ascii", errors="ignore")
                track["handler"] = htype
            elif btype == b"stsz" and plen >= 12:
                uniform_sz, count = struct.unpack_from(">II", data, p_start + 4)
                if uniform_sz > 0:
                    track["sample_sizes"] = [uniform_sz] * min(count, 100_000)
                else:
                    avail = min(count, (plen - 12) // 4)
                    track["sample_sizes"] = list(struct.unpack_from(f">{avail}I", data, p_start + 12))
            elif btype == b"stco" and plen >= 8:
                count = min(struct.unpack_from(">I", data, p_start + 4)[0], (plen - 8) // 4)
                track["chunk_offsets"] = list(struct.unpack_from(f">{count}I", data, p_start + 8))
            elif btype == b"co64" and plen >= 8:
                count = min(struct.unpack_from(">I", data, p_start + 4)[0], (plen - 8) // 8)
                track["chunk_offsets"] = list(struct.unpack_from(f">{count}Q", data, p_start + 8))
            elif btype == b"stsc" and plen >= 8:
                count = min(struct.unpack_from(">I", data, p_start + 4)[0], (plen - 8) // 12)
                entries: list[tuple[int, int]] = []
                for idx in range(count):
                    first_chunk, samples_per_chunk, _sdi = struct.unpack_from(">III", data, p_start + 8 + idx * 12)
                    entries.append((first_chunk, samples_per_chunk))
                track["stsc"] = entries

    _walk(start, end)
    return track


def _compute_mp4_sample_slices(track: dict[str, Any], file_len: int) -> list[tuple[int, int]]:
    sizes: list[int] = track["sample_sizes"]
    chunks: list[int] = track["chunk_offsets"]
    stsc: list[tuple[int, int]] = track["stsc"]
    if not sizes or not chunks:
        return []

    if not stsc:
        stsc = [(1, max(1, len(sizes) // max(1, len(chunks))))]

    samples_per_chunk_list: list[int] = []
    for c_idx in range(1, len(chunks) + 1):
        spc = stsc[0][1]
        for first_c, n_spc in stsc:
            if c_idx >= first_c:
                spc = n_spc
            else:
                break
        samples_per_chunk_list.append(spc)

    slices: list[tuple[int, int]] = []
    s_idx = 0
    for c_off, spc in zip(chunks, samples_per_chunk_list):
        cur = c_off
        for _ in range(spc):
            if s_idx >= len(sizes):
                break
            sz = sizes[s_idx]
            if 0 <= cur and cur + sz <= file_len and sz > 0:
                slices.append((cur, sz))
            cur += sz
            s_idx += 1
        if s_idx >= len(sizes):
            break
    return slices


def _estimate_interframe_motion_diff(data: bytes, frame_slices: list[tuple[int, int]], mdat_span: tuple[int, int] | None) -> float:
    """Compute non-zero temporal payload delta across consecutive video frames in pure stdlib."""
    spans = frame_slices
    if len(spans) < 2 and mdat_span is not None:
        m_start, m_end = mdat_span
        m_len = m_end - m_start
        if m_len >= 64:
            half = m_len // 2
            spans = [(m_start, half), (m_start + half, m_len - half)]
    if len(spans) < 2:
        return 0.0

    pair_diffs: list[float] = []
    step_pairs = max(1, (len(spans) - 1) // 32)
    for idx in range(0, len(spans) - 1, step_pairs):
        off_a, sz_a = spans[idx]
        off_b, sz_b = spans[idx + 1]
        probe_len = min(sz_a, sz_b, 2048)
        if probe_len <= 0:
            continue
        buf_a = data[off_a : off_a + probe_len]
        buf_b = data[off_b : off_b + probe_len]
        stride = max(1, probe_len // 256)
        diffs = [abs(buf_a[k] - buf_b[k]) for k in range(0, probe_len, stride)]
        if diffs:
            pair_diffs.append(sum(diffs) / len(diffs))
        if abs(sz_a - sz_b) > 0 and (not diffs or sum(diffs) == 0):
            pair_diffs.append(min(255.0, abs(sz_a - sz_b) / max(1.0, float(max(sz_a, sz_b))) * 100.0))

    return round(sum(pair_diffs) / len(pair_diffs), 3) if pair_diffs else 0.0


def inspect_video_artifact(path: Path) -> dict[str, Any]:
    """Verify MP4/MOV video container atoms (`ftyp`/`moov`/`mdat`), video frame track, audio track, and motion delta."""
    if not path.is_file():
        raise FileNotFoundError(f"Generated video artifact not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Generated video artifact is empty (0 bytes): {path}")

    sha256 = _sha256_file(path)
    data = path.read_bytes()

    has_ftyp = False
    has_moov = False
    mdat_bytes = 0
    first_mdat_span: tuple[int, int] | None = None
    tracks: list[dict[str, Any]] = []

    for btype, p_start, p_end in _iter_mp4_boxes(data, 0, len(data)):
        if btype == b"ftyp":
            has_ftyp = True
        elif btype == b"mdat":
            chunk_len = max(0, p_end - p_start)
            mdat_bytes += chunk_len
            if first_mdat_span is None and chunk_len > 0:
                first_mdat_span = (p_start, p_end)
        elif btype == b"moov":
            has_moov = True
            for sub_type, t_start, t_end in _iter_mp4_boxes(data, p_start, p_end):
                if sub_type == b"trak":
                    tracks.append(_parse_mp4_track(data, t_start, t_end))

    video_tracks = [t for t in tracks if t["handler"] == "vide"]
    audio_tracks = [t for t in tracks if t["handler"] == "soun"]

    has_video = len(video_tracks) > 0
    has_audio = len(audio_tracks) > 0
    width = 0
    height = 0
    frame_count = 0
    duration_s = 0.0
    fps = 0.0
    motion_diff = 0.0

    if video_tracks:
        vt = video_tracks[0]
        width = int(vt["width"])
        height = int(vt["height"])
        frame_count = len(vt["sample_sizes"])
        if vt["timescale"] > 0 and vt["duration"] > 0:
            duration_s = round(float(vt["duration"]) / float(vt["timescale"]), 2)
        if duration_s > 0 and frame_count > 0:
            fps = round(frame_count / duration_s, 2)
        slices = _compute_mp4_sample_slices(vt, len(data))
        motion_diff = _estimate_interframe_motion_diff(data, slices, first_mdat_span)

    audio_samples = sum(len(at["sample_sizes"]) for at in audio_tracks)
    audio_bytes = sum(sum(at["sample_sizes"]) for at in audio_tracks)
    audio_non_empty = bool(has_audio and audio_samples > 0 and audio_bytes > 0)

    # Optional ffprobe metadata enrichment when installed on host
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,width,height,nb_frames,r_frame_rate,duration",
                    "-of",
                    "json",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                probe_info = json.loads(proc.stdout)
                for st in probe_info.get("streams") or []:
                    ctype = st.get("codec_type")
                    if ctype == "video":
                        has_video = True
                        width = width or int(st.get("width") or 0)
                        height = height or int(st.get("height") or 0)
                        if not frame_count and str(st.get("nb_frames") or "").isdigit():
                            frame_count = int(st["nb_frames"])
                        if duration_s <= 0 and st.get("duration"):
                            try:
                                duration_s = round(float(st["duration"]), 2)
                            except ValueError:
                                pass
                        if fps <= 0 and isinstance(st.get("r_frame_rate"), str) and "/" in st["r_frame_rate"]:
                            num_s, den_s = st["r_frame_rate"].split("/", 1)
                            if num_s.isdigit() and den_s.isdigit() and int(den_s) > 0:
                                fps = round(int(num_s) / int(den_s), 2)
                    elif ctype == "audio":
                        has_audio = True
                        if mdat_bytes > 0:
                            audio_non_empty = True
        except Exception:
            pass

    if not (has_ftyp or has_moov):
        raise ValueError(f"Unsupported or corrupt video container '{path.name}' (missing ISO-BMFF ftyp/moov atoms).")

    valid = bool(
        has_moov
        and mdat_bytes > 0
        and has_video
        and frame_count >= 1
        and (frame_count < 2 or motion_diff > 0.0)
    )

    return {
        "valid": valid,
        "format": path.suffix.lstrip(".").lower() or "mp4",
        "has_ftyp": has_ftyp,
        "has_moov": has_moov,
        "mdat_bytes": mdat_bytes,
        "has_video_track": has_video,
        "has_audio_track": has_audio,
        "audio_non_empty": audio_non_empty,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "fps": fps,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if (width > 0 and height > 0) else "",
        "motion_diff": motion_diff,
        "size_bytes": size_bytes,
        "sha256": sha256,
    }


def _infer_output_path_from_cmd(cmd: str, category: str) -> Path | None:
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()

    def _is_placeholder(val: str) -> bool:
        return "{output}" in val or "{out}" in val

    for idx, tok in enumerate(tokens):
        if tok in ("--output", "--out", "-o", "--output-image", "--output-video", "--out-png", "--out-mp4") and idx + 1 < len(tokens):
            cand = tokens[idx + 1]
            if not cand.startswith("-") and not _is_placeholder(cand):
                return Path(os.path.expanduser(cand))
        for prefix in ("--output=", "--out=", "--out-png=", "--out-mp4="):
            if tok.startswith(prefix):
                val = tok[len(prefix) :]
                if val and not _is_placeholder(val):
                    return Path(os.path.expanduser(val))

    exts = (".png", ".bmp", ".ppm", ".jpg", ".jpeg", ".webp") if category == "image" else (".mp4", ".mov")
    for tok in reversed(tokens):
        if tok.lower().endswith(exts) and not _is_placeholder(tok):
            return Path(os.path.expanduser(tok))
    return None


def _infer_engine_from_cmd(cmd: str, category: str) -> str:
    low = cmd.lower()
    if "draw-things" in low or "draw_things" in low:
        return "Draw Things CLI"
    if "mflux" in low:
        return "mflux"
    if "mlx_video" in low or "mlx-video" in low:
        return "mlx-video"
    if "sd-cli" in low or "stable-diffusion.cpp" in low:
        return "stable-diffusion.cpp"
    if "torch" in low or "diffusers" in low or "mps" in low:
        return "PyTorch MPS"
    return "Local Metal Image Engine" if category == "image" else "Local Metal Video Engine"


def _render_media_command(cmd_template: str, *, seed: int, output_path: Path, run_index: int) -> str:
    return (
        cmd_template.replace("{seed}", str(seed))
        .replace("{output}", shlex.quote(str(output_path)))
        .replace("{run_index}", str(run_index))
    )


def _extract_embedded_resident_timings(stdout: str) -> dict[str, float] | None:
    """Allow an in-process multi-run script to emit `{"m2m_resident_timings": {"cold_e2e_s": ..., "warm_gen_s": ...}}`."""
    for line in (stdout or "").splitlines():
        line_s = line.strip()
        if "m2m_resident_timings" not in line_s or not line_s.startswith("{"):
            continue
        try:
            obj = json.loads(line_s)
            blk = obj.get("m2m_resident_timings")
            if isinstance(blk, dict) and float(blk.get("cold_e2e_s", 0)) > 0 and float(blk.get("warm_gen_s", 0)) > 0:
                return {
                    "cold_e2e_s": float(blk["cold_e2e_s"]),
                    "warm_gen_s": float(blk["warm_gen_s"]),
                }
        except Exception:
            continue
    return None


def _call_resident_media_endpoint(
    resident_url: str,
    *,
    slug: str,
    seed: int,
    output_path: Path,
    run_index: int,
    timeout: float,
) -> float:
    url = resident_url.strip()
    client = _opener(url)
    payload = json.dumps(
        {
            "slug": slug,
            "seed": seed,
            "output": str(output_path),
            "run_index": run_index,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with client.open(req, timeout=timeout) as resp:
        body_bytes = resp.read()
    elapsed = time.perf_counter() - t0

    # If the resident endpoint returns raw binary media directly or JSON containing base64/path, persist if needed
    if body_bytes:
        if body_bytes.startswith(_PNG_SIGNATURE) or body_bytes[:2] in (b"BM", b"P6", b"P5") or b"ftyp" in body_bytes[:16]:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(body_bytes)
    return elapsed


_SHELL_META_RE = re.compile(r"[|&;<>()`$\n]")
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _kill_process_or_group(proc: subprocess.Popen[str], *, use_process_group: bool) -> None:
    import signal

    if use_process_group:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def _run_media_subprocess(
    rendered_cmd: str,
    *,
    env: dict[str, str],
    timeout: float,
    sampler: WiredMemorySampler,
) -> tuple[int, str, str]:
    """Execute a media generator via `subprocess.Popen` so `sampler` tracks real child PIDs via XNU rusage.

    - Parses leading `KEY=VAL` assignments into `env` so `MLX_ENABLE_INT8_QMM=1 mflux-generate ...`
      executes directly with `shell=False` (no SIP `/bin/sh` wrapper).
    - Uses Darwin `waitid(WEXITED | WNOWAIT)` to sample final `proc_pid_rusage` while the exited child
      is still in zombie state (zero `ESRCH` race), then reaps cleanly via `proc.wait()`.
    - When `shell=True` is unavoidable, uses `start_new_session=True` and kills the full process group on timeout.
    """
    import threading

    eff_env = dict(env)
    use_shell = bool(_SHELL_META_RE.search(rendered_cmd))
    argv: list[str] | None = None
    if not use_shell:
        try:
            tokens = shlex.split(rendered_cmd)
            idx = 0
            while idx < len(tokens):
                m_env = _ENV_ASSIGN_RE.match(tokens[idx])
                if not m_env:
                    break
                eff_env[m_env.group(1)] = m_env.group(2)
                idx += 1
            if idx < len(tokens):
                argv = tokens[idx:]
            else:
                use_shell = True
        except ValueError:
            use_shell = True

    if use_shell:
        proc = subprocess.Popen(
            rendered_cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=eff_env,
            start_new_session=True,
        )
    else:
        assert argv is not None
        proc = subprocess.Popen(
            argv,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=eff_env,
        )

    sampler.attach_pid(proc.pid, is_new_process=True)

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream: Any, sink: list[str]) -> None:
        if stream is None:
            return
        try:
            sink.append(stream.read())
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    try:
        waited_zombie = wait_pid_without_reaping(proc.pid, timeout)
        if waited_zombie is False:
            _kill_process_or_group(proc, use_process_group=use_shell)
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            raise subprocess.TimeoutExpired(rendered_cmd, timeout)
        if waited_zombie is True:
            # Child is in zombie state (not yet reaped): capture exact lifetime/interval kernel peak before wait()!
            sampler.sample_rusage_once(is_baseline=False)
            rc = int(proc.wait(timeout=5.0) or 0)
        else:
            # Non-Darwin fallback
            try:
                rc = int(proc.wait(timeout=timeout) or 0)
            except subprocess.TimeoutExpired:
                _kill_process_or_group(proc, use_process_group=use_shell)
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                raise
            sampler.sample_rusage_once(is_baseline=False)
    finally:
        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)

    return rc, "".join(out_chunks), "".join(err_chunks)


def run_media_benchmark(
    category: str = "image",
    *,
    slug: str,
    cmd: str,
    runs: int = 2,
    seed: int = 42,
    output_path: str | Path | None = None,
    output_image: str | Path | None = None,
    output_video: str | Path | None = None,
    resident_url: str = "",
    out: str | Path | None = None,
    out_path: str | Path | None = None,
    raw_jsonl: str | Path | None = None,
    raw_jsonl_path: str | Path | None = None,
    emit_yaml: str | Path | None = None,
    emit_yaml_path: str | Path | None = None,
    update_profile: str | Path | None = None,
    update_profile_path: str | Path | None = None,
    engine: str = "",
    quantization: str = "",
    hf_repo: str = "",
    hf_revision: str = "",
    chip: str = "",
    ram_gb: int = 0,
    gpu_cores: int | None = None,
    requires_sudo: bool = False,
    contributor: str = "@community",
    timeout: float = 1800.0,
    target_pid: int | None = None,
    max_footprint_gib: float | None = None,
    repo_root: Path | None = None,
    sampler: WiredMemorySampler | None = None,
    spec_version: str | None = None,
    idle_base_wired_bytes: int | None = None,
    role_tag: str = "",
    strict_yaml: bool = False,
) -> dict[str, Any]:
    """Run the Model2Metal v2.0/v3.0 Image/Video benchmark with cold/warm split, `vm_stat` zero-swap, and artifact audit."""
    norm_cat = category.strip().lower()
    if norm_cat not in ("image", "video"):
        raise ValueError(f"Unsupported media benchmark category '{category}'. Expected 'image' or 'video'.")
    eff_slug = slug.strip()
    if not eff_slug:
        raise ValueError("`slug` is required for run_media_benchmark")
    if not cmd.strip():
        raise ValueError("`cmd` is required for run_media_benchmark")

    eff_runs = max(1, int(runs))
    rep_mode = "full" if eff_runs >= 2 else "quick"

    req_spec = str(spec_version).strip() if (spec_version is not None and str(spec_version).strip()) else None
    if req_spec is not None and req_spec not in ("2.0", "3.0"):
        raise ValueError(f"Unsupported spec_version '{req_spec}'. Expected '2.0' or '3.0'.")
    eff_spec_version = req_spec if req_spec is not None else ("3.0" if eff_runs >= 2 else "2.0")

    eff_emit = emit_yaml_path or emit_yaml
    eff_update = update_profile_path or update_profile
    if eff_spec_version == "3.0" and eff_runs < 2 and (eff_emit or eff_update):
        raise ValueError(
            f"v3.0 media benchmark with runs={eff_runs} (mode='quick') cannot emit or update a certified Profile YAML "
            "(runs >= 2 / mode='full' required)"
        )

    explicit_out = output_path or (output_image if norm_cat == "image" else output_video) or output_image or output_video
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None

    if explicit_out:
        target_out = Path(os.path.expanduser(str(explicit_out))).resolve()
    else:
        inferred = _infer_output_path_from_cmd(cmd, norm_cat)
        if inferred is not None:
            target_out = inferred.resolve()
        else:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"m2m_bench_{norm_cat}_")
            ext = ".png" if norm_cat == "image" else ".mp4"
            target_out = Path(temp_dir_obj.name) / f"{eff_slug}_out{ext}"

    target_out.parent.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware()
    eff_chip = chip.strip() or hw.chip or "Apple M4"
    eff_ram = int(ram_gb) if int(ram_gb) > 0 else (hw.ram_gb if hw.ram_gb >= 8 else 16)
    eff_gpu_cores = gpu_cores if (gpu_cores and gpu_cores > 0) else hw.gpu_cores
    eff_engine = engine.strip() or _infer_engine_from_cmd(cmd, norm_cat)

    raw_events: list[dict[str, Any]] = []
    cold_times: list[float] = []
    warm_times: list[float] = []
    embedded_resident: dict[str, float] | None = None

    eff_idle_wired_bytes: int | None = None
    if idle_base_wired_bytes is not None and not isinstance(idle_base_wired_bytes, bool) and int(idle_base_wired_bytes) >= 0:
        eff_idle_wired_bytes = int(idle_base_wired_bytes)

    if sampler is not None:
        active_sampler = sampler
        if hasattr(active_sampler, "ram_gb") and getattr(active_sampler, "ram_gb", None) is None:
            active_sampler.ram_gb = eff_ram
        if (
            hasattr(active_sampler, "idle_base_wired_bytes")
            and getattr(active_sampler, "idle_base_wired_bytes", None) is None
            and eff_idle_wired_bytes is not None
        ):
            active_sampler.idle_base_wired_bytes = eff_idle_wired_bytes
    else:
        # Capture genuine pre-launch host idle Wired Memory before spawning cold media subprocess
        if eff_idle_wired_bytes is None:
            eff_idle_wired_bytes = capture_idle_base_wired_bytes()
        active_sampler = WiredMemorySampler(
            pid=target_pid,
            interval_s=0.25,
            idle_base_wired_bytes=eff_idle_wired_bytes,
            ram_gb=eff_ram,
        )

    try:
        with active_sampler:
            # Run 0: Fresh subprocess Cold E2E measurement
            run0_seed = int(seed)
            rendered_cmd0 = _render_media_command(cmd, seed=run0_seed, output_path=target_out, run_index=0)
            env0 = dict(os.environ)
            env0["M2M_BENCH_SEED"] = str(run0_seed)
            env0["M2M_BENCH_OUTPUT"] = str(target_out)
            env0["M2M_BENCH_RUN_INDEX"] = "0"

            t0 = time.perf_counter()
            rc0, out0, err0 = _run_media_subprocess(
                rendered_cmd0,
                env=env0,
                timeout=timeout,
                sampler=active_sampler,
            )
            dt0 = time.perf_counter() - t0
            if rc0 != 0:
                err_tail = (err0 or out0 or "").strip()[-400:]
                raise RuntimeError(f"Media generator command failed (exit {rc0}): {err_tail}")

            cold_times.append(dt0)
            embedded_resident = _extract_embedded_resident_timings(out0)
            raw_events.append(
                {
                    "run_index": 0,
                    "phase": "cold_subprocess",
                    "seed": run0_seed,
                    "elapsed_s": round(dt0, 4),
                    "cmd": rendered_cmd0,
                }
            )

            # Subsequent runs: resident HTTP warm generation vs cold CLI single-shot repeats
            if resident_url.strip() and eff_runs >= 2:
                if target_pid and int(target_pid) > 0:
                    active_sampler.attach_pid(int(target_pid), is_new_process=False)
                for r_idx in range(1, eff_runs):
                    r_seed = int(seed) + r_idx
                    w_dt = _call_resident_media_endpoint(
                        resident_url,
                        slug=eff_slug,
                        seed=r_seed,
                        output_path=target_out,
                        run_index=r_idx,
                        timeout=timeout,
                    )
                    warm_times.append(w_dt)
                    raw_events.append(
                        {
                            "run_index": r_idx,
                            "phase": "resident_warm",
                            "seed": r_seed,
                            "elapsed_s": round(w_dt, 4),
                            "resident_url": resident_url.strip(),
                        }
                    )
            elif embedded_resident is None and eff_runs >= 2:
                for r_idx in range(1, eff_runs):
                    r_seed = int(seed) + r_idx
                    rendered_i = _render_media_command(cmd, seed=r_seed, output_path=target_out, run_index=r_idx)
                    env_i = dict(os.environ)
                    env_i["M2M_BENCH_SEED"] = str(r_seed)
                    env_i["M2M_BENCH_OUTPUT"] = str(target_out)
                    env_i["M2M_BENCH_RUN_INDEX"] = str(r_idx)

                    ti = time.perf_counter()
                    rci, outi, erri = _run_media_subprocess(
                        rendered_i,
                        env=env_i,
                        timeout=timeout,
                        sampler=active_sampler,
                    )
                    dti = time.perf_counter() - ti
                    if rci != 0:
                        err_tail = (erri or outi or "").strip()[-400:]
                        raise RuntimeError(f"Media generator run #{r_idx} failed (exit {rci}): {err_tail}")
                    cold_times.append(dti)
                    raw_events.append(
                        {
                            "run_index": r_idx,
                            "phase": "cold_subprocess",
                            "seed": r_seed,
                            "elapsed_s": round(dti, 4),
                            "cmd": rendered_i,
                        }
                    )

        # For injected mock samplers without explicit idle_base_wired_bytes, only adopt base_wired_bytes
        # when wired memory actually rose during cold launch (constant mocks fall back to OS_WIRED_BASE_GIB).
        if (
            sampler is not None
            and hasattr(active_sampler, "idle_base_wired_bytes")
            and getattr(active_sampler, "idle_base_wired_bytes", None) is None
            and getattr(active_sampler, "vm_stat_valid", False)
            and getattr(active_sampler, "base_wired_bytes", None) is not None
            and getattr(active_sampler, "peak_wired_bytes", None) is not None
            and int(active_sampler.peak_wired_bytes) > int(active_sampler.base_wired_bytes)
        ):
            active_sampler.idle_base_wired_bytes = active_sampler.base_wired_bytes

        mem_snap = active_sampler.snapshot()
        artifact_info = (
            inspect_image_artifact(target_out)
            if norm_cat == "image"
            else inspect_video_artifact(target_out)
        )
        if not artifact_info["valid"]:
            raise ValueError(f"Generated {norm_cat} artifact failed fidelity gate: {artifact_info}")
        raw_events.append({"phase": "artifact_fidelity", **artifact_info})
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()

    if embedded_resident is not None:
        timing_mode = "resident_warm"
        cold_e2e_s = round(embedded_resident["cold_e2e_s"], 3)
        warm_gen_s = round(embedded_resident["warm_gen_s"], 3)
        gen_s = warm_gen_s
    elif warm_times:
        timing_mode = "resident_warm"
        cold_e2e_s = round(cold_times[0], 3)
        warm_gen_s = round(statistics.mean(warm_times), 3)
        gen_s = warm_gen_s
    else:
        timing_mode = "cold_e2e"
        cold_e2e_s = round(statistics.mean(cold_times), 3)
        warm_gen_s = cold_e2e_s
        gen_s = cold_e2e_s

    # Ensure strictly positive (> 0.001s) metrics for schema validation even on ultra-fast mock scripts
    cold_e2e_s = max(0.001, cold_e2e_s)
    warm_gen_s = max(0.001, warm_gen_s)
    gen_s = warm_gen_s if timing_mode == "resident_warm" else cold_e2e_s

    vm_ok = (
        mem_snap.get("vm_stat_valid") is not False
        and mem_snap.get("valid") is not False
        and isinstance(mem_snap.get("swapouts_delta"), int)
        and not isinstance(mem_snap.get("swapouts_delta"), bool)
        and int(mem_snap["swapouts_delta"]) >= 0
        and isinstance(mem_snap.get("peak_wired_gb"), (int, float))
        and not isinstance(mem_snap.get("peak_wired_gb"), bool)
    )
    raw_therm = str(mem_snap.get("thermal_state") or "unknown").strip().lower()
    therm_ok = (
        mem_snap.get("thermal_valid") is not False
        and mem_snap.get("valid") is not False
        and raw_therm in ("nominal", "fair", "serious")
    )
    telemetry_valid = bool(vm_ok and therm_ok)
    peak_fp_gib = mem_snap.get("peak_true_footprint_gib")
    footprint_ok = True
    footprint_fail_reason = ""
    if max_footprint_gib is not None and float(max_footprint_gib) > 0:
        # Fail-Closed: when --max-footprint-gib is enforced, missing kernel footprint telemetry MUST fail.
        if not isinstance(peak_fp_gib, (int, float)) or isinstance(peak_fp_gib, bool):
            footprint_ok = False
            footprint_fail_reason = "missing_rusage_footprint"
        elif float(peak_fp_gib) > float(max_footprint_gib):
            footprint_ok = False
            footprint_fail_reason = f"{float(peak_fp_gib):.2f}GiB>{float(max_footprint_gib):.2f}GiB"

    metrics: dict[str, Any] = {
        "gen_s": gen_s,
        "cold_e2e_s": cold_e2e_s,
        "warm_gen_s": warm_gen_s,
    }
    if vm_ok:
        metrics["peak_wired_gb"] = round(max(float(mem_snap["peak_wired_gb"]), 0.01), 2)
        swapouts_delta: int | None = int(mem_snap["swapouts_delta"])
    else:
        swapouts_delta = None
    thermal_state = raw_therm if therm_ok else "unknown"

    if artifact_info.get("resolution"):
        metrics["resolution"] = artifact_info["resolution"]
    m_steps = re.search(r"--steps(?:=|\s+)(\d+)", cmd)
    if m_steps:
        metrics["steps"] = int(m_steps.group(1))
    if norm_cat == "video":
        if artifact_info.get("frame_count"):
            metrics["frames"] = int(artifact_info["frame_count"])
        if artifact_info.get("fps"):
            metrics["fps"] = float(artifact_info["fps"])
        if artifact_info.get("duration_s"):
            metrics["duration_s"] = float(artifact_info["duration_s"])

    jsonl_bytes, evidence_sha256 = serialize_sanitized_jsonl(raw_events)
    eff_raw_jsonl = raw_jsonl_path or raw_jsonl

    bench_env: dict[str, Any] = {
        "timing_source": "subprocess_wallclock_and_resident_http" if warm_times else "subprocess_wallclock",
        "runs": eff_runs,
        "seed": int(seed),
        "swapouts_delta": swapouts_delta,
        "thermal_state": thermal_state,
        "artifact_sha256": artifact_info["sha256"],
        "evidence_sha256": evidence_sha256,
    }
    # Unconditionally persist dual-caliber working set & diagnostic fields on BOTH pass and fail
    for ws_key in (
        "effective_working_set_gib",
        "peak_true_footprint_gib",
        "idle_base_wired_gb",
        "idle_base_wired_bytes",
        "net_delta_wired_gib",
        "compressor_delta_mb",
    ):
        ws_val = mem_snap.get(ws_key)
        if ws_val is not None:
            metrics[ws_key] = ws_val
            bench_env[ws_key] = ws_val
    if "effective_working_set_gib" not in metrics and vm_ok and "peak_wired_gb" in metrics:
        os_base = interpolate_memory_budget_gib(OS_WIRED_BASE_GIB, eff_ram)
        fb_ws = round(max(0.1, float(metrics["peak_wired_gb"]) * 1e9 / (1024 ** 3) - os_base), 4)
        metrics["effective_working_set_gib"] = fb_ws
        bench_env["effective_working_set_gib"] = fb_ws

    if not telemetry_valid:
        bench_env["telemetry_valid"] = False
        if mem_snap.get("errors"):
            bench_env["telemetry_errors"] = list(mem_snap["errors"])
    if not footprint_ok:
        bench_env["footprint_exceeded"] = True
        bench_env["max_footprint_gib"] = round(float(max_footprint_gib), 3)
        bench_env["peak_true_footprint_gib"] = peak_fp_gib
    if norm_cat == "image":
        bench_env["pixel_std"] = artifact_info["pixel_std"]
    else:
        bench_env["motion_diff"] = artifact_info["motion_diff"]
        bench_env["audio_non_empty"] = artifact_info["audio_non_empty"]
    if eff_raw_jsonl:
        bench_env["evidence_ref"] = Path(eff_raw_jsonl).name

    fp_tag = f", footprint={footprint_fail_reason}" if (not footprint_ok and footprint_fail_reason) else ""
    if norm_cat == "image":
        q_summary = (
            f"Valid {artifact_info['format'].upper()} {artifact_info['resolution']}, "
            f"pixel_std={artifact_info['pixel_std']:.2f}, swapouts_delta={swapouts_delta}"
            + ("" if telemetry_valid else ", telemetry_valid=false")
            + fp_tag
        )
    else:
        aud_tag = ", audio=non-empty" if artifact_info["audio_non_empty"] else ""
        q_summary = (
            f"Valid {artifact_info['format'].upper()} {artifact_info['frame_count']}f "
            f"{artifact_info['resolution']}{aud_tag}, motion_diff={artifact_info['motion_diff']:.2f}, "
            f"swapouts_delta={swapouts_delta}"
            + ("" if telemetry_valid else ", telemetry_valid=false")
            + fp_tag
        )

    v3_media_ok = (
        eff_spec_version != "3.0"
        or (
            swapouts_delta == 0
            and isinstance(metrics.get("effective_working_set_gib"), (int, float))
            and not isinstance(metrics.get("effective_working_set_gib"), bool)
            and float(metrics["effective_working_set_gib"]) > 0.0
        )
    )
    evidence_tier = "lab-audited" if eff_runs >= 2 else "standard"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    report: dict[str, Any] = {
        "bench_spec_version": eff_spec_version,
        "evidence_tier": evidence_tier,
        "category": norm_cat,
        "slug": eff_slug,
        "mode": rep_mode,
        "timing_mode": timing_mode,
        "cmd": cmd,
        "launch_cmd": cmd,
        "runs": eff_runs,
        "seed": int(seed),
        "verified_date": today,
        "engine": eff_engine,
        "quantization": quantization,
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "requires_sudo": requires_sudo,
        "contributor": contributor,
        "evidence_sha256": evidence_sha256,
        "hardware": {
            "chip": eff_chip,
            "ram_gb": eff_ram,
            "gpu_cores": eff_gpu_cores,
            "macos_version": hw.macos_version,
        },
        "bench_env": bench_env,
        "metrics": metrics,
        "artifact": artifact_info,
        "quality_check": {
            "passed": bool(artifact_info["valid"] and telemetry_valid and footprint_ok and v3_media_ok),
            "summary": q_summary,
        },
        "memory_thermal_sampler": mem_snap,
    }
    if role_tag and role_tag.strip():
        report["role_tag"] = role_tag.strip()

    report = sanitize_telemetry_paths(report)

    eff_out = out_path or out
    stage_and_commit_bench_outputs(
        report,
        jsonl_bytes=jsonl_bytes if eff_raw_jsonl else None,
        raw_jsonl_path=Path(eff_raw_jsonl) if eff_raw_jsonl else None,
        out_path=Path(eff_out) if eff_out else None,
        emit_yaml_path=Path(eff_emit) if eff_emit else None,
        update_profile_path=Path(eff_update) if eff_update else None,
        repo_root=repo_root,
        spec_version=eff_spec_version,
        strict_yaml=strict_yaml,
    )

    return report
