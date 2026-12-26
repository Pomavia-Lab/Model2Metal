"""Image & Video Structural Similarity (SSIM) and Perceptual Distance (LPIPS) Engine (v2.0 + v2.1).

Pure Python stdlib fallback (including stdlib PNG/PPM/JSON RGB readers) with optional
NumPy, Pillow, PyTorch/LPIPS, and PyAV/imageio acceleration.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any
import zlib

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

_LPIPS_MODEL_CACHE: dict[str, Any] = {}
_IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".ppm", ".json")
_VIDEO_EXTS: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm", ".gif", ".json")


# ---------------------------------------------------------------------------
# Pure-Stdlib Gaussian SSIM & LPIPS Math (v2.0 Exact Compatibility)
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d_list(size: int = 11, sigma: float = 1.5) -> list[float]:
    mid = (size - 1) / 2.0
    vals = [math.exp(-((i - mid) ** 2) / (2.0 * sigma**2)) for i in range(size)]
    s = sum(vals)
    return [v / s for v in vals]


def _convolve2d_separable_list(img2d: list[list[float]], k1d: list[float]) -> list[list[float]]:
    h = len(img2d)
    w = len(img2d[0]) if h else 0
    klen = len(k1d)
    pad = klen // 2
    if h <= 2 * pad or w <= 2 * pad:
        mean_v = sum(sum(r) for r in img2d) / max(1, h * w)
        return [[mean_v]]
    out_w = w - klen + 1
    tmp: list[list[float]] = []
    for r in img2d:
        tmp.append([sum(r[c + j] * k1d[j] for j in range(klen)) for c in range(out_w)])
    out_h = h - klen + 1
    out: list[list[float]] = []
    for r_idx in range(out_h):
        out.append([sum(tmp[r_idx + j][c] * k1d[j] for j in range(klen)) for c in range(out_w)])
    return out


def _normalize_media_tensor_list(img: Any) -> tuple[int, list[Any]]:
    """Normalize 2D `[H,W]`, 3D `[H,W,C]`, or 4D `[F,H,W,C]` nested lists."""
    if not isinstance(img, (list, tuple)) or not img:
        raise ValueError("Empty media array")
    first = img[0]
    if not isinstance(first, (list, tuple)):
        raise ValueError("Media array must be at least 2D")
    second = first[0]
    if not isinstance(second, (list, tuple)):
        return 3, [[[float(v)] for v in row] for row in img]
    third = second[0]
    if isinstance(third, (list, tuple)):
        return 4, list(img)
    return 3, [[[float(c) for c in px] for px in row] for row in img]


def compute_ssim(ref_rgb: Any, cand_rgb: Any, data_range: float = 255.0) -> float:
    """Compute canonical Wang et al. (2004) 11x11 Gaussian-window Structural Similarity Index (`[0.0, 1.0]`)."""
    if np is not None:
        a = np.asarray(ref_rgb, dtype=np.float64)
        b = np.asarray(cand_rgb, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"SSIM image shape mismatch: {a.shape} vs {b.shape}")
        if a.ndim == 2:
            a = a[..., None]
            b = b[..., None]
        elif a.ndim == 4:
            vals = [compute_ssim(a[i], b[i], data_range=data_range) for i in range(a.shape[0])]
            return round(float(np.mean(vals)), 4)

        k1d = np.asarray(_gaussian_kernel_1d_list(11, 1.5), dtype=np.float64)
        pad = len(k1d) // 2

        def _conv2d_np(m2d: Any) -> Any:
            if m2d.shape[0] <= 2 * pad or m2d.shape[1] <= 2 * pad:
                return np.array([[float(np.mean(m2d))]], dtype=np.float64)
            t = np.apply_along_axis(lambda r: np.convolve(r, k1d, mode="valid"), axis=1, arr=m2d)
            return np.apply_along_axis(lambda r: np.convolve(r, k1d, mode="valid"), axis=0, arr=t)

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        ch_scores: list[float] = []
        for ch in range(a.shape[-1]):
            x = a[..., ch]
            y = b[..., ch]
            mu_x = _conv2d_np(x)
            mu_y = _conv2d_np(y)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y
            sig_x2 = _conv2d_np(x * x) - mu_x2
            sig_y2 = _conv2d_np(y * y) - mu_y2
            sig_xy = _conv2d_np(x * y) - mu_xy
            num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
            ssim_map = num / np.maximum(den, 1e-12)
            ch_scores.append(float(np.clip(np.mean(ssim_map), 0.0, 1.0)))
        return round(float(np.mean(ch_scores)), 4)

    ndim_a, la = _normalize_media_tensor_list(ref_rgb)
    ndim_b, lb = _normalize_media_tensor_list(cand_rgb)
    if ndim_a != ndim_b or len(la) != len(lb):
        raise ValueError("SSIM image shape mismatch")
    if ndim_a == 4:
        f_vals = [compute_ssim(la[i], lb[i], data_range=data_range) for i in range(len(la))]
        return round(sum(f_vals) / len(f_vals), 4)

    h = len(la)
    w = len(la[0])
    ch_n = len(la[0][0])
    if len(lb[0]) != w or len(lb[0][0]) != ch_n:
        raise ValueError("SSIM image shape mismatch")
    k1d_l = _gaussian_kernel_1d_list(11, 1.5)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    scores: list[float] = []
    for ch in range(ch_n):
        x2d = [[la[r][c][ch] for c in range(w)] for r in range(h)]
        y2d = [[lb[r][c][ch] for c in range(w)] for r in range(h)]
        xx2d = [[x2d[r][c] * x2d[r][c] for c in range(w)] for r in range(h)]
        yy2d = [[y2d[r][c] * y2d[r][c] for c in range(w)] for r in range(h)]
        xy2d = [[x2d[r][c] * y2d[r][c] for c in range(w)] for r in range(h)]
        mux = _convolve2d_separable_list(x2d, k1d_l)
        muy = _convolve2d_separable_list(y2d, k1d_l)
        exx = _convolve2d_separable_list(xx2d, k1d_l)
        eyy = _convolve2d_separable_list(yy2d, k1d_l)
        exy = _convolve2d_separable_list(xy2d, k1d_l)
        oh, ow = len(mux), len(mux[0])
        s_acc = 0.0
        for r in range(oh):
            for c in range(ow):
                mx2 = mux[r][c] ** 2
                my2 = muy[r][c] ** 2
                mxy = mux[r][c] * muy[r][c]
                sx2 = exx[r][c] - mx2
                sy2 = eyy[r][c] - my2
                sxy = exy[r][c] - mxy
                num = (2.0 * mxy + c1) * (2.0 * sxy + c2)
                den = max(1e-12, (mx2 + my2 + c1) * (sx2 + sy2 + c2))
                s_acc += num / den
        scores.append(max(0.0, min(1.0, s_acc / (oh * ow))))
    return round(sum(scores) / len(scores), 4)


def compute_lpips(
    ref_rgb: Any,
    cand_rgb: Any,
    *,
    device: str = "cpu",
    allow_fallback: bool = False,
) -> float:
    """Compute Zhang et al. (2018) AlexNet LPIPS perceptual distance (`>= 0.0`, lower is closer)."""
    if np is not None:
        a = np.asarray(ref_rgb, dtype=np.float32)
        b = np.asarray(cand_rgb, dtype=np.float32)
        if a.shape != b.shape:
            raise ValueError(f"LPIPS image shape mismatch: {a.shape} vs {b.shape}")
        if a.ndim == 4:
            vals = [compute_lpips(a[i], b[i], device=device, allow_fallback=allow_fallback) for i in range(a.shape[0])]
            return round(float(np.mean(vals)), 4)

        try:
            import lpips  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            if device not in _LPIPS_MODEL_CACHE:
                loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                _LPIPS_MODEL_CACHE[device] = loss_fn
            loss_fn = _LPIPS_MODEL_CACHE[device]
            ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
            tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
            with torch.no_grad():
                d = float(loss_fn(ta, tb).item())
            return round(max(0.0, d), 4)
        except ImportError:
            if not allow_fallback:
                raise
            an = a / 255.0
            bn = b / 255.0
            l1 = float(np.mean(np.abs(an - bn)))
            gx = float(np.mean(np.abs(np.diff(an, axis=1) - np.diff(bn, axis=1))))
            gy = float(np.mean(np.abs(np.diff(an, axis=0) - np.diff(bn, axis=0))))
            return round(max(0.0, 0.65 * l1 + 0.425 * (gx + gy)), 4)

    if not allow_fallback:
        raise ImportError("PyTorch + lpips (and numpy) required when allow_fallback=False")
    ndim_a, la = _normalize_media_tensor_list(ref_rgb)
    ndim_b, lb = _normalize_media_tensor_list(cand_rgb)
    if ndim_a != ndim_b or len(la) != len(lb):
        raise ValueError("LPIPS image shape mismatch")
    if ndim_a == 4:
        f_vals = [compute_lpips(la[i], lb[i], device=device, allow_fallback=True) for i in range(len(la))]
        return round(sum(f_vals) / len(f_vals), 4)

    h, w, ch_n = len(la), len(la[0]), len(la[0][0])
    l1_acc = 0.0
    gx_acc = 0.0
    gy_acc = 0.0
    for r in range(h):
        for c in range(w):
            for ch in range(ch_n):
                va = la[r][c][ch] / 255.0
                vb = lb[r][c][ch] / 255.0
                l1_acc += abs(va - vb)
                if c + 1 < w:
                    gxa = (la[r][c + 1][ch] - la[r][c][ch]) / 255.0
                    gxb = (lb[r][c + 1][ch] - lb[r][c][ch]) / 255.0
                    gx_acc += abs(gxa - gxb)
                if r + 1 < h:
                    gya = (la[r + 1][c][ch] - la[r][c][ch]) / 255.0
                    gyb = (lb[r + 1][c][ch] - lb[r][c][ch]) / 255.0
                    gy_acc += abs(gya - gyb)
    l1_m = l1_acc / max(1, h * w * ch_n)
    gx_m = gx_acc / max(1, h * max(1, w - 1) * ch_n)
    gy_m = gy_acc / max(1, max(1, h - 1) * w * ch_n)
    return round(max(0.0, 0.65 * l1_m + 0.425 * (gx_m + gy_m)), 4)


# ---------------------------------------------------------------------------
# Pure-Stdlib PNG / PPM / JSON Image & Video I/O (with Optional PIL/PyAV)
# ---------------------------------------------------------------------------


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


def _read_png_rgb_stdlib(path: Path) -> list[list[list[float]]]:
    """Minimal stdlib decoder for 8-bit non-interlaced RGB/RGBA/Grayscale PNG files."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length, ctype = struct.unpack_from(">I4s", data, pos)
        pos += 8
        chunk = data[pos : pos + length]
        pos += length + 4
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 6):
        raise ValueError(
            f"Stdlib PNG reader supports 8-bit non-interlaced Gray/RGB/RGBA only "
            f"(got bit_depth={bit_depth}, color_type={color_type}, interlace={interlace}); install Pillow."
        )
    bpp = 1 if color_type == 0 else (3 if color_type == 2 else 4)
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    prev = bytearray(stride)
    rows: list[list[list[float]]] = []
    idx = 0
    for _ in range(height):
        ftype = raw[idx]
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = scan[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth_predictor(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unsupported PNG scanline filter type {ftype}")
        prev = scan
        row_px: list[list[float]] = []
        if bpp == 1:
            for x in range(width):
                v = float(scan[x])
                row_px.append([v, v, v])
        else:
            for x in range(width):
                base = x * bpp
                row_px.append([float(scan[base]), float(scan[base + 1]), float(scan[base + 2])])
        rows.append(row_px)
    return rows


def write_rgb_png_stdlib(path: Path | str, rgb: Any) -> Path:
    """Write an 8-bit RGB `[H, W, 3]` array to a valid PNG file using pure stdlib `zlib`/`struct`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _, grid = _normalize_media_tensor_list(rgb.tolist() if hasattr(rgb, "tolist") else rgb)
    h = len(grid)
    w = len(grid[0])
    raw_rows = bytearray()
    for r in range(h):
        raw_rows.append(0)  # Filter type None
        for c in range(w):
            px = grid[r][c]
            r_v = max(0, min(255, int(round(px[0]))))
            g_v = max(0, min(255, int(round(px[1] if len(px) > 1 else px[0]))))
            b_v = max(0, min(255, int(round(px[2] if len(px) > 2 else px[0]))))
            raw_rows.extend((r_v, g_v, b_v))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    out_p.write_bytes(png_bytes)
    return out_p


def _read_ppm_rgb_stdlib(path: Path) -> list[list[list[float]]]:
    data = path.read_bytes()
    if data[:2] != b"P6":
        raise ValueError(f"Only binary P6 PPM supported in stdlib fallback: {path}")
    # Parse header tokens skipping # comments
    tokens: list[bytes] = []
    i = 2
    n = len(data)
    while len(tokens) < 3 and i < n:
        while i < n and data[i] in b" \t\r\n":
            i += 1
        if i < n and data[i] == ord("#"):
            while i < n and data[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < n and data[i] not in b" \t\r\n":
            i += 1
        if i > start:
            tokens.append(data[start:i])
    w, h, _maxv = int(tokens[0]), int(tokens[1]), int(tokens[2])
    pixel_start = i + 1
    body = data[pixel_start:]
    rows: list[list[list[float]]] = []
    idx = 0
    for _ in range(h):
        row_px: list[list[float]] = []
        for _ in range(w):
            row_px.append([float(body[idx]), float(body[idx + 1]), float(body[idx + 2])])
            idx += 3
        rows.append(row_px)
    return rows


def _load_image_rgb(path: Path) -> Any:
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(obj, dtype=np.float32) if np is not None else obj
    try:
        from PIL import Image  # type: ignore[import-not-found]

        pil_img = Image.open(path).convert("RGB")
        if np is not None:
            return np.asarray(pil_img, dtype=np.float32)
        w, h = pil_img.size
        flat = list(pil_img.getdata())
        return [[[float(c) for c in flat[r * w + col]] for col in range(w)] for r in range(h)]
    except ImportError:
        if path.suffix.lower() == ".png":
            rows = _read_png_rgb_stdlib(path)
            return np.asarray(rows, dtype=np.float32) if np is not None else rows
        if path.suffix.lower() == ".ppm":
            rows = _read_ppm_rgb_stdlib(path)
            return np.asarray(rows, dtype=np.float32) if np is not None else rows
        raise ImportError(f"Pillow is required to read '{path.suffix}' image files")


def _load_video_frames_rgb(path: Path, max_frames: int = 16) -> Any:
    if path.is_dir():
        frame_files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
        if not frame_files:
            raise ValueError(f"No image frames found in video directory: {path}")
        if len(frame_files) > max_frames:
            step = (len(frame_files) - 1) / max(1, max_frames - 1)
            frame_files = [frame_files[int(round(i * step))] for i in range(max_frames)]
        frames = [_load_image_rgb(fp) for fp in frame_files]
        return np.stack(frames, axis=0) if np is not None else frames

    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(obj, dtype=np.float32) if np is not None else obj

    # Optional PyAV / imageio video decode
    try:
        import av  # type: ignore[import-not-found]

        container = av.open(str(path))
        all_frames = [frame.to_ndarray(format="rgb24").astype("float32") for frame in container.decode(video=0)]
        container.close()
        if not all_frames:
            raise ValueError(f"Decoded 0 frames from {path}")
        if len(all_frames) > max_frames:
            step = (len(all_frames) - 1) / max(1, max_frames - 1)
            all_frames = [all_frames[int(round(i * step))] for i in range(max_frames)]
        return np.stack(all_frames, axis=0) if np is not None else [f.tolist() for f in all_frames]
    except ImportError:
        pass

    try:
        import imageio.v3 as iio  # type: ignore[import-not-found]

        arr = iio.imread(path)
        if len(arr) > max_frames:
            step = (len(arr) - 1) / max(1, max_frames - 1)
            arr = arr[[int(round(i * step)) for i in range(max_frames)]]
        return np.asarray(arr, dtype=np.float32) if np is not None else arr.tolist()
    except ImportError:
        raise ImportError(
            f"PyAV (`av`) or `imageio` is required to decode video file '{path.name}' "
            "(or pass pre-extracted frame directories / JSON tensors)"
        )


def _resize_if_needed(ref_img: Any, cand_path: Path, cand_img: Any) -> Any:
    if np is not None and isinstance(ref_img, np.ndarray) and isinstance(cand_img, np.ndarray):
        if ref_img.shape == cand_img.shape:
            return cand_img
        if ref_img.ndim == 3 and cand_img.ndim == 3:
            try:
                from PIL import Image  # type: ignore[import-not-found]

                c_pil = Image.open(cand_path).convert("RGB").resize((ref_img.shape[1], ref_img.shape[0]))
                return np.asarray(c_pil, dtype=np.float32)
            except ImportError:
                pass
        raise ValueError(f"Media shape mismatch: {ref_img.shape} vs {cand_img.shape}")
    return cand_img


def compare_media_files(
    ref_paths: list[Path],
    cand_paths: list[Path],
    *,
    device: str = "cpu",
    allow_lpips_fallback: bool = False,
) -> dict[str, Any]:
    """Compare aligned lists of reference and candidate images for mean `ssim` and `lpips`."""
    if not ref_paths or len(ref_paths) != len(cand_paths):
        raise ValueError(f"Expected non-empty equal-length image lists, got {len(ref_paths)} vs {len(cand_paths)}")

    ssims: list[float] = []
    lpipss: list[float] = []
    for rp, cp in zip(ref_paths, cand_paths):
        r_img = _load_image_rgb(Path(rp))
        c_img = _resize_if_needed(r_img, Path(cp), _load_image_rgb(Path(cp)))
        ssims.append(compute_ssim(r_img, c_img))
        lpipss.append(compute_lpips(r_img, c_img, device=device, allow_fallback=allow_lpips_fallback))

    mean_ssim = sum(ssims) / len(ssims)
    mean_lpips = sum(lpipss) / len(lpipss)
    return {
        "count": len(ref_paths),
        "ssim_per_sample": [round(x, 4) for x in ssims],
        "lpips_per_sample": [round(x, 4) for x in lpipss],
        "ssim": round(float(mean_ssim), 4),
        "lpips": round(float(mean_lpips), 4),
    }


# ---------------------------------------------------------------------------
# v2.1 10-Prompt Image / 5-Prompt Video Suite Evaluation
# ---------------------------------------------------------------------------


def _evaluate_media_grade(ssim_val: float, lpips_val: float, kind: str) -> dict[str, Any]:
    entry = {"quality_eval_version": "2.1", "ssim": ssim_val, "lpips": lpips_val}
    try:
        from model2metal.schema import evaluate_v21_fidelity  # type: ignore[attr-defined]

        return evaluate_v21_fidelity(entry, category=kind)
    except (ImportError, AttributeError):
        reasons: list[str] = []
        if ssim_val < 0.80:
            reasons.append(f"ssim={ssim_val:.4f} < 0.80")
        if lpips_val > 0.25:
            reasons.append(f"lpips={lpips_val:.4f} > 0.25")
        if reasons:
            return {"grade": None, "passed": False, "reasons": reasons}
        if ssim_val >= 0.97:
            g_s = 1
        elif ssim_val >= 0.90:
            g_s = 2
        elif ssim_val >= 0.84:
            g_s = 3
        else:
            g_s = 4
        if lpips_val <= 0.04:
            g_l = 1
        elif lpips_val <= 0.10:
            g_l = 2
        elif lpips_val <= 0.18:
            g_l = 3
        else:
            g_l = 4
        return {"grade": max(g_s, g_l), "passed": True, "reasons": []}


def _load_expected_media_ids(suite_dir: Path | str | None, kind: str) -> list[str]:
    if suite_dir is None:
        return []
    sdir = Path(suite_dir)
    try:
        from scripts.quality_eval.manifest import load_media_prompts  # type: ignore[import-not-found]

        prompts = load_media_prompts(sdir, kind)
        return [str(p["id"]) for p in prompts if isinstance(p, dict) and p.get("id")]
    except ImportError:
        fname = "image_10_prompts.jsonl" if kind == "image" else "video_5_prompts.jsonl"
        pfile = sdir / "media_prompts" / fname
        if not pfile.is_file():
            raise FileNotFoundError(f"Missing frozen media prompts file: {pfile}")
        ids: list[str] = []
        for line in pfile.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                rec = json.loads(s)
                if rec.get("id"):
                    ids.append(str(rec["id"]))
        return ids


def _list_media_entries(directory: Path, kind: str) -> list[Path]:
    exts = _IMAGE_EXTS if kind == "image" else _VIDEO_EXTS
    items: list[Path] = []
    for p in sorted(directory.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_file() and p.suffix.lower() in exts:
            items.append(p)
        elif kind == "video" and p.is_dir():
            items.append(p)
    return items


def _find_by_id(entries: list[Path], prompt_id: str) -> Path | None:
    for p in entries:
        if p.stem == prompt_id or p.name == prompt_id:
            return p
    for p in entries:
        if p.stem.startswith(prompt_id):
            return p
    return None


def evaluate_media_suite(
    ref_dir: Path | str,
    cand_dir: Path | str,
    suite_dir: Path | str | None = None,
    *,
    kind: str = "image",
    device: str = "cpu",
    allow_lpips_fallback: bool = True,
    max_video_frames: int = 16,
) -> dict[str, Any]:
    """Evaluate 10-prompt Image or 5-prompt Video renders for v2.1 SSIM, LPIPS & `fidelity_grade`."""
    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("image", "video"):
        raise ValueError(f"Unsupported media kind '{kind}' (expected 'image' or 'video')")

    rdir = Path(ref_dir).resolve()
    cdir = Path(cand_dir).resolve()
    if not rdir.is_dir() or not cdir.is_dir():
        raise FileNotFoundError("Both ref_dir and cand_dir must be existing directories")

    ref_entries = _list_media_entries(rdir, kind_norm)
    cand_entries = _list_media_entries(cdir, kind_norm)
    if not ref_entries or not cand_entries:
        raise ValueError("No matching media files found in ref_dir or cand_dir")

    expected_ids = _load_expected_media_ids(suite_dir, kind_norm)
    pairs: list[tuple[str, Path, Path]] = []

    if expected_ids:
        missing_ids: list[str] = []
        for pid in expected_ids:
            rp = _find_by_id(ref_entries, pid)
            cp = _find_by_id(cand_entries, pid)
            if rp is not None and cp is not None:
                pairs.append((pid, rp, cp))
            else:
                missing_ids.append(pid)
        if not pairs and len(ref_entries) == len(cand_entries) == len(expected_ids):
            for pid, rp, cp in zip(expected_ids, ref_entries, cand_entries):
                pairs.append((pid, rp, cp))
        elif missing_ids:
            raise FileNotFoundError(f"Missing media outputs for prompt IDs: {missing_ids}")
    else:
        cand_by_stem = {p.stem: p for p in cand_entries}
        matched_by_stem = [(rp.stem, rp, cand_by_stem[rp.stem]) for rp in ref_entries if rp.stem in cand_by_stem]
        if matched_by_stem:
            pairs = matched_by_stem
        elif len(ref_entries) == len(cand_entries):
            pairs = [(rp.stem, rp, cp) for rp, cp in zip(ref_entries, cand_entries)]
        else:
            raise ValueError(
                f"Cannot align ref_dir ({len(ref_entries)} files) and cand_dir ({len(cand_entries)} files)"
            )

    per_prompt: list[dict[str, Any]] = []
    ssims: list[float] = []
    lpipss: list[float] = []
    for pid, rp, cp in pairs:
        if kind_norm == "image":
            r_arr = _load_image_rgb(rp)
            c_arr = _resize_if_needed(r_arr, cp, _load_image_rgb(cp))
        else:
            r_arr = _load_video_frames_rgb(rp, max_frames=max_video_frames)
            c_arr = _load_video_frames_rgb(cp, max_frames=max_video_frames)
        s_val = compute_ssim(r_arr, c_arr)
        l_val = compute_lpips(r_arr, c_arr, device=device, allow_fallback=allow_lpips_fallback)
        ssims.append(s_val)
        lpipss.append(l_val)
        per_prompt.append({"id": pid, "ssim": s_val, "lpips": l_val})

    mean_ssim = round(sum(ssims) / len(ssims), 4)
    mean_lpips = round(sum(lpipss) / len(lpipss), 4)
    ev = _evaluate_media_grade(mean_ssim, mean_lpips, kind_norm)

    return {
        "quality_eval_version": "2.1",
        "kind": kind_norm,
        "prompt_count": len(per_prompt),
        "expected_prompt_count": 10 if kind_norm == "image" else 5,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "fidelity_grade": ev.get("grade"),
        "passed": bool(ev.get("passed")),
        "reasons": list(ev.get("reasons") or []),
        "ssim_per_sample": [round(x, 4) for x in ssims],
        "lpips_per_sample": [round(x, 4) for x in lpipss],
        "per_prompt": per_prompt,
    }
