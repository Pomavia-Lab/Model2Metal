"""4-Domain Forward KLD, Top-1 Token Agreement & Numeric Fidelity Engine (M2M-QSuite v2.1).

Pure Python stdlib implementation with optional NumPy, MLX, and PyTorch fast paths.
All heavy ML packages are lazily imported so CI-minimal environments pass with zero ML deps.
"""
from __future__ import annotations

from array import array
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any, Iterable, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

KLD_DOMAINS: tuple[str, ...] = ("en", "zh", "code", "tool")
FP16_MAX: float = 65504.0
M2M_LOGITS_MAGIC: bytes = b"M2MLOGIT"
LLAMA_LOGITS_MAGIC: bytes = b"_logits_"

_LLAMA_PPL_RE = re.compile(
    r"(?:Final estimate:\s*PPL\s*=|Mean\s+PPL\(Q\)\s*:)\s*([0-9]+(?:\.[0-9]+)?)",
    re.I,
)
_LLAMA_KLD_RE = re.compile(
    r"(?:Final estimate:\s*KLD\s*=|Mean\s+KLD\s*:)\s*(-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)",
    re.I,
)
_LLAMA_TOP1_RE = re.compile(
    r"(?P<label>Top[- ]?1\s*(?:agreement|match)(?:_pct)?|Same\s+top\s+p|top1_agreement_pct|Final estimate:\s*Top1)"
    r"\s*[:=]\s*(?P<val>[0-9]+(?:\.[0-9]+)?)\s*(?P<pct>%)?",
    re.I,
)


# ---------------------------------------------------------------------------
# Internal Helpers (Pure Stdlib + Optional NumPy)
# ---------------------------------------------------------------------------


def _maybe_tolist(arr: Any) -> Any:
    if isinstance(arr, (list, tuple)):
        return arr
    if np is not None and isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "tolist"):
        return arr.tolist()
    return arr


def _to_2d_float_rows(arr: Any) -> list[list[float]]:
    raw = _maybe_tolist(arr)
    if np is not None and isinstance(raw, np.ndarray):
        a = raw[0] if (raw.ndim == 3 and raw.shape[0] == 1) else raw
        if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D logits [T, V], got shape {raw.shape}")
        return a.astype(float).tolist()
    rows = list(raw)
    if (
        len(rows) == 1
        and isinstance(rows[0], (list, tuple))
        and rows[0]
        and isinstance(rows[0][0], (list, tuple))
    ):
        rows = list(rows[0])
    if not rows or not isinstance(rows[0], (list, tuple)) or not rows[0]:
        raise ValueError("Expected non-empty 2D logits [T, V]")
    vocab = len(rows[0])
    out: list[list[float]] = []
    for r in rows:
        if len(r) != vocab:
            raise ValueError(f"Inconsistent logits row width: expected {vocab}, got {len(r)}")
        out.append([float(x) for x in r])
    return out


def _log_softmax_row(row: Sequence[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    log_z = math.log(sum(exps))
    return [(x - m) - log_z for x in row]


def _argmax_row(row: Sequence[float]) -> int:
    best_i = 0
    best_v = row[0]
    for i in range(1, len(row)):
        v = row[i]
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _flatten_floats(obj: Any) -> list[float]:
    raw = _maybe_tolist(obj)
    if np is not None and isinstance(raw, np.ndarray):
        return raw.astype(np.float64).ravel().tolist()
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return [float(raw)]
    out: list[float] = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            out.extend(_flatten_floats(item))
        return out
    raise ValueError(f"Unsupported tensor type for numeric delta: {type(obj).__name__}")


def _simulate_fp16_scalar(x: float, fp16_max: float = FP16_MAX) -> tuple[float, bool]:
    """Cast float to IEEE-754 float16 using stdlib struct, reporting overflow/non-finite clamp."""
    if not math.isfinite(x):
        if math.isnan(x):
            return 0.0, True
        return math.copysign(fp16_max, x), True
    if abs(x) > fp16_max:
        clamped = math.copysign(fp16_max, x)
        return float(struct.unpack("<e", struct.pack("<e", clamped))[0]), True
    try:
        packed = struct.pack("<e", x)
        val = float(struct.unpack("<e", packed)[0])
        if not math.isfinite(val):
            clamped = math.copysign(fp16_max, x)
            return float(struct.unpack("<e", struct.pack("<e", clamped))[0]), True
        return val, False
    except OverflowError:
        clamped = math.copysign(fp16_max, x)
        return float(struct.unpack("<e", struct.pack("<e", clamped))[0]), True


# ---------------------------------------------------------------------------
# Exact Forward KLD & Top-1 Agreement Math
# ---------------------------------------------------------------------------


def compute_kld_and_top1_from_logits(
    cand_logits: Any,
    targets: Any | None = None,
    ref_logits: Any | None = None,
) -> dict[str, float | int | None]:
    """Compute optional PPL, exact Forward KLD `D_KL(P_ref || P_cand)`, and Top-1 agreement `%`."""
    if np is not None:
        c_arr = np.asarray(_maybe_tolist(cand_logits), dtype=np.float32)
        if c_arr.ndim == 3 and c_arr.shape[0] == 1:
            c_arr = c_arr[0]
        if c_arr.ndim != 2 or c_arr.shape[0] == 0 or c_arr.shape[1] == 0:
            raise ValueError(f"Invalid cand_logits shape: {c_arr.shape}")
        t_len = int(c_arr.shape[0])

        cm = np.max(c_arr, axis=-1, keepdims=True)
        csh = c_arr - cm
        log_q = csh - np.log(np.sum(np.exp(csh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)

        nll: float | None = None
        ppl: float | None = None
        if targets is not None:
            t_arr = np.asarray(_maybe_tolist(targets), dtype=np.int64).reshape(-1)
            if t_arr.shape[0] != t_len:
                raise ValueError(f"Invalid logits/targets shape: {c_arr.shape} vs {t_arr.shape}")
            idx = np.arange(t_len, dtype=np.int64)
            nll = -float(np.mean(log_q[idx, t_arr], dtype=np.float64))
            ppl = float(math.exp(min(nll, 50.0)))

        kld: float | None = None
        top1_pct: float | None = None
        if ref_logits is not None:
            r_arr = np.asarray(_maybe_tolist(ref_logits), dtype=np.float32)
            if r_arr.ndim == 3 and r_arr.shape[0] == 1:
                r_arr = r_arr[0]
            if r_arr.shape != c_arr.shape:
                raise ValueError(f"ref_logits shape {r_arr.shape} != cand_logits shape {c_arr.shape}")
            rm = np.max(r_arr, axis=-1, keepdims=True)
            rsh = r_arr - rm
            log_p = rsh - np.log(np.sum(np.exp(rsh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
            p = np.exp(log_p, dtype=np.float64)
            kl_per_tok = np.sum(p * (log_p.astype(np.float64) - log_q.astype(np.float64)), axis=-1)
            kld = max(0.0, float(np.mean(kl_per_tok)))
            c_top1 = np.argmax(c_arr, axis=-1)
            r_top1 = np.argmax(r_arr, axis=-1)
            top1_pct = float(np.mean(c_top1 == r_top1) * 100.0)

        return {
            "nll": round(nll, 6) if nll is not None else None,
            "ppl": round(ppl, 4) if ppl is not None else None,
            "kld": round(kld, 6) if kld is not None else None,
            "top1_agreement_pct": round(top1_pct, 4) if top1_pct is not None else None,
            "n_positions": t_len,
        }

    c_rows = _to_2d_float_rows(cand_logits)
    t_len = len(c_rows)
    log_q_rows = [_log_softmax_row(r) for r in c_rows]

    nll_val: float | None = None
    ppl_val: float | None = None
    if targets is not None:
        t_list = [int(x) for x in _maybe_tolist(targets)]
        if len(t_list) != t_len:
            raise ValueError(f"Sequence length mismatch: {t_len} vs {len(t_list)}")
        nll_val = -sum(log_q_rows[i][t_list[i]] for i in range(t_len)) / t_len
        ppl_val = math.exp(min(nll_val, 50.0))

    kld_val: float | None = None
    top1_val: float | None = None
    if ref_logits is not None:
        r_rows = _to_2d_float_rows(ref_logits)
        if len(r_rows) != t_len or len(r_rows[0]) != len(c_rows[0]):
            raise ValueError("ref_logits shape mismatch")
        kl_sum = 0.0
        matches = 0
        for r_row, c_row, lq_row in zip(r_rows, c_rows, log_q_rows):
            lp_row = _log_softmax_row(r_row)
            kl_sum += sum(math.exp(lp) * (lp - lq) for lp, lq in zip(lp_row, lq_row))
            if _argmax_row(c_row) == _argmax_row(r_row):
                matches += 1
        kld_val = max(0.0, kl_sum / t_len)
        top1_val = (matches / t_len) * 100.0

    return {
        "nll": round(nll_val, 6) if nll_val is not None else None,
        "ppl": round(ppl_val, 4) if ppl_val is not None else None,
        "kld": round(kld_val, 6) if kld_val is not None else None,
        "top1_agreement_pct": round(top1_val, 4) if top1_val is not None else None,
        "n_positions": t_len,
    }


def compute_ppl_and_kld_from_logits(
    cand_logits: Any,
    target_ids: Any = None,
    ref_logits: Any | None = None,
    *,
    targets: Any | None = None,
) -> dict[str, float | int | None]:
    """v2.0 compatibility wrapper returning `nll`, `ppl`, `kld`, `top1_agreement_pct`, and `n_positions`."""
    t_eff = target_ids if target_ids is not None else targets
    if t_eff is None:
        raise ValueError("target_ids / targets is required for compute_ppl_and_kld_from_logits")
    return compute_kld_and_top1_from_logits(cand_logits, targets=t_eff, ref_logits=ref_logits)


def extract_compact_ref_dist(ref_logits: Any, top_k: int = 256) -> dict[str, Any]:
    """Compress `[T, V]` reference logits into Top-K indices/probs/log-probs, tail mass, and `top1_ids`."""
    if np is not None:
        r_arr = np.asarray(_maybe_tolist(ref_logits), dtype=np.float32)
        if r_arr.ndim == 3 and r_arr.shape[0] == 1:
            r_arr = r_arr[0]
        if r_arr.ndim != 2 or r_arr.shape[0] == 0 or r_arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2D ref_logits, got shape {r_arr.shape}")
        t_len, vocab = r_arr.shape
        k = max(1, min(int(top_k), vocab))
        rm = np.max(r_arr, axis=-1, keepdims=True)
        rsh = r_arr - rm
        log_p = rsh - np.log(np.sum(np.exp(rsh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)
        part_idx = np.argpartition(log_p, -k, axis=-1)[:, -k:]
        rows = np.arange(t_len)[:, None]
        part_vals = log_p[rows, part_idx]
        order = np.argsort(-part_vals, axis=-1)
        top_idx = part_idx[rows, order].astype(np.int32)
        top_logp = part_vals[rows, order].astype(np.float32)
        top_probs = np.exp(top_logp.astype(np.float64)).astype(np.float32)
        top_mass = np.sum(np.exp(top_logp.astype(np.float64)), axis=-1)
        tail_mass = np.clip(1.0 - top_mass, 0.0, 1.0).astype(np.float32)
        top1_ids = np.argmax(r_arr, axis=-1).astype(np.int32)
        return {
            "top_idx": top_idx,
            "top_logp": top_logp,
            "tail_mass": tail_mass,
            "indices": top_idx,
            "probs": top_probs,
            "tail_prob": tail_mass,
            "top1_ids": top1_ids,
            "vocab_size": int(vocab),
        }

    r_rows = _to_2d_float_rows(ref_logits)
    vocab = len(r_rows[0])
    k = max(1, min(int(top_k), vocab))
    top_idx_l: list[list[int]] = []
    top_logp_l: list[list[float]] = []
    top_prob_l: list[list[float]] = []
    tail_l: list[float] = []
    top1_l: list[int] = []
    for row in r_rows:
        lp = _log_softmax_row(row)
        ranked = sorted(range(vocab), key=lambda i: lp[i], reverse=True)[:k]
        tlp = [lp[i] for i in ranked]
        tprob = [math.exp(v) for v in tlp]
        tm = max(0.0, min(1.0, 1.0 - sum(tprob)))
        top_idx_l.append(ranked)
        top_logp_l.append(tlp)
        top_prob_l.append(tprob)
        tail_l.append(tm)
        top1_l.append(_argmax_row(row))
    return {
        "top_idx": top_idx_l,
        "top_logp": top_logp_l,
        "tail_mass": tail_l,
        "indices": top_idx_l,
        "probs": top_prob_l,
        "tail_prob": tail_l,
        "top1_ids": top1_l,
        "vocab_size": int(vocab),
    }


def _extract_vocab_size(compact_ref: dict[str, Any]) -> int:
    raw_v = compact_ref["vocab_size"]
    if isinstance(raw_v, (list, tuple)) or (np is not None and isinstance(raw_v, np.ndarray)):
        return int(raw_v[0])
    return int(raw_v)


def compute_kld_and_top1_against_compact_ref(
    cand_logits: Any,
    compact_ref: dict[str, Any],
) -> dict[str, float | int]:
    """Compute Forward KL Divergence and exact Top-1 agreement `%` against a compact Top-K reference."""
    vocab = _extract_vocab_size(compact_ref)
    raw_idx = compact_ref.get("top_idx") if compact_ref.get("top_idx") is not None else compact_ref["indices"]
    raw_tail = compact_ref.get("tail_mass") if compact_ref.get("tail_mass") is not None else compact_ref["tail_prob"]
    raw_logp = compact_ref.get("top_logp")
    raw_probs = compact_ref.get("probs")
    raw_top1 = compact_ref.get("top1_ids")

    if np is not None:
        c_arr = np.asarray(_maybe_tolist(cand_logits), dtype=np.float32)
        if c_arr.ndim == 3 and c_arr.shape[0] == 1:
            c_arr = c_arr[0]
        if c_arr.ndim != 2 or c_arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D cand_logits, got shape {c_arr.shape}")
        t_len = int(c_arr.shape[0])
        cm = np.max(c_arr, axis=-1, keepdims=True)
        csh = c_arr - cm
        log_q = csh - np.log(np.sum(np.exp(csh, dtype=np.float64), axis=-1, keepdims=True)).astype(np.float32)

        top_idx = np.asarray(raw_idx, dtype=np.int64)
        if top_idx.shape[0] != t_len:
            raise ValueError(f"cand_logits length {t_len} != compact_ref length {top_idx.shape[0]}")
        if raw_logp is not None:
            top_logp = np.asarray(raw_logp, dtype=np.float64)
            top_p = np.exp(top_logp)
        elif raw_probs is not None:
            top_p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-30, 1.0)
            top_logp = np.log(top_p)
        else:
            raise ValueError("compact_ref must provide 'top_logp' or 'probs'")

        tail_mass = np.asarray(raw_tail, dtype=np.float64)
        k = top_idx.shape[1]
        rows = np.arange(t_len)[:, None]
        cand_top_logq = log_q[rows, top_idx].astype(np.float64)
        kl_head = np.sum(top_p * (top_logp - cand_top_logq), axis=-1)
        rem_count = max(1, vocab - k)
        cand_tail_mass = np.clip(1.0 - np.sum(np.exp(cand_top_logq), axis=-1), 1e-12, 1.0)
        mask = tail_mass > 1e-9
        kl_tail = np.zeros_like(kl_head)
        kl_tail[mask] = tail_mass[mask] * (
            np.log(tail_mass[mask] / rem_count) - np.log(cand_tail_mass[mask] / rem_count)
        )
        kld_val = max(0.0, float(np.mean(kl_head + kl_tail)))

        ref_top1 = np.asarray(raw_top1, dtype=np.int64) if raw_top1 is not None else top_idx[:, 0]
        cand_top1 = np.argmax(c_arr, axis=-1)
        top1_pct = float(np.mean(cand_top1 == ref_top1) * 100.0)
        return {
            "kld": round(kld_val, 6),
            "top1_agreement_pct": round(top1_pct, 4),
            "n_positions": t_len,
        }

    c_rows = _to_2d_float_rows(cand_logits)
    t_len = len(c_rows)
    top_idx_l = [list(r) for r in raw_idx]
    if len(top_idx_l) != t_len:
        raise ValueError(f"cand_logits length {t_len} != compact_ref length {len(top_idx_l)}")
    if raw_logp is not None:
        top_logp_l = [[float(v) for v in r] for r in raw_logp]
        top_p_l = [[math.exp(v) for v in r] for r in top_logp_l]
    elif raw_probs is not None:
        top_p_l = [[max(1e-30, min(1.0, float(v))) for v in r] for r in raw_probs]
        top_logp_l = [[math.log(v) for v in r] for r in top_p_l]
    else:
        raise ValueError("compact_ref must provide 'top_logp' or 'probs'")
    tail_l = [float(v) for v in raw_tail]
    ref_top1_l = [int(v) for v in raw_top1] if raw_top1 is not None else [int(idxs[0]) for idxs in top_idx_l]

    k = len(top_idx_l[0])
    rem_count = max(1, vocab - k)
    tot_kl = 0.0
    matches = 0
    for c_row, idxs, tlps, tps, tmass, r_top1 in zip(c_rows, top_idx_l, top_logp_l, top_p_l, tail_l, ref_top1_l):
        lq = _log_softmax_row(c_row)
        clq = [lq[int(i)] for i in idxs]
        kl_h = sum(p * (lp - cq) for p, lp, cq in zip(tps, tlps, clq))
        ctail = max(1e-12, min(1.0, 1.0 - sum(math.exp(cq) for cq in clq)))
        kl_t = tmass * (math.log(tmass / rem_count) - math.log(ctail / rem_count)) if tmass > 1e-9 else 0.0
        tot_kl += kl_h + kl_t
        if _argmax_row(c_row) == r_top1:
            matches += 1

    return {
        "kld": round(max(0.0, tot_kl / t_len), 6),
        "top1_agreement_pct": round((matches / t_len) * 100.0, 4),
        "n_positions": t_len,
    }


def compute_kld_against_compact_ref(cand_logits: Any, compact_ref: dict[str, Any]) -> float:
    """v2.0 compatibility wrapper returning only the scalar Forward KL Divergence."""
    return float(compute_kld_and_top1_against_compact_ref(cand_logits, compact_ref)["kld"])


def compute_streaming_kld_and_top1(
    ref_chunks: Iterable[Any],
    cand_chunks: Iterable[Any],
    *,
    compact_top_k: int | None = None,
) -> dict[str, float | int]:
    """Accumulate exact or compact-ref KLD & Top-1 agreement across chunked sliding-window tensors."""
    total_pos = 0
    weighted_kld = 0.0
    weighted_top1 = 0.0
    for r_chunk, c_chunk in zip(ref_chunks, cand_chunks):
        if compact_top_k is not None:
            cref = extract_compact_ref_dist(r_chunk, top_k=compact_top_k)
            res = compute_kld_and_top1_against_compact_ref(c_chunk, cref)
        else:
            res = compute_kld_and_top1_from_logits(c_chunk, ref_logits=r_chunk)
        n = int(res["n_positions"] or 0)
        if n <= 0:
            continue
        weighted_kld += float(res["kld"] or 0.0) * n
        weighted_top1 += float(res["top1_agreement_pct"] or 0.0) * n
        total_pos += n
    if total_pos == 0:
        raise ValueError("No logit positions were supplied to compute_streaming_kld_and_top1")
    return {
        "kld": round(max(0.0, weighted_kld / total_pos), 6),
        "top1_agreement_pct": round(weighted_top1 / total_pos, 4),
        "n_positions": total_pos,
    }


# ---------------------------------------------------------------------------
# llama-perplexity Stdout & Binary Logits File Parsing
# ---------------------------------------------------------------------------


def parse_llama_perplexity_output(output_text: str) -> dict[str, float | None]:
    """Parse `PPL`, optional `KLD`, and optional `top1_agreement_pct` from `llama-perplexity` stdout."""
    text = output_text or ""
    m_ppl = _LLAMA_PPL_RE.search(text)
    m_kld = _LLAMA_KLD_RE.search(text)
    m_top1 = _LLAMA_TOP1_RE.search(text)

    ppl = round(float(m_ppl.group(1)), 4) if m_ppl else None
    kld = round(max(0.0, float(m_kld.group(1))), 6) if m_kld else None

    top1: float | None = None
    if m_top1:
        val = float(m_top1.group("val"))
        has_pct_sign = bool(m_top1.group("pct"))
        label_low = (m_top1.group("label") or "").lower()
        if not has_pct_sign and 0.0 < val <= 1.0 and "same top p" in label_low:
            val *= 100.0
        top1 = round(max(0.0, min(100.0, val)), 4)

    return {"ppl": ppl, "kld": kld, "top1_agreement_pct": top1}


def _unpack_f32_matrix(
    buf: memoryview,
    n_positions: int,
    vocab_size: int,
    *,
    as_numpy: bool = False,
) -> Any:
    expected = n_positions * vocab_size
    if as_numpy and np is not None:
        return np.frombuffer(buf[: expected * 4], dtype="<f4").reshape(n_positions, vocab_size).copy()
    floats = array("f")
    floats.frombytes(buf[: expected * 4])
    if sys.byteorder != "little":
        floats.byteswap()
    return [list(floats[i * vocab_size : (i + 1) * vocab_size]) for i in range(n_positions)]


def _unpack_i32_list(buf: memoryview, count: int) -> list[int]:
    if np is not None:
        return np.frombuffer(buf[: count * 4], dtype="<i4").tolist()
    ints = array("i")
    ints.frombytes(buf[: count * 4])
    if sys.byteorder != "little":
        ints.byteswap()
    return list(ints)


def _is_llama_b_logits_file(path: Path | str) -> bool:
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 20:
        return False
    with p.open("rb") as fh:
        return fh.read(8) == LLAMA_LOGITS_MAGIC


def _read_llama_b_logits_header(path: Path | str) -> dict[str, Any]:
    """Read 20-byte header + chunk tokens of a `llama-perplexity` `b"_logits_"` quantized log-prob file."""
    p = Path(path)
    size = p.stat().st_size
    if size < 20:
        raise ValueError(f"Truncated b'_logits_' file: {p} ({size} bytes)")
    with p.open("rb") as fh:
        hdr = fh.read(20)
        if hdr[:8] != LLAMA_LOGITS_MAGIC:
            raise ValueError(f"Not a llama b'_logits_' file: {p}")
        n_ctx, n_vocab, n_chunks = struct.unpack("<3I", hdr[8:20])
        if n_ctx == 0 or n_vocab == 0 or n_chunks == 0:
            raise ValueError(f"Invalid b'_logits_' header ({n_ctx}, {n_vocab}, {n_chunks}) in {p}")
        tokens_bytes = n_chunks * n_ctx * 4
        tok_raw = fh.read(tokens_bytes)
        if len(tok_raw) != tokens_bytes:
            raise ValueError(f"Truncated token table in {p}")
    first = n_ctx // 2
    row_bytes = 8 + n_vocab * 2
    rem_bytes = size - 20 - tokens_bytes
    n_scored: int | None = None
    for cand_scored in (n_ctx - first - 1, n_ctx - first, n_ctx):
        if cand_scored > 0 and rem_bytes == n_chunks * cand_scored * row_bytes:
            n_scored = cand_scored
            break
    if n_scored is None:
        raise ValueError(
            f"Unrecognized b'_logits_' payload size in {p}: size={size}, n_ctx={n_ctx}, "
            f"n_vocab={n_vocab}, n_chunks={n_chunks}, rem={rem_bytes}, row_bytes={row_bytes}"
        )
    all_toks = _unpack_i32_list(memoryview(tok_raw), n_chunks * n_ctx)
    chunk_tokens = [all_toks[i * n_ctx : (i + 1) * n_ctx] for i in range(n_chunks)]
    targets: list[int] = []
    target_start = n_ctx - n_scored
    for toks in chunk_tokens:
        targets.extend(toks[target_start:])
    return {
        "path": p,
        "n_ctx": int(n_ctx),
        "vocab_size": int(n_vocab),
        "n_chunks": int(n_chunks),
        "n_scored_per_chunk": int(n_scored),
        "n_positions": int(n_chunks * n_scored),
        "data_offset": 20 + tokens_bytes,
        "row_bytes": int(row_bytes),
        "chunk_tokens": chunk_tokens,
        "targets": targets,
        "format": "llama_b_logits",
        "is_log_probs": True,
    }


def _read_llama_b_logits_rows_slice(
    meta: dict[str, Any],
    start_row: int,
    count: int,
) -> tuple[Any, Any, Any]:
    """Stream `[start_row : start_row + count]` `(scales, biases, u16_mat)` from a `b"_logits_"` file."""
    n_vocab = int(meta["vocab_size"])
    row_bytes = int(meta["row_bytes"])
    byte_off = int(meta["data_offset"]) + int(start_row) * row_bytes
    total_bytes = int(count) * row_bytes
    with Path(meta["path"]).open("rb") as fh:
        fh.seek(byte_off)
        raw = fh.read(total_bytes)
    if len(raw) != total_bytes:
        raise ValueError(f"Short read on {meta['path']} at row {start_row} (got {len(raw)} != {total_bytes})")

    if np is not None:
        rec_dt = np.dtype([("scale", "<f4"), ("bias", "<f4"), ("u16", "<u2", (n_vocab,))])
        arr = np.frombuffer(raw, dtype=rec_dt, count=count)
        return arr["scale"].copy(), arr["bias"].copy(), arr["u16"].copy()

    mv = memoryview(raw)
    scales: list[float] = []
    biases: list[float] = []
    u16_rows: list[list[int]] = []
    for r in range(count):
        off = r * row_bytes
        sc, bi = struct.unpack_from("<2f", mv, off)
        scales.append(float(sc))
        biases.append(float(bi))
        u_arr = array("H")
        u_arr.frombytes(mv[off + 8 : off + row_bytes])
        if sys.byteorder != "little":
            u_arr.byteswap()
        u16_rows.append(list(u_arr))
    return scales, biases, u16_rows


def write_llama_logits_file(
    path: Path | str,
    logits: Any,
    *,
    targets: Sequence[int] | None = None,
    fmt: str = "m2m_bin",
    chunk_tokens: Sequence[Sequence[int]] | None = None,
    n_ctx: int | None = None,
    clamp_min_logp: float = -16.0,
) -> Path:
    """Serialize 2D `[T, V]` logits (and optional targets) in M2M binary, raw 2-int, llama chunked, `llama_b_logits`, or JSON format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _to_2d_float_rows(logits)
    n_pos = len(rows)
    vocab = len(rows[0])
    t_list = [int(x) for x in targets] if targets is not None else None
    if t_list is not None and len(t_list) != n_pos:
        raise ValueError(f"targets length {len(t_list)} != logits length {n_pos}")

    if fmt == "json":
        payload: dict[str, Any] = {"n_positions": n_pos, "vocab_size": vocab, "logits": rows}
        if t_list is not None:
            payload["targets"] = t_list
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return out_path

    if fmt == "llama_b_logits":
        # Serialize exact llama-perplexity b13056 `b"_logits_"` quantized log-prob format
        if chunk_tokens is not None:
            ch_list = [[int(x) for x in ch] for ch in chunk_tokens]
            eff_n_chunks = len(ch_list)
            eff_n_ctx = len(ch_list[0])
        else:
            eff_n_chunks = 1
            eff_n_ctx = int(n_ctx) if n_ctx is not None else (2 * n_pos + 2)
            pad_len = eff_n_ctx - n_pos
            if pad_len < 0:
                raise ValueError(f"n_ctx={eff_n_ctx} too small for n_pos={n_pos}")
            ch_list = [[0] * pad_len + (t_list if t_list is not None else [0] * n_pos)]

        with out_path.open("wb") as fh:
            fh.write(LLAMA_LOGITS_MAGIC)
            fh.write(struct.pack("<3I", eff_n_ctx, vocab, eff_n_chunks))
            for ch in ch_list:
                arr_t = array("i", ch)
                if sys.byteorder != "little":
                    arr_t.byteswap()
                fh.write(arr_t.tobytes())
            for row in rows:
                lps = _log_softmax_row(row)
                clamped = [max(clamp_min_logp, v) for v in lps]
                lo = min(clamped)
                hi = max(clamped)
                scale = (hi - lo) / 65535.0 if hi > lo else 0.0
                fh.write(struct.pack("<2f", scale, lo))
                if scale > 0.0:
                    inv = 1.0 / scale
                    u16s = array("H", (max(0, min(65535, int(round((v - lo) * inv)))) for v in clamped))
                else:
                    u16s = array("H", (0 for _ in clamped))
                if sys.byteorder != "little":
                    u16s.byteswap()
                fh.write(u16s.tobytes())
        return out_path

    flat_f = array("f", (v for row in rows for v in row))
    if sys.byteorder != "little":
        flat_f.byteswap()

    with out_path.open("wb") as fh:
        if fmt == "m2m_bin":
            fh.write(M2M_LOGITS_MAGIC)
            fh.write(struct.pack("<III", n_pos, vocab, 1 if t_list is not None else 0))
            if t_list is not None:
                arr_t = array("i", t_list)
                if sys.byteorder != "little":
                    arr_t.byteswap()
                fh.write(arr_t.tobytes())
            fh.write(flat_f.tobytes())
        elif fmt == "raw_2int":
            fh.write(struct.pack("<II", n_pos, vocab))
            if t_list is not None:
                arr_t = array("i", t_list)
                if sys.byteorder != "little":
                    arr_t.byteswap()
                fh.write(arr_t.tobytes())
            fh.write(flat_f.tobytes())
        elif fmt == "llama_chunked":
            fh.write(struct.pack("<III", 1, n_pos, vocab))
            if t_list is not None:
                arr_t = array("i", t_list)
                if sys.byteorder != "little":
                    arr_t.byteswap()
                fh.write(arr_t.tobytes())
            fh.write(flat_f.tobytes())
        else:
            raise ValueError(f"Unsupported logits file format '{fmt}'")
    return out_path


def parse_llama_logits_file(path: Path | str, *, as_numpy: bool = False) -> dict[str, Any]:
    """Read saved logits from `llama-perplexity --save-all-logits` (`b"_logits_"` or raw), M2M binary, JSON, or NPZ/NPY files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Logits file does not exist: {p}")
    size = p.stat().st_size
    if size == 0:
        raise ValueError(f"Empty logits file: {p}")

    # 0. Native `llama-perplexity` quantized log-prob format (`b"_logits_"`)
    if _is_llama_b_logits_file(p):
        meta = _read_llama_b_logits_header(p)
        n_pos = int(meta["n_positions"])
        scales, biases, u16_mat = _read_llama_b_logits_rows_slice(meta, 0, n_pos)
        if np is not None:
            log_p = biases[:, None].astype(np.float32) + scales[:, None].astype(np.float32) * u16_mat.astype(np.float32)
            logits_val: Any = log_p if as_numpy else log_p.tolist()
        else:
            logits_val = [
                [biases[i] + scales[i] * float(v) for v in u16_mat[i]]
                for i in range(n_pos)
            ]
        return {
            "logits": logits_val,
            "targets": meta["targets"],
            "chunk_tokens": meta["chunk_tokens"],
            "n_chunks": meta["n_chunks"],
            "n_ctx": meta["n_ctx"],
            "n_scored_per_chunk": meta["n_scored_per_chunk"],
            "n_positions": n_pos,
            "vocab_size": meta["vocab_size"],
            "format": "llama_b_logits",
            "is_log_probs": True,
        }

    raw = p.read_bytes()

    # 1. NPZ (ZIP) or NPY binary
    if raw[:4] == b"PK\x03\x04" or raw[:6] == b"\x93NUMPY" or p.suffix.lower() in (".npz", ".npy"):
        if np is None:
            raise ImportError("numpy is required to parse .npz/.npy logits files")
        loaded = np.load(p, allow_pickle=False)
        if hasattr(loaded, "files"):
            key = "logits" if "logits" in loaded.files else loaded.files[0]
            mat = np.asarray(loaded[key], dtype=np.float32)
            t_arr = loaded["targets"] if "targets" in loaded.files else loaded.get("tokens")  # type: ignore[union-attr]
            targets = [int(x) for x in np.asarray(t_arr).reshape(-1).tolist()] if t_arr is not None else None
        else:
            mat = np.asarray(loaded, dtype=np.float32)
            targets = None
        if mat.ndim == 3 and mat.shape[0] == 1:
            mat = mat[0]
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D logits in {p}, got shape {mat.shape}")
        return {
            "logits": mat if as_numpy else mat.tolist(),
            "targets": targets,
            "n_positions": int(mat.shape[0]),
            "vocab_size": int(mat.shape[1]),
            "format": "npz",
        }

    # 2. JSON fallback
    stripped = raw.lstrip()
    if p.suffix.lower() == ".json" or stripped[:1] in (b"{", b"["):
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, list):
            rows = _to_2d_float_rows(obj)
            return {
                "logits": np.asarray(rows, dtype=np.float32) if (as_numpy and np is not None) else rows,
                "targets": None,
                "n_positions": len(rows),
                "vocab_size": len(rows[0]),
                "format": "json",
            }
        if isinstance(obj, dict) and "logits" in obj:
            rows = _to_2d_float_rows(obj["logits"])
            raw_t = obj.get("targets") if obj.get("targets") is not None else obj.get("tokens")
            targets = [int(x) for x in raw_t] if raw_t is not None else None
            return {
                "logits": np.asarray(rows, dtype=np.float32) if (as_numpy and np is not None) else rows,
                "targets": targets,
                "n_positions": len(rows),
                "vocab_size": len(rows[0]),
                "format": "json",
            }
        raise ValueError(f"Unrecognized JSON logits payload in {p}")

    mv = memoryview(raw)

    # 3. M2M explicit magic header: b"M2MLOGIT" + <III (n_positions, vocab_size, has_targets)
    if size >= 20 and raw[:8] == M2M_LOGITS_MAGIC:
        n_pos, vocab, has_targets = struct.unpack_from("<III", mv, 8)
        if n_pos == 0 or vocab == 0:
            raise ValueError(f"Invalid M2MLOGIT dimensions ({n_pos}, {vocab}) in {p}")
        offset = 20
        targets_out: list[int] | None = None
        if has_targets:
            expected_size = offset + n_pos * 4 + n_pos * vocab * 4
            if size != expected_size:
                raise ValueError(f"Truncated M2MLOGIT file {p}: got {size} bytes, expected {expected_size}")
            targets_out = _unpack_i32_list(mv[offset : offset + n_pos * 4], n_pos)
            offset += n_pos * 4
        else:
            expected_size = offset + n_pos * vocab * 4
            if size != expected_size:
                raise ValueError(f"Truncated M2MLOGIT file {p}: got {size} bytes, expected {expected_size}")
        rows = _unpack_f32_matrix(mv[offset:], n_pos, vocab, as_numpy=as_numpy)
        return {
            "logits": rows,
            "targets": targets_out,
            "n_positions": int(n_pos),
            "vocab_size": int(vocab),
            "format": "m2m_bin",
        }

    # 4. 2-int32 binary header: <II (n_positions, vocab_size) + [optional int32 targets] + float32 logits
    if size >= 8:
        n_pos_2, vocab_2 = struct.unpack_from("<II", mv, 0)
        if n_pos_2 > 0 and vocab_2 > 0:
            if size == 8 + n_pos_2 * vocab_2 * 4:
                rows = _unpack_f32_matrix(mv[8:], n_pos_2, vocab_2, as_numpy=as_numpy)
                return {
                    "logits": rows,
                    "targets": None,
                    "n_positions": int(n_pos_2),
                    "vocab_size": int(vocab_2),
                    "format": "raw_2int",
                }
            if size == 8 + n_pos_2 * 4 + n_pos_2 * vocab_2 * 4:
                targets_out = _unpack_i32_list(mv[8 : 8 + n_pos_2 * 4], n_pos_2)
                rows = _unpack_f32_matrix(mv[8 + n_pos_2 * 4 :], n_pos_2, vocab_2, as_numpy=as_numpy)
                return {
                    "logits": rows,
                    "targets": targets_out,
                    "n_positions": int(n_pos_2),
                    "vocab_size": int(vocab_2),
                    "format": "raw_2int_targets",
                }

    # 5. 3-int32 llama-perplexity chunked binary header: <III (n_chunks, n_ctx_or_len, n_vocab)
    if size >= 12:
        n_chunks, seg_len, vocab_3 = struct.unpack_from("<III", mv, 0)
        if n_chunks > 0 and seg_len > 0 and vocab_3 > 0:
            # 5a. Pure chunked float32 logits (no token IDs)
            if size == 12 + n_chunks * seg_len * vocab_3 * 4:
                n_pos = n_chunks * seg_len
                rows = _unpack_f32_matrix(mv[12:], n_pos, vocab_3, as_numpy=as_numpy)
                return {
                    "logits": rows,
                    "targets": None,
                    "n_positions": int(n_pos),
                    "vocab_size": int(vocab_3),
                    "format": "llama_chunked",
                }
            # 5b. Per-chunk int32 tokens + full float32 logits
            chunk_bytes_full = seg_len * 4 + seg_len * vocab_3 * 4
            if size == 12 + n_chunks * chunk_bytes_full:
                all_targets: list[int] = []
                chunk_tokens_list: list[list[int]] = []
                chunk_mats: list[Any] = []
                off = 12
                for _ in range(n_chunks):
                    toks = _unpack_i32_list(mv[off : off + seg_len * 4], seg_len)
                    chunk_tokens_list.append(toks)
                    all_targets.extend(toks)
                    off += seg_len * 4
                    mat = _unpack_f32_matrix(mv[off : off + seg_len * vocab_3 * 4], seg_len, vocab_3, as_numpy=as_numpy)
                    chunk_mats.append(mat)
                    off += seg_len * vocab_3 * 4
                logits_out = (
                    np.concatenate(chunk_mats, axis=0)
                    if (as_numpy and np is not None)
                    else [r for m in chunk_mats for r in m]
                )
                return {
                    "logits": logits_out,
                    "targets": all_targets,
                    "chunk_tokens": chunk_tokens_list,
                    "n_chunks": int(n_chunks),
                    "n_ctx": int(seg_len),
                    "n_positions": int(n_chunks * seg_len),
                    "vocab_size": int(vocab_3),
                    "format": "llama_chunked_targets",
                }
            # 5c/5d. llama.cpp perplexity second-half scoring window:
            # first = n_ctx // 2; n_scored = n_ctx - first (standard) or n_ctx - first - 1
            first = seg_len // 2
            for n_scored in (seg_len - first, seg_len - first - 1):
                if n_scored <= 0:
                    continue
                chunk_bytes_half = seg_len * 4 + n_scored * vocab_3 * 4
                if size == 12 + n_chunks * chunk_bytes_half:
                    all_targets = []
                    chunk_tokens_list = []
                    chunk_mats = []
                    off = 12
                    for _ in range(n_chunks):
                        toks = _unpack_i32_list(mv[off : off + seg_len * 4], seg_len)
                        chunk_tokens_list.append(toks)
                        off += seg_len * 4
                        all_targets.extend(toks[seg_len - n_scored :])
                        mat = _unpack_f32_matrix(
                            mv[off : off + n_scored * vocab_3 * 4], n_scored, vocab_3, as_numpy=as_numpy
                        )
                        chunk_mats.append(mat)
                        off += n_scored * vocab_3 * 4
                    logits_out = (
                        np.concatenate(chunk_mats, axis=0)
                        if (as_numpy and np is not None)
                        else [r for m in chunk_mats for r in m]
                    )
                    return {
                        "logits": logits_out,
                        "targets": all_targets,
                        "chunk_tokens": chunk_tokens_list,
                        "n_chunks": int(n_chunks),
                        "n_ctx": int(seg_len),
                        "n_scored_per_chunk": int(n_scored),
                        "n_positions": int(n_chunks * n_scored),
                        "vocab_size": int(vocab_3),
                        "format": "llama_perplexity_halfctx",
                    }

    raise ValueError(f"Unrecognized or corrupted binary logits file: {p} ({size} bytes)")


def _compute_kld_streaming_llama_b_logits(
    ref_path: Path,
    cand_path: Path,
    *,
    batch_rows: int = 64,
) -> dict[str, float | int | None]:
    """Stream exact PPL, Forward KLD, and Top-1 agreement from two `llama-perplexity` `b"_logits_"` files.

    Avoids multi-GB dense float32 allocations AND avoids re-running full-vocab `log_softmax` on
    already-normalized `-16.0`-clamped `uint16` log-probabilities (which would inject ~+0.028 fake KLD).
    Clamped reference tail entries (`u16_ref == 0`) are masked from `P_ref` (renormalized over active
    entries `u16_ref > 0`) so 248K clamped tail bins contribute zero phantom probability mass.
    """
    ref_meta = _read_llama_b_logits_header(ref_path)
    cand_meta = _read_llama_b_logits_header(cand_path)
    n_pos = int(ref_meta["n_positions"])
    if int(cand_meta["n_positions"]) != n_pos:
        raise ValueError(
            f"Position count mismatch between {ref_path.name} ({n_pos}) and {cand_path.name} ({cand_meta['n_positions']})"
        )
    v_ref = int(ref_meta["vocab_size"])
    v_cand = int(cand_meta["vocab_size"])
    min_v = min(v_ref, v_cand)
    targets = cand_meta["targets"] if cand_meta.get("targets") else ref_meta.get("targets")

    kl_sum = 0.0
    nll_sum = 0.0
    top1_hits = 0
    step = max(1, int(batch_rows))

    for start in range(0, n_pos, step):
        cnt = min(step, n_pos - start)
        r_sc, r_bi, r_u16 = _read_llama_b_logits_rows_slice(ref_meta, start, cnt)
        c_sc, c_bi, c_u16 = _read_llama_b_logits_rows_slice(cand_meta, start, cnt)

        if np is not None:
            if v_ref != min_v:
                r_u16 = r_u16[:, :min_v]
            if v_cand != min_v:
                c_u16 = c_u16[:, :min_v]

            top1_hits += int(np.sum(np.argmax(r_u16, axis=-1) == np.argmax(c_u16, axis=-1)))

            log_p_ref = r_bi[:, None].astype(np.float64) + r_sc[:, None].astype(np.float64) * r_u16.astype(np.float64)
            log_p_cand = c_bi[:, None].astype(np.float64) + c_sc[:, None].astype(np.float64) * c_u16.astype(np.float64)

            # Mask clamped tail entries (`u16 == 0`) from P_ref and renormalize active mass cleanly
            active_mask = r_u16 > 0
            p_raw = np.where(active_mask, np.exp(log_p_ref), 0.0)
            p_sum = np.sum(p_raw, axis=-1, keepdims=True)
            p_ref = np.where(p_sum > 0.0, p_raw / np.maximum(p_sum, 1e-30), 0.0)

            kl_batch = np.sum(p_ref * (log_p_ref - log_p_cand), axis=-1)
            kl_sum += float(np.sum(kl_batch))

            if targets is not None:
                bt = np.asarray(targets[start : start + cnt], dtype=np.int64)
                nll_sum += -float(np.sum(log_p_cand[np.arange(cnt, dtype=np.int64), bt]))
        else:
            for i in range(cnt):
                rr = r_u16[i][:min_v]
                cc = c_u16[i][:min_v]
                if _argmax_row(rr) == _argmax_row(cc):
                    top1_hits += 1
                rsc, rbi = float(r_sc[i]), float(r_bi[i])
                csc, cbi = float(c_sc[i]), float(c_bi[i])
                active_p: list[tuple[float, float, float]] = []
                p_tot = 0.0
                for rv, cv in zip(rr, cc):
                    if rv > 0:
                        lr = rbi + rsc * rv
                        lc = cbi + csc * cv
                        pr = math.exp(lr)
                        p_tot += pr
                        active_p.append((pr, lr, lc))
                if p_tot > 0.0:
                    inv_p = 1.0 / p_tot
                    kl_sum += sum((pr * inv_p) * (lr - lc) for pr, lr, lc in active_p)
                if targets is not None:
                    t_id = int(targets[start + i])
                    nll_sum += -(cbi + csc * float(cc[t_id]))

    kld = max(0.0, kl_sum / max(1, n_pos))
    top1_pct = (top1_hits / max(1, n_pos)) * 100.0
    nll: float | None = None
    ppl: float | None = None
    if targets is not None:
        nll = nll_sum / max(1, n_pos)
        ppl = math.exp(min(nll, 50.0))

    return {
        "nll": round(nll, 6) if nll is not None else None,
        "ppl": round(ppl, 4) if ppl is not None else None,
        "kld": round(kld, 6),
        "top1_agreement_pct": round(top1_pct, 4),
        "n_positions": n_pos,
    }


def compute_kld_and_top1_from_logits_files(
    ref_logits_path: Path | str,
    cand_logits_path: Path | str,
) -> dict[str, float | int | None]:
    """Load saved reference & candidate logits files and compute exact PPL, KLD, and Top-1 agreement `%`."""
    ref_p = Path(ref_logits_path)
    cand_p = Path(cand_logits_path)
    if _is_llama_b_logits_file(ref_p) and _is_llama_b_logits_file(cand_p):
        return _compute_kld_streaming_llama_b_logits(ref_p, cand_p)

    use_np = np is not None
    ref_obj = parse_llama_logits_file(ref_p, as_numpy=use_np)
    cand_obj = parse_llama_logits_file(cand_p, as_numpy=use_np)
    targets = cand_obj["targets"] if cand_obj["targets"] is not None else ref_obj["targets"]
    return compute_kld_and_top1_from_logits(
        cand_obj["logits"],
        targets=targets,
        ref_logits=ref_obj["logits"],
    )


# ---------------------------------------------------------------------------
# 4-Domain Aggregation & Dual-Backend (GGUF / MLX) Runners
# ---------------------------------------------------------------------------


def _normalize_domain_key(key: str) -> str:
    low = str(key).strip().lower()
    if low.startswith("kld_"):
        low = low[4:]
    return low


def aggregate_4domain_kld(
    domain_results: dict[str, dict[str, Any]],
    *,
    weighted: bool = True,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Aggregate `en`, `zh`, `code`, `tool` domain results into `kld_4domain` and `top1_agreement_pct`."""
    if not isinstance(domain_results, dict) or not domain_results:
        raise ValueError("domain_results must be a non-empty mapping")

    norm_map: dict[str, dict[str, Any]] = {}
    for k, v in domain_results.items():
        if isinstance(v, dict):
            norm_map[_normalize_domain_key(k)] = v

    missing = [d for d in KLD_DOMAINS if d not in norm_map]
    if missing and not allow_partial:
        raise ValueError(f"Missing required KLD domain(s): {missing}")

    present = [d for d in KLD_DOMAINS if d in norm_map]
    if not present:
        raise ValueError(f"No recognized KLD domains in {sorted(domain_results.keys())}")

    out: dict[str, Any] = {}
    kld_pairs: list[tuple[float, float]] = []
    top1_pairs: list[tuple[float, float]] = []
    total_positions = 0

    for dom in present:
        rec = norm_map[dom]
        raw_kld = rec.get("kld") if rec.get("kld") is not None else rec.get(f"kld_{dom}")
        if raw_kld is None:
            raise ValueError(f"Domain '{dom}' missing numeric 'kld'")
        kld_v = max(0.0, float(raw_kld))
        out[f"kld_{dom}"] = round(kld_v, 6)

        n_pos = rec.get("n_positions")
        if n_pos is None:
            n_pos = rec.get("tokens")
        weight = float(n_pos) if (weighted and n_pos is not None and float(n_pos) > 0.0) else 0.0
        if n_pos is not None and int(n_pos) > 0:
            total_positions += int(n_pos)

        kld_pairs.append((kld_v, weight))

        raw_top1 = rec.get("top1_agreement_pct")
        if raw_top1 is not None:
            t1_v = max(0.0, min(100.0, float(raw_top1)))
            out[f"top1_{dom}"] = round(t1_v, 4)
            top1_pairs.append((t1_v, weight))

        if rec.get("ppl") is not None:
            out[f"ppl_{dom}"] = round(float(rec["ppl"]), 4)

    use_weights = weighted and all(w > 0.0 for _, w in kld_pairs)
    if use_weights:
        tot_w = sum(w for _, w in kld_pairs)
        kld_4 = sum(v * w for v, w in kld_pairs) / tot_w
    else:
        kld_4 = sum(v for v, _ in kld_pairs) / len(kld_pairs)
    out["kld_4domain"] = round(max(0.0, kld_4), 6)

    if top1_pairs:
        use_t1_weights = weighted and all(w > 0.0 for _, w in top1_pairs)
        if use_t1_weights:
            tot_w = sum(w for _, w in top1_pairs)
            top1_4 = sum(v * w for v, w in top1_pairs) / tot_w
        else:
            top1_4 = sum(v for v, _ in top1_pairs) / len(top1_pairs)
        out["top1_agreement_pct"] = round(max(0.0, min(100.0, top1_4)), 4)
    else:
        out["top1_agreement_pct"] = None

    out["total_positions"] = total_positions
    out["domains_evaluated"] = present
    return out


def _load_domain_texts(
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
) -> dict[str, str]:
    if domain_texts is not None:
        return {_normalize_domain_key(k): str(v) for k, v in domain_texts.items()}
    if suite_dir is not None:
        sdir = Path(suite_dir)
    else:
        try:
            from scripts.quality_eval.manifest import find_default_suite_dir  # type: ignore[import-not-found]

            found = find_default_suite_dir()
            sdir = found if found is not None else Path()
        except ImportError:
            sdir = Path()
    if not sdir or not sdir.is_dir():
        raise FileNotFoundError("Frozen M2M-KLD-16K suite_dir not found; pass suite_dir or domain_texts")
    try:
        from scripts.quality_eval.manifest import load_kld_corpus  # type: ignore[import-not-found]

        return load_kld_corpus(sdir)
    except ImportError:
        kdir = sdir / "kld_corpus"
        texts: dict[str, str] = {}
        for dom in KLD_DOMAINS:
            fp = kdir / f"kld_{dom}.txt"
            if not fp.is_file():
                raise FileNotFoundError(f"Missing KLD corpus file: {fp}")
            texts[dom] = fp.read_text(encoding="utf-8")
        return texts


def run_gguf_perplexity_and_kld(
    llama_bin_dir: Path,
    model_gguf: Path,
    work_dir: Path,
    *,
    wiki_corpus: str,
    code_corpus: str,
    ctx_size: int = 192,
    chunks: int = 2,
    kv_type: str = "f16",
    save_kld_base_prefix: str = "",
    kld_base_prefix: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """v2.0 helper: run `llama-perplexity` on frozen WikiText-2 & Code corpora with optional KLD."""
    work_dir.mkdir(parents=True, exist_ok=True)
    wiki_file = work_dir / "wiki_frozen.txt"
    code_file = work_dir / "code_frozen.txt"
    if not wiki_file.is_file():
        wiki_file.write_text(wiki_corpus + "\n", encoding="utf-8")
    if not code_file.is_file():
        code_file.write_text(code_corpus + "\n", encoding="utf-8")

    ppl_bin = llama_bin_dir / "llama-perplexity"
    env = {**os.environ, "DYLD_LIBRARY_PATH": str(llama_bin_dir)}
    out_metrics: dict[str, Any] = {}

    for tag, corpus_path in (("wiki", wiki_file), ("code", code_file)):
        cmd = [
            str(ppl_bin),
            "-m",
            str(model_gguf),
            "-f",
            str(corpus_path),
            "-c",
            str(ctx_size),
            "--chunks",
            str(chunks),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            kv_type,
            "-ctv",
            kv_type,
        ]
        if extra_args:
            cmd.extend(extra_args)
        if save_kld_base_prefix:
            base_f = work_dir / f"{save_kld_base_prefix}_{tag}.kld"
            cmd.extend(["--kl-divergence-base", str(base_f)])
        elif kld_base_prefix:
            base_f = work_dir / f"{kld_base_prefix}_{tag}.kld"
            cmd.extend(["--kl-divergence-base", str(base_f), "--kl-divergence"])

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        combined = f"{proc.stdout}\n{proc.stderr}"
        parsed = parse_llama_perplexity_output(combined)
        if parsed["ppl"] is None:
            raise RuntimeError(f"llama-perplexity failed on {tag} (rc={proc.returncode}): {combined[-800:]}")
        out_metrics[f"ppl_{tag}"] = parsed["ppl"]
        if parsed["kld"] is not None:
            out_metrics[f"kld_{tag}"] = parsed["kld"]
        if parsed["top1_agreement_pct"] is not None:
            out_metrics[f"top1_{tag}"] = parsed["top1_agreement_pct"]

    return out_metrics


def _merge_window_logits_files(window_paths: Sequence[Path], out_path: Path) -> Path:
    """Merge per-window logits files (`llama_b_logits` or dense formats) into one combined logits file."""
    if not window_paths:
        raise ValueError("window_paths must be non-empty")
    if len(window_paths) == 1:
        os.replace(window_paths[0], out_path)
        return out_path

    if all(_is_llama_b_logits_file(p) for p in window_paths):
        metas = [_read_llama_b_logits_header(p) for p in window_paths]
        n_ctx = int(metas[0]["n_ctx"])
        n_vocab = int(metas[0]["vocab_size"])
        n_scored = int(metas[0]["n_scored_per_chunk"])
        row_bytes = int(metas[0]["row_bytes"])
        for m in metas[1:]:
            if int(m["n_ctx"]) != n_ctx or int(m["vocab_size"]) != n_vocab or int(m["n_scored_per_chunk"]) != n_scored:
                raise ValueError(
                    f"Incompatible llama_b_logits window headers: expected ({n_ctx}, {n_vocab}, {n_scored}), "
                    f"got ({m['n_ctx']}, {m['vocab_size']}, {m['n_scored_per_chunk']})"
                )
        total_chunks = sum(int(m["n_chunks"]) for m in metas)
        tmp_out = out_path.with_name(out_path.name + ".merge.tmp")
        with tmp_out.open("wb") as out_fh:
            out_fh.write(LLAMA_LOGITS_MAGIC)
            out_fh.write(struct.pack("<3I", n_ctx, n_vocab, total_chunks))
            for p, m in zip(window_paths, metas):
                tok_bytes = int(m["n_chunks"]) * n_ctx * 4
                with p.open("rb") as in_fh:
                    in_fh.seek(20)
                    raw_toks = in_fh.read(tok_bytes)
                    if len(raw_toks) != tok_bytes:
                        raise ValueError(f"Short read copying token table from {p}")
                    out_fh.write(raw_toks)
            for p, m in zip(window_paths, metas):
                payload_bytes = int(m["n_chunks"]) * n_scored * row_bytes
                with p.open("rb") as in_fh:
                    in_fh.seek(int(m["data_offset"]))
                    rem = payload_bytes
                    while rem > 0:
                        chunk = in_fh.read(min(rem, 4 * 1024 * 1024))
                        if not chunk:
                            raise ValueError(f"Short read copying logits payload from {p}")
                        out_fh.write(chunk)
                        rem -= len(chunk)
        os.replace(tmp_out, out_path)
        for p in window_paths:
            p.unlink(missing_ok=True)
        return out_path

    all_rows: list[list[float]] = []
    all_targets: list[int] = []
    has_all_targets = True
    for p in window_paths:
        parsed = parse_llama_logits_file(p, as_numpy=False)
        all_rows.extend(_to_2d_float_rows(parsed["logits"]))
        if parsed.get("targets") is not None:
            all_targets.extend(int(t) for t in parsed["targets"])
        else:
            has_all_targets = False
    write_llama_logits_file(
        out_path,
        all_rows,
        targets=all_targets if has_all_targets else None,
        fmt="m2m_bin",
    )
    for p in window_paths:
        p.unlink(missing_ok=True)
    return out_path


def _build_gguf_chat_prefixed_windows(
    text: str,
    chat_prefix: str,
    *,
    n_windows: int = 4,
) -> list[str]:
    """Slice domain corpus into clean-newline chat-prefixed windows for single-chunk `llama-perplexity` runs."""
    eff_prefix = chat_prefix
    for bos_tok in ("<bos>", "<s>"):
        if eff_prefix.startswith(bos_tok):
            eff_prefix = eff_prefix[len(bos_tok) :]
            break
    eff_n = max(1, int(n_windows))
    fracs = [0.0] if eff_n == 1 else [i * 0.58 / (eff_n - 1) for i in range(eff_n)]
    windows: list[str] = []
    for frac in fracs:
        raw_off = int(len(text) * frac)
        if raw_off > 0 and len(text) > 200:
            nl = text.find("\n", raw_off)
            off = (nl + 1) if (nl != -1 and nl < len(text) - 200) else raw_off
        else:
            off = raw_off
        # Append trailing corpus copies purely as unscored buffer so `llama-perplexity --chunks 1`
        # always sees >= 2 * n_ctx tokens while chunk 0 [0..n_ctx-1] stays strictly inside `text[off:]`.
        windows.append(f"{eff_prefix}{text[off:]}\n\n{text}\n\n{text}")
    return windows


def eval_gguf_4domain_kld(
    llama_bin_dir: Path | str,
    model_gguf: Path | str,
    work_dir: Path | str,
    *,
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
    ref_model_gguf: Path | str | None = None,
    ctx_size: int = 2048,
    chunks: int = 2,
    kv_type: str = "f16",
    save_kld_base_prefix: str = "",
    kld_base_prefix: str = "",
    save_logits_prefix: str = "",
    ref_logits_prefix: str = "",
    extra_args: list[str] | None = None,
    batch_size: int | None = None,
    chat_prefix: str = "",
    chat_prefix_windows: int = 4,
) -> dict[str, Any]:
    """Run `llama-perplexity` over all 4 frozen M2M-KLD-16K domains (`en`, `zh`, `code`, `tool`)."""
    bin_dir = Path(llama_bin_dir).resolve()
    ppl_bin = bin_dir / "llama-perplexity"
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)

    use_chat_windows = bool(chat_prefix)
    eff_batch_size = int(batch_size) if (batch_size is not None and int(batch_size) > 0) else (int(ctx_size) if use_chat_windows else None)
    extra_list = list(extra_args or [])
    has_explicit_batch = any(a in ("-b", "--batch-size") or a.startswith("-b=") or a.startswith("--batch-size=") for a in extra_list)

    corpus_files: dict[str, Path] = {}
    window_corpus_files: dict[str, list[Path]] = {}
    for dom in KLD_DOMAINS:
        if dom not in texts:
            raise ValueError(f"Missing KLD domain text '{dom}'")
        if use_chat_windows:
            win_texts = _build_gguf_chat_prefixed_windows(texts[dom], chat_prefix, n_windows=chat_prefix_windows)
            w_paths: list[Path] = []
            for wi, wtxt in enumerate(win_texts):
                wf = wdir / f"kld_{dom}_chat_w{wi}.txt"
                wf.write_text(wtxt, encoding="utf-8")
                w_paths.append(wf)
            window_corpus_files[dom] = w_paths
        else:
            cf = wdir / f"kld_{dom}.txt"
            cf.write_text(texts[dom], encoding="utf-8")
            corpus_files[dom] = cf

    env = {**os.environ, "DYLD_LIBRARY_PATH": str(bin_dir)}

    def _run_one(
        gguf_path: Path,
        corpus_path: Path,
        *,
        base_file: Path | None = None,
        compute_kld: bool = False,
        save_logits_file: Path | None = None,
        chunks_override: int | None = None,
    ) -> dict[str, float | None]:
        cmd = [
            str(ppl_bin),
            "-m",
            str(gguf_path),
            "-f",
            str(corpus_path),
            "-c",
            str(ctx_size),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            kv_type,
            "-ctv",
            kv_type,
        ]
        if eff_batch_size is not None and not has_explicit_batch:
            cmd.extend(["-b", str(eff_batch_size)])
        eff_chunks = int(chunks_override) if chunks_override is not None else int(chunks)
        if eff_chunks != 0:
            cmd.extend(["--chunks", str(eff_chunks)])
        if extra_list:
            cmd.extend(extra_list)
        if save_logits_file is not None:
            # In llama-perplexity (e.g. b13056), `--save-all-logits` and `--kl-divergence-base`
            # are aliases of the same CLI option; never pass both in a single invocation.
            cmd.extend(["--save-all-logits", str(save_logits_file)])
        elif base_file is not None:
            cmd.extend(["--kl-divergence-base", str(base_file)])
            if compute_kld:
                cmd.append("--kl-divergence")

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        combined = f"{proc.stdout}\n{proc.stderr}"
        parsed = parse_llama_perplexity_output(combined)
        if save_logits_file is not None:
            if proc.returncode != 0 or not save_logits_file.is_file() or save_logits_file.stat().st_size == 0:
                raise RuntimeError(
                    f"llama-perplexity failed writing logits {save_logits_file.name} on {corpus_path.name} "
                    f"(rc={proc.returncode}): {combined[-800:]}"
                )
        elif parsed["ppl"] is None:
            raise RuntimeError(
                f"llama-perplexity failed on {corpus_path.name} (rc={proc.returncode}): {combined[-800:]}"
            )
        return parsed

    def _run_domain(
        gguf_path: Path,
        dom: str,
        *,
        base_file: Path | None = None,
        compute_kld: bool = False,
        save_logits_file: Path | None = None,
    ) -> dict[str, float | None]:
        if not use_chat_windows:
            return _run_one(
                gguf_path,
                corpus_files[dom],
                base_file=base_file,
                compute_kld=compute_kld,
                save_logits_file=save_logits_file,
            )
        w_files = window_corpus_files[dom]
        win_logits: list[Path] = []
        ppls: list[float] = []
        for wi, wf in enumerate(w_files):
            wlf = (
                save_logits_file.with_name(f"{save_logits_file.stem}.w{wi}{save_logits_file.suffix}")
                if save_logits_file is not None
                else None
            )
            parsed = _run_one(
                gguf_path,
                wf,
                base_file=None if wlf is not None else base_file,
                compute_kld=False if wlf is not None else compute_kld,
                save_logits_file=wlf,
                chunks_override=1,
            )
            if wlf is not None:
                win_logits.append(wlf)
            if parsed["ppl"] is not None and parsed["ppl"] > 0.0:
                ppls.append(float(parsed["ppl"]))
        if save_logits_file is not None and win_logits:
            _merge_window_logits_files(win_logits, save_logits_file)
        mean_ppl = round(math.exp(sum(math.log(v) for v in ppls) / len(ppls)), 4) if ppls else None
        return {"ppl": mean_ppl, "kld": None, "top1_agreement_pct": None}

    eff_kld_base = kld_base_prefix
    eff_ref_logits = ref_logits_prefix
    if ref_model_gguf is not None and not eff_kld_base and not eff_ref_logits:
        if save_logits_prefix or use_chat_windows:
            eff_ref_logits = "ref_logits"
            if not save_logits_prefix:
                save_logits_prefix = "cand_logits"
            for dom in KLD_DOMAINS:
                ref_lf = wdir / f"{eff_ref_logits}_{dom}.logits"
                _run_domain(Path(ref_model_gguf).resolve(), dom, save_logits_file=ref_lf)
        else:
            eff_kld_base = "ref_base"
            for dom in KLD_DOMAINS:
                base_f = wdir / f"{eff_kld_base}_{dom}.kld"
                _run_domain(Path(ref_model_gguf).resolve(), dom, base_file=base_f, compute_kld=False)

    per_domain: dict[str, dict[str, Any]] = {}
    has_kld_all = True
    for dom in KLD_DOMAINS:
        cand_logits_f = (wdir / f"{save_logits_prefix}_{dom}.logits") if save_logits_prefix else None
        base_f: Path | None = None
        compute_kld = False
        if cand_logits_f is None:
            if save_kld_base_prefix:
                base_f = wdir / f"{save_kld_base_prefix}_{dom}.kld"
                compute_kld = False
            elif eff_kld_base:
                base_f = wdir / f"{eff_kld_base}_{dom}.kld"
                compute_kld = True

        parsed = _run_domain(
            Path(model_gguf).resolve(),
            dom,
            base_file=base_f,
            compute_kld=compute_kld,
            save_logits_file=cand_logits_f,
        )
        dom_rec: dict[str, Any] = {
            "ppl": parsed["ppl"],
            "kld": parsed["kld"],
            "top1_agreement_pct": parsed["top1_agreement_pct"],
        }

        if eff_ref_logits and cand_logits_f is not None and cand_logits_f.is_file():
            ref_logits_f = wdir / f"{eff_ref_logits}_{dom}.logits"
            if ref_logits_f.is_file():
                exact = compute_kld_and_top1_from_logits_files(ref_logits_f, cand_logits_f)
                dom_rec["kld"] = exact["kld"]
                dom_rec["top1_agreement_pct"] = exact["top1_agreement_pct"]
                dom_rec["n_positions"] = exact["n_positions"]
                if exact["ppl"] is not None:
                    dom_rec["ppl"] = exact["ppl"]

        if dom_rec["kld"] is None:
            has_kld_all = False
        per_domain[dom] = dom_rec

    result: dict[str, Any] = {
        "eval_engine": "llama.cpp",
        "domains": per_domain,
    }
    if use_chat_windows:
        result["chat_prefix_applied"] = True
        result["chat_prefix_windows"] = int(chat_prefix_windows)
    if eff_batch_size is not None:
        result["batch_size"] = int(eff_batch_size)
    if has_kld_all:
        agg = aggregate_4domain_kld(per_domain)
        result.update(agg)
    else:
        for dom, rec in per_domain.items():
            if rec.get("ppl") is not None:
                result[f"ppl_{dom}"] = rec["ppl"]
    return result


def _mlx_load_model_and_tokenizer(model_path: str | Path) -> tuple[Any, Any, str]:
    """Load an MLX LLM or multimodal VLM language backbone (`mlx_lm` first, `mlx_vlm` + oMLX oQH/MTP hooks fallback)."""
    from contextlib import nullcontext

    path_str = str(model_path)
    last_err: Exception | None = None
    try:
        post_lm = None
        try:
            from omlx.utils.model_loading import (  # type: ignore[import-not-found]
                apply_post_load_transforms,
                maybe_apply_pre_load_patches,
            )

            maybe_apply_pre_load_patches(path_str, for_vlm=False)
            post_lm = apply_post_load_transforms
        except Exception:
            pass

        import mlx_lm  # type: ignore[import-not-found]

        try:
            model, tok = mlx_lm.load(path_str, tokenizer_config={"trust_remote_code": True})
        except TypeError:
            model, tok = mlx_lm.load(path_str)
        if post_lm is not None:
            try:
                post_lm(model, path_str)
            except Exception:
                pass
        return model, tok, "mlx-lm"
    except Exception as exc:
        last_err = exc

    try:
        ctx: Any = nullcontext()
        post_vlm = None
        try:
            from omlx.utils.model_loading import (  # type: ignore[import-not-found]
                apply_post_load_transforms,
                maybe_apply_pre_load_patches,
            )
            from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load  # type: ignore[import-not-found]

            maybe_apply_pre_load_patches(path_str, for_vlm=True)
            ctx = _force_qwen4_exp_sanitize_on_load(Path(path_str))
            post_vlm = apply_post_load_transforms
        except Exception:
            try:
                from omlx.patches.mlx_vlm_qwen4_exp_compat import (  # type: ignore[import-not-found]
                    apply_mlx_vlm_qwen4_exp_compat_patch,
                )

                apply_mlx_vlm_qwen4_exp_compat_patch()
            except Exception:
                pass

        import mlx_vlm  # type: ignore[import-not-found]

        with ctx:
            try:
                model, processor = mlx_vlm.load(path_str, trust_remote_code=True)
            except TypeError:
                model, processor = mlx_vlm.load(path_str)
        if post_vlm is not None:
            try:
                post_vlm(model, path_str)
            except Exception:
                pass
        lm = getattr(model, "language_model", None)
        eff_model = lm if callable(lm) else model
        eff_tok = getattr(processor, "tokenizer", processor)
        return eff_model, eff_tok, "mlx-vlm"
    except Exception as exc2:
        raise RuntimeError(
            f"Failed to load MLX model '{path_str}' via mlx_lm ({last_err}) or mlx_vlm ({exc2})"
        ) from exc2


def _mlx_encode_text(tok: Any, text: str, *, add_special_tokens: bool | None = None) -> list[int]:
    enc_obj = tok if hasattr(tok, "encode") else getattr(tok, "tokenizer", None)
    if enc_obj is None or not hasattr(enc_obj, "encode"):
        raise TypeError(f"Unsupported tokenizer object: {type(tok).__name__}")
    if add_special_tokens is not None:
        try:
            ids = enc_obj.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = enc_obj.encode(text)
    else:
        ids = enc_obj.encode(text)
    return [int(x) for x in ids]


def _mlx_forward_logits_2d(model: Any, token_ids: Sequence[int]) -> Any:
    """Run a single sliding-window forward pass through an MLX model returning float32 `[T-1, V]` logits."""
    import mlx.core as mx  # type: ignore[import-not-found]

    x = mx.array([list(token_ids[:-1])], dtype=mx.int32)
    out = model(x)
    if hasattr(out, "logits"):
        logits = out.logits
    elif isinstance(out, tuple):
        logits = out[0]
    else:
        logits = out
    if logits.ndim == 3:
        logits = logits[0]
    if logits.dtype != mx.float32:
        logits = logits.astype(mx.float32)
    mx.eval(logits)
    return logits


def _iter_sliding_windows(
    token_ids: Sequence[int],
    window_size: int = 2048,
    stride: int = 2048,
) -> list[tuple[list[int], int]]:
    """Split token sequence into `(window_tokens, score_start_idx)` pairs so every transition is scored once."""
    n = len(token_ids)
    if n < 2:
        return []
    w = max(2, int(window_size))
    s = max(1, min(int(stride), w - 1 if w > 2 else 1)) if stride < w else w
    windows: list[tuple[list[int], int]] = []
    start = 0
    prev_end = 0
    while start < n - 1:
        end = min(n, start + w)
        if end - start < 2:
            break
        # Overlap positions already scored in previous window are skipped
        score_start = max(0, prev_end - 1 - start) if prev_end > 0 else 0
        windows.append((list(token_ids[start:end]), score_start))
        prev_end = end
        if end >= n:
            break
        start += s
    return windows


def _iter_prefixed_sliding_windows(
    body_ids: Sequence[int],
    prefix_ids: Sequence[int],
    window_size: int = 2048,
    stride: int = 2048,
) -> list[tuple[list[int], int]]:
    """Prepend `prefix_ids` to every sliding window while scoring strictly post-prefix corpus transitions."""
    pref = [int(x) for x in prefix_ids]
    if not pref:
        return _iter_sliding_windows(body_ids, window_size=window_size, stride=stride)
    eff_w = max(2, int(window_size) - len(pref))
    if int(stride) >= int(window_size):
        eff_s = eff_w
    else:
        eff_s = max(1, min(int(stride), eff_w - 1 if eff_w > 2 else 1))
    windows: list[tuple[list[int], int]] = []
    for body_win, body_score_start in _iter_sliding_windows(body_ids, window_size=eff_w, stride=eff_s):
        windows.append((pref + body_win, len(pref) + body_score_start))
    return windows


def eval_mlx_4domain_kld(
    cand_model_path: str | Path,
    ref_model_path: str | Path | None = None,
    *,
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
    compact_ref_dir: str | Path | None = None,
    save_compact_ref_dir: str | Path | None = None,
    window_size: int = 2048,
    stride: int = 2048,
    top_k: int = 256,
    chat_prefix: str = "",
) -> dict[str, Any]:
    """Run streaming 2K sliding-window 4-domain KLD + Top-1 agreement on MLX checkpoints."""
    import mlx.core as mx  # type: ignore[import-not-found]

    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)
    compact_cache: dict[str, list[dict[str, Any]]] = {}

    def _encode_domain_windows(tok_obj: Any, text: str) -> list[tuple[list[int], int]]:
        if not chat_prefix:
            ids = _mlx_encode_text(tok_obj, text)
            return _iter_sliding_windows(ids, window_size=window_size, stride=stride)
        pref_ids = _mlx_encode_text(tok_obj, chat_prefix, add_special_tokens=False)
        body_ids = _mlx_encode_text(tok_obj, text, add_special_tokens=False)
        return _iter_prefixed_sliding_windows(body_ids, pref_ids, window_size=window_size, stride=stride)

    same_ref_cand = (
        ref_model_path is not None
        and Path(cand_model_path).expanduser().resolve() == Path(ref_model_path).expanduser().resolve()
    )

    if ref_model_path is not None:
        ref_model, ref_tok, ref_engine = _mlx_load_model_and_tokenizer(ref_model_path)
        save_dir = Path(save_compact_ref_dir).resolve() if save_compact_ref_dir else None
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
        self_domains: dict[str, dict[str, Any]] = {}
        for dom in KLD_DOMAINS:
            dom_chunks: list[dict[str, Any]] = []
            tot_n = 0
            w_nll = 0.0
            for win_ids, score_start in _encode_domain_windows(ref_tok, texts[dom]):
                logits = _mlx_forward_logits_2d(ref_model, win_ids)
                targets = win_ids[1:]
                if score_start > 0:
                    logits = logits[score_start:]
                    targets = targets[score_start:]
                arr_np = np.asarray(logits) if np is not None else logits.tolist()
                cref = extract_compact_ref_dist(arr_np, top_k=top_k)
                dom_chunks.append(cref)
                if same_ref_cand:
                    ppl_res = compute_kld_and_top1_from_logits(arr_np, targets=targets)
                    n = int(ppl_res["n_positions"] or 0)
                    tot_n += n
                    w_nll += float(ppl_res["nll"] or 0.0) * n
                del logits
                mx.clear_cache()
            compact_cache[dom] = dom_chunks
            if save_dir is not None and np is not None:
                for old_fp in save_dir.glob(f"ref_{dom}_chunk*.npz"):
                    old_fp.unlink(missing_ok=True)
                for idx, cref in enumerate(dom_chunks):
                    np.savez_compressed(
                        save_dir / f"ref_{dom}_chunk{idx:03d}.npz",
                        top_idx=cref["top_idx"],
                        top_logp=cref["top_logp"],
                        tail_mass=cref["tail_mass"],
                        top1_ids=cref["top1_ids"],
                        vocab_size=np.array([cref["vocab_size"]], dtype=np.int32),
                    )
            if same_ref_cand:
                mean_nll = w_nll / max(1, tot_n)
                self_domains[dom] = {
                    "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
                    "kld": 0.0,
                    "top1_agreement_pct": 100.0,
                    "n_positions": tot_n,
                }
        del ref_model
        mx.clear_cache()
        if same_ref_cand:
            agg = aggregate_4domain_kld(self_domains)
            out_self: dict[str, Any] = {
                "eval_engine": ref_engine,
                "domains": self_domains,
                **agg,
            }
            if chat_prefix:
                out_self["chat_prefix_applied"] = True
            return out_self
    elif compact_ref_dir is not None:
        cdir = Path(compact_ref_dir).resolve()
        if np is None:
            raise ImportError("numpy is required to load saved .npz compact reference distributions")
        for dom in KLD_DOMAINS:
            files = sorted(cdir.glob(f"ref_{dom}_chunk*.npz"))
            if not files:
                raise FileNotFoundError(f"No compact ref chunks found for '{dom}' in {cdir}")
            dom_chunks = []
            for fp in files:
                d = np.load(fp, allow_pickle=False)
                dom_chunks.append(
                    {
                        "top_idx": d["top_idx"],
                        "top_logp": d["top_logp"],
                        "tail_mass": d["tail_mass"],
                        "top1_ids": d["top1_ids"] if "top1_ids" in d.files else d["top_idx"][:, 0],
                        "vocab_size": int(d["vocab_size"][0]),
                    }
                )
            compact_cache[dom] = dom_chunks
    else:
        raise ValueError("Either ref_model_path or compact_ref_dir must be provided")

    cand_model, cand_tok, cand_engine = _mlx_load_model_and_tokenizer(cand_model_path)
    per_domain: dict[str, dict[str, Any]] = {}
    for dom in KLD_DOMAINS:
        windows = _encode_domain_windows(cand_tok, texts[dom])
        ref_chunks = compact_cache[dom]
        if len(windows) != len(ref_chunks):
            raise ValueError(
                f"Window count mismatch on domain '{dom}': cand={len(windows)} vs ref={len(ref_chunks)} "
                "(ensure reference and candidate share identical tokenizer)"
            )
        tot_n = 0
        w_kld = 0.0
        w_top1 = 0.0
        w_nll = 0.0
        for (win_ids, score_start), cref in zip(windows, ref_chunks):
            logits = _mlx_forward_logits_2d(cand_model, win_ids)
            targets = win_ids[1:]
            if score_start > 0:
                logits = logits[score_start:]
                targets = targets[score_start:]
            arr_np = np.asarray(logits) if np is not None else logits.tolist()
            c_res = compute_kld_and_top1_against_compact_ref(arr_np, cref)
            ppl_res = compute_kld_and_top1_from_logits(arr_np, targets=targets)
            n = int(c_res["n_positions"])
            tot_n += n
            w_kld += float(c_res["kld"]) * n
            w_top1 += float(c_res["top1_agreement_pct"]) * n
            w_nll += float(ppl_res["nll"] or 0.0) * n
            del logits
            mx.clear_cache()

        mean_nll = w_nll / max(1, tot_n)
        per_domain[dom] = {
            "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
            "kld": round(max(0.0, w_kld / max(1, tot_n)), 6),
            "top1_agreement_pct": round(w_top1 / max(1, tot_n), 4),
            "n_positions": tot_n,
        }

    del cand_model
    mx.clear_cache()

    agg = aggregate_4domain_kld(per_domain)
    out_cand: dict[str, Any] = {
        "eval_engine": cand_engine,
        "domains": per_domain,
        **agg,
    }
    if chat_prefix:
        out_cand["chat_prefix_applied"] = True
    return out_cand


def _compute_ref_logits_vs_cand_logprobs(
    ref_logits: Any,
    cand_log_probs: Any,
    targets: Sequence[int],
    cand_u16: Any | None = None,
) -> dict[str, float | int]:
    """Compute exact Forward KLD `D_KL(P_ref || P_cand)`, Top-1 %, and PPLs where `cand_log_probs` are already normalized."""
    if np is not None:
        r_arr = np.asarray(_maybe_tolist(ref_logits), dtype=np.float32)
        c_lp = np.asarray(_maybe_tolist(cand_log_probs), dtype=np.float32)
        if r_arr.shape[1] != c_lp.shape[1]:
            min_v = min(r_arr.shape[1], c_lp.shape[1])
            r_arr = r_arr[:, :min_v]
            c_lp = c_lp[:, :min_v]
            if cand_u16 is not None:
                cand_u16 = cand_u16[:, :min_v]
        t_len = int(r_arr.shape[0])
        rm = np.max(r_arr, axis=-1, keepdims=True)
        rsh = r_arr - rm
        log_p = rsh.astype(np.float64) - np.log(np.sum(np.exp(rsh, dtype=np.float64), axis=-1, keepdims=True))
        p_ref = np.exp(log_p)
        kl_per_tok = np.sum(p_ref * (log_p - c_lp.astype(np.float64)), axis=-1)
        kld = max(0.0, float(np.mean(kl_per_tok)))

        r_top1 = np.argmax(r_arr, axis=-1)
        c_top1 = np.argmax(cand_u16, axis=-1) if cand_u16 is not None else np.argmax(c_lp, axis=-1)
        top1_pct = float(np.mean(r_top1 == c_top1) * 100.0)

        t_arr = np.asarray(list(targets), dtype=np.int64)
        idx = np.arange(t_len, dtype=np.int64)
        nll_ref = -float(np.mean(log_p[idx, t_arr]))
        nll_cand = -float(np.mean(c_lp.astype(np.float64)[idx, t_arr]))
        return {
            "kld": round(kld, 6),
            "top1_agreement_pct": round(top1_pct, 4),
            "nll_ref": round(nll_ref, 6),
            "nll_cand": round(nll_cand, 6),
            "n_positions": t_len,
        }

    r_rows = _to_2d_float_rows(ref_logits)
    c_rows = _to_2d_float_rows(cand_log_probs)
    min_v = min(len(r_rows[0]), len(c_rows[0]))
    t_len = len(r_rows)
    kl_sum = 0.0
    hits = 0
    nll_ref_sum = 0.0
    nll_cand_sum = 0.0
    for i in range(t_len):
        rr = r_rows[i][:min_v]
        cc = c_rows[i][:min_v]
        lp = _log_softmax_row(rr)
        kl_sum += sum(math.exp(lr) * (lr - lc) for lr, lc in zip(lp, cc))
        if _argmax_row(rr) == _argmax_row(cc):
            hits += 1
        tid = int(targets[i])
        nll_ref_sum += -lp[tid]
        nll_cand_sum += -cc[tid]
    return {
        "kld": round(max(0.0, kl_sum / max(1, t_len)), 6),
        "top1_agreement_pct": round((hits / max(1, t_len)) * 100.0, 4),
        "nll_ref": round(nll_ref_sum / max(1, t_len), 6),
        "nll_cand": round(nll_cand_sum / max(1, t_len), 6),
        "n_positions": t_len,
    }


def eval_cross_format_mlx_vs_gguf_logits(
    mlx_ref_model_path: str | Path,
    gguf_logits_dir: str | Path,
    *,
    gguf_logits_prefix: str = "q8_0",
    max_delta: float = 0.005,
    chat_prefix: str = "",
) -> dict[str, Any]:
    """Compute exact 4-domain cross-format Forward KLD `D_KL(P_mlx_ref || P_gguf)` on aligned token chunks."""
    import mlx.core as mx  # type: ignore[import-not-found]

    gdir = Path(gguf_logits_dir).resolve()
    ref_model, ref_tok, ref_engine = _mlx_load_model_and_tokenizer(mlx_ref_model_path)
    min_corpus_target_idx = 0
    if chat_prefix:
        try:
            min_corpus_target_idx = len(_mlx_encode_text(ref_tok, chat_prefix, add_special_tokens=False))
        except Exception:
            min_corpus_target_idx = 0
    per_domain: dict[str, dict[str, Any]] = {}

    for dom in KLD_DOMAINS:
        cand_path = None
        for ext in (".logits", ".kld", ".bin"):
            p = gdir / f"{gguf_logits_prefix}_{dom}{ext}"
            if p.is_file():
                cand_path = p
                break
        if cand_path is None:
            raise FileNotFoundError(
                f"Missing GGUF logits file for domain '{dom}' with prefix '{gguf_logits_prefix}' in {gdir}"
            )

        is_b_logits = _is_llama_b_logits_file(cand_path)
        if is_b_logits:
            b_meta = _read_llama_b_logits_header(cand_path)
            chunk_tokens = b_meta["chunk_tokens"]
            n_scored = int(b_meta["n_scored_per_chunk"])
            gguf_all = None
        else:
            b_meta = None
            parsed = parse_llama_logits_file(cand_path, as_numpy=(np is not None))
            chunk_tokens = parsed.get("chunk_tokens")
            if not chunk_tokens:
                raise ValueError(
                    f"GGUF logits file {cand_path} (format={parsed.get('format')}) lacks embedded chunk_tokens for alignment"
                )
            n_ctx = int(parsed.get("n_ctx") or len(chunk_tokens[0]))
            n_scored = int(parsed.get("n_scored_per_chunk") or (n_ctx - n_ctx // 2))
            gguf_all = parsed["logits"]

        tot_n = 0
        w_kld = 0.0
        w_top1 = 0.0
        w_nll_ref = 0.0
        w_nll_cand = 0.0

        row_off = 0
        for toks in chunk_tokens:
            mlx_full = _mlx_forward_logits_2d(ref_model, toks)
            # `mlx_full[k]` predicts `toks[k+1]`. Align the last `n_scored` predictions:
            # predicting `toks[len(toks)-n_scored : len(toks)]` uses `mlx_full[len(toks)-1-n_scored : len(toks)-1]`.
            target_start = len(toks) - n_scored
            skip_prefix = max(0, min_corpus_target_idx - target_start) if min_corpus_target_idx > 0 else 0
            if skip_prefix >= n_scored:
                skip_prefix = 0
            start_idx = len(toks) - 1 - n_scored + skip_prefix
            mlx_slice = mlx_full[start_idx : len(toks) - 1]
            arr_ref = np.asarray(mlx_slice) if np is not None else mlx_slice.tolist()
            targets = toks[target_start + skip_prefix :]

            if is_b_logits and b_meta is not None:
                c_sc, c_bi, c_u16 = _read_llama_b_logits_rows_slice(
                    b_meta, row_off + skip_prefix, n_scored - skip_prefix
                )
                row_off += n_scored
                if np is not None:
                    cand_lp = c_bi[:, None].astype(np.float32) + c_sc[:, None].astype(np.float32) * c_u16.astype(np.float32)
                else:
                    cand_lp = [
                        [c_bi[i] + c_sc[i] * float(v) for v in c_u16[i]]
                        for i in range(n_scored - skip_prefix)
                    ]
                res_b = _compute_ref_logits_vs_cand_logprobs(arr_ref, cand_lp, targets, cand_u16=(c_u16 if np is not None else None))
                n = int(res_b["n_positions"])
                tot_n += n
                w_kld += float(res_b["kld"]) * n
                w_top1 += float(res_b["top1_agreement_pct"]) * n
                w_nll_cand += float(res_b["nll_cand"]) * n
                w_nll_ref += float(res_b["nll_ref"]) * n
                del c_sc, c_bi, c_u16, cand_lp
            else:
                gguf_slice = gguf_all[row_off + skip_prefix : row_off + n_scored]
                row_off += n_scored
                if np is not None:
                    arr_cand = np.asarray(gguf_slice, dtype=np.float32)
                    if arr_ref.shape[1] != arr_cand.shape[1]:
                        min_v = min(arr_ref.shape[1], arr_cand.shape[1])
                        arr_ref = arr_ref[:, :min_v]
                        arr_cand = arr_cand[:, :min_v]
                else:
                    arr_cand = gguf_slice
                res = compute_kld_and_top1_from_logits(arr_cand, targets=targets, ref_logits=arr_ref)
                res_ref = compute_kld_and_top1_from_logits(arr_ref, targets=targets)
                n = int(res["n_positions"] or 0)
                tot_n += n
                w_kld += float(res["kld"] or 0.0) * n
                w_top1 += float(res["top1_agreement_pct"] or 0.0) * n
                w_nll_cand += float(res["nll"] or 0.0) * n
                w_nll_ref += float(res_ref["nll"] or 0.0) * n
            del mlx_full, mlx_slice
            mx.clear_cache()

        per_domain[dom] = {
            "ppl": round(math.exp(min(w_nll_cand / max(1, tot_n), 50.0)), 4),
            "ref_ppl": round(math.exp(min(w_nll_ref / max(1, tot_n), 50.0)), 4),
            "kld": round(max(0.0, w_kld / max(1, tot_n)), 6),
            "top1_agreement_pct": round(w_top1 / max(1, tot_n), 4),
            "n_positions": tot_n,
        }

    del ref_model
    mx.clear_cache()

    agg = aggregate_4domain_kld(per_domain)
    out_cross: dict[str, Any] = {
        "eval_engine": f"{ref_engine}+llama.cpp",
        "domains": per_domain,
        **agg,
        "cross_format_aligned": check_cross_format_kld_alignment(float(agg["kld_4domain"]), max_delta=max_delta),
    }
    if chat_prefix:
        out_cross["chat_prefix_applied"] = True
    return out_cross


def build_4domain_logprob_prefixes(
    *,
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
    probes_per_domain: int = 16,
    prefix_chars: int = 1200,
) -> list[dict[str, str]]:
    """Deterministically slice multi-domain text prefixes from M2M-KLD-16K for API next-token KLD probes."""
    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)
    probes: list[dict[str, str]] = []
    n_per = max(1, int(probes_per_domain))
    win = max(128, int(prefix_chars))
    for dom in KLD_DOMAINS:
        txt = texts.get(dom) or ""
        if not txt:
            continue
        if win > len(txt):
            # Build a true long-context deterministic haystack (~win chars) with distinct depth queries
            sections: list[str] = []
            seg_len = max(400, min(1200, len(txt) // max(1, n_per)))
            acc = 0
            sec_idx = 0
            while acc < win:
                off = (sec_idx * seg_len) % max(1, len(txt) - seg_len)
                body = txt[off : off + seg_len].strip()
                blk = f"\n[Section {dom.upper()}-{sec_idx:03d}]\n{body}\n"
                sections.append(blk)
                acc += len(blk)
                sec_idx += 1
            haystack = "".join(sections)
            total_secs = len(sections)
            for idx in range(n_per):
                target_sec = min(total_secs - 1, max(0, int(((idx + 0.5) / n_per) * total_secs)))
                cue = sections[target_sec].splitlines()[2][:120] if len(sections[target_sec].splitlines()) > 2 else ""
                prompt_txt = (
                    f"{haystack}\n"
                    f"Refer back to Section {dom.upper()}-{target_sec:03d} starting with \"{cue}\" "
                    f"and continue the next sentence verbatim:"
                )
                probes.append({"id": f"{dom}_{idx:02d}", "domain": dom, "prefix": prompt_txt})
            continue
        max_start = max(1, len(txt) - win)
        step = max(1, max_start // n_per)
        for idx in range(n_per):
            start = min(max_start, idx * step)
            chunk = txt[start : start + win].strip()
            if chunk:
                probes.append({"id": f"{dom}_{idx:02d}", "domain": dom, "prefix": chunk})
    return probes


_WORD_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,20}|[\u4e00-\u9fff]{2,6}")


def build_4domain_judgment_probes(
    *,
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
    probes_per_domain: int = 16,
    prefix_chars: int = 1200,
    context_tokens: int = 0,
    options_count: int = 16,
) -> list[dict[str, Any]]:
    """Build deterministic multi-option probes for Splash `/v1/judgments` across all 4 KLD domains.

    When `context_tokens == 0`, each probe uses a short domain excerpt (~`prefix_chars`) and 16
    deterministic candidate continuation tokens extracted from the same domain.
    When `context_tokens > 0` (e.g. `16384` for KV-cache audits), all probes in each domain share
    one deterministic ~`context_tokens` haystack `state` (enabling KV prefix-cache reuse while
    probing attention across 10%..90% depth).
    """
    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)
    n_per = max(1, int(probes_per_domain))
    n_opts = max(2, min(16, int(options_count)))
    probes: list[dict[str, Any]] = []

    for dom in KLD_DOMAINS:
        txt = texts.get(dom) or ""
        if not txt:
            continue
        vocab_words: list[str] = []
        seen: set[str] = set()
        for m in _WORD_TOK_RE.finditer(txt):
            w = m.group(0)
            wl = w.lower()
            if wl not in seen:
                seen.add(wl)
                vocab_words.append(w)
        fallback_pool = [f"opt_{i:02d}" for i in range(n_opts * 2)]
        pool = vocab_words if len(vocab_words) >= n_opts else (vocab_words + fallback_pool)

        if int(context_tokens) > 0:
            # Build one shared deterministic long-context state per domain (~3.6 chars/token)
            target_chars = max(4000, int(int(context_tokens) * 3.6))
            sections: list[str] = []
            sec_keywords: list[str] = []
            sec_idx = 0
            acc = 0
            seg_len = max(400, min(1200, len(txt) // max(1, n_per)))
            while acc < target_chars:
                off = (sec_idx * seg_len) % max(1, len(txt) - seg_len)
                body = txt[off : off + seg_len].strip()
                kw = pool[(sec_idx * 7 + 3) % len(pool)]
                block = f"\n[Section {dom.upper()}-{sec_idx:03d} | Tag: {kw}]\n{body}\n"
                sections.append(block)
                sec_keywords.append(kw)
                acc += len(block)
                sec_idx += 1
            shared_state = "".join(sections)
            total_secs = len(sections)
            for idx in range(n_per):
                target_sec = min(total_secs - 1, max(0, int(((idx + 0.5) / n_per) * total_secs)))
                correct = sec_keywords[target_sec]
                opts = [correct]
                start_c = (idx * 5 + 1) % len(pool)
                for step_i in range(len(pool)):
                    if len(opts) >= n_opts:
                        break
                    cand = pool[(start_c + step_i) % len(pool)]
                    if cand not in opts:
                        opts.append(cand)
                # Deterministic rotation so correct option position varies cleanly across probes
                rot = (idx * 3) % len(opts)
                opts = opts[rot:] + opts[:rot]
                opt_objs = [{"id": chr(ord("a") + i), "description": txt_opt} for i, txt_opt in enumerate(opts)]
                probes.append(
                    {
                        "id": f"{dom}_ctx{int(context_tokens)}_{idx:02d}",
                        "domain": dom,
                        "state": shared_state,
                        "question": (
                            f"In the document above, what exact Tag value appears in the header of "
                            f"Section {dom.upper()}-{target_sec:03d}?"
                        ),
                        "options": opt_objs,
                    }
                )
        else:
            win = max(128, int(prefix_chars))
            max_start = max(1, len(txt) - win - 80)
            step = max(1, max_start // n_per)
            for idx in range(n_per):
                start = min(max_start, idx * step)
                prefix = txt[start : start + win].strip()
                after = txt[start + win : start + win + 120]
                m_next = _WORD_TOK_RE.search(after)
                correct = m_next.group(0) if m_next else pool[idx % len(pool)]
                opts = [correct]
                start_c = (idx * 7 + 5) % len(pool)
                for step_i in range(len(pool)):
                    if len(opts) >= n_opts:
                        break
                    cand = pool[(start_c + step_i) % len(pool)]
                    if cand not in opts:
                        opts.append(cand)
                rot = (idx * 5) % len(opts)
                opts = opts[rot:] + opts[:rot]
                opt_objs = [{"id": chr(ord("a") + i), "description": txt_opt} for i, txt_opt in enumerate(opts)]
                probes.append(
                    {
                        "id": f"{dom}_{idx:02d}",
                        "domain": dom,
                        "state": prefix,
                        "question": "Which option best continues or matches the next term immediately following the excerpt above?",
                        "options": opt_objs,
                    }
                )
    return probes


def _extract_option_logits_from_judgment_body(
    body: dict[str, Any],
    options: Sequence[Any],
) -> list[float] | None:
    """Extract ordered `option_logits` float vector from a Splash `POST /v1/judgments` response."""
    containers: list[dict[str, Any]] = [body]
    for k in ("data", "result"):
        sub = body.get(k)
        if isinstance(sub, dict):
            containers.append(sub)
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        containers.append(choices[0])

    opt_keys: list[tuple[str, str]] = []
    for opt in options:
        if isinstance(opt, dict):
            opt_keys.append((str(opt.get("id") or ""), str(opt.get("description") or "")))
        else:
            s = str(opt)
            opt_keys.append((s, s))

    for cont in containers:
        for key in ("option_logits", "logits", "option_logprobs", "scores"):
            raw = cont.get(key)
            if isinstance(raw, list) and len(raw) == len(options):
                if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw):
                    return [float(x) for x in raw]
            if isinstance(raw, dict):
                vals: list[float] = []
                ok = True
                for oid, odesc in opt_keys:
                    v = raw.get(oid) if oid in raw else raw.get(odesc)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals.append(float(v))
                    else:
                        ok = False
                        break
                if ok and len(vals) == len(options):
                    return vals
        # List of {"id": ..., "logit": ...} entries
        opt_objs = cont.get("options")
        if isinstance(opt_objs, list) and len(opt_objs) == len(options) and all(isinstance(x, dict) for x in opt_objs):
            vals = []
            for entry in opt_objs:
                lv = entry.get("logit") if entry.get("logit") is not None else entry.get("logprob")
                if isinstance(lv, (int, float)) and not isinstance(lv, bool):
                    vals.append(float(lv))
            if len(vals) == len(options):
                return vals
    return None


def _extract_top_logprobs_from_oai_body(body: dict[str, Any]) -> dict[str, float] | None:
    """Extract `{token_str: logprob}` from `/v1/completions` or `/v1/chat/completions` response."""
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    lp_blk = choices[0].get("logprobs")
    if not isinstance(lp_blk, dict):
        return None
    # `/v1/completions`: {"top_logprobs": [{"tok": -0.1, ...}]}
    tlp = lp_blk.get("top_logprobs")
    if isinstance(tlp, list) and tlp and isinstance(tlp[0], dict):
        return {str(k): float(v) for k, v in tlp[0].items() if isinstance(v, (int, float))}
    # `/v1/chat/completions`: {"content": [{"token": ..., "logprob": ..., "top_logprobs": [{"token": ..., "logprob": ...}]}]}
    content_lp = lp_blk.get("content")
    if isinstance(content_lp, list) and content_lp and isinstance(content_lp[0], dict):
        entries = content_lp[0].get("top_logprobs")
        if isinstance(entries, list) and entries:
            out: dict[str, float] = {}
            for e in entries:
                if isinstance(e, dict) and e.get("token") is not None and isinstance(e.get("logprob"), (int, float)):
                    out[str(e["token"])] = float(e["logprob"])
            if out:
                return out
    return None


def compute_topk_logprobs_kld_and_top1(
    ref_dists: Sequence[dict[str, float]],
    cand_dists: Sequence[dict[str, float]],
    *,
    tail_floor_logp: float = -20.0,
) -> dict[str, float | int]:
    """Compute approximate Forward KLD `D_KL(P_ref || P_cand)` and Top-1 agreement `%` from Top-K logprob dicts."""
    if len(ref_dists) != len(cand_dists) or not ref_dists:
        raise ValueError(f"Mismatched or empty logprob distributions: {len(ref_dists)} vs {len(cand_dists)}")
    kl_sum = 0.0
    matches = 0
    valid = 0
    for r_map, c_map in zip(ref_dists, cand_dists):
        if not r_map or not c_map:
            continue
        r_top1 = max(r_map.items(), key=lambda kv: kv[1])[0]
        c_top1 = max(c_map.items(), key=lambda kv: kv[1])[0]
        if r_top1 == c_top1:
            matches += 1

        # Normalize ref top-K probabilities and compute tail mass
        r_probs = {tok: math.exp(lp) for tok, lp in r_map.items() if math.isfinite(lp)}
        r_mass = sum(r_probs.values())
        if r_mass <= 0.0:
            continue
        if r_mass > 1.0:
            r_probs = {tok: p / r_mass for tok, p in r_probs.items()}
            r_mass = 1.0
        r_tail = max(0.0, 1.0 - r_mass)

        c_probs_all = {tok: math.exp(lp) for tok, lp in c_map.items() if math.isfinite(lp)}
        c_min_lp = min((lp for lp in c_map.values() if math.isfinite(lp)), default=tail_floor_logp)
        c_fallback_lp = min(tail_floor_logp, c_min_lp - 2.0)

        kl_pos = 0.0
        cand_covered_mass = 0.0
        for tok, p in r_probs.items():
            if p <= 0.0:
                continue
            lp = math.log(p)
            if tok in c_map and math.isfinite(c_map[tok]):
                lq = float(c_map[tok])
                cand_covered_mass += c_probs_all.get(tok, 0.0)
            else:
                lq = c_fallback_lp
            kl_pos += p * (lp - lq)

        if r_tail > 1e-6:
            c_tail = max(1e-9, min(1.0, 1.0 - cand_covered_mass))
            kl_pos += r_tail * (math.log(r_tail) - math.log(c_tail))

        kl_sum += max(0.0, kl_pos)
        valid += 1

    if valid == 0:
        raise ValueError("No valid logprob distributions available for KLD computation")
    return {
        "logit_kld_delta": round(kl_sum / valid, 6),
        "top1_agreement_pct": round((matches / valid) * 100.0, 4),
        "n_probes": valid,
    }


def collect_api_top_logprobs(
    base_url: str,
    model: str,
    *,
    suite_dir: Path | str | None = None,
    domain_texts: dict[str, str] | None = None,
    probes_per_domain: int = 16,
    prefix_chars: int = 1200,
    context_tokens: int = 0,
    options_count: int = 16,
    top_logprobs: int = 20,
    mode: str = "auto",
    api_key: str = "m2m-local-bench",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Query an OpenAI/Splash server for deterministic 4-domain logits (`/v1/judgments` or Top-K `logprobs`)."""
    import urllib.request

    base = str(base_url).rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    elif not (base.endswith("/v1") or base.endswith("/v4")):
        base = base + "/v1"

    judgments_url = base + "/judgments"
    comp_url = base + "/completions"
    chat_url = base + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    eff_mode = str(mode or "auto").strip().lower()

    # 1. Splash native `POST /v1/judgments` (exact raw final-position `option_logits`, zero generation overhead)
    if eff_mode in ("auto", "judgments"):
        j_probes = build_4domain_judgment_probes(
            suite_dir=suite_dir,
            domain_texts=domain_texts,
            probes_per_domain=probes_per_domain,
            prefix_chars=prefix_chars,
            context_tokens=context_tokens,
            options_count=options_count,
        )
        j_records: list[dict[str, Any]] = []
        judgments_ok = True
        for idx, pr in enumerate(j_probes):
            try:
                body = _post(
                    judgments_url,
                    {
                        "model": model,
                        "id": pr["id"],
                        "state": pr["state"],
                        "question": pr["question"],
                        "options": pr["options"],
                    },
                )
                opt_logits = _extract_option_logits_from_judgment_body(body, pr["options"])
                if opt_logits is None:
                    raise RuntimeError(f"POST /v1/judgments returned no parseable option_logits: {list(body.keys())}")
                j_records.append(
                    {
                        "id": pr["id"],
                        "domain": pr["domain"],
                        "options": pr["options"],
                        "option_logits": opt_logits,
                    }
                )
            except Exception:
                if eff_mode == "judgments" or idx > 0:
                    raise
                judgments_ok = False
                break
        if judgments_ok and j_records:
            return {
                "endpoint_mode": "judgments",
                "options_count": int(options_count),
                "context_tokens": int(context_tokens),
                "n_probes": len(j_records),
                "probes": j_records,
            }

    # 2. OpenAI `/v1/completions` or `/v1/chat/completions` Top-K logprobs fallback
    probes = build_4domain_logprob_prefixes(
        suite_dir=suite_dir,
        domain_texts=domain_texts,
        probes_per_domain=probes_per_domain,
        prefix_chars=max(prefix_chars, int(context_tokens * 3.6)) if int(context_tokens) > 0 else prefix_chars,
    )
    lp_mode: str | None = None
    records: list[dict[str, Any]] = []
    for pr in probes:
        lp_dict: dict[str, float] | None = None
        if lp_mode in (None, "completions"):
            try:
                body = _post(
                    comp_url,
                    {
                        "model": model,
                        "prompt": pr["prefix"],
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "logprobs": int(top_logprobs),
                    },
                )
                lp_dict = _extract_top_logprobs_from_oai_body(body)
                if lp_dict:
                    lp_mode = "completions"
            except Exception:
                if lp_mode == "completions":
                    raise
        if lp_dict is None and lp_mode in (None, "chat"):
            body = _post(
                chat_url,
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "Continue the text verbatim without commentary."},
                        {"role": "user", "content": pr["prefix"]},
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": int(top_logprobs),
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            lp_dict = _extract_top_logprobs_from_oai_body(body)
            if lp_dict:
                lp_mode = "chat"
        if not lp_dict:
            raise RuntimeError(
                f"Endpoint {base} did not return logits/top_logprobs on probe {pr['id']} "
                "(judgments, completions, and chat all returned None)"
            )
        records.append({"id": pr["id"], "domain": pr["domain"], "top_logprobs": lp_dict})

    return {
        "endpoint_mode": lp_mode or "unknown",
        "top_logprobs_k": int(top_logprobs),
        "context_tokens": int(context_tokens),
        "n_probes": len(records),
        "probes": records,
    }


def eval_api_logprobs_kld_delta(
    ref_snapshot: dict[str, Any],
    cand_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Compare baseline and candidate API logit/logprob snapshots to compute 4-domain `logit_kld_delta`."""
    ref_map = {str(p["id"]): p for p in (ref_snapshot.get("probes") or [])}
    cand_map = {str(p["id"]): p for p in (cand_snapshot.get("probes") or [])}
    common_ids = [pid for pid in ref_map if pid in cand_map]
    if not common_ids:
        raise ValueError("No overlapping probe IDs between ref_snapshot and cand_snapshot")

    is_judgments = (
        ref_snapshot.get("endpoint_mode") == "judgments"
        or "option_logits" in ref_map[common_ids[0]]
    )
    if is_judgments:
        by_dom_vec: dict[str, tuple[list[list[float]], list[list[float]]]] = {}
        all_r_vec: list[list[float]] = []
        all_c_vec: list[list[float]] = []
        for pid in common_ids:
            dom = str(ref_map[pid].get("domain") or "en")
            rv = [float(x) for x in ref_map[pid]["option_logits"]]
            cv = [float(x) for x in cand_map[pid]["option_logits"]]
            if len(rv) != len(cv):
                raise ValueError(f"Probe {pid} option_logits length mismatch: {len(rv)} vs {len(cv)}")
            all_r_vec.append(rv)
            all_c_vec.append(cv)
            rl, cl = by_dom_vec.setdefault(dom, ([], []))
            rl.append(rv)
            cl.append(cv)
        overall_j = compute_kld_and_top1_from_logits(all_c_vec, ref_logits=all_r_vec)
        dom_out_j: dict[str, Any] = {}
        for dom, (rl, cl) in sorted(by_dom_vec.items()):
            dj = compute_kld_and_top1_from_logits(cl, ref_logits=rl)
            dom_out_j[dom] = {
                "logit_kld_delta": dj["kld"],
                "top1_agreement_pct": dj["top1_agreement_pct"],
                "n_probes": dj["n_positions"],
            }
        return {
            "method": "splash_judgments_4domain",
            "endpoint_mode": "judgments",
            "context_tokens": int(cand_snapshot.get("context_tokens") or ref_snapshot.get("context_tokens") or 0),
            "logit_kld_delta": overall_j["kld"],
            "top1_agreement_pct": overall_j["top1_agreement_pct"],
            "n_probes": overall_j["n_positions"],
            "domains": dom_out_j,
        }

    by_dom: dict[str, tuple[list[dict[str, float]], list[dict[str, float]]]] = {}
    all_ref: list[dict[str, float]] = []
    all_cand: list[dict[str, float]] = []
    for pid in common_ids:
        dom = str(ref_map[pid].get("domain") or "en")
        r_lp = ref_map[pid]["top_logprobs"]
        c_lp = cand_map[pid]["top_logprobs"]
        all_ref.append(r_lp)
        all_cand.append(c_lp)
        r_list, c_list = by_dom.setdefault(dom, ([], []))
        r_list.append(r_lp)
        c_list.append(c_lp)

    overall = compute_topk_logprobs_kld_and_top1(all_ref, all_cand)
    dom_out: dict[str, Any] = {}
    for dom, (rl, cl) in sorted(by_dom.items()):
        dom_out[dom] = compute_topk_logprobs_kld_and_top1(rl, cl)

    return {
        "method": "api_topk_logprobs_4domain",
        "endpoint_mode": cand_snapshot.get("endpoint_mode") or ref_snapshot.get("endpoint_mode"),
        "context_tokens": int(cand_snapshot.get("context_tokens") or ref_snapshot.get("context_tokens") or 0),
        "logit_kld_delta": overall["logit_kld_delta"],
        "top1_agreement_pct": overall["top1_agreement_pct"],
        "n_probes": overall["n_probes"],
        "domains": dom_out,
    }


# ---------------------------------------------------------------------------
# Cross-Format Alignment & BF16 -> FP16 Numeric Delta
# ---------------------------------------------------------------------------


def check_cross_format_kld_alignment(kld_val: float, max_delta: float = 0.005) -> bool:
    """Return True iff cross-format KLD alignment (`oQ8h` vs `GGUF Q8_0`) stays within `max_delta`."""
    try:
        val = float(kld_val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val) and 0.0 <= val <= float(max_delta)


def eval_bf16_to_fp16_numeric_delta(
    bf16_logits: Any,
    fp16_logits: Any | None = None,
    *,
    weights: dict[str, Any] | Sequence[Any] | None = None,
    max_kld_delta: float = 0.03,
    fp16_max: float = FP16_MAX,
) -> dict[str, Any]:
    """Evaluate BF16->FP16 conversion numeric KLD delta and IEEE-754 FP16 overflow clamping count."""
    bf16_rows = _to_2d_float_rows(bf16_logits)
    clamped_count = 0
    max_abs = 0.0
    overflow_tensors: list[str] = []
    logits_overflowed = False

    if fp16_logits is None:
        sim_fp16_rows: list[list[float]] = []
        sanitized_bf16_rows: list[list[float]] = []
        for row in bf16_rows:
            s_row: list[float] = []
            r_clean: list[float] = []
            for v in row:
                if math.isfinite(v):
                    av = abs(v)
                    if av > max_abs:
                        max_abs = av
                    r_clean.append(v)
                else:
                    r_clean.append(0.0 if math.isnan(v) else math.copysign(fp16_max, v))
                fv, did_clamp = _simulate_fp16_scalar(v, fp16_max=fp16_max)
                if did_clamp:
                    clamped_count += 1
                    logits_overflowed = True
                s_row.append(fv)
            sim_fp16_rows.append(s_row)
            sanitized_bf16_rows.append(r_clean)
        cand_rows = sim_fp16_rows
        ref_rows = sanitized_bf16_rows
    else:
        fp16_rows = _to_2d_float_rows(fp16_logits)
        if len(fp16_rows) != len(bf16_rows) or len(fp16_rows[0]) != len(bf16_rows[0]):
            raise ValueError("bf16_logits and fp16_logits shape mismatch")
        ref_rows = []
        cand_rows = []
        for r_row, c_row in zip(bf16_rows, fp16_rows):
            rc: list[float] = []
            cc: list[float] = []
            for rv, cv in zip(r_row, c_row):
                overflow_here = False
                if math.isfinite(rv):
                    av = abs(rv)
                    if av > max_abs:
                        max_abs = av
                    if av > fp16_max:
                        overflow_here = True
                    rc.append(rv)
                else:
                    overflow_here = True
                    rc.append(0.0 if math.isnan(rv) else math.copysign(fp16_max, rv))
                if math.isfinite(cv):
                    cc.append(cv)
                else:
                    overflow_here = True
                    cc.append(0.0 if math.isnan(cv) else math.copysign(fp16_max, cv))
                if overflow_here:
                    clamped_count += 1
                    logits_overflowed = True
            ref_rows.append(rc)
            cand_rows.append(cc)

    if logits_overflowed:
        overflow_tensors.append("logits")

    if weights is not None:
        items: list[tuple[str, Any]] = (
            [(str(k), v) for k, v in weights.items()]
            if isinstance(weights, dict)
            else [(f"weight_{idx}", v) for idx, v in enumerate(weights)]
        )
        for name, tensor in items:
            vals = _flatten_floats(tensor)
            t_clamped = 0
            for v in vals:
                if not math.isfinite(v):
                    t_clamped += 1
                else:
                    av = abs(v)
                    if av > max_abs:
                        max_abs = av
                    if av > fp16_max:
                        t_clamped += 1
            if t_clamped > 0:
                clamped_count += t_clamped
                overflow_tensors.append(name)

    metrics = compute_kld_and_top1_from_logits(cand_rows, ref_logits=ref_rows)
    kld_delta = float(metrics["kld"] or 0.0)
    top1_pct = float(metrics["top1_agreement_pct"] or 0.0)
    passed = (kld_delta <= float(max_kld_delta)) and (clamped_count == 0)

    return {
        "logit_kld_delta": round(kld_delta, 6),
        "top1_agreement_pct": round(top1_pct, 4),
        "clamped_count": int(clamped_count),
        "max_abs_value": round(max_abs, 4),
        "overflow_tensors": overflow_tensors,
        "passed": passed,
    }
