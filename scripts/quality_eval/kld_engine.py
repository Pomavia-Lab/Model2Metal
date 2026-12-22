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


def _unpack_f32_matrix(buf: memoryview, n_positions: int, vocab_size: int) -> list[list[float]]:
    expected = n_positions * vocab_size
    floats = array("f")
    floats.frombytes(buf[: expected * 4])
    if sys.byteorder != "little":
        floats.byteswap()
    return [list(floats[i * vocab_size : (i + 1) * vocab_size]) for i in range(n_positions)]


def _unpack_i32_list(buf: memoryview, count: int) -> list[int]:
    ints = array("i")
    ints.frombytes(buf[: count * 4])
    if sys.byteorder != "little":
        ints.byteswap()
    return list(ints)


def write_llama_logits_file(
    path: Path | str,
    logits: Any,
    *,
    targets: Sequence[int] | None = None,
    fmt: str = "m2m_bin",
) -> Path:
    """Serialize 2D `[T, V]` logits (and optional targets) in M2M binary, raw 2-int, llama chunked, or JSON format."""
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


def parse_llama_logits_file(path: Path | str) -> dict[str, Any]:
    """Read saved logits from `llama-perplexity --save-all-logits`, M2M binary, JSON, or NPZ/NPY files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Logits file does not exist: {p}")
    raw = p.read_bytes()
    size = len(raw)
    if size == 0:
        raise ValueError(f"Empty logits file: {p}")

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
            "logits": mat.tolist(),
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
                "logits": rows,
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
                "logits": rows,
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
        rows = _unpack_f32_matrix(mv[offset:], n_pos, vocab)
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
                rows = _unpack_f32_matrix(mv[8:], n_pos_2, vocab_2)
                return {
                    "logits": rows,
                    "targets": None,
                    "n_positions": int(n_pos_2),
                    "vocab_size": int(vocab_2),
                    "format": "raw_2int",
                }
            if size == 8 + n_pos_2 * 4 + n_pos_2 * vocab_2 * 4:
                targets_out = _unpack_i32_list(mv[8 : 8 + n_pos_2 * 4], n_pos_2)
                rows = _unpack_f32_matrix(mv[8 + n_pos_2 * 4 :], n_pos_2, vocab_2)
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
                rows = _unpack_f32_matrix(mv[12:], n_pos, vocab_3)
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
                all_rows: list[list[float]] = []
                off = 12
                for _ in range(n_chunks):
                    all_targets.extend(_unpack_i32_list(mv[off : off + seg_len * 4], seg_len))
                    off += seg_len * 4
                    all_rows.extend(_unpack_f32_matrix(mv[off : off + seg_len * vocab_3 * 4], seg_len, vocab_3))
                    off += seg_len * vocab_3 * 4
                return {
                    "logits": all_rows,
                    "targets": all_targets,
                    "n_positions": len(all_rows),
                    "vocab_size": int(vocab_3),
                    "format": "llama_chunked_targets",
                }
            # 5c. llama.cpp perplexity second-half scoring window (first = n_ctx // 2, n_logits = n_ctx - first)
            first = seg_len // 2
            n_scored = seg_len - first
            chunk_bytes_half = seg_len * 4 + n_scored * vocab_3 * 4
            if n_scored > 0 and size == 12 + n_chunks * chunk_bytes_half:
                all_targets = []
                all_rows = []
                off = 12
                for _ in range(n_chunks):
                    toks = _unpack_i32_list(mv[off : off + seg_len * 4], seg_len)
                    off += seg_len * 4
                    all_targets.extend(toks[first:])
                    all_rows.extend(_unpack_f32_matrix(mv[off : off + n_scored * vocab_3 * 4], n_scored, vocab_3))
                    off += n_scored * vocab_3 * 4
                return {
                    "logits": all_rows,
                    "targets": all_targets,
                    "n_positions": len(all_rows),
                    "vocab_size": int(vocab_3),
                    "format": "llama_perplexity_halfctx",
                }

    raise ValueError(f"Unrecognized or corrupted binary logits file: {p} ({size} bytes)")


def compute_kld_and_top1_from_logits_files(
    ref_logits_path: Path | str,
    cand_logits_path: Path | str,
) -> dict[str, float | int | None]:
    """Load saved reference & candidate logits files and compute exact PPL, KLD, and Top-1 agreement `%`."""
    ref_obj = parse_llama_logits_file(ref_logits_path)
    cand_obj = parse_llama_logits_file(cand_logits_path)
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
) -> dict[str, Any]:
    """Run `llama-perplexity` over all 4 frozen M2M-KLD-16K domains (`en`, `zh`, `code`, `tool`)."""
    bin_dir = Path(llama_bin_dir).resolve()
    ppl_bin = bin_dir / "llama-perplexity"
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)

    corpus_files: dict[str, Path] = {}
    for dom in KLD_DOMAINS:
        if dom not in texts:
            raise ValueError(f"Missing KLD domain text '{dom}'")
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
    ) -> dict[str, float | None]:
        cmd = [
            str(ppl_bin),
            "-m",
            str(gguf_path),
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
        if save_logits_file is not None:
            cmd.extend(["--save-all-logits", str(save_logits_file)])
        if base_file is not None:
            cmd.extend(["--kl-divergence-base", str(base_file)])
            if compute_kld:
                cmd.append("--kl-divergence")

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        combined = f"{proc.stdout}\n{proc.stderr}"
        parsed = parse_llama_perplexity_output(combined)
        if parsed["ppl"] is None and save_logits_file is None:
            raise RuntimeError(
                f"llama-perplexity failed on {corpus_path.name} (rc={proc.returncode}): {combined[-800:]}"
            )
        return parsed

    eff_kld_base = kld_base_prefix
    eff_ref_logits = ref_logits_prefix
    if ref_model_gguf is not None and not eff_kld_base and not eff_ref_logits:
        eff_kld_base = "ref_base"
        for dom in KLD_DOMAINS:
            base_f = wdir / f"{eff_kld_base}_{dom}.kld"
            _run_one(Path(ref_model_gguf).resolve(), corpus_files[dom], base_file=base_f, compute_kld=False)

    per_domain: dict[str, dict[str, Any]] = {}
    has_kld_all = True
    for dom in KLD_DOMAINS:
        base_f: Path | None = None
        compute_kld = False
        if save_kld_base_prefix:
            base_f = wdir / f"{save_kld_base_prefix}_{dom}.kld"
            compute_kld = False
        elif eff_kld_base:
            base_f = wdir / f"{eff_kld_base}_{dom}.kld"
            compute_kld = True

        cand_logits_f = (wdir / f"{save_logits_prefix}_{dom}.logits") if save_logits_prefix else None
        parsed = _run_one(
            Path(model_gguf).resolve(),
            corpus_files[dom],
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
    if has_kld_all:
        agg = aggregate_4domain_kld(per_domain)
        result.update(agg)
    else:
        for dom, rec in per_domain.items():
            if rec.get("ppl") is not None:
                result[f"ppl_{dom}"] = rec["ppl"]
    return result


def _mlx_forward_logits_2d(model: Any, token_ids: Sequence[int]) -> Any:
    """Run a single sliding-window forward pass through an mlx_lm model returning `[T-1, V]` logits."""
    import mlx.core as mx  # type: ignore[import-not-found]

    x = mx.array([list(token_ids[:-1])], dtype=mx.int32)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    if logits.ndim == 3:
        logits = logits[0]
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
) -> dict[str, Any]:
    """Run streaming 2K sliding-window 4-domain KLD + Top-1 agreement on MLX checkpoints."""
    import mlx.core as mx  # type: ignore[import-not-found]
    import mlx_lm  # type: ignore[import-not-found]

    texts = _load_domain_texts(suite_dir=suite_dir, domain_texts=domain_texts)
    compact_cache: dict[str, list[dict[str, Any]]] = {}

    if ref_model_path is not None:
        ref_model, ref_tok = mlx_lm.load(str(ref_model_path))
        save_dir = Path(save_compact_ref_dir).resolve() if save_compact_ref_dir else None
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
        for dom in KLD_DOMAINS:
            ids = ref_tok.encode(texts[dom])
            dom_chunks: list[dict[str, Any]] = []
            for win_ids, score_start in _iter_sliding_windows(ids, window_size=window_size, stride=stride):
                logits = _mlx_forward_logits_2d(ref_model, win_ids)
                if score_start > 0:
                    logits = logits[score_start:]
                arr_np = np.asarray(logits) if np is not None else logits.tolist()
                cref = extract_compact_ref_dist(arr_np, top_k=top_k)
                dom_chunks.append(cref)
                del logits
                mx.clear_cache()
            compact_cache[dom] = dom_chunks
            if save_dir is not None and np is not None:
                for idx, cref in enumerate(dom_chunks):
                    np.savez_compressed(
                        save_dir / f"ref_{dom}_chunk{idx:03d}.npz",
                        top_idx=cref["top_idx"],
                        top_logp=cref["top_logp"],
                        tail_mass=cref["tail_mass"],
                        top1_ids=cref["top1_ids"],
                        vocab_size=np.array([cref["vocab_size"]], dtype=np.int32),
                    )
        del ref_model
        mx.clear_cache()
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

    cand_model, cand_tok = mlx_lm.load(str(cand_model_path))
    per_domain: dict[str, dict[str, Any]] = {}
    for dom in KLD_DOMAINS:
        ids = cand_tok.encode(texts[dom])
        windows = _iter_sliding_windows(ids, window_size=window_size, stride=stride)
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
    return {
        "eval_engine": "mlx-lm",
        "domains": per_domain,
        **agg,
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
