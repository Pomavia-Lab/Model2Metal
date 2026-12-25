"""Deterministic v2.1 benchmark scorers and JSONL batch scoring aggregator."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from ..manifest import VALID_BENCHMARK_DIMENSIONS, load_benchmark_items
from ..runner_api import load_jsonl_checkpoint
from .bfcl_scorer import extract_tool_calls, score_bfcl_item
from .ifeval_scorer import IFEVAL_CHECKERS, detect_language_stdlib, score_ifeval_item
from .lcb_sandbox import extract_lcb_code, score_lcb_item
from .math_gpqa_scorer import (
    extract_boxed,
    extract_gpqa_choice,
    extract_math_answer,
    math_answers_equivalent,
    score_math_gpqa_item,
)

__all__ = [
    "IFEVAL_CHECKERS",
    "detect_language_stdlib",
    "extract_boxed",
    "extract_gpqa_choice",
    "extract_lcb_code",
    "extract_math_answer",
    "extract_tool_calls",
    "math_answers_equivalent",
    "score_bfcl_item",
    "score_ifeval_item",
    "score_jsonl_predictions",
    "score_lcb_item",
    "score_math_gpqa_item",
]

_DIM_TO_PASS_KEY: dict[str, str] = {
    "code": "lcb_pass_pct",
    "tool": "bfcl_pass_pct",
    "reason": "reason_pass_pct",
    "instruct": "ifeval_pass_pct",
}


def _prediction_text(pred: dict[str, Any]) -> str:
    if pred.get("final_answer"):
        return str(pred["final_answer"])
    return str(pred.get("raw_content") or "")


def _is_prediction_truncated(pred: dict[str, Any]) -> bool:
    if pred.get("truncated") is not None:
        return bool(pred["truncated"])
    return pred.get("finish_reason") == "length" or bool(pred.get("unclosed_think"))


def score_jsonl_predictions(
    suite_dir: Path | str,
    predictions_jsonl: Path | str,
    *,
    workers: int = 4,
    dimensions: Sequence[str] | None = None,
    lcb_timeout_s: float = 10.0,
    lcb_cpu_limit_s: float = 5.0,
    lcb_mem_limit_mb: int = 1024,
) -> dict[str, Any]:
    """Score a JSONL prediction log against the frozen M2M-QSuite v2.1 benchmarks."""
    preds_by_id = load_jsonl_checkpoint(predictions_jsonl)

    if dimensions is not None:
        active_dims = [str(d).strip().lower() for d in dimensions]
    else:
        seen_dims = {
            str(r.get("dimension") or "").strip().lower()
            for r in preds_by_id.values()
            if str(r.get("dimension") or "").strip().lower() in VALID_BENCHMARK_DIMENSIONS
        }
        active_dims = (
            [d for d in VALID_BENCHMARK_DIMENSIONS if d in seen_dims]
            if seen_dims
            else list(VALID_BENCHMARK_DIMENSIONS)
        )

    suite_items = load_benchmark_items(suite_dir, dimensions=active_dims)

    dim_summaries: dict[str, dict[str, Any]] = {}
    dim_counts: dict[str, tuple[int, int]] = {}
    item_results: list[dict[str, Any]] = []
    providers_seen: set[str] = set()
    models_seen: set[str] = set()
    total_scored = 0
    total_passed = 0
    total_truncated = 0
    total_items = 0

    for dim in active_dims:
        items = suite_items.get(dim) or []
        dim_total = len(items)
        dim_passed = 0
        dim_scored = 0
        dim_missing = 0
        dim_truncated = 0
        sub_breakdown: dict[str, dict[str, int]] = {}

        def _record_meta(pred: dict[str, Any]) -> None:
            if pred.get("provider"):
                providers_seen.add(str(pred["provider"]))
            if pred.get("model"):
                models_seen.add(str(pred["model"]))

        if dim == "code":
            # Execute LiveCodeBench sandboxed items concurrently across OS processes
            scored_map: dict[str, dict[str, Any]] = {}
            to_run: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for it in items:
                iid = str(it["id"])
                pred = preds_by_id.get(iid)
                if pred is None or pred.get("error") is not None:
                    dim_missing += 1
                    scored_map[iid] = {
                        "id": iid,
                        "passed": False,
                        "status": "missing" if pred is None else "api_error",
                        "truncated": False,
                    }
                    continue
                _record_meta(pred)
                dim_scored += 1
                is_trunc = _is_prediction_truncated(pred)
                if is_trunc:
                    dim_truncated += 1
                to_run.append((it, pred))

            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                fut_map = {
                    pool.submit(
                        score_lcb_item,
                        it,
                        _prediction_text(pred),
                        timeout_s=lcb_timeout_s,
                        cpu_limit_s=lcb_cpu_limit_s,
                        mem_limit_mb=lcb_mem_limit_mb,
                    ): (it, pred)
                    for it, pred in to_run
                }
                for fut in as_completed(fut_map):
                    it, pred = fut_map[fut]
                    iid = str(it["id"])
                    res = fut.result()
                    res["truncated"] = _is_prediction_truncated(pred)
                    scored_map[iid] = res

            for it in items:
                iid = str(it["id"])
                res = scored_map[iid]
                ok = bool(res.get("passed"))
                if ok:
                    dim_passed += 1
                tt = str(it.get("testtype") or "unknown")
                sb = sub_breakdown.setdefault(tt, {"passed": 0, "total": 0})
                sb["total"] += 1
                if ok:
                    sb["passed"] += 1
                item_results.append(
                    {
                        "id": iid,
                        "dimension": dim,
                        "passed": ok,
                        "truncated": bool(res.get("truncated", False)),
                        "status": res.get("status"),
                    }
                )

        else:
            for it in items:
                iid = str(it["id"])
                pred = preds_by_id.get(iid)
                if pred is None or pred.get("error") is not None:
                    dim_missing += 1
                    item_results.append(
                        {
                            "id": iid,
                            "dimension": dim,
                            "passed": False,
                            "truncated": False,
                            "status": "missing" if pred is None else "api_error",
                        }
                    )
                    sub_key = str(it.get("sub_benchmark") or it.get("category") or "")
                    if sub_key:
                        sub_breakdown.setdefault(sub_key, {"passed": 0, "total": 0})["total"] += 1
                    continue

                _record_meta(pred)
                dim_scored += 1
                is_trunc = _is_prediction_truncated(pred)
                if is_trunc:
                    dim_truncated += 1

                text = _prediction_text(pred)
                if dim == "tool":
                    res = score_bfcl_item(it, text, tool_calls=pred.get("tool_calls"))
                    sub_key = str(it.get("category") or "unknown")
                elif dim == "reason":
                    res = score_math_gpqa_item(it, text)
                    sub_key = str(res.get("sub_benchmark") or it.get("sub_benchmark") or "unknown")
                else:
                    res = score_ifeval_item(it, text)
                    sub_key = ""

                ok = bool(res.get("passed"))
                if ok:
                    dim_passed += 1
                if sub_key:
                    sb = sub_breakdown.setdefault(sub_key, {"passed": 0, "total": 0})
                    sb["total"] += 1
                    if ok:
                        sb["passed"] += 1
                item_results.append(
                    {
                        "id": iid,
                        "dimension": dim,
                        "passed": ok,
                        "truncated": is_trunc,
                        "detail": res.get("reason") or res.get("predicted"),
                    }
                )

        pass_pct = round((dim_passed / dim_total) * 100.0, 2) if dim_total else 0.0
        trunc_pct = round((dim_truncated / dim_scored) * 100.0, 2) if dim_scored else 0.0
        dim_counts[dim] = (dim_passed, dim_total)
        dim_summaries[dim] = {
            "passed": dim_passed,
            "total": dim_total,
            "scored": dim_scored,
            "missing": dim_missing,
            "pass_pct": pass_pct,
            "truncated": dim_truncated,
            "truncation_rate_pct": trunc_pct,
            "breakdown": {
                k: {
                    **v,
                    "pass_pct": round((v["passed"] / v["total"]) * 100.0, 2) if v["total"] else 0.0,
                }
                for k, v in sorted(sub_breakdown.items())
            },
        }
        total_items += dim_total
        total_scored += dim_scored
        total_passed += dim_passed
        total_truncated += dim_truncated

    nt_scored = sum(
        int(dim_summaries[d]["scored"]) for d in ("tool", "instruct") if d in dim_summaries
    )
    nt_truncated = sum(
        int(dim_summaries[d]["truncated"]) for d in ("tool", "instruct") if d in dim_summaries
    )
    out: dict[str, Any] = {
        "predictions_jsonl": str(predictions_jsonl),
        "dimensions": dim_summaries,
        "dim_counts": dim_counts,
        "total_items": total_items,
        "total_scored": total_scored,
        "total_passed": total_passed,
        "total_truncated": total_truncated,
        "truncation_rate_pct": round((total_truncated / total_scored) * 100.0, 2) if total_scored else 0.0,
        "non_thinking_truncation_rate_pct": round((nt_truncated / nt_scored) * 100.0, 2) if nt_scored else None,
        "providers_seen": sorted(providers_seen),
        "models_seen": sorted(models_seen),
        "item_results": item_results,
    }
    for dim, key in _DIM_TO_PASS_KEY.items():
        if dim in dim_summaries:
            out[key] = dim_summaries[dim]["pass_pct"]
    return out
