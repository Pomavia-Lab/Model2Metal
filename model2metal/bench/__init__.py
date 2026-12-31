"""Standardized Model2Metal v2.0 tri-modal (`llm | image | video`) zero-dependency benchmark suite."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .media_runner import inspect_image_artifact, inspect_video_artifact, run_media_benchmark
from .prompts import BENCH_TASKS
from .quality import (
    STANDARD_LLM_CHECKS,
    detect_ngram_loop,
    evaluate_batch_loop_rate,
    evaluate_smoke_checks,
    inspect_wav_stats,
)
from .report import (
    apply_report_to_profile_yaml,
    atomic_commit_file_batch,
    emit_candidate_profile_yaml,
    recover_interrupted_commits,
    sanitize_telemetry_paths,
    stage_and_commit_bench_outputs,
)
from .runner import run_llm_benchmark
from .sampler import (
    WiredMemorySampler,
    capture_idle_base_wired_bytes,
    list_process_tree_pids,
    maybe_cooldown_if_throttled,
    parse_pmset_therm,
    parse_vm_stat,
    process_tree_rss_gb,
    read_pid_rusage_v6,
    read_thermal_state,
    read_vm_stat,
    reset_pid_footprint_interval,
    vm_wired_gb,
)

__all__ = [
    "BENCH_TASKS",
    "STANDARD_LLM_CHECKS",
    "WiredMemorySampler",
    "apply_report_to_profile_yaml",
    "atomic_commit_file_batch",
    "capture_idle_base_wired_bytes",
    "cmd_bench",
    "detect_ngram_loop",
    "emit_candidate_profile_yaml",
    "evaluate_batch_loop_rate",
    "evaluate_smoke_checks",
    "inspect_image_artifact",
    "inspect_video_artifact",
    "inspect_wav_stats",
    "list_process_tree_pids",
    "maybe_cooldown_if_throttled",
    "parse_pmset_therm",
    "parse_vm_stat",
    "process_tree_rss_gb",
    "read_pid_rusage_v6",
    "read_thermal_state",
    "read_vm_stat",
    "recover_interrupted_commits",
    "register_bench_subparser",
    "reset_pid_footprint_interval",
    "run_llm_benchmark",
    "run_media_benchmark",
    "sanitize_telemetry_paths",
    "stage_and_commit_bench_outputs",
    "vm_wired_gb",
]


def _add_shared_output_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="", help="Write sanitized v2.0 JSON benchmark report to this path.")
    p.add_argument("--raw-jsonl", default="", help="Write sanitized per-request telemetry JSONL archive to this path.")
    p.add_argument("--emit-yaml", default="", help="Emit a schema-valid v2.0 candidate Profile YAML to this path.")
    p.add_argument("--update-profile", default="", help="Update an existing Profile YAML in-place with v2.0 metrics.")
    p.add_argument("--engine", default="", help="Optional inference engine name & version label.")
    p.add_argument("--quantization", default="", help="Optional weight/KV quantization descriptor.")
    p.add_argument("--hf-repo", default="", help="Optional Hugging Face repository ID.")
    p.add_argument("--hf-revision", default="", help="Optional Hugging Face commit SHA (7-64 hex chars).")
    p.add_argument("--chip", default="", help="Optional Apple Silicon chip override (defaults to host detection).")
    p.add_argument("--ram", type=int, default=0, help="Optional Unified Memory GB override (defaults to host detection).")
    p.add_argument("--gpu-cores", type=int, default=0, help="Optional GPU core count override.")
    p.add_argument("--target-pid", type=int, default=0, help="Optional target engine PID for XNU rusage_info_v6 footprint tracking.")
    p.add_argument("--max-footprint-gib", type=float, default=0.0, help="Optional upper bound on process-tree Peak_True_Footprint (GiB).")
    p.add_argument(
        "--idle-base-wired-bytes",
        type=int,
        default=-1,
        help="Optional pre-launch host idle Wired Memory in exact bytes for dual-caliber working set calculation.",
    )
    p.add_argument(
        "--spec-version",
        choices=["2.0", "3.0"],
        default="",
        help="Benchmark protocol version (defaults to 3.0; auto-selects 2.0 for legacy probe/1024 or runs<2).",
    )
    p.add_argument("--role-tag", default="", help="Optional profile role tag (e.g. daily-best, dedicated-max).")
    p.add_argument("--contributor", default="@community", help="Contributor GitHub handle for emitted YAML.")
    p.add_argument("--json", action="store_true", help="Print full JSON report to stdout.")


def register_bench_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Attach `m2m bench {llm,image,video}` to the main `m2m` CLI subparsers."""
    bench_p = subparsers.add_parser(
        "bench",
        help="Run standardized v2.0 zero-swap benchmarks across LLM/VLM, Image, and Video modalities.",
    )
    bench_p.set_defaults(func=cmd_bench, _handler=cmd_bench)
    bench_sub = bench_p.add_subparsers(dest="bench_modality", required=True)

    # 1. m2m bench llm
    llm_p = bench_sub.add_parser(
        "llm",
        help="Benchmark a running OpenAI-compatible LLM/VLM server (5 heterogeneous tasks + ±2%% token calibration).",
    )
    llm_p.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible endpoint URL.")
    llm_p.add_argument("--slug", required=True, help="Target Model2Metal model slug (e.g. qwen4-35b-a3b).")
    llm_p.add_argument("--model", default="", help="Explicit API model ID (auto-discovered from /models when omitted).")
    llm_p.add_argument("--mode", choices=["quick", "full"], default="quick", help="quick (Standard) or full (Lab-Audited).")
    llm_p.add_argument(
        "--ctx-list",
        default="",
        help="Comma-separated context token targets (default: 4096 in quick; 1024,4096,16384,32768,65536 in full).",
    )
    llm_p.add_argument("--concurrency", type=int, default=4, help="Concurrent streams for full-mode batch throughput (default: 4).")
    llm_p.add_argument("--max-tokens", type=int, default=384, help="Max completion tokens per task (auto-expands to 2048 for thinking).")
    llm_p.add_argument("--thinking", action="store_true", help="Force 2048+ token budget for reasoning/thinking models.")
    llm_p.add_argument(
        "--probe-max-ctx",
        action="store_true",
        help="Run isolated post-certification Phase B context probe up to native_max_ctx without contaminating Stage A.",
    )
    llm_p.add_argument(
        "--native-max-ctx",
        type=int,
        default=0,
        help="Optional native max context token limit override (auto-loaded from meta.yaml native_max_ctx when omitted).",
    )
    llm_p.add_argument(
        "--server-ctx-limit",
        type=int,
        default=0,
        help="Explicit server startup context window limit (e.g. -c / --max-context) for v3.0 full-window budgeting.",
    )
    llm_p.add_argument(
        "--allow-remote-diagnostic",
        action="store_true",
        help="Permit non-loopback endpoint for non-certified v3.0 diagnostic runs only (forbids YAML certification).",
    )
    llm_p.add_argument("--launch-cmd", default="", help="Optional reproducible server launch command for --emit-yaml.")
    llm_p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds.")
    _add_shared_output_flags(llm_p)
    llm_p.set_defaults(func=cmd_bench, _handler=cmd_bench)

    # 2. m2m bench image (uses dest="media_cmd" to avoid colliding with top-level cli.py dest="cmd")
    img_p = bench_sub.add_parser(
        "image",
        help="Benchmark an Image generation command with cold_e2e_s / warm_gen_s split and pixel fidelity check.",
    )
    img_p.add_argument("--slug", required=True, help="Target Image model slug (e.g. flux2-klein-9b).")
    img_p.add_argument("--cmd", dest="media_cmd", required=True, help="Generator command template (supports {seed}, {output}).")
    img_p.add_argument("--runs", type=int, default=2, help="Number of benchmark runs (default: 2).")
    img_p.add_argument("--seed", type=int, default=42, help="Deterministic base RNG seed (default: 42).")
    img_p.add_argument("--output-image", default="", help="Path to generated output image file.")
    img_p.add_argument("--resident-url", default="", help="Optional warm resident HTTP endpoint for warm_gen_s.")
    img_p.add_argument("--timeout", type=float, default=900.0, help="Per-run subprocess/HTTP timeout in seconds.")
    _add_shared_output_flags(img_p)
    img_p.set_defaults(func=cmd_bench, _handler=cmd_bench)

    # 3. m2m bench video (uses dest="media_cmd" to avoid colliding with top-level cli.py dest="cmd")
    vid_p = bench_sub.add_parser(
        "video",
        help="Benchmark a Video generation command with cold_e2e_s / warm_gen_s split and MP4/MOV track audit.",
    )
    vid_p.add_argument("--slug", required=True, help="Target Video model slug (e.g. wan2.2-t2v-a14b, minimax-h3).")
    vid_p.add_argument("--cmd", dest="media_cmd", required=True, help="Generator command template (supports {seed}, {output}).")
    vid_p.add_argument("--runs", type=int, default=2, help="Number of benchmark runs (default: 2).")
    vid_p.add_argument("--seed", type=int, default=42, help="Deterministic base RNG seed (default: 42).")
    vid_p.add_argument("--output-video", default="", help="Path to generated output video file.")
    vid_p.add_argument("--resident-url", default="", help="Optional warm resident HTTP endpoint for warm_gen_s.")
    vid_p.add_argument("--timeout", type=float, default=2400.0, help="Per-run subprocess/HTTP timeout in seconds.")
    _add_shared_output_flags(vid_p)
    vid_p.set_defaults(func=cmd_bench, _handler=cmd_bench)

    return bench_p


def _print_human_summary(report: dict[str, Any]) -> None:
    cat = report.get("category", "llm")
    metrics = report.get("metrics") or {}
    benv = report.get("bench_env") or {}
    qc = report.get("quality_check") or {}

    print(
        f"=== Model2Metal Bench v{report.get('bench_spec_version', '2.0')} "
        f"[{report.get('evidence_tier', 'standard')}] · {cat.upper()} / {report.get('slug')} ==="
    )
    if cat in ("llm", "vlm"):
        print(
            f"5-Task Decode : avg={metrics.get('tg_avg_tok_s')} tok/s | "
            f"median={metrics.get('tg_median_tok_s')} tok/s | "
            f"peak={metrics.get('tg_peak_tok_s')} tok/s ({metrics.get('tg_peak_task')})"
        )
        print(f"By Task       : {json.dumps(metrics.get('tg_by_task') or {}, ensure_ascii=False)}")
        if metrics.get("pp_4k_tok_s") is not None:
            print(
                f"Context @4K   : PP@4K={metrics.get('pp_4k_tok_s')} tok/s | "
                f"TTFT@4K={metrics.get('ttft_4k_s')}s | TG@4K={metrics.get('tg_4k_tok_s')} tok/s"
            )
        if metrics.get("ttft_warm_reuse_ms") is not None:
            print(f"Turn-2 Reuse  : TTFT={metrics.get('ttft_warm_reuse_ms')} ms")
        if metrics.get("tg_batch4_tok_s") is not None:
            print(f"Concurrency   : C=4 total={metrics.get('tg_batch4_tok_s')} tok/s")
    else:
        print(
            f"Timing ({report.get('timing_mode')}) : gen_s={metrics.get('gen_s')}s | "
            f"cold_e2e_s={metrics.get('cold_e2e_s')}s | warm_gen_s={metrics.get('warm_gen_s')}s"
        )

    print(
        f"Hardware Gate : Peak Wired={metrics.get('peak_wired_gb')} GB | "
        f"Swapouts={benv.get('swapouts_delta')} | "
        f"Cold Violations={benv.get('cold_cache_violations', 0)} | "
        f"Thermal={benv.get('thermal_state')}"
    )
    print(f"Quality Gate  : {'PASS' if qc.get('passed') else 'FAIL'} — {qc.get('summary')}")
    print(f"Evidence SHA  : {report.get('evidence_sha256')}")


def cmd_bench(args: argparse.Namespace) -> int:
    """CLI entrypoint for `m2m bench {llm,image,video}`."""
    modality = str(getattr(args, "bench_modality", "") or "").strip().lower()
    try:
        if modality == "llm":
            raw_idle_b = getattr(args, "idle_base_wired_bytes", -1)
            eff_idle_b = int(raw_idle_b) if (raw_idle_b is not None and int(raw_idle_b) >= 0) else None
            report = run_llm_benchmark(
                url=getattr(args, "url", "http://127.0.0.1:8000/v1"),
                slug=args.slug,
                model=getattr(args, "model", ""),
                mode=getattr(args, "mode", "quick"),
                ctx_list=getattr(args, "ctx_list", "") or None,
                concurrency=int(getattr(args, "concurrency", 4)),
                max_tokens=int(getattr(args, "max_tokens", 384)),
                thinking=bool(getattr(args, "thinking", False)),
                out_path=getattr(args, "out", "") or None,
                raw_jsonl_path=getattr(args, "raw_jsonl", "") or None,
                emit_yaml_path=getattr(args, "emit_yaml", "") or None,
                update_profile_path=getattr(args, "update_profile", "") or None,
                engine=getattr(args, "engine", ""),
                quantization=getattr(args, "quantization", ""),
                hf_repo=getattr(args, "hf_repo", ""),
                hf_revision=getattr(args, "hf_revision", ""),
                chip=getattr(args, "chip", ""),
                ram_gb=int(getattr(args, "ram", 0)),
                gpu_cores=int(getattr(args, "gpu_cores", 0)) or None,
                target_pid=int(getattr(args, "target_pid", 0)) or None,
                probe_max_ctx=bool(getattr(args, "probe_max_ctx", False)),
                native_max_ctx=int(getattr(args, "native_max_ctx", 0)) or None,
                max_footprint_gib=float(getattr(args, "max_footprint_gib", 0.0)) or None,
                launch_cmd=getattr(args, "launch_cmd", ""),
                contributor=getattr(args, "contributor", "@community"),
                timeout=float(getattr(args, "timeout", 300.0)),
                spec_version=getattr(args, "spec_version", "") or None,
                server_ctx_limit=int(getattr(args, "server_ctx_limit", 0)) or None,
                idle_base_wired_bytes=eff_idle_b,
                allow_remote_diagnostic=bool(getattr(args, "allow_remote_diagnostic", False)),
                role_tag=getattr(args, "role_tag", ""),
            )
        elif modality in ("image", "video"):
            media_cmd = getattr(args, "media_cmd", "")
            out_media = (
                getattr(args, "output_image", "")
                if modality == "image"
                else getattr(args, "output_video", "")
            )
            raw_idle_b = getattr(args, "idle_base_wired_bytes", -1)
            eff_idle_b = int(raw_idle_b) if (raw_idle_b is not None and int(raw_idle_b) >= 0) else None
            report = run_media_benchmark(
                category=modality,
                slug=args.slug,
                cmd=media_cmd,
                runs=int(getattr(args, "runs", 2)),
                seed=int(getattr(args, "seed", 42)),
                output_path=out_media or None,
                resident_url=getattr(args, "resident_url", ""),
                out_path=getattr(args, "out", "") or None,
                raw_jsonl_path=getattr(args, "raw_jsonl", "") or None,
                emit_yaml_path=getattr(args, "emit_yaml", "") or None,
                update_profile_path=getattr(args, "update_profile", "") or None,
                engine=getattr(args, "engine", ""),
                quantization=getattr(args, "quantization", ""),
                hf_repo=getattr(args, "hf_repo", ""),
                hf_revision=getattr(args, "hf_revision", ""),
                chip=getattr(args, "chip", ""),
                ram_gb=int(getattr(args, "ram", 0)),
                gpu_cores=int(getattr(args, "gpu_cores", 0)) or None,
                target_pid=int(getattr(args, "target_pid", 0)) or None,
                max_footprint_gib=float(getattr(args, "max_footprint_gib", 0.0)) or None,
                contributor=getattr(args, "contributor", "@community"),
                timeout=float(getattr(args, "timeout", 900.0)),
                spec_version=getattr(args, "spec_version", "") or None,
                idle_base_wired_bytes=eff_idle_b,
                role_tag=getattr(args, "role_tag", ""),
            )
        else:
            print(f"Unknown bench modality '{modality}'. Expected llm, image, or video.", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"[m2m bench] Error: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human_summary(report)

    benv = report.get("bench_env") or {}
    qc = report.get("quality_check") or {}
    if benv.get("telemetry_valid") is False:
        print(
            f"[m2m bench] Telemetry validity gate failed: errors={benv.get('telemetry_errors')}",
            file=sys.stderr,
        )
        return 1
    sw_delta = benv.get("swapouts_delta")
    if sw_delta is None or isinstance(sw_delta, bool) or not isinstance(sw_delta, (int, float)) or int(sw_delta) != 0:
        print(f"[m2m bench] Zero-swap gate failed: swapouts_delta={sw_delta!r}", file=sys.stderr)
        return 1
    tstate = str(benv.get("thermal_state") or "unknown").strip().lower()
    if tstate not in ("nominal", "fair", "serious"):
        print(f"[m2m bench] Thermal telemetry gate failed: thermal_state={tstate!r}", file=sys.stderr)
        return 1
    cc_val = benv.get("cold_cache_violations")
    if cc_val is not None and (isinstance(cc_val, bool) or int(cc_val) > 0):
        print(
            f"[m2m bench] Cold-cache gate failed: cold_cache_violations={cc_val!r}",
            file=sys.stderr,
        )
        return 1
    if not qc.get("passed", True):
        print(f"[m2m bench] Quality gate failed: {qc.get('summary')}", file=sys.stderr)
        return 1
    return 0
