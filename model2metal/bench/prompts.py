"""Standard 5-bucket heterogeneous LLM prompts, UUID cache-busting nonces, and 64K+ deterministic corpus."""
from __future__ import annotations

import functools
import random
import uuid
from typing import Any

BENCH_TASKS: tuple[str, ...] = (
    "code_py",
    "code_rust",
    "math_reason",
    "structured_json",
    "prose_en",
)

TASK_SPECS: dict[str, dict[str, str]] = {
    "code_py": {
        "category": "code",
        "description": "Python algorithm & data structure with strict complexity analysis",
        "prompt": (
            "Implement a self-contained, thread-safe Python 3.11 module providing a generic "
            "`TTLLRUCache[K, V]` backed by an explicit doubly-linked list and dictionary (do not use "
            "`functools.lru_cache` or `OrderedDict`). Include:\n"
            "1. `get(key: K) -> V | None`, `put(key: K, value: V, ttl_s: float | None = None) -> None`, "
            "`evict_expired() -> int`, and `stats() -> dict[str, int]`.\n"
            "2. Injectable monotonic clock callable for deterministic testing.\n"
            "3. Complete type annotations, O(1) amortized time complexity proof for `get` and `put`, "
            "and 4 concise assertion tests covering eviction order and TTL expiry."
        ),
    },
    "code_rust": {
        "category": "code",
        "description": "Strong-typed concurrent Rust data structure refactoring",
        "prompt": (
            "Write idiomatic, safe Rust (edition 2021, zero `unsafe` blocks) implementing a bounded "
            "multi-producer multi-consumer work-stealing ticket queue `BoundedWorkQueue<T>` using "
            "`std::sync::{Arc, Mutex, Condvar}` and `std::collections::VecDeque`.\n"
            "Requirements:\n"
            "1. Support `push_timeout(&self, item: T, timeout: Duration) -> Result<(), QueueError<T>>`, "
            "`pop_timeout(&self, timeout: Duration) -> Result<T, QueueError<()>>`, and graceful `close(&self)`.\n"
            "2. Avoid lost wakeups and spurious wakeup bugs under contention.\n"
            "3. Provide complete error types, `Clone` handle ergonomics, and a multi-threaded unit test."
        ),
    },
    "math_reason": {
        "category": "math",
        "description": "Multi-step mathematical derivation and exact numerical evaluation",
        "prompt": (
            "Solve the following two-part quantitative problem step by step, showing every algebraic "
            "transformation clearly:\n"
            "Part A: A memory controller services 8 independent banks. Each cycle, an incoming request "
            "targets one bank chosen uniformly at random. Derive the exact expected number of requests E[T] "
            "and variance Var(T) required until all 8 banks have been accessed at least once, expressed both "
            "as exact fractions and rounded to 4 decimal places.\n"
            "Part B: Suppose a 32-layer Transformer with hidden dimension d=4096, GQA with 32 query heads "
            "and 8 KV heads (head_dim=128) caches KV states in 4.5-bit group-quantized blocks (effective "
            "0.5625 bytes/element including scales). Compute the exact KV cache footprint in MiB (1024^2 bytes) "
            "at sequence lengths S=16384 and S=65536, and find the maximum sequence length S_max that fits "
            "within a 6.0 GiB KV budget."
        ),
    },
    "structured_json": {
        "category": "json",
        "description": "Strict nested JSON schema synthesis and normalization",
        "prompt": (
            "Output ONLY a single valid, deeply structured JSON object (no markdown fences or commentary "
            "before/after if possible, or strict valid JSON inside a single json block) conforming to an "
            "enterprise unified-memory inference cluster telemetry manifest with the following required fields:\n"
            "- `schema_version`: string `\"2.0\"`\n"
            "- `cluster_id`: string\n"
            "- `nodes`: array of 4 distinct Apple Silicon node objects, each containing `node_id`, `chip_tier`, "
            "`unified_ram_gb`, `wired_limit_mb`, `dram_bw_gbs`, `thermal_zone` (`nominal`|`fair`), and an "
            "`active_workloads` array of 2 objects (`slug`, `precision_tier`, `ctx_limit`, `ttft_p95_ms`, "
            "`decode_tok_s`, `swapouts_delta`)\n"
            "- `slo_policies`: object mapping `interactive`, `batch_throughput`, and `long_context` to "
            "`max_ttft_ms`, `min_decode_tok_s`, `zero_swap_enforced`, and `fallback_route`\n"
            "- `capacity_summary`: aggregated totals and bottleneck diagnosis."
        ),
    },
    "prose_en": {
        "category": "prose",
        "description": "Low-repetition systems architecture technical essay (speculative acceptance floor probe)",
        "prompt": (
            "Write a rigorous, low-repetition systems architecture analysis examining why unified memory "
            "SoCs behave fundamentally differently from discrete PCIe GPU systems during autoregressive "
            "Transformer inference. Contrast TLB shootdowns, page-table walk latency, SLC cache residency, "
            "Metal command-buffer encoding overhead, and NVMe demand-paging penalties when decoding dense "
            "versus sparse Mixture-of-Experts models. Avoid bullet lists and repetitive transitional phrases; "
            "develop a cohesive four-paragraph technical narrative with concrete microarchitectural mechanisms."
        ),
    },
}


def make_nonce() -> str:
    """Generate a fresh 32-hex-character UUID4 nonce to bust prefix KV caches at token 0."""
    return uuid.uuid4().hex


def prepend_nonce(prompt: str, nonce: str | None = None) -> tuple[str, str]:
    """Prepend a fixed-width cache-busting UUID4 header to `prompt`, returning `(wrapped_prompt, nonce)`."""
    used = (nonce or make_nonce()).strip()
    return f"[M2M-REQ-NONCE:{used}]\n{prompt}", used


def build_task_prompt(task_id: str, *, nonce: str | None = None) -> tuple[str, str]:
    """Return `(cache_busted_prompt, nonce)` for one of the 5 canonical `BENCH_TASKS`."""
    if task_id not in TASK_SPECS:
        raise ValueError(f"Unknown benchmark task '{task_id}'. Expected one of {list(BENCH_TASKS)}.")
    return prepend_nonce(TASK_SPECS[task_id]["prompt"], nonce=nonce)


_DOMAINS: tuple[str, ...] = (
    "unified-memory page table walker",
    "speculative tree attention verifier",
    "dequantized SIMD group-matrix kernel",
    "asynchronous Metal command queue scheduler",
    "log-structured B-tree compaction pipeline",
    "lock-free ring buffer allocator",
    "quorum-replicated Raft state machine",
    "adaptive congestion window estimator",
    "System Level Cache eviction controller",
    "block-sparse MoE router dispatcher",
    "FP16 accumulator numerical stabilizer",
    "zero-copy mmap weight streamer",
)

_COMPONENTS: tuple[str, ...] = (
    "dispatch_barrier",
    "tile_accumulator",
    "tlb_coalescer",
    "radix_evictor",
    "trellis_codebook",
    "simdgroup_mma",
    "page_wire_guard",
    "ring_cursor",
    "entropy_calibrator",
    "stride_prefetcher",
    "fence_sequencer",
    "hazard_tracker",
)

_VERBS: tuple[str, ...] = (
    "amortizes",
    "bounds",
    "serializes",
    "coalesces",
    "decouples",
    "reconciles",
    "pipelines",
    "partitions",
    "attenuates",
    "stabilizes",
    "interleaves",
    "validates",
)

_FAILURE_MODES: tuple[str, ...] = (
    "catastrophic SSD pageout thrashing under bursty KV growth",
    "subnormal exponent underflow across unscaled residual branches",
    "false-sharing cache line ping-pong between producer threads",
    "command encoder stall gaps exceeding microsecond launch budgets",
    "fragmented virtual address spans inside persistent KV arenas",
    "head-of-line blocking behind unchunked prefill batches",
    "register pressure spilling vector accumulators to threadgroup SRAM",
    "non-monotonic latency spikes during background compressor sweeps",
)


_OPENERS: tuple[str, ...] = (
    "Architectural telemetry",
    "Cycle-accurate simulation",
    "Microbenchmark profiling",
    "Post-silicon trace analysis",
    "Formal invariant verification",
    "Kernel counter attribution",
    "Hardware performance monitors",
    "Instruction pipeline audit",
    "Memory controller diagnostics",
    "Compiler pass instrumentation",
    "Concurrency stress replay",
    "Cache-line residency sampling",
)

_METRICS_NOUNS: tuple[str, ...] = (
    "sustained read bandwidth",
    "bi-directional fabric throughput",
    "command retirement cadence",
    "page-walk completion rate",
    "coalesced burst efficiency",
    "threadgroup drain velocity",
    "atomic commit bandwidth",
    "descriptor fetch throughput",
    "crossbar arbitration yield",
    "vector lane utilization",
    "prefetch hit ratio",
    "ring-slot turnover rate",
)

_LATENCY_NOUNS: tuple[str, ...] = (
    "tail fence delay",
    "p99 barrier jitter",
    "doorbell wakeup lag",
    "TLB refill penalty",
    "mutex handoff cost",
    "writeback flush duration",
    "epoch sync latency",
    "quorum ack turnaround",
    "pipeline bubble span",
    "checkpoint seal time",
    "allocator split overhead",
    "dispatch queue sojourn",
)

_OUTCOME_CLAUSES: tuple[str, ...] = (
    "eliminating SSD pageout stalls",
    "suppressing subnormal exponent drift",
    "preventing false-sharing cache bounces",
    "bounding command-encoder launch gaps",
    "avoiding virtual-arena fragmentation",
    "mitigating head-of-line prefill blocking",
    "curbing vector register spill pressure",
    "damping background compressor spikes",
    "preserving strict linearizability",
    "guaranteeing wait-free progress",
    "maintaining deterministic rounding",
    "isolating noisy-neighbor bandwidth",
)


_CORPUS_CACHE: str = ""


def get_calibration_corpus(min_chars: int = 560_000) -> str:
    """Build a deterministic, genuinely non-repetitive systems corpus covering 64K–1M+ tokens.

    Combines 12 distinct sentence templates with orthogonal technical lexicons and unique deterministic PRNG
    parameters per clause so neither tokenizer BPE merges nor N-gram speculative drafters encounter periodic
    template repetition. Uses a monotonic grow-only cache so binary-search probes above 64K never rebuild.
    """
    global _CORPUS_CACHE
    target_chars = max(560_000, int(min_chars))
    if len(_CORPUS_CACHE) >= target_chars:
        return _CORPUS_CACHE

    # Quantize upward to 512 KiB increments to prevent repeated rebuilds during binary-search calibration.
    alloc_chars = max(560_000, ((target_chars + 524_287) // 524_288) * 524_288)
    rng = random.Random(20261216)
    blocks: list[str] = []
    total_chars = 0
    sec_idx = 1

    while total_chars < alloc_chars:
        dom_a = _DOMAINS[(sec_idx * 7 + rng.randint(0, 11)) % len(_DOMAINS)]
        dom_b = _DOMAINS[(sec_idx * 13 + rng.randint(1, 11)) % len(_DOMAINS)]
        comp_a = f"{_COMPONENTS[(sec_idx * 5 + rng.randint(0, 11)) % len(_COMPONENTS)]}_{sec_idx}"
        comp_b = f"{_COMPONENTS[(sec_idx * 11 + rng.randint(1, 11)) % len(_COMPONENTS)]}_{sec_idx * 3 % 997}"
        verb_a = _VERBS[(sec_idx * 3 + rng.randint(0, 11)) % len(_VERBS)]
        verb_b = _VERBS[(sec_idx * 9 + rng.randint(1, 11)) % len(_VERBS)]
        fail_m = _FAILURE_MODES[(sec_idx + rng.randint(0, 7)) % len(_FAILURE_MODES)]
        opener = _OPENERS[(sec_idx * 5 + rng.randint(0, 11)) % len(_OPENERS)]
        m_noun = _METRICS_NOUNS[(sec_idx * 7 + rng.randint(0, 11)) % len(_METRICS_NOUNS)]
        l_noun = _LATENCY_NOUNS[(sec_idx * 11 + rng.randint(0, 11)) % len(_LATENCY_NOUNS)]
        outcome = _OUTCOME_CLAUSES[(sec_idx * 3 + rng.randint(0, 11)) % len(_OUTCOME_CLAUSES)]

        bw_gbs = round(rng.uniform(104.3, 842.9), 2)
        lat_us = round(rng.uniform(2.15, 412.85), 2)
        sram_kb = 16 + ((sec_idx * 19 + rng.randint(1, 239)) % 240)
        tile_m = rng.choice((16, 24, 32, 48, 64, 96, 128))
        tile_n = rng.choice((32, 48, 64, 96, 128, 192, 256))
        occ_pct = round(rng.uniform(51.3, 97.9), 1)
        rev_tag = f"r{sec_idx:04d}-{rng.getrandbits(24):06x}"
        inv_id = f"INV-{sec_idx * 17 + 3:05d}"
        slot_id = (sec_idx * 23 + rng.randint(0, 63)) % 256

        variant = sec_idx % 6
        if variant == 0:
            body = (
                f"Under build {rev_tag}, the {dom_a} {verb_a} `{comp_a}` across {tile_m}x{tile_n} blocks "
                f"using {sram_kb} KiB local store. {opener} confirms {bw_gbs} GB/s {m_noun} ({occ_pct}% active) "
                f"and {lat_us} us {l_noun}. Pairing `{comp_b}` with the {dom_b} {verb_b} state transitions, "
                f"{outcome} under rule {inv_id} (slot {slot_id})."
            )
        elif variant == 1:
            body = (
                f"{opener} for commit {rev_tag} measured {lat_us} us {l_noun} when `{comp_a}` {verb_a} "
                f"the {dom_a}. Allocating {sram_kb} KiB scratchpad over a {tile_m}-by-{tile_n} grid yields "
                f"{bw_gbs} GB/s {m_noun} at {occ_pct}% residency, while `{comp_b}` {verb_b} the {dom_b} "
                f"against {fail_m} [{inv_id}, channel {slot_id}]."
            )
        elif variant == 2:
            body = (
                f"To guard against {fail_m}, `{comp_a}` ({rev_tag}) {verb_a} requests entering the {dom_a} "
                f"before `{comp_b}` touches {sram_kb} KiB of tile-{tile_m}x{tile_n} buffers. {opener} reports "
                f"{occ_pct}% occupancy, {bw_gbs} GB/s {m_noun}, and {lat_us} us {l_noun}, thereby {outcome} "
                f"per {inv_id}@{slot_id}."
            )
        elif variant == 3:
            body = (
                f"Snapshot {rev_tag} couples `{comp_a}` with `{comp_b}`: the {dom_a} {verb_a} {tile_m}*{tile_n} "
                f"workgroups ({sram_kb} KiB quota) as the {dom_b} {verb_b} queue {slot_id}. {opener} logged "
                f"{bw_gbs} GB/s {m_noun} alongside {lat_us} us {l_noun} ({occ_pct}% fill), {outcome} ({inv_id})."
            )
        elif variant == 4:
            body = (
                f"Within module `{comp_a}` [{rev_tag}], {sram_kb} KiB partitions back a {tile_m}x{tile_n} "
                f"schedule where the {dom_a} {verb_a} upstream descriptors. {opener} observed {occ_pct}% load, "
                f"{lat_us} us {l_noun}, and {bw_gbs} GB/s {m_noun}; `{comp_b}` simultaneously {verb_b} "
                f"the {dom_b}, {outcome} ({inv_id}, bank {slot_id})."
            )
        else:
            body = (
                f"Assertion {inv_id} (shard {slot_id}, tag {rev_tag}) verifies that `{comp_a}` {verb_a} "
                f"the {dom_a} without {fail_m}. Across {tile_m}x{tile_n} tiles ({sram_kb} KiB cache), "
                f"{opener.lower()} recorded {bw_gbs} GB/s {m_noun} and {lat_us} us {l_noun} at {occ_pct}% "
                f"utilization while `{comp_b}` {verb_b} the {dom_b}."
            )

        para = f"## Entry {sec_idx} · {rev_tag}\n{body}\n\n"
        blocks.append(para)
        total_chars += len(para)
        sec_idx += 1

    _CORPUS_CACHE = "".join(blocks)
    return _CORPUS_CACHE


_CONTEXT_SYNTHESIS_SUFFIX = (
    "\n\n---\n"
    "Based strictly on the technical architecture log above, provide a detailed engineering synthesis "
    "identifying the earliest and latest revision tags mentioned, comparing their memory bandwidth and "
    "threadgroup SRAM trade-offs, and explaining four concrete design invariants that prevent queue or "
    "memory stalls."
)


def build_context_prompt_for_chars(
    body_chars: int,
    *,
    nonce: str | None = None,
    suffix: str | None = None,
) -> tuple[str, str]:
    """Slice `body_chars` of the deterministic non-repetitive corpus with a fresh leading UUID4 nonce."""
    used_nonce = (nonce or make_nonce()).strip()
    clamped = max(32, int(body_chars))
    corpus = get_calibration_corpus(min_chars=max(560_000, clamped + 4096))
    question = _CONTEXT_SYNTHESIS_SUFFIX if suffix is None else suffix
    prompt = f"[M2M-CTX-NONCE:{used_nonce}]\n{corpus[:clamped]}{question}"
    return prompt, used_nonce


def build_turn2_followup_messages(turn1_prompt: str, turn1_reply: str) -> list[dict[str, str]]:
    """Construct an immediate Turn-2 multi-turn message list preserving the exact Turn-1 16K prefix."""
    return [
        {"role": "user", "content": turn1_prompt},
        {"role": "assistant", "content": turn1_reply or "Synthesis acknowledged."},
        {
            "role": "user",
            "content": (
                "Follow-up Turn 2: Extract three concise quantitative takeaways from our preceding "
                "architecture discussion and rank the dominant latency bottlenecks."
            ),
        },
    ]
