# Model2Metal Open Certification Protocol (`M2M-OCP` v2 / v3)

> **Specification Status**: Authoritative `v2.0` / `v3.0` Protocol & CLI Reference  
> **Scope**: `m2m bench` (`llm` · `image` · `video`), `m2m certify` (`--profile` · `--machine`), Profile YAML `v2.0` / `v3.0`, Two-Layer `quant_quality`, and `machines/<chip>-<ram>g.yaml` Grand-Slam Ledgers.  
> **Related Guides**: [Contributor Workflow (`CONTRIBUTING.md`)](../CONTRIBUTING.md) · [3-Minute Quickstart (`QUICKSTART.md`)](QUICKSTART.md) · [System Baseline Law 01](laws/01-system-baseline.md)

---

## 1. Core Governance Philosophy: Black-Box Exploration, White-Box Verification

Apple Silicon unified memory rewards deep, unconventional hardware co-design—far beyond stock CLI defaults. **M2M-OCP** decouples **how an optimization is discovered** from **how it is admitted into the public registry**:

1. **100% Black-Box Free Extreme Exploration (Unrestricted Tuning Process)**  
   - **Any Inference Engine**: `Splash`, `oMLX`, `mlx-lm` / `mlx-vlm`, `vllm-mlx`, `llama.cpp` / `ik_llama.cpp`, `uzu` / `MetalRT`, `Draw Things CLI`, `mflux`, `mlx-video`, `stable-diffusion.cpp`, `PyTorch MPS`, or newly developed Metal runtimes.
   - **Any Quantization & Staged Offload**: lossless `BF16`/`FP16` down to `<2-bit` (`sub2bit`), GGUF `UD-Q*`/`IQ*`, MLX affine/trellis `oQ*`, DiT `i8x`/`q8`/`q6`/`q4`, two-stage Text Encoder serial eviction, static PLE/Engram NVMe streaming (`os.preadv`), or MoE active-expert residency tuning.
   - **Any 4-Layer Extreme Squeeze**: system/hidden flags, quantized speculative draft heads (`DFlash2`, `MTP`, `NextN`), Python runtime hooks (`python-hook`), offline/online weight surgery (`weight-surgery`, e.g., Apple7/Apple8 `BF16 -> FP16` execution path or rank-8 AdaLN folding), and custom C++/Metal kernels (`git-diff` / `metal-kernel`).
2. **White-Box Two-Layer Automated Verification (Strict Exit Gate)**  
   Every candidate—whether produced by Pomavia Lab hardware sweeps or submitted by an external contributor—must pass the exact same zero-heavy-dependency stdlib ruler ([`m2m bench`](#2-physical-measurement-protocol-m2m-bench)) and two-layer automated certification ([`m2m certify`](#3-layer-1-single-profile-five-hard-gates-m2m-certify---profile)):
   - **Layer 1 (`m2m certify --profile <yaml>`)**: Single-Profile **Five Hard Gates** enforcing physical reality, intelligence/media fidelity, SKU-calibrated Roofline squeeze, `daily-best` anti-gaming sanity, and 4D same-track fair evolution.
   - **Layer 2 (`m2m certify --machine <chip>-<ram>g`)**: Machine-Level **100% Tri-State Grand-Slam Certification** (`admitted` + `measured_rejected` + `physically_infeasible` = 100% of catalog models) paired with **3 Dynamic Hot-Update Workflows** so certified machines never freeze or require full-machine re-testing on upstream upgrades.

---

## 2. Physical Measurement Protocol (`m2m bench`)

`m2m bench` is implemented purely with Python 3.11+ standard library modules plus `pyyaml>=6.0` (zero heavy third-party benchmark dependencies) so every developer and lab node measures with the exact same physical clock and telemetry logic.

### 2.1 CLI Reference (`m2m bench llm | image | video`)

```bash
# 1. Standard Community Mode (~5-8 min -> emits evidence_tier: standard, bench_spec_version: "2.0")
m2m bench llm \
  --url http://127.0.0.1:8000/v1 \
  --slug qwen4-35b-a3b \
  --mode quick \
  --out bench_report.json \
  --emit-yaml candidate.yaml

# 2. Lab-Audited Full Mode (~15-20 min -> 1K-64K calibrated curve + Turn-2 warm TTFT + C=4 + dual sampling)
m2m bench llm \
  --url http://127.0.0.1:8000/v1 \
  --slug qwen4-35b-a3b \
  --mode full \
  --ctx-list 1024,4096,16384,32768,65536 \
  --concurrency 4 \
  --raw-jsonl qwen4.sanitized.jsonl \
  --emit-yaml candidate.yaml

# 3. Image Cold/Warm Dual-State Mode (separates cold_e2e_s vs warm_gen_s + vm_stat zero-swap audit)
m2m bench image \
  --slug flux2-klein-9b \
  --cmd "draw-things-cli generate --model flux_2_klein_9b_i8x.ckpt --steps 4 --seed 42 --output out.png" \
  --runs 2 \
  --seed 42 \
  --output-image out.png \
  --emit-yaml candidate_img.yaml

# 4. Video Cold/Warm Dual-State Mode (validates container/frames/audio + vm_stat + pmset thermal state)
m2m bench video \
  --slug wan2.2-t2v-a14b \
  --cmd "python3 models/video/wan2.2-t2v-a14b/run.py --seed 42 --out out.mp4" \
  --runs 2 \
  --seed 42 \
  --output-video out.mp4 \
  --emit-yaml candidate_vid.yaml

# 5. In-Place Hot Update on an Existing Profile YAML (Scenario A: engine/patch upgrade)
m2m bench llm \
  --url http://127.0.0.1:8000/v1 \
  --slug qwen4-35b-a3b \
  --mode full \
  --update-profile models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-mtp5-sudo.yaml
```

| Subcommand | Supported Flags |
| :--- | :--- |
| `m2m bench llm` | `--url <url>`, `--slug <slug>`, `--model <api_model>`, `--mode {quick,full}`, `--ctx-list <csv>`, `--concurrency <int>`, `--max-tokens <int>`, `--thinking`, `--out <report.json>`, `--raw-jsonl <sanitized.jsonl>`, `--emit-yaml <candidate.yaml>`, `--update-profile <existing.yaml>`, `--engine <id>`, `--quantization <label>`, `--hf-repo <repo>`, `--hf-revision <sha>` |
| `m2m bench image` | `--slug <slug>`, `--cmd "<command>"`, `--runs <int>`, `--seed <int>`, `--output-image <path>`, `--resident-url <url>`, `--out <report.json>`, `--raw-jsonl <sanitized.jsonl>`, `--emit-yaml <candidate.yaml>`, `--update-profile <existing.yaml>` |
| `m2m bench video` | `--slug <slug>`, `--cmd "<command>"`, `--runs <int>`, `--seed <int>`, `--output-video <path>`, `--resident-url <url>`, `--out <report.json>`, `--raw-jsonl <sanitized.jsonl>`, `--emit-yaml <candidate.yaml>`, `--update-profile <existing.yaml>` |

---

### 2.2 Four Physical Calibration & Anti-Drift Rules

#### Rule 1: Five Heterogeneous Task Buckets, Cache-Busting Nonce & `--mode quick` vs `--mode full`

Speculative decoding acceptance rates vary by `1.5x–2.0x` between structured code and low-redundancy prose. `m2m bench llm` eliminates single-prompt cherry-picking by evaluating **5 mandatory task buckets** (`REQUIRED_V2_LLM_TASKS`):

| Task Key | Workload Category | Physical Purpose |
| :--- | :--- | :--- |
| `code_py` | Python algorithm & data structures | High-acceptance coding throughput & cross-generation `v1 -> v2` bucket anchor |
| `code_rust` | Strongly typed Rust concurrency/ownership | Dense syntax & borrow-checker token distribution |
| `math_reason` | Multi-step quantitative & symbolic reasoning | Arithmetic/logical chain stability under low-bit quantization |
| `structured_json` | Strict JSON schema extraction | Constrained structural formatting & key-value accuracy |
| `prose_en` | Low-redundancy technical English prose | True lower-bound speculative draft acceptance rate probe |

- **UUID Cache-Busting Nonce**: Every benchmark prompt prepends a fresh random UUIDv4 nonce so cross-request KV prefix caches cannot inflate prefill or TTFT numbers.
- **Completion Token Budget**: Defaults to `--max-tokens 384`, automatically expanding to `2048` when reasoning/thinking output is detected or `--thinking` is set so thinking models never truncate mid-chain-of-thought.
- **`--mode quick` (`evidence_tier: standard`, ~5–8 min)**: Runs greedy `temp=0.0` across all 5 task buckets (`tg_avg_tok_s`, `tg_median_tok_s`, `tg_peak_tok_s`, `tg_peak_task`, `tg_by_task`), binary-calibrated `PP@4K` + `TTFT@4K`, `0.25s` `vm_stat` zero-swap check, `pmset -g therm` thermal check, and `3/3` deterministic smoke + n-gram loop detection.
- **`--mode full` (`evidence_tier: lab-audited`, ~15–20 min)**: Includes everything in `quick`, plus:
  1. **Dual-Sampling Verification**: Compares `temp=0.0` greedy decoding against official sampling (`temp=0.7, top_p=0.95`) and records sampling temperature delta telemetry.
  2. **Calibrated `1K–64K` Context Curve**: Measures `pp_{1k,4k,16k,32k,64k}_tok_s`, `tg_{1k,4k,16k,32k,64k}_tok_s`, `ttft_1k_s`, and `ttft_4k_s` up to the profile's zero-swap ceiling.
  3. **`16K` Turn-2 Warm Prefix Reuse**: Immediately dispatches a same-prefix Turn-2 follow-up after the `16K` cold request to measure multi-turn cache hit latency `ttft_warm_reuse_ms`.
  4. **`C=4` Concurrency**: Measures aggregate parallel decode throughput `tg_batch4_tok_s` under 4 simultaneous requests (`--concurrency 4`).

#### Rule 2: Speculative Streaming First-Chunk Formula & Thinking-Model `TTFT`

- **Exact Token Accounting (Never Count SSE Chunks)**: Requests always send `stream=True` and `stream_options={"include_usage": True}`. If an engine omits streaming `usage`, `m2m bench` queries `/tokenize` (or `/v1/tokenize`) to count exact tokens—**raw SSE chunk counts are strictly forbidden** as a proxy for `completion_tokens`.
- **Speculative First-Chunk Decode Formula**: Multi-token speculative engines (`DFlash2`, `MTP`, `NextN`) can emit `1..8` tokens inside the first non-empty SSE delta (`first_emit_tokens`). Counting those tokens inside steady decode inflates short-stream throughput. Steady-state decode speed is strictly computed as:

  ```text
  tg_tok_s = (completion_tokens - first_emit_tokens) / (t_last - t_first_non_empty)
  ```

- **Thinking-Model `TTFT` Alignment**: `TTFT` is defined as wall-clock elapsed time from request dispatch to the **first non-empty text delta across either `reasoning_content` (or `reasoning`) or `content`**. `reasoning_tokens` and `content_tokens` are recorded separately alongside optional `draft_accept_tokens`.

#### Rule 3: Adaptive Binary-Search Prompt Token Calibration (`±2.0%`) & Cold-Cache Audit

Fixed-character long-context prompts produce `>50%` prompt-token skew across heterogeneous tokenizers (e.g., `Gemma-4` vs `Qwen4` vs `Inkling`).

- **Binary-Search Slice Calibration**: Using a deterministic, non-repetitive technical corpus spanning `64K+` tokens, `m2m bench` probes actual `usage.prompt_tokens` (or `/tokenize`) and binary-adjusts character boundaries—injecting a fresh UUID nonce on every probe—until `abs(prompt_tokens - target) / target <= 0.02` (`bench_env.prompt_token_tolerance_pct <= 2.0`) at each target context (`1024`, `4096`, `16384`, `32768`, `65536`).
- **Hard Cold-Cache Assertion**: Every cold-cache request asserts `cached_tokens < 64`. Any request with `cached_tokens >= 64` increments `bench_env.cold_cache_violations`, which **must equal `0`** for v2.0 admission.

#### Rule 4: `0.25s` `vm_stat` Zero-Swap Sampling, Zero-`sudo` `pmset -g therm` & Media Cold/Warm Split

- **`0.25s` `vm_stat` Zero-Swap Gate**: A background stdlib sampler polls `vm_stat` and the engine process-tree RSS every `0.25s`, recording `peak_wired_gb` and enforcing `bench_env.swapouts_delta == 0`.
- **Zero-`sudo` Thermal Throttling Monitor**: Polls `pmset -g therm` without `sudo` to capture `CPU_Speed_Limit` and thermal state (`nominal | fair | serious`). When passive-cooled hardware (e.g., MacBook Air) experiences thermal throttling, `m2m bench` logs the exact `thermal_state` and inserts inter-stage cooldown pauses.
- **Image & Video Cold/Warm Split (`timing_mode`)**:
  - `cold_e2e_s`: Fresh subprocess wall-clock time including process startup, weight loading / 2-stage encoder eviction, and first media artifact emission.
  - `warm_gen_s`: Steady second-run generation latency on a resident server (`--resident-url` or multi-run resident engine). For single-shot CLI or 2-stage component-eviction runners that cannot keep all stages resident simultaneously, `timing_mode` is set to `cold_e2e` with `gen_s == cold_e2e_s == warm_gen_s`; resident servers declare `timing_mode: resident_warm` with `gen_s == warm_gen_s`.
  - **Same-Caliber Speedup Enforcement**: `baselines.stock.timing_mode` and `baselines.controlled.timing_mode` **must match** the profile's `timing_mode`—dividing a cold single-stage baseline by a resident warm run without matching `timing_mode` fails schema validation.

---

### 2.3 Protocol Generations (`bench_spec_version`)

Model2Metal isolates benchmark generations explicitly so legacy single-prompt peaks and multi-task averages are never silently mixed:

| `bench_spec_version` | UI / CLI Badge | Headline Metric | Physical Provenance & Scope |
| :--- | :--- | :--- | :--- |
| `"1.0"` | `v1 (peak)` | `tg_peak_tok_s` | Historical early lab records (`E-001`–`E-005`) predating per-request raw JSONL telemetry; transparently badged as `v1 (peak)` until refreshed on bare metal. |
| `"1.1"` | `v1.1 (avg)` | `tg_avg_tok_s` | Lossless multi-prompt mean (`tg_avg_tok_s`, `tg_median_tok_s`) and `ttft_*` recomputed directly from sanitized cold-cache zero-swap raw JSONL logs (`E-006`–`E-010`) with Release `evidence_sha256`. Never interpolated or disguised as `"2.0"`. |
| `"2.0"` | `v2 (5-task avg)` | `tg_avg_tok_s` | Native `m2m bench` standard: 5 heterogeneous task buckets (`tg_by_task`), `±2.0%` binary token calibration, speculative first-chunk formula, zero-swap/cold-cache/thermal audit, and M2M-OCP 5-gate certification. |
| `"3.0"` | `v3 (5-task avg)` | `tg_avg_tok_s` | Unified context, multitask headroom & fidelity protocol (`--mode full` only): dual-caliber `effective_working_set_gib`, per-tier `(PP, TG, TTFT, ws, swapouts)` adaptive curve, integer warm-reuse evidence, preallocated report equivalence (`tested_server_ctx_limit` / `tested_max_memory_mib`), measured `fidelity_status == "passed"`, and Gate 5 dual-role coexistence (`daily-best` + `dedicated-max`). |

---

## 3. Layer 1: Single-Profile Five Hard Gates (`m2m certify --profile`)

Every new or updated profile is audited locally and in CI via `m2m certify --profile <yaml>`:

```bash
# Human-readable 5-gate audit (exits 0 on PASS, 1 on FAIL)
m2m certify --profile models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-dflash2.yaml

# Structured JSON output for CI & automated tooling
m2m certify --profile models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-dflash2.yaml --json --out certify_report.json
```

### 3.1 Five Hard Gates Engineering Specification

| Gate | Anti-Patterns Blocked | Automated Pass Criteria (`m2m certify --profile` & CI) |
| :--- | :--- | :--- |
| **Gate 1: Physical Reality & Supply-Chain Repro** | Warm prefix-cache leakage, hidden NVMe swap bursts, 1-prompt speculative cherry-picking, ice-pack thermal gaming, mutable external git forks or swapped HF weights, or chimera recipe/report mismatches | • Passes `schema.validate_profile`<br>• `bench_env.swapouts_delta == 0` and `cold_cache_violations == 0` (`cached_tokens < 64`)<br>• v2.0/v3.0 `prompt_token_tolerance_pct <= 2.0` + recorded `thermal_state`<br>• v3.0 companion `.report.json` enforces preallocated equivalence (`recipe_ctx == tested_server_ctx_limit` and Splash `--max-memory == tested_max_memory_mib`), per-tier `effective_prompt_target` `<= 2.0%` + anti-short-prompt lower bound, per-tier `(PP/TG/TTFT/ws/swapouts)` completeness, and integer warm-reuse token consistency<br>• Same-caliber `speedup_vs_stock` / `speedup_vs_controlled` within `±0.03` (and matching `timing_mode` on Image/Video)<br>• Zero `git clone` or unpinned `git+https://` in `recipe`; `git-diff` patches archived in-repo (`models/<cat>/<slug>/patches/*.patch` or `model2metal/patches/*.patch`) with 40-char hex `base_commit`; third-party weights pin hex `hf_revision`; sanitized `<M2M_WORK>/` evidence binds 64-hex `evidence_sha256` |
| **Gate 2: Intelligence & Media Fidelity** | Ultra-low-bit (`1.5-bit`) or aggressive lossy KV configs that score high `tok/s` while collapsing into n-gram repetition loops, broken reasoning, blank/NaN images, silent/frozen video, or unregistered lossy runtime flags | • Exceeds `D-20261211-02` `unusable` floor (LLM `TG >= 8` & `PP@4K >= 30`; Image `<= 300s`; Video `<= 1800s`)<br>• `quality_check.passed == true` + runtime 5-task `ngram_loop_rate == 0` (Image: non-zero pixel `std`; Video: keyframe `motion_diff` + non-empty audio RMS)<br>• Profiles using `< 4-bit` weights (`3bit`, `2bit`, `sub2bit`), `< 16-bit` lossy KV, or weight surgery resolve against two-layer `meta.yaml -> quant_quality` (`variants` + `runtime_modifiers`) and satisfy fidelity floors<br>• v3.0 requires measured `fidelity_status == "passed"` (rejects unmeasured variants and unregistered lossy runtime flags such as `-ctk q4_0` without a matching modifier) |
| **Gate 3: SKU Roofline Squeeze & Occam's Razor** | Submitting unoptimized stock runs as "optimal" (e.g., forgetting Apple7/8 `FP16` cast, skipping speculative drafters, or ignoring faster engines), or stacking placebo flags | • Calibrates physical DRAM bandwidth & TFLOPS against exact `(chip_family, gpu_cores)` SKU (e.g., 30C vs 38C `M2 Max`, 32C vs 40C `M4 Max`)<br>• `η >= 75%` (or hybrid NVMe offload `>= 85%` of calibrated `nvme_read_gbs` / `>= 95%` of `8.90 GB/s` ceiling) -> certified **Silicon Limit**<br>• `η < 60%` (`kernel_bottleneck`) -> **requires** non-empty `bottleneck_audit` documenting multi-engine & hardware-path comparison, and sets `community_bounty_target: true`<br>• **Occam's Razor**: every step in `ablation_steps` must yield a net-positive gain in speed, `peak_wired_gb`, `swapouts`, or context; `ablation_steps[-1]` matches headline metric (`±0.05`) with `swapouts: 0` |
| **Gate 4: `daily-best` Anti-Gaming Sanity** | Promoting geek-only benchmark configs as default out-of-box recommendations (requiring `sudo sysctl`, amputating context to `2K/4K`, exhausting multitasking RAM, or letting `1.75-bit` displace an already smooth `4-bit` profile) | Enforces **5 hard rules** whenever `tier_recommended: true` or `role_tag: daily-best`:<br>1. Usability tier is `🟢 smooth` or `🟡 usable` (`experimental` forbidden)<br>2. **`requires_sudo: false`** (`sudo` cliff profiles are parallel companions only)<br>3. Context & multitasking headroom: v1.1/v2.0 requires `max_zero_swap_ctx >= 8192` (`< 24 GB`) or `>= 16384` (`>= 24 GB`); **v3.0** requires `usable_ctx >= 32768`, non-null `copilot_usable_ctx` within the `copilot` working-set budget, and forces `L1_constrained_16k` (`16384 <= usable_ctx < 32768`) to set `tier_recommended: false` and `recommended: false`<br>4. Precision / fidelity integrity: v1.1/v2.0 blocks `< 3-bit` when an active zero-`sudo` `>= 4-bit` peer on the same `(chip_family, ram_gb)` is already `🟢 smooth`; **v3.0** enforces measured `fidelity_status == "passed"`<br>5. Structured 4D trade-off disclosure (fidelity, Wired/disk footprint, long-ctx/concurrency/TTFT, deployment complexity) |
| **Gate 5: 4D Same-Track Fair Evolution** | `1.75-bit sudo` configs on newer chips unfairly rejecting `4-bit` zero-`sudo` PRs on older chips, redundant duplicate-slot profiles, in-place bypass edits, or stale historical profiles cluttering leaderboards after engine upgrades | • Competes strictly inside the **4D Track `(chip_family, ram_gb, precision_tier, requires_sudo)`** partitioned into orthogonal **`daily_slot`** (`daily-best`, etc.) vs **`dedicated_slot`** (`dedicated-max`, `long-ctx`)<br>• Classifies candidate as `NEW_TRACK_UNLOCKED`, `ROLE_COMPLEMENT_UNLOCKED` (complementary `dedicated-max` with strictly larger `usable_ctx` or `>= +5.0%` speed coexisting alongside `daily-best`, without superseding `daily-best`), `IN_PLACE_UPDATE` (re-validating slot uniqueness `DUPLICATE_TRACK_ROLE_CONFLICT` and dual-slot complementarity on v3.0 / `dedicated-max` / role mutations), `SUPERSEDES_CHAMPION` (`>= 5%` speed gain, or `>= -2%` speed with lower `min_ram_gb`, `>= 1.0 GB` / `5%` Wired savings, or larger usable context), `SPEC_UPGRADE_ELIGIBLE` (cross-spec `v2.0`/`v3.0` vs legacy `v1.0`/`v1.1` or `v2.0 -> v3.0`), or `BELOW_CHAMPION`<br>• Machine certification enforces at most **one** active `tier_recommended: true` profile per `(model, machine)` as a hard error; dethroned profiles transition to `status: superseded` + `superseded_by: <new_profile_id>` |

### 3.2 Two-Layer `quant_quality` Architecture (`variants` + `runtime_modifiers`)

Stored once in `models/<cat>/<slug>/meta.yaml` and automatically linked by `(hf_repo, quantization)` (or explicit `quant_quality_ref`):

1. **Layer 2a — Weight-Level Fidelity (`quant_quality.variants`)**: Measured once on a 256 GB reference Mac Studio against lossless `BF16` and shared across all hardware tiers:
   - **LLM / VLM**: Dual-corpus (`WikiText-2` + `Code`) `kld` / `ppl`, `humaneval_retention_pct` (164 problems), `gsm8k_retention_pct` (100 problems), and 20-prompt long-output `ngram_loop_rate`.
   - **Image / Video**: Fixed 3-category prompt suite (typography, complex lighting, portrait geometry) at `seed=42`, reporting `lpips` and `ssim` against lossless `BF16`.
2. **Layer 2b — Runtime KV & Weight-Surgery Fidelity (`quant_quality.runtime_modifiers`)**: Audits cross-engine runtime transformations that weight-only PPL misses:
   - Covers `< 16-bit` lossy KV caches (`nvfp4`, `tq4` + `omlx_m1_tq_fix`, `q4_0`) and weight surgeries (`Apple7/8 BF16->FP16 cast`, `AdaLN rank-8 fold`).
   - Measures `16K` / `32K` 3-Needle-in-a-Haystack retrieval (`needle_16k_pct`, `needle_32k_pct`) and `logit_kld_delta` (proving e.g. `Apple7/8 FP16` cast achieves `logit_kld_delta < 0.001` lossless equivalence while disclosing exact long-context boundaries of 4-bit KV formats).

---

## 4. Layer 2: Machine-Level 100% Grand-Slam Certification (`m2m certify --machine`)

While Layer 1 certifies an individual profile, Layer 2 certifies that an entire Apple Silicon hardware tier (`machines/<chip>-<ram>g.yaml`) has **zero untested blind spots** across the full Model2Metal catalog.

### 4.1 CLI Reference (`m2m certify`)

```bash
# 1. Layer 1: Certify a single candidate or updated profile against Gates 1-5
m2m certify --profile models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-mtp5.yaml

# 2. Layer 2: Certify 100% tri-state catalog completeness & all admitted profiles for one machine
m2m certify --machine m2-max-32g

# 3. Layer 2: Audit all certified machine ledgers in machines/*.yaml
m2m certify --machine --all

# 4. Scenario C Incremental Radar: identify exact retest queue when a new model is added to the repo
m2m certify --machine --all --incremental-model qwen4-35b-a3b
```

| Flag | Description |
| :--- | :--- |
| `--profile <yaml>` | Run Layer 1 Five-Gate certification on a single profile YAML. |
| `--machine [chip-ram-or-yaml]` | Run Layer 2 100% tri-state Grand-Slam certification on a machine ID (e.g. `m2-max-32g`) or ledger YAML path; combine with `--all` to audit every ledger. |
| `--all` | Audit all machine ledgers under `machines/` (works as `m2m certify --machine --all` or `m2m certify --all`). |
| `--incremental-model <slug>` | Compute Scenario C incremental test radar across all machine ledgers for a newly added or updated model slug. |
| `--machines-dir <dir>` | Optional override directory for `machines/*.yaml` ledgers. |
| `--repo-root <root>` | Optional repository root override. |
| `--json` | Print machine-readable JSON certification report to stdout. |
| `--out <report.json>` | Write structured JSON certification report to disk. |

---

### 4.2 Four-Step Bare-Metal Machine Tuning Loop

Every new hardware tier follows a deterministic 4-step closed loop (automated by `m2m_rental_kit` v2 and verified by `m2m certify --machine`):

1. **Step 0 — 5-Minute Bare-Metal Silicon Calibration**  
   Measures real sustained DRAM bandwidth (`dram_bw_gbs`), GEMM/QMM `fp16_tflops` vs `bf16_tflops` (flagging Apple7 `M1*` / Apple8 `M2*` `BF16` software-emulation penalties for automatic `FP16` path routing), uncached NVMe sequential read throughput (`nvme_read_gbs`), GPU Family feature bits, dual-state Metal working-set ceilings (`zero_sudo_wired_limit_mb` vs `sudo_wired_limit_mb`), and OS/chip engine compatibility (`Splash` macOS 26.4+ & M3+, `oMLX` / `Draw Things CLI` macOS 15.0+, `llama.cpp` / `mflux` macOS 14.0+). Outputs the `calibration` header of `machines/<chip>-<ram>g.yaml`.
2. **Step 1 — 100% Full-Catalog Tri-State Model Partition**  
   Every model in `models/*/*/meta.yaml` is partitioned into three mutually exclusive, collectively exhaustive states (**0 missing models, 0 duplicates**):
   - `admitted`: Runs zero-swap above the usability floor and is admitted with 1–3 role profiles.
   - `measured_rejected`: Tested on bare metal and halted by the early-stop circuit breaker upon breaching `swapouts_delta > 0` or `D-20261211-02` `🔴 unusable` thresholds (LLM `TG < 8` or `PP@4K < 30`, Image `> 300s`, Video `> 1800s`), recorded with measured telemetry reason.
   - `physically_infeasible`: Minimum extreme-quantization / staged-offload active byte lower bound mathematically exceeds the machine's calibrated Metal working-set ceiling, recorded with byte proof.
3. **Step 2 — Multi-Engine Cold-Cache Horse-Racing & 4-Layer Extreme Squeeze**  
   All non-infeasible models race across every compatible engine on cold cache with instant early-stop circuit breaking, followed by 4-layer optimization stacking (flags/offload -> speculative draft heads -> runtime hooks -> weight surgery & custom Metal kernels).
4. **Step 3 — Role-Matrix Emission & Grand-Slam Certification**  
   Each `admitted` model emits 1–3 curated profiles via `m2m bench --mode full --emit-yaml ...` (1 mandatory zero-`sudo` `daily-best` + optional `high-precision`, `speed-max`, `long-ctx`, or `*-sudo` cliff companion). Running `m2m certify --machine <chip>-<ram>g` asserts `admitted + measured_rejected + physically_infeasible == 100%` of repository models and verifies Gates 1–5 on every admitted profile.

---

### 4.3 "Grand-Slam != Frozen": 3 Dynamic Hot-Update Workflows

Machine Grand-Slam certification **never freezes** an older Mac tier or forces a full-catalog re-test when engines, patches, or frontier models evolve:

#### Scenario A: In-Place Update (Upstream Engine Release or Same-Route Patch Speedup)
When a new engine release (e.g., `oMLX` or `Splash` point upgrade) or refined hook speeds up an existing configuration along the same route:
```bash
m2m bench llm --url http://127.0.0.1:8000/v1 --slug qwen4-35b-a3b --mode full \
  --update-profile models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-mtp5-sudo.yaml
m2m certify --profile models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-mtp5-sudo.yaml
```
`--update-profile` refreshes `bench_spec_version: "2.0"`, `metrics`, `bench_env`, `evidence_sha256`, and `speedup_vs_*` in place while keeping `profile_id` unchanged. Leaderboards and charts update automatically without touching the other 17 models on that machine.

#### Scenario B: Record-Breaking Supersede (Cross-Engine Dethroning or New Breakthrough)
When a different engine or community PR beats the reigning champion in the same 4D `(chip_family, ram_gb, precision_tier, requires_sudo)` track by `>= 5%` (or unlocks significant Wired RAM / context gains):
1. Emit and certify the new profile (`m2m bench --mode full --emit-yaml ...` + `m2m certify --profile ...`).
2. Mark the previous profile `status: superseded` and `superseded_by: <new_profile_id>`.
3. Update `machines/<chip>-<ram>g.yaml` `admitted` profile IDs and run `m2m certify --machine <chip>-<ram>g`.
`load_registry()` immediately promotes the new champion across `LEADERBOARD.md` and `m2m quickstart`, while preserving the previous `@contributor` permanently in `CONTRIBUTORS.md` and optimization timelines.

#### Scenario C: Incremental New-Model Radar (New Frontier Model Added to Catalog)
When a new model directory (`models/<cat>/<new-slug>/meta.yaml`) lands in the repository, existing profiles remain 100% untouched. Run:
```bash
m2m certify --machine --all --incremental-model <new-slug>
```
The incremental radar inspects every `machines/*.yaml` ledger against calibrated Metal working-set ceilings and partitions all certified machines into:
- `already_certified`: Ledger already accounts for `<new-slug>`.
- `auto_exempt_physically_infeasible`: Minimum extreme-quant byte bound exceeds the machine's Metal ceiling (auto-exempt with mathematical byte proof, zero hardware rental needed).
- `targeted_bench_required`: Exact single-model benchmark queue requiring only a ~15-minute single-model run to restore `100%` Grand-Slam status.

---

## 5. YAML v2 Schema Reference & 13 `public_stage_key` Values

### 5.1 LLM / VLM Profile YAML (`models/llm/<slug>/profiles/<profile_id>.yaml`)

```yaml
profile_id: m1-max-64g-oq4h-dflash2
bench_spec_version: "2.0"            # "1.0" | "1.1" | "2.0" | "3.0"
evidence_tier: lab-audited           # standard | lab-audited
status: active                       # active | superseded
superseded_by: null                  # set to new profile_id ONLY when status == superseded
chip: Apple M1 Max
gpu_cores: 24                        # SKU-exact Roofline calibration (1..512)
ram_gb: 64
macos: "15.4"
min_macos: "15.0"
engine: oMLX 0.8.6rc2
quantization: "oQ4h-mtp Trellis v2 (FP16, PLE SSD offload) + incoai DFlash2 Q4"
precision_tier: 4bit                 # lossless | 8bit | 6bit | 5bit | 4bit | 3bit | 2bit | sub2bit
mode: table-offload                  # pure-ram | table-offload | moe-offload | double-hybrid | distilled | training-free-cache | baseline
max_zero_swap_ctx: 65536             # Gate 4 daily-best requires >= 8192 (<24GB) or >= 16384 (>=24GB)
hf_repo: Pomavia/Qwen4-35B-A3B-oQ4h-FP16
hf_revision: "a1b2c3d4e5f60123456789abcdef0123456789ab"
quant_quality_ref: oq4h-mtp-fp16     # optional override; auto-matched via (hf_repo, quantization) when omitted
tier_recommended: true
role_tag: daily-best                 # daily-best | dedicated-max | speed-max | long-ctx | high-precision | low-ram | compat | experimental
requires_sudo: false                 # Gate 4: MUST be false whenever tier_recommended=true or role_tag=daily-best
bottleneck_audit: null               # Gate 3: REQUIRED non-empty string/mapping when Roofline primary_pct < 60%
contributor: "@hiddendevj"
verified_by: "Pomavia Lab"
verified_date: "2026-12-16"

bench_env:
  timing_source: client_sse_usage
  sampling: "temp=0.0 (greedy) + temp=0.7 verification"
  tasks: ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"]
  max_tokens: 384
  prompt_token_tolerance_pct: 1.8    # v2.0 requires <= 2.0
  cold_cache_violations: 0           # v2.0 requires 0 (cached_tokens < 64 on all cold requests)
  swapouts_delta: 0                  # hard zero-swap gate: must be 0
  thermal_state: nominal             # nominal | fair | serious
  background_load: idle
  evidence_ref: "release:evidence-e009/m1-max-64g-qwen4.sanitized.jsonl"
  evidence_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

metrics:
  tg_avg_tok_s: 66.1                 # v1.1/v2.0 authoritative primary headline metric
  tg_median_tok_s: 65.4
  tg_peak_tok_s: 74.2
  tg_peak_task: "code_py"
  tg_by_task:                        # v2.0 required 5-task breakdown
    code_py: 74.2
    code_rust: 70.1
    math_reason: 71.8
    structured_json: 65.4
    prose_en: 49.0
  pp_1k_tok_s: 703.8
  pp_4k_tok_s: 694.0                 # universal leaderboard prefill anchor (PP@4K)
  pp_16k_tok_s: 687.3
  pp_32k_tok_s: 680.6
  pp_64k_tok_s: 668.0
  tg_1k_tok_s: 60.6
  tg_4k_tok_s: 56.3
  tg_16k_tok_s: 52.8
  tg_32k_tok_s: 46.7
  tg_64k_tok_s: 45.8
  ttft_1k_s: 1.48
  ttft_4k_s: 5.91
  ttft_warm_reuse_ms: 420.0
  tg_batch4_tok_s: 74.6
  draft_accept_tokens: 2.65
  peak_wired_gb: 29.77
  speedup_vs_stock: 1.75             # must equal tg_avg_tok_s / baselines.stock.tg_avg_tok_s (±0.03)
  speedup_vs_controlled: 1.49        # must equal tg_avg_tok_s / baselines.controlled.tg_avg_tok_s (±0.03)

baselines:
  stock:
    tg_avg_tok_s: 37.7
    pp_4k_tok_s: 491.5
    peak_wired_gb: 27.71
    source: "llama.cpp b13171 stock UD-Q4_K_XL on same M1 Max 64GB"
  controlled:
    tg_avg_tok_s: 44.3
    pp_4k_tok_s: 482.8
    peak_wired_gb: 41.97
    source: "oMLX 0.8.6rc2 same oQ4h-mtp BF16 without FP16 cast, PLE offload, or DFlash2"

ablation_steps:
  - step: "1. Stock Baseline"
    layer: stock
    public_stage_key: stock_baseline
    summary: "llama.cpp b13171 UD-Q4_K_XL (FP16 KV, single-step)"
    tg_avg_tok_s: 37.7
    pp_4k_tok_s: 491.5
    peak_wired_gb: 27.71
    swapouts: 0
  - step: "2. Engine Switch (oMLX BF16)"
    layer: engine
    public_stage_key: engine_switch
    summary: "oMLX 0.8.6rc2 oQ4h-mtp BF16 single-step"
    tg_avg_tok_s: 44.3
    pp_4k_tok_s: 482.8
    peak_wired_gb: 41.97
    swapouts: 35180
  - step: "3. +M2M Apple7 FP16 Cast & PLE NVMe Offload"
    layer: m2m_opt
    public_stage_key: apple78_fp16_and_table_offload
    summary: "Native FP16 weight cast + PLE tiered NVMe offload (-14.1 GB Wired, zero swap)"
    tg_avg_tok_s: 55.6
    pp_4k_tok_s: 674.3
    peak_wired_gb: 27.83
    swapouts: 0
  - step: "4. +DFlash2 Q4 & kv_roll Ring Fix (Optimal)"
    layer: speculative
    public_stage_key: speculative_and_longctx_kv_fix
    summary: "Quantized DFlash2 Q4 drafter + O(1) KV ring stabilization (45.8 tok/s @ 64K)"
    tg_avg_tok_s: 66.1
    pp_4k_tok_s: 694.0
    peak_wired_gb: 29.77
    swapouts: 0

quality_check:
  passed: true
  summary: "5/5 multi-task verified, 0% n-gram loop rate, Apple7 FP16 KLD < 0.001"

recipe:
  launch_cmd: "omlx serve --model Pomavia/Qwen4-35B-A3B-oQ4h-FP16 --max-context 65536 --port 8000"
  patches:
    - path: models/llm/qwen4-35b-a3b/patches/omlx_kv_roll_fix.patch
      kind: git-diff
      base_commit: "0123456789abcdef0123456789abcdef01234567"
      description: "Eliminate O(N) KV buffer copy at >32K context on Apple Silicon"
```

### 5.2 Image / Video Profile YAML (`models/image/<slug>/profiles/<profile_id>.yaml`)

```yaml
profile_id: m4-max-36g-draw-things-i8x
bench_spec_version: "2.0"
evidence_tier: lab-audited
status: active
chip: Apple M4 Max
gpu_cores: 32
ram_gb: 36
engine: Draw Things CLI
quantization: "Draw Things i8x (8-bit S)"
precision_tier: 8bit
timing_mode: resident_warm           # cold_e2e | resident_warm
mode: pure-ram
tier_recommended: true
role_tag: daily-best
requires_sudo: false
contributor: "@hiddendevj"
verified_by: "Pomavia Lab"
verified_date: "2026-12-16"

bench_env:
  swapouts_delta: 0
  thermal_state: nominal

metrics:
  gen_s: 20.76                       # must match warm_gen_s (resident_warm) or cold_e2e_s (cold_e2e)
  cold_e2e_s: 26.40
  warm_gen_s: 20.76
  peak_wired_gb: 11.20
  speedup_vs_stock: 8.13             # baselines.stock.gen_s / metrics.gen_s under matching timing_mode
  speedup_vs_controlled: 2.05

baselines:
  stock:
    gen_s: 168.80
    timing_mode: resident_warm
    peak_wired_gb: 19.40
    source: "PyTorch MPS BF16 default on same M4 Max 36GB"
  controlled:
    gen_s: 42.60
    timing_mode: resident_warm
    peak_wired_gb: 13.80
    source: "Draw Things CLI BF16 without i8x quantization on same M4 Max 36GB"

ablation_steps:
  - step: "1. Stock Baseline"
    layer: stock
    public_stage_key: stock_baseline
    summary: "PyTorch MPS BF16 single-stage default"
    gen_s: 168.80
    peak_wired_gb: 19.40
    swapouts: 0
  - step: "2. Metal FlashAttention + i8x Quantization"
    layer: engine
    public_stage_key: dit_quant_and_metal_fa
    summary: "Draw Things Metal FlashAttention + i8x weight quantization"
    gen_s: 20.76
    peak_wired_gb: 11.20
    swapouts: 0

quality_check:
  passed: true
  summary: "3-prompt seed=42 typography & portrait verified (LPIPS 0.014, SSIM 0.986)"

recipe:
  launch_cmd: "draw-things-cli generate --model flux_2_klein_9b_i8x.ckpt --steps 4 --seed 42 --output out.png"
```

### 5.3 Two-Layer `quant_quality` in `models/<cat>/<slug>/meta.yaml`

```yaml
slug: qwen4-35b-a3b
name: Qwen4-35B-A3B
category: llm
family: qwen4
source_repo: Qwen/Qwen4-35B-A3B
license: Apache-2.0
min_ram_gb: 16
aa_score: 25
summary: "35B MoE (3B active) frontier reasoning & coding model."

quant_quality:
  variants:
    oq4h-mtp-fp16:
      hf_repo: Pomavia/Qwen4-35B-A3B-oQ4h-FP16
      quantization: "oQ4h-mtp Trellis v2 (FP16)"
      precision_tier: 4bit
      kld_wiki: 0.018
      kld_code: 0.014
      ppl_wiki: 5.42
      humaneval_retention_pct: 99.4
      gsm8k_retention_pct: 99.0
      ngram_loop_rate: 0.0
      passed: true
      summary: "Near-lossless 4-bit trellis quantization with 99%+ coding/math retention"
  runtime_modifiers:
    apple78-fp16-cast:
      kind: weight-surgery
      logit_kld_delta: 0.0004
      needle_16k_pct: 100.0
      needle_32k_pct: 100.0
      passed: true
      summary: "Lossless BF16->FP16 cast eliminating Apple7/Apple8 software BF16 emulation"
    omlx-tq4-m1-fix:
      kind: lossy-kv
      logit_kld_delta: 0.021
      needle_16k_pct: 100.0
      needle_32k_pct: 96.7
      passed: true
      summary: "4-bit TurboQuant KV with Apple7/8 stabilization hook verified to 32K"
```

### 5.4 Machine Grand-Slam Ledger (`machines/<chip>-<ram>g.yaml`)

```yaml
machine_id: m2-max-32g
chip: "Apple M2 Max (30-core GPU)"
gpu_cores: 30
ram_gb: 32
macos_version: "26.4"
calibrated_date: "2026-12-16"
certified_date: "2026-12-16"

calibration:
  dram_bw_gbs: 371.4
  fp16_tflops: 20.8
  bf16_tflops: 9.8
  nvme_read_gbs: 5.6
  zero_sudo_wired_limit_mb: 22528
  sudo_wired_limit_mb: 27648

models:
  admitted:
    qwen4-35b-a3b:
      profiles:
        - m2-max-32g-oq4h-mtp5
        - m2-max-32g-oq4h-mtp5-sudo
  measured_rejected:
    wan2.2-t2v-a14b:
      reason: "Measured cold_e2e_s=2140s > 1800s unusable video ceiling on 30-core M2 Max"
  physically_infeasible:
    deepseek-v4.1-flash:
      reason: "Minimum 2-bit active MoE + MLA footprint (48.6 GB) exceeds 27.0 GiB Metal working-set limit"
```

### 5.5 Controlled 13 `PUBLIC_STAGE_KEYS` & 5 `VALID_ABLATION_LAYERS`

Every `ablation_steps[]` entry declares:
- `layer` in `VALID_ABLATION_LAYERS`: `stock` | `engine` | `quant` | `m2m_opt` | `speculative`
- `public_stage_key` in `PUBLIC_STAGE_KEYS` (exact **13** microarchitectural mechanism keys):

| # | `public_stage_key` | Microarchitectural Mechanism (Public Stage Label) |
| ---: | :--- | :--- |
| 1 | `stock_baseline` | Out-of-Box Default Baseline |
| 2 | `engine_switch` | Native Metal Inference Engine Migration |
| 3 | `quant_tier_tuning` | Mixed-Precision Weight Quantization Tuning |
| 4 | `apple78_fp16_path` | Apple7/8 Native FP16 Execution Path (Eliminates BF16 Emulation) |
| 5 | `static_table_nvme_offload` | Zero-Swap Static Embedding Tiered Offload |
| 6 | `apple78_fp16_and_table_offload` | Native FP16 Path + Tiered Static Table Offload |
| 7 | `expert_residency_cliff` | MoE Active Expert 100% Physical Memory Residency Tuning |
| 8 | `kv_cache_compression` | Low-Bit KV Cache & Context Runway Tuning |
| 9 | `longctx_kv_stabilization` | Long-Context KV Ring Allocation Stabilization |
| 10 | `speculative_decoding` | Quantized Draft Speculative Decoding |
| 11 | `speculative_and_longctx_kv_fix` | Quantized Speculative Decoding + 64K KV Stabilization |
| 12 | `two_stage_component_evict` | Multi-Stage Serial Component Eviction |
| 13 | `dit_quant_and_metal_fa` | Metal FlashAttention + Low-Bit DiT Quantization |

*(In the Apache-2.0 GitHub repository, `ablation_steps[].summary` and `recipe.patches` remain 100% open-source; on public static web views, only the 13 `public_stage_key` labels and numeric telemetry are projected.)*

---

## 6. M2M-OCP `v3.0` Unified Context, Multitask Headroom & Dual-Role Protocol

`bench_spec_version: "3.0"` extends `v2.0` for unified real-world deployment on Apple Silicon without breaking any existing `"1.0"`, `"1.1"`, or `"2.0"` profiles:

### 6.1 Dual-Caliber Working Set, Context Walls & Derived Fields

| Field / Concept | Scope | Specification |
| :--- | :--- | :--- |
| `metrics.effective_working_set_gib` & `ws_stage1_gib` / `ws_{tag}_gib` | All `v3.0` profiles | Dual-caliber working set (`max(peak_true_footprint_gib, net_delta_wired_gib)`) that eliminates `mmap` false-low footprint readings (`llama.cpp`) and enforces per-tier cumulative monotonicity. |
| `usable_ctx` & `copilot_usable_ctx` | `v3.0` LLM / VLM | Computed strictly from the contiguous measured zero-swap interactive prefix (`4096` + `>=16384` tiers with complete `(pp, tg, ttft, ws)` and valid integer warm-reuse evidence whenever `30s < TTFT <= 60s`), capped by `quality_ctx_cap` and explicit `recipe` context limits. |
| `quality_ctx_cap` & `quality_ctx_source` | `v3.0` LLM / VLM | Honest 5-state context quality cap provenance (`verified`, `provisional_kv_degradation_cap`, `provisional_4bit_kv_cap`, `provisional_model_policy_cap`, `unverified_native_cap`). |
| `ctx_tier` & `recommended_max_input_tokens` | `v3.0` LLM / VLM | Buckets `usable_ctx` into `L1_constrained_16k` (`16384 <= usable_ctx < 32768`, forced `tier_recommended: false` & `recommended: false`), `L2_office_agent_32k`, `L3_deep_prod_64k_128k`, and `L4_workstation_256k_plus`. |
| `headroom_tier` | All `v3.0` profiles | Forward authorization budget tier (`copilot`, `solo_desktop`, `dedicated_server`): zero-`sudo` profiles can never borrow `sudo` memory ceilings, and `daily-best` LLM/VLM profiles must fit within the `copilot` working-set budget at `>= 32768` tokens. |
| Preallocated Report Equivalence & Warm-Reuse Parity | `v3.0` Gate 1 | Companion `.report.json` must record `mode: "full"`, matching `tested_server_ctx_limit == recipe_ctx`, matching Splash `tested_max_memory_mib`, per-tier `effective_prompt_target` within `<= 2.0%` above the anti-short-prompt lower bound, complete `(PP/TG/TTFT/ws/swapouts==0)`, and exact integer warm-reuse token parity (`warm_cached_tokens`, `warm_prompt_tokens`, `ttft_warm_ms`). |
| Dual-Role Orthogonal Coexistence (`daily-best` + `dedicated-max`) | Gate 5 | A single 4D track can hold at most one `daily_slot` (`daily-best`, `tier_recommended: true`) and one complementary `dedicated_slot` (`dedicated-max` / `long-ctx` with strictly larger `usable_ctx` or `>= +5.0%` speed -> `ROLE_COMPLEMENT_UNLOCKED`). Duplicate slots (`DUPLICATE_TRACK_ROLE_CONFLICT`) or in-place updates that break complementarity are rejected. |

### 6.2 Reference `v3.0` LLM Profile YAML (`bench_spec_version: "3.0"`)

```yaml
profile_id: m4-pro-24g-oq4h-v3
bench_spec_version: "3.0"
evidence_tier: lab-audited
status: active
superseded_by: null
chip: Apple M4 Pro
gpu_cores: 16
ram_gb: 24
macos: "26.4"
min_macos: "15.0"
engine: oMLX 0.8.6rc2
quantization: "oQ4h-mtp Trellis v2 + incoai DFlash2 Q4"
precision_tier: 4bit
mode: table-offload
max_zero_swap_ctx: 65536
usable_ctx: 65536
copilot_usable_ctx: 65536
quality_ctx_cap: 131072
quality_ctx_source: unverified_native_cap
recommended_max_input_tokens: 57344
ctx_tier: L3_deep_prod_64k_128k
headroom_tier: copilot
hf_repo: Pomavia/Qwen4-35B-A3B-oQ4h-FP16
hf_revision: "a1b2c3d4e5f60123456789abcdef0123456789ab"
tier_recommended: true
role_tag: daily-best
requires_sudo: false
contributor: "@hiddendevj"
verified_by: "Pomavia Lab"
verified_date: "2026-12-31"

bench_env:
  timing_source: client_sse_usage
  sampling: "temp=0.0 (greedy) + temp=0.7 verification"
  tasks: ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"]
  max_tokens: 384
  prompt_token_tolerance_pct: 1.4
  cold_cache_violations: 0
  swapouts_delta: 0
  thermal_state: nominal
  background_load: idle
  tested_server_ctx_limit: 65536
  evidence_ref: "release:evidence-v3/m4-pro-24g-qwen4.sanitized.jsonl"
  evidence_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

metrics:
  tg_avg_tok_s: 64.0
  tg_median_tok_s: 64.0
  tg_peak_tok_s: 70.0
  tg_peak_task: "code_py"
  tg_by_task:
    code_py: 70.0
    code_rust: 66.0
    math_reason: 64.0
    structured_json: 62.0
    prose_en: 58.0
  ws_stage1_gib: 13.8
  pp_4k_tok_s: 620.0
  tg_4k_tok_s: 62.0
  ttft_4k_s: 6.6
  ws_4k_gib: 14.0
  pp_32k_tok_s: 560.0
  tg_32k_tok_s: 54.0
  ttft_32k_s: 24.5
  ws_32k_gib: 14.8
  pp_64k_tok_s: 510.0
  tg_64k_tok_s: 48.0
  ttft_64k_s: 29.0
  ws_64k_gib: 15.4
  effective_working_set_gib: 15.4
  peak_wired_gb: 15.4
  speedup_vs_stock: 1.60
  speedup_vs_controlled: 1.28

baselines:
  stock:
    tg_avg_tok_s: 40.0
    pp_4k_tok_s: 410.0
    peak_wired_gb: 16.2
    source: "llama.cpp b13171 stock UD-Q4_K_XL on same M4 Pro 24GB"
  controlled:
    tg_avg_tok_s: 50.0
    pp_4k_tok_s: 590.0
    peak_wired_gb: 15.2
    source: "oMLX 0.8.6rc2 same oQ4h-mtp without DFlash2"

quality_check:
  passed: true
  summary: "5/5 multi-task verified, 0% n-gram loop rate, v3.0 copilot-budgeted 64K zero-swap"

recipe:
  launch_cmd: "omlx serve --model Pomavia/Qwen4-35B-A3B-oQ4h-FP16 --max-context 65536 --port 8000"
```
