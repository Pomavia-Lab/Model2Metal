# Contributing to Model2Metal (`M2M-OCP` v2 Workflow)

Thank you for helping push every frontier AI model to the bare metal on Apple Silicon!

Model2Metal is governed by the **[Model2Metal Open Certification Protocol (`M2M-OCP` v2)](docs/OPTIMIZATION_AND_CERTIFICATION.md)**: **100% Black-Box Free Extreme Exploration** (any engine, quantization, staged offload, runtime hook, weight surgery, or custom Metal kernel) paired with **White-Box Two-Layer Automated Verification** (`m2m bench` + `m2m certify`).

---

## 🚀 "Submit Once, Free Multi-Mac Lab Reproduction & Signed Datasheet" Program

Most Metal, GGUF, and MLX hackers only have **1 personal Mac** on their desk (for example, a 16 GB or 32 GB MacBook Pro) and cannot afford to test a breakthrough across every Apple Silicon generation and Unified Memory tier.

**You bring the optimization; Pomavia Lab brings the multi-Mac hardware cluster:**

1. **Submit from Any Single Mac (or Even Without Big-RAM Hardware)**: Submit a reproducible recipe, quantization, runtime hook, weight-surgery script, or engine `.patch` tested on your single Mac—or propose an architectural patch targeting 64 GB–512 GB tiers.
2. **Free 8+ Tier Bare-Metal Lab Reproduction**: **[Pomavia Lab](https://pomavia.com)** reproduces validated breakthroughs **for free across 8+ physical Apple Silicon hardware tiers** (`M4 16GB`, `M6 16GB`, `M1 Pro 16GB`, `M4 24GB`, `M4 Pro 24GB`, `M2 Max 32GB`, `M4 Max 36GB`, `M1 Max 64GB`, `M5 Ultra 256GB`, and expanding tiers) under strict cold-cache, zero-swap `m2m bench --mode full` auditing.
3. **Signed Lab Datasheet & Permanent `@contributor` Attribution**: Every reproduced configuration receives `verified_by: Pomavia Lab`, auto-generated Lab Telemetry Datasheet charts, and **permanent `@github-handle` attribution** in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), [`LEADERBOARD.md`](LEADERBOARD.md), [`MATRIX.md`](MATRIX.md), `models/*/*/profiles/*.yaml`, and [model2metal.dev](https://model2metal.dev/?utm_source=github&utm_medium=docs). Even if a speed record is later surpassed (`status: superseded`), your verified attribution remains permanently preserved in the contributor ledger and optimization timeline.

---

## 🎚️ Two-Tier Evidence Admission (Low-Friction Community Entry)

To keep community contributions fast and accessible without compromising scientific rigor, `m2m bench` supports two official evidence tiers (zero heavy third-party dependencies—pure Python 3.11+ stdlib + `pyyaml`):

| Evidence Tier | CLI Mode & Runtime | What It Measures Automatically | When to Use |
| :--- | :--- | :--- | :--- |
| **1. `standard`** *(Community PR Entry Baseline)* | `m2m bench ... --mode quick` *(~5–8 minutes)* | • 5 heterogeneous tasks (`code_py`, `code_rust`, `math_reason`, `structured_json`, `prose_en`) with UUID cache-busting nonces (`tg_avg_tok_s` + `tg_by_task`)<br>• Speculative first-chunk timing & thinking-model `TTFT`<br>• Binary-calibrated `PP@4K` & `TTFT@4K` (`±2.0%` token accuracy, `cached_tokens < 64`)<br>• `0.25s` `vm_stat` (`swapouts_delta == 0`) & zero-`sudo` `pmset -g therm`<br>• `3/3` deterministic smoke + n-gram repetition loop check | **Recommended for community PRs!** Fast 5–8 min run on your Mac; Pomavia Lab upgrades accepted breakthroughs to `lab-audited` during reproduction. |
| **2. `lab-audited`** *(Full Lab Sign-Off Grade)* | `m2m bench ... --mode full` *(~15–20 minutes)* | Everything in `standard`, **plus**:<br>• Dual-sampling verification (`temp=0.0` greedy vs `temp=0.7, top_p=0.95`)<br>• Binary-calibrated `1K / 4K / 16K / 32K / 64K` context decay curve<br>• `16K` Turn-2 warm prefix-cache reuse (`ttft_warm_reuse_ms`)<br>• `C=4` concurrent decode throughput (`tg_batch4_tok_s`)<br>• Dual baselines (`stock` + `controlled`), `ablation_steps`, and two-layer `quant_quality` linkage | Full Pomavia Lab bare-metal sign-off, or contributors who want to submit complete long-context & concurrency curves upfront. |

---

## 🏟️ 4D Same-Track Arena & Local Self-Check

### Fair 4D Competition Tracks (`(chip_family, ram_gb, precision_tier, requires_sudo)`)

Model2Metal **never** throws all chips, bit-widths, and `sudo` kernel tweaks into a single naive RAM bucket. Every submission competes strictly inside its **4D Track**:

```text
Track = (chip_family, ram_gb, precision_tier, requires_sudo)
```

- **Why this protects fair engineering**: A high-fidelity **`4-bit` zero-`sudo` Apple M1 Pro 16GB** recipe (`(m1-pro, 16, 4bit, false)`)—or a `2-bit` M1 Pro 16GB recipe—competes strictly against peers on the exact same chip family, RAM size, precision tier (`lossless`, `8bit`, `6bit`, `5bit`, `4bit`, `3bit`, `2bit`, `sub2bit`), and `sudo` status. It is **never** unfairly rejected or overshadowed by a **`1.75-bit` (`sub2bit`) `sudo` Apple M6 16GB** configuration (`(m6, 16, sub2bit, true)`).
- **Unclaimed Track Unlock**: The first verified profile in any `(chip_family, ram_gb, precision_tier, requires_sudo)` track automatically unlocks **`NEW CHIP / PRECISION TRACK UNLOCKED`**.
- **Same-Track Evolution & Cross-Spec Fairness**: Beating an active incumbent in the same 4D track by **`>= 5%`** (or matching speed within `-2%` while lowering `min_ram_gb`, saving `>= 1.0 GB` / `>= 5%` Wired RAM, or expanding zero-swap context) supersedes the previous record (`status: superseded` + `superseded_by`). When a `v2.0` 5-task average profile challenges a legacy `v1.0`/`v1.1` record, CI compares the `tg_by_task.code_py` bucket first or grants `SPEC_UPGRADE_ELIGIBLE` for Lab same-caliber re-verification.
- **Out-of-Box `daily-best` Protection (Gate 4)**: Default primary recommendations (`tier_recommended: true` / `role_tag: daily-best`) must be `🟢 smooth` or `🟡 usable`, **`requires_sudo: false`**, sustain zero-swap context `>= 8192` (`< 24 GB` Mac) or `>= 16384` (`>= 24 GB` Mac), and prioritize `>= 4-bit` whenever `>= 4-bit` is already `🟢 smooth` on that machine. (See [Roofline `η < 60%` Community Bounty Targets](docs/OPTIMIZATION_AND_CERTIFICATION.md#31-five-hard-gates-engineering-specification) for open kernel challenges!)

---

## ⚡ Step-by-Step Workflow: Benchmark, Self-Certify & Open a PR

### Step 1 — Install & Configure Safe Zero-Swap Baseline
```bash
git clone https://github.com/Pomavia-Lab/Model2Metal.git
cd Model2Metal
pip install -e ".[dev]"
```
Check [`docs/laws/01-system-baseline.md`](docs/laws/01-system-baseline.md) and [`docs/QUICKSTART.md`](docs/QUICKSTART.md). Default `daily-best` profiles must run **zero-`sudo` and zero-swap** under stock macOS Metal limits (`requires_sudo: true` is reserved for optional `*-sudo` cliff companion profiles).

### Step 2 — Run `m2m bench` (`--mode quick` or `--mode full`)
Start your optimized local inference server (or prepare your Image/Video CLI command) and run `m2m bench` to generate a calibrated `v2.0` profile YAML:

```bash
# Option A: LLM / VLM (~5-8 min Standard community tier)
m2m bench llm \
  --url http://127.0.0.1:8000/v1 \
  --slug qwen4-35b-a3b \
  --mode quick \
  --engine "llama.cpp b13171" \
  --quantization "GGUF UD-Q4_K_XL" \
  --hf-repo unsloth/Qwen4-35B-A3B-GGUF \
  --hf-revision a1b2c3d4e5f60123456789abcdef0123456789ab \
  --raw-jsonl qwen4-bench.sanitized.jsonl \
  --out bench_report.json \
  --emit-yaml models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-ud-q4-k-xl.yaml

# Option B: Image Generation (cold_e2e_s + warm_gen_s + vm_stat zero-swap audit)
m2m bench image \
  --slug flux2-klein-4b \
  --cmd "draw-things-cli generate --model flux_2_klein_4b_i8x.ckpt --steps 4 --seed 42 --output out.png" \
  --runs 2 \
  --seed 42 \
  --output-image out.png \
  --emit-yaml models/image/flux2-klein-4b/profiles/m1-pro-16g-draw-things-i8x.yaml

# Option C: Video Generation
m2m bench video \
  --slug wan2.2-t2v-a14b \
  --cmd "python3 models/video/wan2.2-t2v-a14b/run.py --seed 42 --out out.mp4" \
  --runs 2 \
  --seed 42 \
  --output-video out.mp4 \
  --emit-yaml models/video/wan2.2-t2v-a14b/profiles/m1-max-64g-mlx-fp16.yaml
```
*(Updating an existing profile after an engine upgrade? Pass `--update-profile models/<cat>/<slug>/profiles/<id>.yaml` to refresh metrics and evidence hashes in place!)*

Add `"contributor": "@your-github-handle"` and `"verified_by": "Pending Pomavia Lab"` in the emitted YAML (or scaffold quick comparisons with `m2m challenge <slug> --by @your-github ...`).

### Step 3 — Run Local M2M-OCP Self-Certification Before Opening a PR
Verify your profile against all **Five Hard Gates** and repository integrity checks locally:

```bash
# 1. Layer 1 M2M-OCP 5-Gate self-check on your candidate profile
m2m certify --profile models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-ud-q4-k-xl.yaml

# 2. 4D same-track challenge evaluation & supply-chain lock audit
python scripts/verify_challenge_pr.py --profile models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-ud-q4-k-xl.yaml

# 3. Full repository schema, AST safety, leaderboard regeneration & unit tests
m2m validate
python scripts/validate_repo.py
m2m leaderboard
pytest
```
> **Git Cleanliness Rule**: Never commit temporary `.jsonl` outputs, `.png`/`.mp4` sample artifacts, or `.venv` folders. Stage only your exact profile YAML, audited `.patch` / hook files, tests, and regenerated `LEADERBOARD.md`, `MATRIX.md`, and `CONTRIBUTORS.md`.

---

## 🔒 Supply-Chain Reproducibility & Anti-Tampering Lock

To protect every Model2Metal user from broken external links, silent branch force-pushes, or supply-chain poisoning, all submissions and `verified_by: Pomavia Lab` profiles enforce three strict reproducibility locks:

1. **In-Repo `.patch` + 40-Char `base_commit` SHA for Engine Modifications**:
   - `recipe.launch_cmd`, `recipe.omlx_recipe`, and `recipe.flags` **must never** contain external `git clone` commands or unpinned `git+https://` URLs pointing to mutable personal forks/branches.
   - If your optimization modifies an upstream C++/Metal/Python engine (such as `llama.cpp`, `mlx-lm`, `oMLX`, or `mflux`), commit a clean, audited UTF-8 unified diff under **`models/<cat>/<slug>/patches/*.patch`** (or `model2metal/patches/*.patch` if shared across models) with `kind: git-diff` and pin `base_commit` to the exact **40-character upstream git commit hex SHA**.
2. **Immutable `hf_revision` Commit SHA on Third-Party Weights**:
   - Whenever referencing third-party or community-quantized Hugging Face repositories (`hf_repo`), record the immutable commit hash in **`hf_revision`** (`7–64` hex chars, full 40-char git SHA recommended)—never rely on a mutable `main` branch pointer.
3. **Path Sanitization (`<M2M_WORK>/`) & SHA256 Evidence Binding**:
   - Raw benchmark telemetry (`--raw-jsonl` or Release evidence attachments) is automatically sanitized by `m2m bench` so local macOS home directories (`/Users/<username>/...`) are rewritten to **`<M2M_WORK>/...`** with zero private hostnames or cluster identifiers, and bound via a 64-character hex `bench_env.evidence_sha256`.

---

## 📄 Profile YAML v2 Example (`standard` Community Submission)

```yaml
profile_id: m1-pro-16g-ud-q4-k-xl
bench_spec_version: "2.0"
evidence_tier: standard
status: active
chip: Apple M1 Pro
gpu_cores: 16
ram_gb: 16
macos: "15.4"
min_macos: "14.0"
engine: llama.cpp b13171
quantization: GGUF UD-Q4_K_XL
precision_tier: 4bit
mode: pure-ram
max_zero_swap_ctx: 16384
hf_repo: unsloth/Qwen4-35B-A3B-GGUF
hf_revision: "a1b2c3d4e5f60123456789abcdef0123456789ab"
tier_recommended: true
role_tag: daily-best
requires_sudo: false
contributor: "@your-github-handle"
verified_by: "Pending Pomavia Lab"
verified_date: "2026-12-16"

bench_env:
  timing_source: client_sse_usage
  sampling: "temp=0.0 (greedy)"
  tasks: ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"]
  max_tokens: 384
  prompt_token_tolerance_pct: 1.5
  cold_cache_violations: 0
  swapouts_delta: 0
  thermal_state: nominal
  evidence_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

metrics:
  tg_avg_tok_s: 34.8
  tg_median_tok_s: 34.5
  tg_peak_tok_s: 38.2
  tg_peak_task: "code_py"
  tg_by_task:
    code_py: 38.2
    code_rust: 35.9
    math_reason: 36.1
    structured_json: 34.5
    prose_en: 29.3
  pp_4k_tok_s: 312.0
  ttft_4k_s: 13.1
  peak_wired_gb: 11.4

quality_check:
  passed: true
  summary: "5/5 multi-task verified, 3/3 deterministic smoke passed, 0% n-gram loop rate"

recipe:
  launch_cmd: "llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL -c 16384 -ngl 99 --port 8000"
```

---

## 🧩 Contributing Heavy Code, Kernel & Weight-Surgery Patches

Many of the largest Apple Silicon speedups go far beyond CLI flags. Model2Metal supports **4 tiers of optimizations**, kept self-contained inside `models/<cat>/<slug>/patches/` (or shared in `model2metal/patches/`):

| Tier | `recipe.patches[].kind` | Where It Lives | Supply-Chain & Verification Requirement |
| :--- | :--- | :--- | :--- |
| **1. Engine Recipe** | *(no patch file)* | `profiles/*.yaml` | Reproducible flags (`omlx_recipe`, `launch_cmd`, `flags`), zero `git clone` |
| **2. Runtime Hook** | `python-hook` | `models/<cat>/<slug>/patches/*.py` | Pure AST-safe Python hook + pinned `target_pkg` version |
| **3. Weight Surgery** | `weight-surgery` | `models/<cat>/<slug>/patches/*.py` | Numerical equivalence unit test + `meta.yaml -> quant_quality.runtime_modifiers` |
| **4. Engine Diff / Metal Kernel** | `git-diff` / `metal-kernel` | `models/<cat>/<slug>/patches/*.patch` or `*.metal` | In-repo unified diff `.patch` + **40-char upstream `base_commit` SHA** (or `.metal` shader) |

### Declaring Patches with Upstream Commit Lock in `profiles/*.yaml`
```yaml
recipe:
  launch_cmd: "llama-server -m ./qwen4.gguf -c 32768 -ngl 99 --port 8000"
  patches:
    - path: models/llm/qwen4-35b-a3b/patches/metal_qmm_simd.patch
      kind: git-diff
      base_commit: "8f3d2c1b0a9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c"
      description: "Fuse QMM dequantization LUT into Metal SIMDgroup matrix multiply"
```

### Mandatory 3-Layer Verification for Code Patches
1. **Synthetic Small-Tensor Equivalence Test (`tests/`)**: Every `python-hook`, `weight-surgery`, or `metal-kernel` PR **must** include a fast unit test on toy dimensions (e.g. `hidden=32, seq=64` — zero multi-GB weight download needed!) asserting `max_abs_err` / `cosine_similarity >= 0.999` against the unpatched reference op.
2. **Static AST Security Gate ([`scripts/validate_repo.py`](scripts/validate_repo.py))**: Patch scripts must not contain dynamic `eval()`, `exec()`, `compile()`, `__import__()`, or unauthorized network/subprocess calls.
3. **Full-Weight Bare-Metal Quality Proof**: Attach your `m2m bench` report and `m2m certify --profile` output (`5/5` LLM tasks with `0%` n-gram loops, typography visual check + `LPIPS`/`SSIM` for images, or `f0/fmid/flast` keyframes + WAV audio RMS for video) in the PR description.

---

## 📦 Contributing a New Model Directory

Place new frontier models under `models/<llm|vlm|image|video>/<model-slug>/`:
- `meta.yaml` — Model metadata (`slug`, `name`, `category`, `family`, `source_repo`, `license`, `min_ram_gb`, `summary`, and optional two-layer `quant_quality`)
- `README.md` — Concise optimization architecture guide, ablation table, Roofline breakdown, and hardware pitfalls
- `profiles/*.yaml` — At least 1 `m2m bench` + `m2m certify --profile` verified hardware profile
- `run.sh` or `run.py` — Optional one-command reproducible runner

After a new model lands, maintainers run `m2m certify --machine --all --incremental-model <model-slug>` (Scenario C Incremental Radar) to automatically classify exempt machines and queue targeted single-model benchmarks across certified hardware tiers.
