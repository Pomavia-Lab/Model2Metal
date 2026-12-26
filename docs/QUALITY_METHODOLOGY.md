# Model2Metal Offline Quantization Quality Evaluation Methodology (`v2.1`)

> **Language**: **English** · [简体中文](QUALITY_METHODOLOGY.zh-CN.md)  
> **Specification Status**: Authoritative `v2.1` Offline Fidelity Standard (`M2M-QSuite v2.1` · `M2M-KLD-16K v2.1` · `M2M-OCP` Gate 2)  
> **Frozen Manifest SHA-256**: `e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8`  
> **Related Guides**: [M2M-OCP Certification Protocol (`OPTIMIZATION_AND_CERTIFICATION.md`)](OPTIMIZATION_AND_CERTIFICATION.md) · [Quickstart (`QUICKSTART.md`)](QUICKSTART.md) · [Contributing (`CONTRIBUTING.md`)](../CONTRIBUTING.md)

---

## 1. Dual-Track Philosophy: External Aptitude vs. Self-Measured On-Device Fidelity

Measuring local Apple Silicon LLM and generative media deployments requires separating two fundamentally different questions:

1. **Base Model Aptitude (External Authority)**: How intelligent is the full-precision model itself? Model2Metal continues to reference established external leaderboards (**Artificial Analysis Intelligence Index** for LLMs/VLMs, and **Artificial Analysis Image / Video Elo** for generative media) rather than reinventing a general AI ranking.
2. **On-Device Quantization & Runtime Fidelity (Self-Measured by Model2Metal)**: How much of that full-precision capability survives after **aggressive file-level quantization** (`8-bit` down to `<2-bit` GGUF `UD-Q*`/`IQ*`, MLX `oQ*`, DiT `i8x`/`i4x`) and **Apple Silicon runtime compression** (`NVFP4` / `TurboQuant` / `Q4_0` / `INT8` KV caches, `Splash --weights auto`, `Apple7/8 BF16 -> FP16` cast)? External cloud leaderboards never test these local deployment stacks.

### 1.1 Why `v2.0` Was Retired

Model2Metal `v2.0` used a lightweight 36-item probe (`HumanEval-16` + `GSM8K-20`) paired with a short English-only WikiText/Code perplexity check. Auditing all 18 catalog models exposed four structural flaws:

- **Benchmark Saturation**: Frontier 2025–2026 models trivially saturate 2021-era Python and grade-school math probes (`4-bit`, `3-bit`, and `2.8-bit` variants all hit `100.0%`, hiding real degradation).
- **Small-Sample Rank Inversions**: With only 36 items, a single question swings a score by `5.0–6.2` percentage points, causing noisy `2.1-bit` variants to outscore cleaner `3.6-bit` variants even when physical KL divergence was nearly `9x` worse.
- **Hidden Physical Telemetry & Coarse Buckets**: Monotonic KL divergence was buried beneath noisy probe headlines, some variants lacked KLD measurements, and distinct GGUF files (`UD-Q2_K_XL`, `UD-IQ2_M`, `UD-IQ2_XXS`, `Q2_ENCODE`) were occasionally collapsed into coarse `q2` keys or approximated with in-memory dynamic quantization proxies.
- **Incomplete Runtime Modifier Auditing**: Lossy runtime flags such as `Splash --weights auto` (dynamically quantizing non-expert BF16 layers and `lm_head` to `Q8_0`) were not yet covered alongside KV quantization and weight surgery in Layer 2 `runtime_modifiers`.

### 1.2 Why `v2.1` Refuses Black-Box Composite Formulas

`v2.1` enforces a **strictly transparent dual-track architecture** with **zero arbitrary KLD-to-percentage blending weights**:

- **Track A — Full-Precision Capability Recovery (`M2M Recovery %`)**: Directly measures real-world task retention relative to the model's own full-precision baseline (`100.0%`) across **841 deterministic, zero-judge items** from 4 international open-source benchmarks (following the standard `Accuracy Recovery` definition established by Red Hat / Neural Magic and Unsloth).
- **Track B — Zero-Variance Physical Distribution Metrics (`M2M-KLD-16K`)**: Measures exact forward KL divergence (`kld_4domain`), next-token Top-1 decision agreement (`top1_agreement_pct`), and 20-prompt long-generation 6-gram repetition loop rate (`ngram_loop_rate`) directly on **real on-disk weight files** across a frozen 4-domain `16,509`-token corpus.

Both tracks are displayed side by side and combined only through a **transparent, auditable conservative bucket-floor grade** ([§5](#5-4-tier-conservative-bucket-floor-grading-fidelity_grade-14--gate-2-fail)). Track B is never silently blended into Track A's percentage.

---

## 2. Track A — Full-Precision Capability Recovery (`M2M Recovery %`)

### 2.1 Frozen 4-Benchmark Suite (`M2M-QSuite v2.1`, `N = 841`)

Every item in `M2M-QSuite v2.1` is **100% programmatically verified** (zero LLM-as-a-Judge bias, zero manual grading, fixed `seed = 42` stratified selection):

| Dimension Key | Upstream Benchmark | Target Quantization Failure Modes | Frozen Items | Deterministic Scoring |
| :--- | :--- | :--- | ---: | :--- |
| **`code`** | **LiveCodeBench v6** (`release_v6`, `test6.jsonl`, contest window `2025-01-26` to `2025-04-06`) | Algorithmic edge-case breakdown, off-by-one regressions, syntax corruption under low-bit weights | **60** (`40` Medium + `20` Hard; `30` AtCoder + `30` LeetCode; `30` `stdin` + `30` `functional`) | Isolated unprivileged Python sandbox executing all public & private tests (`pass@1`, `temp=0.0`) |
| **`tool`** | **BFCL v4** (Berkeley Function Calling Leaderboard curated strata) | **First capability to collapse under low-bit quant**: wrong tool selection, broken JSON schemas, wrong argument types, hallucinated calls on irrelevance prompts | **140** (`30` Simple / `30` Multiple / `30` Parallel [`15` parallel + `15` parallel_multiple] / `30` Live [`10` simple + `10` multiple + `5` parallel + `5` parallel_multiple] / `20` Irrelevance [`10` base + `10` live]) | Strict AST & JSON Schema validation (order-insensitive matching for parallel calls; exact refusal check on irrelevance) |
| **`reason`** | **MATH-500 (Level 4–5)** + **GPQA Diamond** | Multi-step symbolic drift, algebraic error propagation, graduate-level scientific reasoning collapse | **100** (`60` MATH-500 [`30` L4 + `30` L5 across 7 subjects] + `40` GPQA Diamond [`4` Biology, `19` Chemistry, `17` Physics]) | Symbolic equivalence (`sympy` with deterministic algebraic stdlib fallback) on balanced `\boxed{...}` + strict final-option `A`/`B`/`C`/`D` extraction |
| **`instruct`** | **Google IFEval** (full official prompt set) | Multi-constraint forgetting, formatting/casing/word-count/JSON/forbidden-word drift | **541** (`834` verifiable constraints across all 25 canonical instruction types) | Official **Prompt-Level Strict Accuracy** across all 25 verifiable checkers |

**Statistical Precision**: Expanding from `36` items (`v2.0`) to **`841` deterministic items** (`v2.1`) compresses the 95% Wilson confidence interval half-width from `±5.0–6.2%` per single question flip down to **`±1.2%–1.8%`**, eliminating rank inversions while keeping full-suite execution fast under concurrent local serving.

### 2.2 Mathematical Formulas (Zero Black-Box Coefficients)

Let $R_i \in [0, 100]$ be the absolute pass rate (%) of the model's full-precision reference baseline on dimension $i \in \{\text{code}, \text{tool}, \text{reason}, \text{instruct}\}$, and let $S_{q,i} \in [0, 100]$ be the measured absolute pass rate (%) of candidate quantization variant $q$.

1. **Per-Dimension Clamped Recovery (`*_recovery_pct`)**:
   - Standard regime ($R_i \ge 15.0\%$):
     $$\text{Rec}^{\text{raw}}_{q,i} = \frac{S_{q,i}}{R_i} \times 100, \qquad \text{Rec}_{q,i} = \min\!\left(100.0,\ \max\!\left(0.0,\ \text{Rec}^{\text{raw}}_{q,i}\right)\right)$$
     Raw unclamped values (`*_recovery_raw_pct`) are preserved for audit transparency, while aggregation clamps at `100.0%` so sampling noise never displays misleading `>100%` recovery headlines.
   - **Low-Baseline Denominator Guard ($R_i < 15.0\%$):** When a small base model scores below `15.0%` on a hard dimension (preventing a 1-question swing from magnifying into a `20%+` ratio artifact), that dimension switches to a bounded linear delta penalty and records its key in `low_baseline_dims`:
     $$\text{Rec}_{q,i} = \max\!\left(0.0,\ \min\!\left(100.0,\ 100.0 - 2.5 \cdot \max\!\left(0.0,\ R_i - S_{q,i}\right)\right)\right)$$
2. **Equal-Weight 4-Dimension Capability Recovery (`recovery_pct`)**:
   $$\text{Recovery}_q = \frac{1}{4}\sum_{i \in \{\text{code},\ \text{tool},\ \text{reason},\ \text{instruct}\}} \text{Rec}_{q,i}$$
3. **Weakest-Dimension Floor (`min_dim_recovery_pct`)**:
   $$\text{MinDimRec}_q = \min_{i \in \{\text{code},\ \text{tool},\ \text{reason},\ \text{instruct}\}} \text{Rec}_{q,i}$$
   Exposes single-capability bottlenecks (such as an agentic `tool` collapse masked by high `instruct` adherence) and enforces the Gate 2 hard floor `min_dim_recovery_pct >= 55.0%`.
4. **95% Wilson Confidence Interval Half-Width (`recovery_ci95_pct`)**:
   For each dimension $i$ with $k_i$ passes out of $n_i$ items ($\hat{p}_i = k_i / n_i$, $z = 1.959964$), the Wilson score interval half-width in percentage points is:
   $$h_i = 100 \cdot \frac{z \sqrt{\frac{\hat{p}_i (1 - \hat{p}_i)}{n_i} + \frac{z^2}{4 n_i^2}}}{1 + \frac{z^2}{n_i}}$$
   Propagated through the reference denominator $R_i$ (using $R_i / 100$ when $R_i \ge 15.0\%$, or linear slope $2.5$ under the low-baseline guard) and combined across the 4 independent equal-weight dimensions:
   $$\sigma_{\text{rec},i} = \begin{cases} \dfrac{h_i}{R_i / 100}, & R_i \ge 15.0\% \\ 2.5 \cdot h_i, & R_i < 15.0\% \end{cases}, \qquad \text{CI95}_q = \frac{1}{4}\sqrt{\sum_{i=1}^{4} \sigma_{\text{rec},i}^2}$$

### 2.3 Inference Determinism, Thinking Stripping, Truncation & Sandbox Security

- **Deterministic Decoding**: All evaluations use greedy decoding `temperature = 0.0` and `seed = 42`. If a model officially requires non-zero sampling to avoid degenerate reasoning, `seed = 42` remains pinned and the exact sampling tuple is recorded in `eval_sampling`.
- **Thinking-Chain Stripping & Truncation Gate (`truncation_rate_pct <= 2.0%`)**:
  - `runner_api.py` automatically handles separate `reasoning_content` / `reasoning` fields as well as inline `<think>...</think>`, `<thought>...</thought>`, and `<|thought|>...</|thought|>` blocks, stripping reasoning traces prior to answer scoring.
  - Default completion budgets are `max_tokens = 4096` for `tool` / `instruct` (Pass-2 retry up to `8192`) and `max_tokens = 8192` for `code` / `reason` (Pass-2 retry up to `max_tokens_hard = 32768`).
  - **Dimension-Scoped Thinking Policy (Hybrid Reasoning Models)**: For hybrid thinking models (e.g., Qwen3.8/Qwen4), deep algorithmic & scientific reasoning dimensions (`code`, `reason`) keep native thinking enabled, while direct tool-calling and format-adherence dimensions (`tool`, `instruct`) may be evaluated uniformly across the baseline and every candidate with `chat_template_kwargs: {"enable_thinking": false}` (`--disable-thinking-dims tool instruct`). The exact policy is recorded verbatim in `eval_sampling` (e.g., `temp=0.0, seed=42, think=code+reason(cap32k), nothink=tool+instruct`).
  - **Deep-CoT Dual Truncation Gate (`truncation_rate_pct` + `non_thinking_truncation_rate_pct`)**:
    - Any response ending with `finish_reason == "length"` or an unclosed thinking block increments `truncation_rate_pct` (and `tool`/`instruct` truncations increment `non_thinking_truncation_rate_pct`).
    - For standard non-thinking evaluations and Layer 2 runtime modifiers, **`truncation_rate_pct <= 2.0%`** remains a hard Gate 2 ceiling.
    - For thinking-enabled 32K evaluations (`"think="` in `eval_sampling` or `non_thinking_truncation_rate_pct` present), even lossless 8-bit baselines naturally hit the `32,768`-token CoT ceiling on a small fraction of Hard AtCoder problems (`1.8%–3.7%` overall) while staying `< 0.6%` on non-thinking dimensions. Gate 2 therefore enforces a **dual ceiling**: **`non_thinking_truncation_rate_pct <= 2.0%` AND `truncation_rate_pct <= 6.0%`** (strictly separating healthy deep-CoT checkpoints from low-bit repetition/truncation collapses).
- **Per-Item JSONL Crash-Resume**: Every completed prompt is flushed atomically to JSONL; interrupted local or cloud runs resume at the exact next uncompleted `item_id` with zero duplicate inference calls.
- **Isolated LiveCodeBench Sandbox**: Generated Python code executes inside a fresh non-privileged subprocess in an isolated temporary directory with scrubbed environment variables (`PYTHONNOUSERSITE=1`), monkey-patched network blockers (`socket`, `urllib`), write confinement outside the sandbox temp dir, POSIX `RLIMIT_CPU` (`5s`) / `RLIMIT_FSIZE` / `RLIMIT_AS` (`1024 MB`, best-effort on macOS arm64), and wall-clock `10s` process-group `SIGKILL` reaping.

---

## 3. Track B — Zero-Variance Physical Distribution Metrics (`M2M-KLD-16K`)

While 841-item benchmark recovery measures end-to-end task competence, tightly spaced quantization recipes (e.g., `UD-IQ2_M` vs. `UD-Q2_K_XL`, `0.2 bpw` apart) can sit within `±1.5%` statistical CI of each other. Track B provides a **zero-variance, teacher-forced physical tie-breaker** over **~16,500 exact next-token logit distributions**.

### 3.1 Frozen 4-Domain `CC0-1.0` Corpus (`M2M-KLD-16K v2.1`)

100% original technical prose, multi-language source code, and synthetic desensitized agent tool-calling trajectories authored specifically for Model2Metal `v2.1` under **`CC0-1.0`** (zero copyrighted text, zero internal identifiers, zero PII/secrets):

| File | Domain | `o200k_base` Tokens | `cl100k_base` Tokens | Bytes | Scope |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `kld_corpus/kld_en.txt` | English Technical & Scientific Prose | `4,042` | `4,080` | `22,342` | GPU roofline math, Raft/Paxos, compiler SSA, mixed-precision numerical error, CRISPR-Cas, macroeconomics |
| `kld_corpus/kld_zh.txt` | Chinese Technical & Logical Prose | `4,203` | `5,890` | `14,025` | LSM vs. B+Tree, virtual memory, quantization channel sensitivity, distributed transactions, lithography, logical reasoning |
| `kld_corpus/kld_code.txt` | Multi-Language Source Code | `4,204` | `4,193` | `14,139` | Python, Rust, TypeScript, Swift, and Metal Shading Language (MSL) |
| `kld_corpus/kld_tool.txt` | Agent Tool-Calling & Git Diffs | `4,060` | `4,066` | `14,066` | Nested OpenAI JSON Schema tools, parallel calls, error-recovery retries, unified Git diffs |
| **Total** | **4 Balanced Domains** | **`16,509`** | **`18,229`** | **`64,572`** | Primary target tokenizer `tiktoken:o200k_base` (`~4,096` tokens/domain) |

### 3.2 Core Physical Formulas

At each teacher-forced prediction position $t \in \{1, \dots, N\}$ over vocabulary $\mathcal{V}$, let $P_{\text{ref}}(\cdot \mid x_{<t})$ be the softmax probability distribution of the full-precision reference model and $P_{\text{cand}}(\cdot \mid x_{<t})$ be the candidate quantized model's distribution:

1. **Forward KL Divergence (`kld_4domain`, plus per-domain `kld_en`, `kld_zh`, `kld_code`, `kld_tool`)**:
   $$D_{\text{KL}}\!\left(P_{\text{ref}} \,\|\, P_{\text{cand}}\right) = \frac{1}{N}\sum_{t=1}^{N}\sum_{v \in \mathcal{V}} P_{\text{ref}}(v \mid x_{<t}) \log \frac{P_{\text{ref}}(v \mid x_{<t})}{P_{\text{cand}}(v \mid x_{<t})}$$
   `kld_4domain` aggregates the four domain KLDs across the full `M2M-KLD-16K` corpus (`0.0` means mathematically identical token probabilities).
2. **Top-1 Token Decision Agreement (`top1_agreement_pct`)**:
   $$\text{Top1Match} = \frac{1}{N}\sum_{t=1}^{N} \mathbb{I}\!\left[\arg\max_{v \in \mathcal{V}} P_{\text{cand}}(v \mid x_{<t}) = \arg\max_{v \in \mathcal{V}} P_{\text{ref}}(v \mid x_{<t})\right] \times 100\%$$
   Measures the exact percentage of ~16,500 token positions where the quantized checkpoint selects the **exact same greedy top-1 token** as the reference checkpoint (typical empirical bands: `8-bit` `>98.5%`, strong `4-bit` `93%–97%`, `3-bit` `88%–93%`, dynamic `2-bit` `80%–88%`).
3. **20-Prompt Long-Generation Repetition Rate (`ngram_loop_rate`)**:
   Percentage of 20 open-ended long-generation prompts exhibiting degenerate 6-gram repetition loops. Hard Gate 2 ceiling: **`ngram_loop_rate <= 2.0%`**.

### 3.3 Dual-Backend Real-File Evaluation & Cross-Format Alignment

- **Zero Memory-Proxy Substitutions**: Every `v2.1` variant MUST be measured against the **actual quantized weight file** served to users. Any `v2.1` variant whose `eval_engine` contains `"proxy"` (case-insensitive) is hard-rejected by `model2metal/schema.py` and `model2metal/certify.py`.
- **GGUF Backend (`llama.cpp` / `Splash`)**: Runs `llama-perplexity` (`--kl-divergence-base` / `--save-all-logits`) across the 4 frozen domain texts against the model's `BF16` or `Q8_0` GGUF reference, computing both `kld_4domain` and exact `top1_agreement_pct` from saved reference and candidate logits.
- **MLX Backend (`oMLX` / `mlx-lm`)**: Runs a 2K sliding-window Metal tensor forward pass streaming chunk-by-chunk over the 4 frozen domain texts against `BF16` or `oQ8h`, computing exact forward KLD and `top1_agreement_pct` with low peak memory.
- **Cross-Format Alignment Gate (`< 0.005`)**: Whenever a model ships both MLX (`oQ8h` / `MLX-8bit`) and GGUF (`Q8_0`) reference checkpoints, their mutual KLD is verified to be **`< 0.005`** so MLX and GGUF quantization ladders are directly comparable on the same physical scale.

---

## 4. Layer 2 — Runtime Lossy Modifiers Audit

Model2Metal separates **lossless systems optimizations** from **numerical runtime modifiers**:

- **Lossless Optimizations (Zero Re-Measurement)**: Switching Apple Silicon chips, raising `iogpu.wired_limit_mb`, static table NVMe streaming (`os.preadv`), and exact lossless speculative rejection sampling (`DFlash2`, `MTP`, `NextN`) do **not** alter the target token distribution. They directly inherit Layer 1 `quant_quality.variants` cards with zero redundant evaluation.
- **Lossy Runtime Modifiers (Mandatory Layer 2 Gate 2 Audit)**: Any runtime switch that modifies intermediate activations, KV caches, or non-expert weights must pass an isolated same-weight A/B delta audit (`meta.yaml -> quant_quality.runtime_modifiers`):

| Modifier ID (`V21_MODIFIER_FLOORS`) | Runtime Mechanism | Controlled A/B Audit Method | Gate 2 Pass Thresholds |
| :--- | :--- | :--- | :--- |
| **`splash_weights_auto`** | `Splash --weights auto` (dynamically quantizes non-expert BF16 layers & `lm_head` to `Q8_0`) | Same GGUF: `--weights native` vs. `--weights auto` logit KLD delta + `BFCL`/`IFEval` capability delta | `logit_kld_delta <= 0.05` · capability drop `<= 1.5 pp` (`capability_delta_pp >= -1.5`) |
| **`nvfp4_kv`** | 4-bit NVFP4 E2M1 block-16 KV cache | Same weights vs. `BF16`/`INT8` KV: logit KLD delta + `16K`/`32K` 3-Needle + `16K` IFEval check | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 90.0%` · `32K 3-Needle >= 85.0%` |
| **`tq4_kv`** | `oMLX` TurboQuant 4-bit KV cache | Same weights vs. lossless KV: logit KLD delta + `16K`/`32K` 3-Needle + `16K` IFEval check | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 85.0%` · `32K 3-Needle >= 75.0%` |
| **`q4_0_kv`** | `llama.cpp` `Q4_0` KV cache (`-ctk q4_0 -ctv q4_0`) | Same weights vs. `F16` KV: logit KLD delta + `16K`/`32K` 3-Needle retrieval | `logit_kld_delta <= 0.15` · `16K 3-Needle >= 85.0%` · `32K 3-Needle >= 75.0%` |
| **`int8_kv` / `q8_0_kv` / `tq8_kv`** | 8-bit KV cache (`INT8` / `Q8_0` / `TurboQuant 8-bit`) | Same weights vs. lossless KV: near-lossless fast verification | `logit_kld_delta <= 0.03` · `16K 3-Needle >= 95.0%` · `32K 3-Needle >= 95.0%` |
| **`bf16_to_fp16`** | Apple7/Apple8 (`M1*`/`M2*`) native `BF16 -> FP16` weight/activation execution path | Exact tensor numerical KLD delta + overflow clamping counter + `16K`/`32K` 3-Needle | `logit_kld_delta <= 0.03` · **`clamped_count == 0`** (zero FP16 overflow clamping) |

---

## 5. 4-Tier Conservative Bucket-Floor Grading (`fidelity_grade 1–4` + Gate 2 FAIL)

To prevent either metric from masking degradation in the other, `fidelity_grade` uses **conservative bucket-floor grading**:

$$\text{fidelity\_grade} = \max\!\left(\text{grade}(\text{recovery\_pct}),\ \text{grade}(\text{kld\_4domain})\right)$$

Whenever both Track A and Track B are measured, the **more conservative (higher-numbered) grade wins**. For example, a variant with `recovery_pct = 99.0%` (Grade 1) but `kld_4domain = 0.120` (Grade 3) is strictly graded **`3` (`🟡 Moderate Loss`)**, never Grade 1. `model2metal/schema.py` and `model2metal/certify.py` automatically recompute this grade and **reject any manually inflated `fidelity_grade` in CI**.

### 5.1 LLM / VLM Fidelity Grade & Gate 2 Table

| `fidelity_grade` | Badge | `recovery_pct` Condition | `kld_4domain` Condition (when local ref exists) | Hard Gate 2 Checks & Typical Usage Guidance |
| :---: | :--- | :---: | :---: | :--- |
| **`1`** | 🟢 **Near-Lossless** | `>= 98.0%` | `<= 0.030` | `8-bit`, `6-bit`, top-tier `5/4-bit`; indistinguishable from full precision across all workloads |
| **`2`** | 🟢 **High Fidelity** | `93.0% – 97.9%` | `0.031 – 0.080` | Mainstream `4-bit`, strong `3-bit`; reliable daily driver for coding, tool calling, and deep reasoning |
| **`3`** | 🟡 **Moderate Loss** | `83.0% – 92.9%` | `0.081 – 0.180` | Dynamic `2-bit` (`UD-Q2_K_XL`, `UD-IQ2_XXS`); solid for chat, summarization, and light coding; complex agent schemas may show occasional edge-case errors |
| **`4`** | 🟠 **Noticeable Loss** | `72.0% – 82.9%` | `0.181 – 0.350` | Extreme `2-bit` / `<2-bit` (`UD-IQ1_M`); low-RAM exploration only; not recommended for strict JSON tool chains or production coding |
| **`FAIL`** | ❌ **FAIL** *(CI Blocked)* | `< 72.0%` or `min_dim_recovery_pct < 55.0%` | `> 0.350` | Also fails on `ngram_loop_rate > 2.0%`, non-thinking `truncation_rate_pct > 2.0%`, or deep-CoT `non_thinking_truncation_rate_pct > 2.0%` / `truncation_rate_pct > 6.0%`; **hard-blocked from public registry admission** |

### 5.2 Transparent Special Regimes (Zero Fabrication Policy)

1. **`kld_fastpass` (Near-Lossless 8-Bit Secondary Tier)**:
   - If an `8-bit` checkpoint (`oQ8h`, `MLX-8bit`, `Q8_0`) **is** the model's highest local reference, it runs all `841` items as the `100.0%` denominator (`ref_kind: "local_q8"`).
   - If a model already has a local `BF16` reference (`ref_kind: "local_bf16"`) and a secondary `8-bit` variant measures **`kld_4domain < 0.005`** AND **`top1_agreement_pct >= 98.5%`**, the pipeline may skip heavy `LiveCodeBench` + `MATH/GPQA` reruns and run fast `BFCL + IFEval` format-drift checks instead, explicitly labeling `eval_mode: "kld_fastpass"`. Unmeasured dimensions remain `null` and are **never fabricated**.
2. **Cloud `official_api` Full-Precision Pinning (Giant Models `>256 GB`)**:
   - For frontier MoE checkpoints whose unquantized weights exceed 256 GB unified memory (e.g., `552B–816B` models), the exact same frozen `841` items are evaluated once against a verified full-precision (`BF16`/`FP16`/`FP8`) API baseline (`ref_kind: "official_api"`, recording `ref_api_model`, `ref_provider`, and `ref_date`).
   - **Mandatory OpenRouter Quantization Guardrail**: Default price-based routing on OpenRouter can silently serve `fp4` / `nvfp4` / `mxfp4` endpoints, which would corrupt a `100.0%` denominator and artificially inflate local quantization recovery. `runner_api.py` automatically detects OpenRouter URLs and strictly injects:
     ```json
     "provider": {
       "quantizations": ["bf16", "fp16", "fp8"],
       "allow_fallbacks": false
     }
     ```
     and logs the actual responding `provider` string in every raw JSONL receipt.
3. **`none_absolute_only` Honest Degradation**:
   - When no verified `BF16`/`FP16`/`FP8` reference checkpoint or cloud API is reachable (for example, an ultra-new 800B+ release where public clouds only expose unverified or `FP4` endpoints), the entry declares `ref_kind: "none_absolute_only"` and `eval_mode: "absolute_only"`.
   - It publishes the 4-dimension absolute mean (`abs_score_pct`) and per-dimension pass rates, checks `truncation_rate_pct` and `ngram_loop_rate <= 2.0%`, and **never fabricates `recovery_pct`**. Once a verified full-precision baseline becomes available, running the denominator once upgrades the card in place.
4. **Community Fine-Tune Derivative Disclosure (`fine_tune_derivative: true`)**:
   - When an admitted community quantization is built from a fine-tuned / abliterated derivative checkpoint rather than the vanilla upstream weights, it MUST explicitly set `fine_tune_derivative: true`, declare a non-empty `derivative_base`, and provide a clear `summary` disclosure.
   - Its cross-base `kld_4domain` against the vanilla reference is recorded transparently for audit without triggering the vanilla-base `0.350` KLD cliff; its `fidelity_grade` is conservatively capped at **`>= 3` (`max(3, grade_from_recovery)`)** so a fine-tune derivative never sits at Grade 1–2 alongside vanilla weights; and on thinking-enabled runs with `ngram_loop_rate == 0.0`, `non_thinking_truncation_rate_pct <= 3.0%` (with `truncation_rate_pct <= 6.0%`) is permitted. Normal vanilla variants cannot invoke this path or bypass `kld_4domain <= 0.350` / `non_thinking_truncation_rate_pct <= 2.0%`.

---

## 6. Image & Video Modality Standard (`SSIM` + `LPIPS`)

Generative image and video models retain the peer-reviewed perceptual metrics **`SSIM`** (Wang et al. 2004, `11x11` Gaussian window structural similarity) and **`LPIPS`** (Zhang et al. 2018 AlexNet perceptual distance) measured against lossless `BF16` reference renders at fixed `seed = 42`, upgraded from `3` prompts to expanded frozen visual stress-test suites:

- **Image Suite (`10` Frozen Prompts, `media_prompts/image_10_prompts.jsonl`, `seed = 42`)**:
  `img_01_portrait_skin_hands`, `img_02_bilingual_typography`, `img_03_architectural_perspective`, `img_04_glass_metal_reflections`, `img_05_low_light_night`, `img_06_complex_multi_object`, `img_07_natural_landscape_texture`, `img_08_macro_micro_details`, `img_09_stylized_illustration`, `img_10_hdr_cinematic_motion`.
- **Video Suite (`5` Frozen Prompts, `media_prompts/video_5_prompts.jsonl`, `seed = 42`)**:
  `vid_01_camera_motion`, `vid_02_fluid_cloth_physics`, `vid_03_human_animal_articulation`, `vid_04_night_reflections`, `vid_05_continuous_tracking_shot`.

### 6.1 Image & Video Conservative Bucket-Floor Grading

$$\text{fidelity\_grade} = \max\!\left(\text{grade}(\text{SSIM}),\ \text{grade}(\text{LPIPS})\right)$$

| `fidelity_grade` | Badge | `SSIM` Condition | `LPIPS` Condition | Guidance |
| :---: | :--- | :---: | :---: | :--- |
| **`1`** | 🟢 **Near-Lossless** | `>= 0.97` | `<= 0.04` | Indistinguishable from `BF16` at pixel and perceptual level |
| **`2`** | 🟢 **High Fidelity** | `>= 0.90` | `<= 0.10` | Clean structure, crisp typography, minor micro-texture variance |
| **`3`** | 🟡 **Moderate Loss** | `>= 0.84` | `<= 0.18` | Coherent framing and subject; noticeable fine-detail softening or lighting drift |
| **`4`** | 🟠 **Noticeable Loss** | `>= 0.80` | `<= 0.25` | Acceptable for rapid low-RAM previews; visible structural/color divergence vs. `BF16` |
| **`FAIL`** | ❌ **FAIL** *(CI Blocked)* | `< 0.80` | `> 0.25` | Structural collapse, artifacts, or excessive perceptual drift; blocked by Gate 2 |

---

## 7. Frozen Asset Integrity & Anti-Contamination Registry

### 7.1 Anti-Contamination Policy

To prevent public web crawlers from scraping evaluation prompts into future pretraining corpora—and to respect upstream dataset licensing (especially gated `Idavidrein/gpqa` Diamond items)—Model2Metal enforces a strict **Zero Raw Questions in Git** policy:

- The public repository (`scripts/quality_eval/manifest.py`, `docs/QUALITY_METHODOLOGY.md`, `docs/QUALITY_METHODOLOGY.zh-CN.md`) publishes **ONLY** upstream repository names, pinned Git/HuggingFace commit SHAs, stratified item counts, selection rules, and cryptographic **SHA-256 digests**.
- **Zero raw benchmark prompts, test inputs, or ground-truth answers** are committed to Git or included in documentation.
- Local evaluation runners reconstruct/fetch the exact upstream revisions locally and verify all 13 file digests against `SHA256SUMS.txt` before executing any run.

### 7.2 Complete Frozen Checksum Table (All 13 Frozen Files)

| File Path (Relative to Suite Root) | Upstream Source / Provenance | Pinned Commit SHA | Count / Tokens | License | Exact SHA-256 Digest |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dataset_manifest.json` | Model2Metal frozen manifest (IDs + hashes only) | — | `841` LLM + `4` KLD + `15` Media | CC0-1.0 / Metadata | `e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8` |
| `benchmarks/benchmarks_meta.json` | Frozen benchmark provenance & strata metadata | — | `841` total items (`seed=42`) | Metadata | `dd9c85cb3feb71c625d561dd1e34656209fe7c3c29d5996e311921ae013d0585` |
| `benchmarks/lcb_60.jsonl` | `livecodebench/code_generation_lite` (`test6.jsonl`, `release_v6`) | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `60` items (`40` M + `20` H) | CC-BY-4.0 / MIT | `50d7fbd33a0f1643813f078250a3324cfba1a1212dadbcfb1e2357c6ccc6b60c` |
| `benchmarks/bfcl_140.jsonl` | `ShishirPatil/gorilla` (`bfcl_eval/data`, BFCL v4) | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | `140` items (`5` strata) | Apache-2.0 | `6e771d9a2acb159efc62d056300de83cb9dba4bde65930783419a85d5a7f3446` |
| `benchmarks/math_gpqa_100.jsonl` | `HuggingFaceH4/MATH-500` (`test.jsonl`) + `Idavidrein/gpqa` (`gpqa_diamond.csv`) | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` / `83022cefff930aea54f654c0b282e74b9eeda5c6` | `100` items (`60` MATH + `40` GPQA) | MIT + CC-BY-4.0 (gated) | `1331d7ecd05503f23f91eb5b371cd9898e6f38cbccbe8a14ea093d0eca670108` |
| `benchmarks/ifeval_541.jsonl` | `google/IFEval` (`ifeval_input_data.jsonl`) | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `541` items (`834` constraints) | Apache-2.0 | `ea5afd5e04c16032272cf3358aa0845bc1e51df2b4b4924730d3b1e5087b9010` |
| `kld_corpus/kld_corpus_meta.json` | `M2M-KLD-16K v2.1` corpus manifest & stats | — | `16,509` `o200k_base` tok | CC0-1.0 | `4539cd91e1f247c87f30740bf1f37f036ea2769b650b3130ee9a55e81ae27b88` |
| `kld_corpus/kld_en.txt` | Original English technical/scientific prose | — | `4,042` `o200k_base` tok | CC0-1.0 | `456db66ee06bbbb013054e7a5fd76ebe585f9ff4a807ac88dfcfd3dbcb432223` |
| `kld_corpus/kld_zh.txt` | Original Chinese technical/reasoning prose | — | `4,203` `o200k_base` tok | CC0-1.0 | `fc0ccf193993e39b1abecf82ea0d0b5582d7e5de715fcf0663e4cdc8bd018006` |
| `kld_corpus/kld_code.txt` | Original Python/Rust/TS/Swift/MSL code | — | `4,204` `o200k_base` tok | CC0-1.0 | `1b77eeedf17c6e37fe84cfaf52453d1d9091a281534e300e48e20dde6961c101` |
| `kld_corpus/kld_tool.txt` | Original JSON Schema tool calls & Git diffs | — | `4,060` `o200k_base` tok | CC0-1.0 | `ec99826ab65db5e70773444713183b7e3566c61e22155ef0931842c7c9cbadbe` |
| `media_prompts/image_10_prompts.jsonl` | Original `10`-category visual stress suite (`seed=42`) | — | `10` prompts | CC0-1.0 | `37cdf9952c375301a1d3f7df129f1c562fa4122a13bbe46d982c2d39233006ab` |
| `media_prompts/video_5_prompts.jsonl` | Original `5`-category motion/physics suite (`seed=42`) | — | `5` prompts | CC0-1.0 | `8b67e81c9151f752e5786d33eab02ef7910a821512f35f4b79036d20957c2a81` |

---

## 8. Community One-Command Reproduction

Any researcher or contributor can reproduce Model2Metal `v2.1` offline fidelity numbers end-to-end using `scripts/eval_quant_quality.py` against a local `M2M-QSuite v2.1` directory (`M2M_QSUITE_DIR` or `~/.cache/model2metal/datasets/m2m_qsuite_v21`):

```bash
export M2M_QSUITE_DIR="${M2M_QSUITE_DIR:-$HOME/.cache/model2metal/datasets/m2m_qsuite_v21}"

# 1. Cryptographically verify all 13 frozen suite files & item counts
python3 scripts/eval_quant_quality.py verify-suite \
  --suite-dir "$M2M_QSUITE_DIR"

# 2. Run concurrent 841-prompt inference with per-item JSONL crash-resume
#    (Automatic OpenRouter BF16/FP16/FP8 provider pinning when calling openrouter.ai)
python3 scripts/eval_quant_quality.py eval-suite \
  --suite-dir "$M2M_QSUITE_DIR" \
  --api-url http://127.0.0.1:8000/v1 \
  --model-id qwen4-35b-a3b \
  --concurrency 4 \
  --output-jsonl ./runs/cand_predictions.jsonl

# 3. Deterministic programmatic scoring (LCB sandbox + BFCL AST + MATH/GPQA + IFEval strict)
python3 scripts/eval_quant_quality.py score-suite \
  --suite-dir "$M2M_QSUITE_DIR" \
  --predictions-jsonl ./runs/cand_predictions.jsonl \
  --out-json ./runs/cand_scores.json

# 4. Run 16K 4-domain KLD + Top-1 token agreement (GGUF via llama.cpp OR MLX via Metal tensors)
python3 scripts/eval_quant_quality.py eval-kld \
  --backend gguf \
  --suite-dir "$M2M_QSUITE_DIR" \
  --llama-bin-dir ./llama-bin \
  --ref-model ./weights/ref-q8_0.gguf \
  --cand-model ./weights/cand-ud-iq2_xxs.gguf \
  --out-json ./runs/cand_kld.json

python3 scripts/eval_quant_quality.py eval-kld \
  --backend mlx \
  --suite-dir "$M2M_QSUITE_DIR" \
  --ref-model mlx-community/Qwen4-35B-A3B-oQ8h \
  --cand-model mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --out-json ./runs/cand_mlx_kld.json

# 5. Image (10-prompt) / Video (5-prompt) SSIM + LPIPS evaluation against BF16 renders
python3 scripts/eval_quant_quality.py eval-media-v21 \
  --suite-dir "$M2M_QSUITE_DIR" \
  --kind image \
  --ref-dir ./renders/bf16 \
  --cand-dir ./renders/mlx-4bit \
  --out-json ./runs/media_scores.json

# 6. Aggregate candidate + reference scores + KLD into sanitized v2.1 results JSON
python3 scripts/eval_quant_quality.py summarize-v21 \
  --slug qwen4-35b-a3b \
  --variant-id ud-iq2-xxs \
  --precision-tier 2bit \
  --quantization "GGUF UD-IQ2_XXS" \
  --eval-engine llama.cpp \
  --ref-kind local_q8 \
  --cand-scores-json ./runs/cand_scores.json \
  --ref-scores-json ./runs/ref_scores.json \
  --kld-json ./runs/cand_kld.json \
  --out-json ./runs/v21_results.json

# 7. Atomically validate, sanitize, and write into models/<cat>/<slug>/meta.yaml
python3 scripts/eval_quant_quality.py apply-results \
  --results-json ./runs/v21_results.json \
  --repo-root .

# 8. Strict full-repository Gate 2 coverage & leaderboard sync check
python3 scripts/eval_quant_quality.py audit-coverage --repo-root . --strict
python3 scripts/build_leaderboard.py --check
python3 scripts/validate_repo.py
```

> **Note on Reproducibility Variance**: Track B (`kld_4domain`, `top1_agreement_pct`) is strictly deterministic (`0` sampling variance on identical weights and tokenizer). Track A (`recovery_pct`) uses `temperature = 0.0` and `seed = 42`; minor floating-point tie-break variance across Metal GPU families or library versions stays bounded inside the reported 95% Wilson confidence interval (`±1.2%–1.8%`).
