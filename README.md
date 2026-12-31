# Model2Metal

See what your Mac can run, reproduce the benchmarks, and beat the results.

**[Check my Mac](https://model2metal.dev/?utm_source=github&utm_medium=readme_hero#picker) · [Find a model](https://model2metal.dev/models/?utm_source=github&utm_medium=readme_hero) · [Choose a Mac](https://model2metal.dev/mac/?utm_source=github&utm_medium=readme_hero) · [Research](https://model2metal.dev/guides/?utm_source=github&utm_medium=readme_hero) · [Quick start](https://model2metal.dev/mcp/?utm_source=github&utm_medium=readme_hero)**

**Star** for easy access to new benchmarks, engine improvements and buying advice. Choose **Watch → Custom → Releases** for release notifications.

English · [简体中文](README.zh-CN.md)

<!-- M2M:WHATS_NEW:START -->
### Qwen4-35B-A3B

| Mac | Decode | Method | Tested |
| --- | ---: | --- | --- |
| M4 · 16 GB | [55.7 tok/s](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-8382462133851edfb797e702) | v1.1 average | 2026-12-11 |
| M4 · 24 GB | [68.6 tok/s](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-cab0ded98cfff5705379073b) | v1.0 peak | 2026-12-09 |
| M5 Ultra · 256 GB | [345.4 tok/s](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=readme_table#result-45bc4b92a32b446c1d523698) | v1.0 peak | 2026-12-08 |

Peak and average speeds are not directly comparable. Select a speed to inspect that run.

### Latest tests

- **`2026-12-30` · Apple M5 Ultra · 96 GB** (*50 configs across 14 models*): [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) **676.9 tok/s** v2.0 (1.82×) *(+13 more models)*
- **`2026-12-24` · Apple M6 · 24 GB** (*31 configs across 12 models*): [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m6-24g-splash-mlx-4bit-noane-32k.yaml) **122.5 tok/s** v2.0 (2.04×) *(+11 more models)*
- **`2026-12-23` · Apple M4 Max · 128 GB** (*39 configs across 15 models*): [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) **349.3 tok/s** v2.0 (3.64×) *(+14 more models)*

> Auto-updated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` · Explore full records in **[MATRIX.md](MATRIX.md)** · **[LEADERBOARD.md](LEADERBOARD.md)** · **[CONTRIBUTORS.md](CONTRIBUTORS.md)**.
<!-- M2M:WHATS_NEW:END -->

## Apply tuned settings on your Mac

1. [Find your Mac and model](https://model2metal.dev/models/?utm_source=github&utm_medium=readme_apply) and choose **Apply** on a tested result.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sign in. For an AI assistant, paste the MCP configuration into its private settings, restart the service and send only the separate prompt. Without an AI client, select **Terminal**, run the copied command and enter your key when prompted. Keep both the key and the configuration out of chat.
3. Review system requirements, free space and download size before confirming. Check for a useful reply or a playable sample after launch.

[Terminal and setup help](docs/QUICKSTART.md) · [Matrix](MATRIX.md) · [Leaderboard](LEADERBOARD.md)

[Submit a benchmark](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=submit-benchmark.yml) · [Request hardware](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=request-mac-hardware.yml) · [Request a model](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=request-model.yml) · [Beat this speed](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=beat-this-speed.yml)

Community results await reproduction. Only results verified on hardware by Pomavia Lab enter the [permanent ledger](CONTRIBUTORS.md).

## Research & Guides

<!-- M2M:GUIDES:START -->
Bare-metal research studies built from **13 verified Apple Silicon Macs**, **18 models**, and **391 configs** — browse all studies on **[Model2Metal Research](https://model2metal.dev/guides/?utm_source=github&utm_medium=readme_guides)**:

- **[Mac Local LLM Guide (16 GB–256 GB)](https://model2metal.dev/guides/mac-local-llm-guide/?utm_source=github&utm_medium=readme_guides)** — Unified memory sizing across verified 16 GB to 256 GB Macs, zero-swap limits, bandwidth scaling, and quantization trade-offs.
- **[Apple Silicon Local AI Engines Compared](https://model2metal.dev/guides/mac-llm-engines-comparison/?utm_source=github&utm_medium=readme_guides)** — Cold-cache comparison of oMLX, Splash, llama.cpp, mlx-lm, Ollama, LM Studio, mflux, and Draw Things across LLM, image, and video workloads.
- **[Apple Silicon LLM Optimization & Tuning](https://model2metal.dev/guides/apple-silicon-llm-tuning/?utm_source=github&utm_medium=readme_guides)** — Bandwidth roofline math, wired memory limits, KV cache compression, quality gates, and speculative decoding.
- **[Mac Buying Guide for Local AI](https://model2metal.dev/guides/mac-m4-m4-pro-buying-guide/?utm_source=github&utm_medium=readme_guides)** — Measured buying data comparing 16 GB vs. 24 GB, M4 / M4 Pro / M4 Max / M6, M1/M2 Max, and M5 Ultra configurations.
<!-- M2M:GUIDES:END -->

<!-- M2M:BADGES:START -->
[![Website](https://img.shields.io/badge/Website-model2metal.dev-0ea5e9.svg)](https://model2metal.dev/?utm_source=github&utm_medium=readme_hero)
[![CI](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml/badge.svg)](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml)
[![Verification Lab](https://img.shields.io/badge/Hardware_Lab-Pomavia_Lab-10b981.svg)](https://pomavia.com)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)
[![Models](https://img.shields.io/badge/Models-18_Frontier_Models-brightgreen.svg)](LEADERBOARD.md)
[![Profiles](https://img.shields.io/badge/Pomavia_Verified-391_Configs-orange.svg)](CONTRIBUTORS.md)
[![Hardware](https://img.shields.io/badge/Verified_Macs-13_Mac_Tiers-8b5cf6.svg)](MATRIX.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-ff69b4.svg)](CONTRIBUTING.md)
<!-- M2M:BADGES:END -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/hero-attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/hero-attribution-waterfall-light.svg" />
    <img alt="Model2Metal Stepwise Optimization Attribution Waterfall & Apple Silicon Roofline Telemetry" src="docs/charts/hero-attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/hero-silicon-scaling-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/hero-silicon-scaling-light.svg" />
    <img alt="Qwen4-35B-A3B Cross-Silicon Scaling Across 8 Verified Apple Silicon Mac Tiers" src="docs/charts/hero-silicon-scaling-light.svg" width="100%" />
  </picture>
</p>

> ### 🛠️ **Have a Faster Metal/GGUF/MLX Recipe? Submit Once → Free 8-Mac Bare-Metal Lab Reproduction & Signed Datasheet**
>
> Most Metal, GGUF, and MLX hackers only have **1 personal Mac** on their desk. Submit your reproducible engine recipe, quantization config, runtime Python hook, weight-surgery script, or Metal/C++ `.patch` — **[Pomavia Lab](https://pomavia.com)** reproduces validated breakthroughs **for free across 8+ physical Apple Silicon hardware tiers** (`M4 16GB` → `M6 16GB` → `M4 / M4 Pro 24GB` → `M2 Max 32GB` → `M4 Max 36GB` → `M1 Max 64GB` → `M5 Ultra 256GB`) under cold-cache, zero-swap `m2m bench` auditing:
> - **Low-Friction 5-Minute Entry**: Run `m2m bench ... --mode quick` + `m2m certify --profile` locally and compete fairly inside your **4D Track** `(chip_family, ram_gb, precision_tier, requires_sudo)`.
> - **Signed Lab Datasheet & Permanent Attribution**: Receive `verified_by: Pomavia Lab`, auto-generated vector telemetry datasheets, and permanent `@contributor` credit in **[CONTRIBUTORS.md](CONTRIBUTORS.md)**, **[LEADERBOARD.md](LEADERBOARD.md)**, and **[model2metal.dev](https://model2metal.dev/?utm_source=github&utm_medium=readme_hero)**.
> - 👉 **[Submit Your Recipe or Patch (`CONTRIBUTING.md`)](CONTRIBUTING.md)** · **[Read the `M2M-OCP` v2 Five-Gate Certification Spec (`docs/OPTIMIZATION_AND_CERTIFICATION.md`)](docs/OPTIMIZATION_AND_CERTIFICATION.md)**

---

## Why Model2Metal?

Apple Silicon optimization knowledge is scattered across hundreds of Reddit threads, Discord messages, and outdated M1–M3 blog posts. Worse, many old tricks **actively hurt performance on M4/M5** (for example, Dual-ANE prefill is up to **57% slower** than M5 `Q4A8` GPU prefill, and blind KV quantization slows down MLA/GDN models by **10%–38%**).

**Model2Metal** is an executable, model-centric open-source registry where **every frontier model gets its own directory** containing:
- **Verified hardware profiles (`profiles/*.yaml`)** — exact engine flags, one-click `omlx-recipe` strings, `Splash` / `Draw Things` / `llama-server` / `mflux` / `diffusers` commands, peak wired memory, and quality-check proof.
- **Original Apple Silicon patches (`model2metal/patches/`)** — drop-in Python fixes for real macOS Metal/MPS blockers (like the `MPSGraph INT_MAX` crash in `pi-H3 1.5`, 95 KB online AdaLN rank-8 folding that saves **26 GB RAM**, and the 2-line `kv_roll.py` fix that restores **+71.6%** 64K speed).
- **One CLI (`m2m`)** — detect your Mac's chip & RAM, recommend models that fit, inspect recipes, tune `iogpu.wired_limit_mb`, and validate community PRs.

---

## Operating Model: Community Submission + Pomavia Lab Verification

Model2Metal runs on a strict **Community Submission + Hardware Lab Verification** workflow so every benchmark is zero-hype, hardware-reproducible, and fairly credited:

1. **Community Submission (`m2m challenge` / PR / Issue)**: Developers submit optimization recipes, quantization configs, or 4-tier code/kernel patches (`Engine Recipe` · `python-hook` · `weight-surgery` · `metal-kernel / git-diff`). Even if you don't own a 256 GB or 512 GB Mac Studio, you can submit recipes or patches for lab verification.
2. **Pomavia Lab Bare-Metal Reproduction**: **[Pomavia Lab](https://pomavia.com)** serves as the official bare-metal Apple Silicon testing lab for Model2Metal. Every accepted submission is reproduced on physical Apple Silicon hardware (`cold-cache`, `vm_stat` wired RAM audit, `iostat` NVMe swap verification, and mandatory `3/3` output quality checks).
3. **Permanent Record & Attribution**: Once reproduced by Pomavia Lab, both the verified benchmark result (`verified_by: Pomavia Lab`) and the submitting developer's `@contributor` handle are **permanently recorded** in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), [`LEADERBOARD.md`](LEADERBOARD.md), `models/*/*/profiles/*.yaml`, and [model2metal.dev](https://model2metal.dev/?utm_source=github&utm_medium=readme_hero) — even if a later breakthrough sets an even faster record.

---

## Headline Results (Bare-Metal Verified by Pomavia Lab)

<!-- M2M:HEADLINES:START -->
### 1. Mainstream 24 GB Macs (Apple M4 Pro · 24 GB vs. Apple M4 · 24 GB — All 9 Runnable Models Zero-Swap, 50 Configs)

#### 1.1 24 GB Frontier LLMs (Zero `sudo` · Zero NVMe Swap)

| Model | Winning 24 GB Engine & Strategy | M4 Pro · 24 GB (273 GB/s) | M4 · 24 GB (120 GB/s) | Max vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-IQ3_XXS + DFlash2` | [**202.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) *(B4: 228)* | [**130.5 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-24g-splash-ud-q2-k-xl-bf16state.yaml) *(B4: 140)* | **3.98×** | 16.4–17.6 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-IQ3_XXS + incoai/Qwen…` | [**110.8 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml) *(B4: 179)* | [**68.6 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-24g-splash-ud-iq3-xxs-ctx16k.yaml) *(B4: 107)* | **2.46×** | 18.6–18.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `3-bit` · Splash v1.8.0 · `GGUF UD-Q3_K_XL + DFlash2` | [**92.3 tok/s**](models/llm/inkling-2-mini/profiles/m4-pro-24g-splash-ud-q3-k-xl.yaml) *(B4: 124)* | [**56.1 tok/s**](models/llm/inkling-2-mini/profiles/m4-24g-splash-ud-q3-k-xl.yaml) *(B4: 73)* | **4.71×** | 18.8–18.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `3-bit` · Splash v1.8.0 · `GGUF UD-Q3_K_XL + DFlash2` | [**40.0 tok/s**](models/llm/qwen3.8-27b/profiles/m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml) *(B4: 50)* | [**25.4 tok/s**](models/llm/qwen3.8-27b/profiles/m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) *(B4: 29)* | **4.03×** | 19.0–19.1 GB |

#### 1.2 24 GB Image & Video Generation (Zero-Swap · Visually Verified)

| Model | Modality | Winning 24 GB Engine & Strategy | M4 Pro · 24 GB | M4 · 24 GB | Max vs Stock | Peak Wired |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | [**20.12s**](models/image/flux2-klein-4b/profiles/m4-pro-24g-draw-things-i8x.yaml) | [**26.61s**](models/image/flux2-klein-4b/profiles/m4-24g-draw-things-i8x.yaml) | **2.46×** | 6.0–6.2 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | [**49.83s**](models/image/z-image-turbo/profiles/m4-pro-24g-draw-things-i8x.yaml) | [**64.05s**](models/image/z-image-turbo/profiles/m4-24g-draw-things-i8x.yaml) | **3.25×** | 6.9–7.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `4-bit` · mflux 0.24.0 + M2M 2-Stage Component-Evict · `MLX 4-bit (Zero-Swap 2-Stage)` | [**59.11s**](models/image/flux2-klein-9b/profiles/m4-pro-24g-mflux-2stage-4bit.yaml) | [**102.6s**](models/image/flux2-klein-9b/profiles/m4-24g-mflux-2stage-8bit.yaml) | **4.06×** | 6.8–7.5 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `4-bit` · mflux 0.24.0 + M2M 2-Stage TE-Evict · `MLX 4-bit Turbo 8-step` | [**102.3s**](models/image/qwen-image-2.1/profiles/m4-pro-24g-mflux-2stage-turbo-4bit.yaml) | [**174.1s**](models/image/qwen-image-2.1/profiles/m4-24g-mflux-2stage-turbo-8bit.yaml) | **1.11×** | 12.8–16.2 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `4-bit` · Native MLX 0.32.5 · `MLX 4-bit Fused Dual-LoRA DiT` | [**730.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-pro-24g-mlx4-seq-480p-49f.yaml) | [**1268.5s**](models/video/wan2.2-t2v-a14b/profiles/m4-24g-mlx4-seq-480p-49f.yaml) | **2.60×** | 11.3–13.4 GB |

### 2. Flagship Workstation (Apple M5 Ultra · 256 GB — Pure-RAM & >256 GB Hybrid SSD, 35 Configs)

#### 2.1 256 GB Frontier LLMs (Up to 552B / 753B / 816B)

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc1 · `MLX 4-bit` | **11,041.1** (@4K) | [**449.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) *(+1)* | 64K: `332.1` | **2.75× vs Stock** · `+70% Pure Opt` | 31.5 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4e-MTP` | **10,744.1** (@4K) | [**345.4 tok/s**](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq4e-dflash2.yaml) *(+2)* | 64K: `274.8` | **1.74× vs Stock** · `+27% Pure Opt` | 42.8 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4e-MTP (4-bit)` | **6,189.4** (@4K) | [**171.8 tok/s**](models/llm/inkling-2-mini/profiles/m5-ultra-256g-oq4e-mtp.yaml) | 64K: `141.8` | **3.69× vs Stock** · `+67% Pure Opt` | 30.8 GB |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | `4-bit` · oMLX 0.8.3 · `MLX 4-bit + MTP` | **2,374.0** (@4K) | [**168.1 tok/s**](models/llm/glm-5.3-flash/profiles/m5-ultra-256g-4bit-mtp.yaml) | 128K: `155.9` | **2.36× vs Stock** · `+41% Pure Opt` | 195.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc1 · `MLX 4-bit` | **2,788.3** (@4K) | [**154.5 tok/s**](models/llm/qwen3.8-27b/profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) *(+1)* | 64K: `124.1` | **3.04× vs Stock** · `+197% Pure Opt` | 31.7 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `8-bit` · oMLX 0.8.6rc1 · `oQ8e-MTP (8-bit gs=64)` | **5,069.0** (@4K) | [**145.5 tok/s**](models/llm/qwen3.8-flash-next/profiles/m5-ultra-256g-oq8e-mtp.yaml) | 128K: `92.3` | **3.48× vs Stock** · `+9% Pure Opt` | 209.8 GB |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | `2-bit` · oMLX 0.8.3 · `oQ2.5e-MTP (~2.5-bit)` | **1,547.0** (@4K) | [**108.2 tok/s**](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-oq25e-mtp.yaml) *(+1)* | — | **1.97× vs Stock** · `+28% Pure Opt` | 223.0 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `4-bit` · oMLX 0.8.6rc1 · `oQ4h-MTP (4-bit)` | **2,503.0** (@4K) | [**78.2 tok/s**](models/llm/hy4-flash/profiles/m5-ultra-256g-oq4h-mtp.yaml) | 128K: `66.3` | **1.69× vs Stock** · `+1% Pure Opt` | 143.5 GB |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | `2-bit` · llama.cpp b13056 · `GGUF UD-IQ2_M` | **318.9** (@4K) | [**46.8 tok/s**](models/llm/glm-5.3/profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) | 32K: `22.9` | **31.2× vs Stock** · `+69% Pure Opt` | 252.8 GB |
| [**Muse-Spark-Open-816B-A42B**](models/llm/muse-spark-open-816b/) | `2-bit` · llama.cpp b12991 · `GGUF UD-IQ2_XXS (2.06 bpw)` | **711.9** (@4K) | [**30.5 tok/s**](models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) | 80K: `24.1` | **1.33× vs Stock** · `+3% Pure Opt` | 226.0 GB |

#### 2.2 256 GB Image & Video Generation (Incl. 128 GB Offload Unlocks)

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` (4-step) | [**2.04s**](models/image/flux2-klein-4b/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) | **1.18× vs Stock** · `+1% Pure Opt` | 25.0 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` (4-step) | [**3.66s**](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mflux-8bit.yaml) *(+1)* | **2.46× vs Stock** · `+56% Pure Opt` | 30.0 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · mflux 0.24.0 Resident Warm · `MLX 8-bit (Turbo 8-step)` | `1024x1024` (8-step) | [**5.00s**](models/image/qwen-image-2.1/profiles/m5-ultra-256g-turbo-8bit.yaml) *(+1)* | **5.32× vs Stock** · `+224% Pure Opt` | 39.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · mflux 0.24.0 · `MLX 8-bit` | `1024x1024` (8-step) | [**5.44s**](models/image/z-image-turbo/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) *(+1)* | **1.64× vs Stock** · `+6% Pure Opt` | 46.0 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `BF16/FP16` · diffusers 0.43.0 + torch 2.15.0 · `BF16` | `2048x2048` (6-step) | [**13.18s**](models/image/minimax-h3-image/profiles/m5-ultra-256g-mps-bf16-2k.yaml) *(+1)* | **1.19× vs Stock** · `+11% Pure Opt` | 145.7 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `BF16/FP16` · diffusers 0.43.0 + torch 2.15.0 · `BF16 DiT + BF16 VAE + lightx2v 4-…` | `832x480` · 5.06s (4-step) | [**82.50s**](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) *(+5)* | **21.4× vs Stock** · `+923% Pure Opt` | 90.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `BF16/FP16` · diffusers 0.43.0 + LakonLab + Model2Metal MPS patches · `BF16 + Online Rank-8 AdaLN Fold +…` | `1344x768` · 5.17s (4-step) | [**162.2s**](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) *(+4)* | **13.8× vs Stock** · `+21% Pure Opt` | 147.5 GB |

### 3. Verified Tier (Apple M4 Max · 128 GB — 39 Configs)

#### 3.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **2,453.2** (@4K) | [**349.3 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `187.9` | **3.64× vs Stock** · `+37% Pure Opt` | 29.0 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **2,034.4** (@4K) | [**214.3 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-max-128g-splash-ud-iq4-xs-bf16-64k.yaml) *(+3)* | 64K: `267.0` | **2.77× vs Stock** · `+33% Pure Opt` | 30.3 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `8-bit` · oMLX 0.8.8 · `MLX 8-bit + Native Online Q8 DFla…` | **1,440.9** (@4K) | [**124.7 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-max-128g-omlx-8bit-dflash-q8-bf16-64k.yaml) *(+1)* | 64K: `63.7` | **1.37× vs Stock** · `+9% Pure Opt` | 36.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.8 · `oQ4e-MTP + incoai DFlash2 Q8` | **1,083.7** (@4K) | [**119.6 tok/s**](models/llm/inkling-2-mini/profiles/m4-max-128g-omlx-oq4e-dflash2-bf16-64k.yaml) *(+1)* | 64K: `87.3` | **6.27× vs Stock** · `+58% Pure Opt` | 30.0 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **985.8** (@4K) | [**109.3 tok/s**](models/llm/qwen3.8-flash-next/profiles/m4-max-128g-splash-ud-q4-k-xl-bf16-64k.yaml) | 64K: `138.2` | **2.56× vs Stock** · `+22% Pure Opt` | 94.7 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **540.6** (@4K) | [**85.4 tok/s**](models/llm/qwen3.8-27b/profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `73.4` | **3.72× vs Stock** · `+11% Pure Opt` | 35.2 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `4-bit` · llama.cpp + AngelSlim HY4 Metal Patch · `GGUF Q4_K_M + Built-in MTP K=2` | **313.5** (@4K) | [**44.8 tok/s**](models/llm/hy4-flash/profiles/m4-max-128g-llamacpp-q4-k-m-mtp2-64k.yaml) | 64K: `48.2` | **1.62× vs Stock** · `+58% Pure Opt` | 108.9 GB |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | `2-bit` · llama.cpp b13597 · `GGUF UD-Q2_K_XL + Built-in MTP` | **195.8** (@4K) | [**29.0 tok/s**](models/llm/glm-5.3-flash/profiles/m4-max-128g-llamacpp-ud-q2-k-xl-mtp-32k.yaml) | 32K: `33.2` | **1.09× vs Stock** · `-1% Pure Opt` | 114.2 GB |

#### 3.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**11.31s**](models/image/flux2-klein-4b/profiles/m4-max-128g-mflux-bf16.yaml) *(+1)* | **1.01× vs Stock** · `+40% Pure Opt` | 18.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**22.90s**](models/image/flux2-klein-9b/profiles/m4-max-128g-mflux-bf16.yaml) *(+1)* | **1.02× vs Stock** · `+5% Pure Opt` | 26.9 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**26.52s**](models/image/z-image-turbo/profiles/m4-max-128g-draw-things-i8x.yaml) *(+1)* | **1.47× vs Stock** · `+37% Pure Opt` | 9.6 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.59s**](models/image/qwen-image-2.1/profiles/m4-max-128g-draw-things-i8x.yaml) *(+1)* | **1.35× vs Stock** · `+25% Pure Opt` | 18.4 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `1024x1024` (6-step) | [**32.13s**](models/image/minimax-h3-image/profiles/m4-max-128g-draw-things-i8x-1k.yaml) *(+3)* | **6.48× vs Stock** | 19.5 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**189.5s**](models/video/minimax-h3/profiles/m4-max-128g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **11.8× vs Stock** | 17.0 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**228.1s**](models/video/wan2.2-t2v-a14b/profiles/m4-max-128g-draw-things-i8x-448p-49f.yaml) *(+7)* | **1.54× vs Stock** · `+33% Pure Opt` | 12.9 GB |

### 4. Verified Tier (Apple M5 Ultra · 96 GB — 50 Configs)

#### 4.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **20,034.1** (@4K) | [**676.9 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) *(+2)* | 128K: `404.8` | **1.82× vs Stock** · `+39% Pure Opt` | 42.7 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **11,288.5** (@4K) | [**393.1 tok/s**](models/llm/qwen4-35b-a3b/profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m.yaml) *(+3)* | 128K: `410.6` | **1.81× vs Stock** · `+28% Pure Opt` | 79.9 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `6-bit` · oMLX 0.8.8 · `MLX 6-bit + z-lab DFlash Q4` | **8,311.0** (@4K) | [**242.8 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-96g-omlx-mlx6-dflash-q4-256k.yaml) *(+3)* | 128K: `73.4` | **1.80× vs Stock** · `+11% Pure Opt` | 45.5 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.1 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **8,578.6** (@4K) | [**233.4 tok/s**](models/llm/inkling-2-mini/profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k.yaml) *(+2)* | 128K: `259.9` | **1.28× vs Stock** | 69.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **3,561.9** (@4K) | [**226.8 tok/s**](models/llm/qwen3.8-27b/profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) *(+2)* | 128K: `283.5` | **2.15× vs Stock** | 66.2 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **5,551.0** (@4K) | [**218.8 tok/s**](models/llm/qwen3.8-flash-next/profiles/m5-ultra-96g-splash-ud-iq4-xs-bf16-128k.yaml) *(+3)* | 128K: `401.2` | **3.29× vs Stock** · `+186% Pure Opt` | 83.7 GB |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `2-bit` · llama.cpp + AngelSlim HY4 Metal Patch · `GGUF IQ2_AH + Built-in MTP K=2` | **945.6** (@4K) | [**64.6 tok/s**](models/llm/hy4-flash/profiles/m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k.yaml) *(+1)* | 128K: `63.8` | **1.53× vs Stock** · `+50% Pure Opt` | 84.9 GB |

#### 4.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.25.0 · `BF16 100% Lossless (Resident)` | `1024x1024` (4-step) | [**2.06s**](models/image/flux2-klein-4b/profiles/m5-ultra-96g-mflux-bf16.yaml) *(+2)* | **2.34× vs Stock** | 30.1 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**3.22s**](models/image/flux2-klein-9b/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **2.12× vs Stock** · `+14% Pure Opt` | 42.4 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit Turbo` | `1024x1024` (8-step) | [**4.57s**](models/image/qwen-image-2.1/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **2.01× vs Stock** · `+15% Pure Opt` | 74.6 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (9-step) | [**4.87s**](models/image/z-image-turbo/profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) *(+2)* | **1.51× vs Stock** · `+13% Pure Opt` | 46.0 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `2048x2048` (6-step) | [**20.78s**](models/image/minimax-h3-image/profiles/m5-ultra-96g-draw-things-i8x-2k.yaml) *(+3)* | **6.19× vs Stock** · `+197% Pure Opt` | 38.5 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**37.55s**](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-96g-draw-things-i8x-448p-49f.yaml) *(+6)* | **1.59× vs Stock** · `+36% Pure Opt` | 36.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `BF16/FP16` · PyTorch 2.16.0 MPS + LakonLab pi-H3 1.5 · `BF16 100% Lossless + 95KB Rank-8…` | `1344x768` · 5.17s (2-step) | [**130.8s**](models/video/minimax-h3/profiles/m5-ultra-96g-pih3-2step-2stage-768p-5s.yaml) *(+3)* | **17.1× vs Stock** · `+61% Pure Opt` | 78.9 GB |

### 5. Verified Tier (Apple M1 Max · 64 GB — 31 Configs)

#### 5.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **874.0** (@4K) | [**101.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m1-max-64g-4bit-fp16-dflash2.yaml) *(+1)* | 32K: `60.3` | **1.98× vs Stock** · `+9% Pure Opt` | 29.3 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4h-mtp Trellis v2` | **694.0** (@4K) | [**66.1 tok/s**](models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-fp16-ple-dflash2.yaml) *(+2)* | 64K: `45.8` | **1.75× vs Stock** · `+19% Pure Opt` | 29.8 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `8-bit` · oMLX 0.8.6rc2 · `MLX 8-bit` | **529.9** (@4K) | [**48.9 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m1-max-64g-8bit-tq4-64k-m1fix.yaml) *(+1)* | 64K: `35.4` | **0.99× vs Stock** · `+7% Pure Opt` | 37.0 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4e-mtp` | **447.9** (@4K) | [**45.6 tok/s**](models/llm/inkling-2-mini/profiles/m1-max-64g-oq4e-fp16-dflash2.yaml) *(+2)* | 32K: `32.1` | **4.26× vs Stock** · `+13% Pure Opt` | 26.9 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **124.8** (@4K) | [**24.7 tok/s**](models/llm/qwen3.8-27b/profiles/m1-max-64g-4bit-fp16-dflash2.yaml) *(+1)* | 32K: `29.1` | **2.35× vs Stock** · `+31% Pure Opt` | 26.7 GB |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `2-bit` · llama.cpp b13171 · `GGUF UD-Q2_K_XL` | **226.0** (@4K) | [**24.4 tok/s**](models/llm/qwen3.8-flash-next/profiles/m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml) *(+3)* | 32K: `30.0` | **1.08× vs Stock** · `+8% Pure Opt` | 56.2 GB |

#### 5.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**23.99s**](models/image/flux2-klein-4b/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.80× vs Stock** · `+3% Pure Opt` | 11.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**50.80s**](models/image/flux2-klein-9b/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.91× vs Stock** · `+3% Pure Opt` | 10.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**56.51s**](models/image/minimax-h3-image/profiles/m1-max-64g-draw-things-i4x-1k.yaml) *(+3)* | **1.08× vs Stock** | 12.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**70.77s**](models/image/z-image-turbo/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.94× vs Stock** · `+8% Pure Opt` | 9.5 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**83.53s**](models/image/qwen-image-2.1/profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) | **1.53× vs Stock** · `+3% Pure Opt` | 18.8 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**587.5s**](models/video/wan2.2-t2v-a14b/profiles/m1-max-64g-draw-things-i8x-448p-49f.yaml) *(+3)* | **2.45× vs Stock** · `+16% Pure Opt` | 7.9 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.05s (8-step) | [**619.1s**](models/video/minimax-h3/profiles/m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **3.61× vs Stock** | 10.0 GB |

### 6. Verified Tier (Apple M4 Max · 36 GB — 32 Configs)

#### 6.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2` | **1,919.8** (@4K) | [**202.8 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+4)* | 32K: `152.6` | **2.61× vs Stock** · `+32% Pure Opt` | 28.5 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **1,533.2** (@4K) | [**135.9 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml) *(+2)* | 16K: `118.3` | **2.19× vs Stock** · `+35% Pure Opt` | 30.9 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `6-bit` · oMLX 0.8.6rc1 · `MLX 6-bit + DFlash Q4` | **1,202.3** (@4K) | [**100.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-max-36g-6bit-dflash-q4-b5-bf16kv.yaml) | 16K: `74.8` | **1.31× vs Stock** · `+17% Pure Opt` | 31.6 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2` | **995.4** (@4K) | [**88.8 tok/s**](models/llm/inkling-2-mini/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+2)* | 32K: `84.4` | **2.60× vs Stock** · `+20% Pure Opt` | 25.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash v1.8.0 · `GGUF UD-Q4_K_XL + DFlash2 + ANE F…` | **469.2** (@4K) | [**53.6 tok/s**](models/llm/qwen3.8-27b/profiles/m4-max-36g-splash-ud-q4-k-xl-ane.yaml) *(+5)* | 32K: `51.8` | **2.87× vs Stock** · `+29% Pure Opt` | 27.8 GB |

#### 6.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**12.02s**](models/image/flux2-klein-4b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **1.22× vs Stock** · `+18% Pure Opt` | 8.1 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**20.76s**](models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **8.13× vs Stock** · `+38% Pure Opt` | 10.2 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**25.89s**](models/image/z-image-turbo/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **2.42× vs Stock** · `+60% Pure Opt` | 10.1 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.97s**](models/image/qwen-image-2.1/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | **1.69× vs Stock** · `+67% Pure Opt` | 11.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `2048x2048` (6-step) | [**84.16s**](models/image/minimax-h3-image/profiles/m4-max-36g-draw-things-i4x-2k.yaml) | **1.03× vs Stock** | 13.2 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x512` · 3.06s (4-step) | [**292.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml) *(+4)* | **2.21× vs Stock** · `+30% Pure Opt` | 11.6 GB |

### 7. Verified Tier (Apple M2 Max · 32 GB — 28 Configs)

#### 7.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **1,084.2** (@4K) | [**134.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m2-max-32g-4bit-fp16-dflash2-q8.yaml) *(+2)* | 64K: `77.1` | **2.30× vs Stock** · `+31% Pure Opt` | 27.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4e-mtp` | **562.5** (@4K) | [**74.3 tok/s**](models/llm/inkling-2-mini/profiles/m2-max-32g-oq4e-fp16-dflash2-q8.yaml) *(+2)* | 32K: `48.6` | **5.94× vs Stock** · `+39% Pure Opt` | 26.8 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13304 · `GGUF UD-Q4_K_XL (FP16 KV, -np 4)` | **664.1** (@4K) | [**64.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m2-max-32g-llamacpp-ud-q4-k-xl-c4.yaml) *(+1)* | — | **1.06× vs Stock** · `+29% Pure Opt` | 21.9 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · oMLX 0.8.6rc2 · `oQ4h-mtp Trellis v2` | **532.3** (@4K) | [**63.2 tok/s**](models/llm/qwen4-35b-a3b/profiles/m2-max-32g-oq4h-bf16-ple-ss.yaml) *(+2)* | 32K: `52.7` | **1.23× vs Stock** · `+5% Pure Opt` | 28.3 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · oMLX 0.8.6rc2 · `MLX 4-bit` | **159.2** (@4K) | [**31.6 tok/s**](models/llm/qwen3.8-27b/profiles/m2-max-32g-4bit-fp16-dflash2-fixed.yaml) *(+2)* | 32K: `30.6` | **2.27× vs Stock** · `+52% Pure Opt` | 26.8 GB |

#### 7.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**18.06s**](models/image/flux2-klein-4b/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.80× vs Stock** · `+7% Pure Opt` | 11.8 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (4-step) | [**36.74s**](models/image/flux2-klein-9b/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) | **4.45× vs Stock** · `+7% Pure Opt` | 10.0 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**53.14s**](models/image/z-image-turbo/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) | **4.13× vs Stock** · `+8% Pure Opt` | 7.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 2-Stage · `BF16 Weights + Native FP16 Inner…` | `1024x1024` (8-step) | [**64.74s**](models/image/qwen-image-2.1/profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) *(+1)* | **1.48× vs Stock** · `+4% Pure Opt` | 19.6 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**64.91s**](models/image/minimax-h3-image/profiles/m2-max-32g-draw-things-i4x-1k.yaml) *(+1)* | **1.00× vs Stock** · `+7% Pure Opt` | 10.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**433.6s**](models/video/wan2.2-t2v-a14b/profiles/m2-max-32g-draw-things-i8x-448p-49f.yaml) *(+3)* | **3.17× vs Stock** · `+16% Pure Opt` | 9.0 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.05s (8-step) | [**466.3s**](models/video/minimax-h3/profiles/m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **4.79× vs Stock** | 11.3 GB |

### 8. Verified Tier (Apple M6 · 32 GB — 33 Configs)

#### 8.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.0 · `MLX 4-bit + incoai DFlash2` | **3,968.0** (@4K) | [**167.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-32g-splash-mlx-4bit-noane-64k.yaml) *(+3)* | 64K: `125.3` | **3.69× vs Stock** · `+52% Pure Opt` | 26.1 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.0 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,922.8** (@4K) | [**118.6 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-32g-splash-ud-iq4-xs-int8-64k.yaml) *(+3)* | 64K: `105.1` | **2.73× vs Stock** · `+17% Pure Opt` | 27.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.0 · `GGUF UD-Q4_K_XL + incoai DFlash2` | **1,388.7** (@4K) | [**63.9 tok/s**](models/llm/inkling-2-mini/profiles/m6-32g-splash-ud-q4-k-xl-ane-64k.yaml) *(+1)* | 64K: `82.3` | **4.79× vs Stock** · `+32% Pure Opt` | 27.3 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13559 · `GGUF UD-Q4_K_XL + MTP Draft (32K)` | **1,009.4** (@4K) | [**50.0 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-32g-llamacpp-ud-q4-k-xl-mtp.yaml) *(+1)* | 32K: `26.0` | **1.32× vs Stock** | 21.2 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `4-bit` · Splash 1.9.0 · `MLX 4-bit + incoai DFlash2` | **564.3** (@4K) | [**39.5 tok/s**](models/llm/qwen3.8-27b/profiles/m6-32g-splash-mlx-4bit-ane-64k.yaml) *(+2)* | 64K: `48.0` | **4.96× vs Stock** · `+33% Pure Opt` | 27.4 GB |

#### 8.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.25.0 · `BF16 Lossless (2-Stage TE Evict)` | `1024x1024` (4-step) | [**12.44s**](models/image/flux2-klein-4b/profiles/m6-32g-mflux-2stage-bf16.yaml) *(+1)* | **0.88× vs Stock** · `+43% Pure Opt` | 9.8 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**20.43s**](models/image/flux2-klein-9b/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **8.10× vs Stock** · `+55% Pure Opt` | 9.7 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (9-step) | [**28.79s**](models/image/z-image-turbo/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **2.20× vs Stock** · `+43% Pure Opt` | 7.8 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit Turbo` | `1024x1024` (8-step) | [**33.93s**](models/image/qwen-image-2.1/profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) *(+2)* | **1.24× vs Stock** · `+3% Pure Opt` | 11.7 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**45.93s**](models/image/minimax-h3-image/profiles/m6-32g-draw-things-i4x-1k.yaml) *(+1)* | **1.00× vs Stock** | 11.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**261.3s**](models/video/wan2.2-t2v-a14b/profiles/m6-32g-draw-things-i8x-448p-49f.yaml) *(+4)* | **1.51× vs Stock** · `+33% Pure Opt` | 7.7 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**293.2s**](models/video/minimax-h3/profiles/m6-32g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **7.61× vs Stock** | 12.4 GB |

### 9. Verified Tier (Apple M6 · 24 GB — 31 Configs)

#### 9.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `4-bit` · Splash 1.9.1 · `MLX 4-bit + incoai DFlash2` | **2,499.6** (@4K) | [**122.5 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-24g-splash-mlx-4bit-noane-32k.yaml) *(+2)* | 32K: `114.2` | **2.04× vs Stock** · `+12% Pure Opt` | 19.4 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,576.3** (@4K) | [**95.8 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-24g-splash-ud-iq4-xs-nvfp4-64k.yaml) *(+2)* | 64K: `107.6` | **2.18× vs Stock** · `+5% Pure Opt` | 19.1 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `4-bit` · Splash 1.9.1 · `GGUF UD-IQ4_XS + incoai DFlash2` | **1,145.8** (@4K) | [**60.1 tok/s**](models/llm/inkling-2-mini/profiles/m6-24g-splash-ud-iq4-xs-ane-64k.yaml) *(+1)* | 64K: `63.5` | **4.25× vs Stock** · `+14% Pure Opt` | 19.0 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `4-bit` · llama.cpp b13597 · `GGUF UD-IQ4_NL + MTP Draft` | **992.3** (@4K) | [**55.8 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-24g-llamacpp-ud-iq4-nl-mtp-16k.yaml) | 16K: `45.8` | **1.45× vs Stock** | 17.1 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `3-bit` · Splash 1.9.1 · `GGUF UD-IQ3_XXS + incoai DFlash2` | **604.8** (@4K) | [**44.6 tok/s**](models/llm/qwen3.8-27b/profiles/m6-24g-splash-ud-iq3-xxs-ane-32k.yaml) *(+2)* | 32K: `43.5` | **3.68× vs Stock** · `+2% Pure Opt` | 19.9 GB |

#### 9.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.25.0 · `BF16 Lossless (2-Stage TE Evict)` | `1024x1024` (4-step) | [**12.13s**](models/image/flux2-klein-4b/profiles/m6-24g-mflux-2stage-bf16.yaml) *(+2)* | **4.15× vs Stock** · `+10% Pure Opt` | 9.5 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · mflux 0.25.0 · `MLX 8-bit` | `1024x1024` (4-step) | [**20.99s**](models/image/flux2-klein-9b/profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) *(+1)* | **16.8× vs Stock** · `+35% Pure Opt` | 9.6 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (9-step) | [**25.67s**](models/image/z-image-turbo/profiles/m6-24g-draw-things-i8x.yaml) *(+2)* | **5.30× vs Stock** · `+13% Pure Opt` | 7.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**30.56s**](models/image/qwen-image-2.1/profiles/m6-24g-draw-things-i8x.yaml) *(+1)* | **9.07× vs Stock** · `+10% Pure Opt` | 9.8 GB |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | Image | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `1024x1024` (6-step) | [**36.04s**](models/image/minimax-h3-image/profiles/m6-24g-draw-things-i4x-1k.yaml) *(+2)* | **1.00× vs Stock** | 3.9 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v26.1128.0 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**224.9s**](models/video/wan2.2-t2v-a14b/profiles/m6-24g-draw-things-i8x-448p-49f.yaml) *(+3)* | **1.71× vs Stock** · `+48% Pure Opt` | 7.2 GB |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | Video | `4-bit` · Draw Things CLI v26.1128.0 · `Draw Things i4x` | `832x448` · 3.04s (8-step) | [**237.5s**](models/video/minimax-h3/profiles/m6-24g-draw-things-fasth3-i4x-448p-73f.yaml) *(+1)* | **9.40× vs Stock** | 7.2 GB |

### 10. Verified Tier (Apple M1 Pro · 16 GB — 11 Configs)

#### 10.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **399.1** (@4K) | [**39.6 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m1-pro-16g-llamacpp-ud-iq2-xxs.yaml) | — | — | 12.8 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · llama.cpp b13277 + PR #20 mac-16gb-v2 · `GGUF Q2_ENCODE` | **256.8** (@4K) | [**38.2 tok/s**](models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-llamacpp-encode-dflash2.yaml) | 32K: `41.2` | **1.41× vs Stock** · `+38% Pure Opt` | 12.7 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **312.9** (@4K) | [**29.0 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m1-pro-16g-llamacpp-ud-iq2-xxs-ngram.yaml) | 16K: `15.2` | **1.13× vs Stock** · `+13% Pure Opt` | 12.2 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · llama.cpp b13277 · `GGUF UD-Q2_K_XL` | **61.1** (@4K) | [**8.2 tok/s**](models/llm/inkling-2-mini/profiles/m1-pro-16g-llamacpp-ud-q2-k-xl.yaml) | — | **1.13× vs Stock** · `+13% Pure Opt` | 11.6 GB |

#### 10.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**41.48s**](models/image/flux2-klein-4b/profiles/m1-pro-16g-draw-things-i8x.yaml) *(+1)* | **1.33× vs Stock** · `+5% Pure Opt` | 3.3 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**96.18s**](models/image/flux2-klein-9b/profiles/m1-pro-16g-draw-things-i8x.yaml) | — | 3.7 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**113.4s**](models/image/z-image-turbo/profiles/m1-pro-16g-draw-things-i8x.yaml) *(+1)* | **1.65× vs Stock** · `+16% Pure Opt` | 3.3 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · mflux 0.24.0 · `MLX 8-bit Turbo 8-step` | `1024x1024` (8-step) | [**166.7s**](models/image/qwen-image-2.1/profiles/m1-pro-16g-mflux-lowram-8bit-fp16.yaml) | **1.33× vs Stock** · `+33% Pure Opt` | 9.4 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x` | `832x448` · 3.06s (4-step) | [**942.4s**](models/video/wan2.2-t2v-a14b/profiles/m1-pro-16g-draw-things-i8x-448p-49f.yaml) | — | 6.4 GB |

### 11. Verified Tier (Apple M4 · 16 GB — 22 Configs)

#### 11.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **539.4** (@4K) | [**87.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) *(+2)* | 16K: `92.8` | **2.11× vs Stock** · `+13% Pure Opt` | 11.9 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + incoai DFlash2` | **465.4** (@4K) | [**55.7 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml) *(+4)* | — | **1.74× vs Stock** · `+54% Pure Opt` | 11.7 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **306.6** (@4K) | [**47.5 tok/s**](models/llm/inkling-2-mini/profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) *(+2)* | 16K: `52.7` | **2.81× vs Stock** · `+22% Pure Opt` | 12.2 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13067 · `GGUF UD-IQ2_XXS` | **331.0** (@4K) | [**35.2 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) *(+1)* | — | **1.07× vs Stock** · `+4% Pure Opt` | 12.0 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XS + DFlash2` | **68.6** (@4K) | [**17.1 tok/s**](models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xs-noane.yaml) | — | **2.09× vs Stock** | 12.2 GB |

#### 11.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (4-step) | [**27.33s**](models/image/flux2-klein-4b/profiles/m4-16g-draw-things-i8x.yaml) *(+1)* | **4.50× vs Stock** · `+70% Pure Opt` | 4.8 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `8-bit` · Draw Things CLI v1.20260430 · `Draw Things i8x (8-bit S)` | `1024x1024` (8-step) | [**74.41s**](models/image/z-image-turbo/profiles/m4-16g-draw-things-i8x.yaml) *(+1)* | **8.78× vs Stock** · `+105% Pure Opt` | 4.7 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (4-step) | [**104.0s**](models/image/flux2-klein-9b/profiles/m4-16g-mflux-2stage-4bit.yaml) *(+1)* | **3.74× vs Stock** · `+0% Pure Opt` | 4.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `4-bit` · mflux 0.24.0 CLI --low-ram · `MLX 4-bit Turbo 8-step` | `1024x1024` (8-step) | [**194.3s**](models/image/qwen-image-2.1/profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) | **1.00× vs Stock** · `+0% Pure Opt` | 7.3 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `3-bit` · mlx-video + M2M 16GB 4-Stage Isolated Pre-Fused Dual-LoRA · `MLX 3-bit pre-fused 4-step LightX…` | `832x480x49f` (4-step) | [**1252.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml) | **1.03× vs Stock** | 6.1 GB |

### 12. Verified Tier (Apple M6 · 16 GB — 29 Configs)

#### 12.1 Frontier LLMs

| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **1,894.0** (@4K) | [**131.4 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+2)* | 16K: `167.7` | **2.12× vs Stock** · `+6% Pure Opt` | 12.3 GB |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + incoai DFlash2` | **1,681.8** (@4K) | [**89.4 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) *(+8)* | 16K: `80.4` | **1.87× vs Stock** · `+55% Pure Opt` | 12.2 GB |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XXS + DFlash2` | **1,157.6** (@4K) | [**86.7 tok/s**](models/llm/inkling-2-mini/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+3)* | 16K: `104.3` | **3.10× vs Stock** · `+74% Pure Opt` | 12.7 GB |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `2-bit` · llama.cpp b13170 · `GGUF UD-IQ2_XXS (Q8 KV, ngram-mod)` | **1,011.5** (@4K) | [**56.9 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) *(+2)* | — | **1.12× vs Stock** · `+8% Pure Opt` | 12.7 GB |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `2-bit` · Splash v1.8.0 · `GGUF UD-IQ2_XS + DFlash2` | **304.5** (@4K) | [**40.0 tok/s**](models/llm/qwen3.8-27b/profiles/m6-16g-splash-ud-iq2-xs-noane.yaml) *(+2)* | — | **2.78× vs Stock** · `+10% Pure Opt` | 12.7 GB |

#### 12.2 Image & Video Generation

| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | Image | `BF16/FP16` · mflux 0.24.0 + M2M 16GB 2-Stage TE-Evict · `Lossless BF16` | `1024x1024` (4-step) | [**13.96s**](models/image/flux2-klein-4b/profiles/m6-16g-mflux-2stage-bf16.yaml) *(+1)* | **8.08× vs Stock** · `+10% Pure Opt` | 8.4 GB |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | Image | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (4-step) | [**28.60s**](models/image/flux2-klein-9b/profiles/m6-16g-mflux-2stage-4bit.yaml) | **15.0× vs Stock** · `+3% Pure Opt` | 5.9 GB |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | Image | `4-bit` · mflux 0.24.0 + M2M 16GB 2-Stage Component-Evict · `MLX 4-bit` | `1024x1024` (8-step) | [**38.29s**](models/image/z-image-turbo/profiles/m6-16g-mflux-2stage-4bit.yaml) *(+1)* | **12.5× vs Stock** · `+1% Pure Opt` | 4.9 GB |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | Image | `8-bit` · mflux 0.24.0 CLI --low-ram · `MLX 8-bit Turbo 8-step (Zero-Swap)` | `1024x1024` (8-step) | [**56.71s**](models/image/qwen-image-2.1/profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) | **1.03× vs Stock** | 7.7 GB |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | Video | `3-bit` · mlx-video + M2M 16GB 4-Stage Isolated Pre-Fused Dual-LoRA · `MLX 3-bit pre-fused 4-step LightX…` | `832x480x49f` (4-step) | [**378.6s**](models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml) | **1.04× vs Stock** | 6.6 GB |

> Full **391-profile** breakdown across all **18** frontier models, Three-Point Baseline Rulers, and exact commands: see **[LEADERBOARD.md](LEADERBOARD.md)**, 2D lookup **[MATRIX.md](MATRIX.md)**, and **[model2metal.dev](https://model2metal.dev/?utm_source=github&utm_medium=readme_table)**.
<!-- M2M:HEADLINES:END -->

---

### Use Our Reusable MPS Patches Directly in Python
```python
# Fix pi-H3 1.5 MPSGraph INT_MAX crash + fold 26 GB of redundant AdaLN weights on the fly:
from model2metal.patches.minimax_h3_mps import (
    patch_sol_h3_swiglu_for_mps,
    patch_adaln_online_folding,
)
patch_sol_h3_swiglu_for_mps(chunk_tokens=16384)
patch_adaln_online_folding("/path/to/adaln_affine.safetensors")

# Accelerate Wan2.2-T2V-A14B 21.4x with dual-LoRA verification + lossless BF16 VAE:
from model2metal.patches.wan22_mps import apply_wan22_lightx2v_4step, apply_wan22_first_block_cache
```

---

## The 5 Empirical Laws of Apple Silicon Inference

Read our deep-dive engineering notes distilled from 60+ controlled ablations:
1. **[System Baseline & `wired_limit_mb` Tuning](docs/laws/01-system-baseline.md)** — Safe memory limits from 24 GB to 512 GB.
2. **[M5 `QxA8` vs. Dual-ANE](docs/laws/02-m5-qxa8-vs-ane.md)** — Why `bits ∈ {4,5,8}` + `group_size=64` beats Dual-ANE by **+38% to +63%** on M5.
3. **[KV-Cache & MTP Depth Rules](docs/laws/03-kv-cache-and-mtp.md)** — When TurboQuant helps (+60%) vs. hurts (-38%), and why MTP `depth=5` wins.
4. **[The SSD Hybrid Physics Wall](docs/laws/04-ssd-hybrid-wall.md)** — Lookup-table offload (`108 tok/s`) vs. MoE expert streaming (`2.3 tok/s`) vs. Double-Hybrid FP8 (`31 tok/s`).
5. **[MLX vs. PyTorch MPS Diffusion](docs/laws/05-mlx-vs-mps-diffusion.md)** — 5× memory gap at 2K, why 4-bit MLX rarely helps on M5, and 14×–27× video acceleration.

---

## Community Hardware Matrix — Help Us Fill Every Chip!

See the auto-generated 2D **Chip × RAM × Model** quick-lookup table & Three-Point Baseline Ruler in **[MATRIX.md](MATRIX.md)**! **Your Mac is the missing piece!** Submit a single YAML profile via PR in 3 minutes (see [CONTRIBUTING.md](CONTRIBUTING.md)) and get permanently credited on [LEADERBOARD.md](LEADERBOARD.md) and [CONTRIBUTORS.md](CONTRIBUTORS.md):

<!-- M2M:HW_MATRIX_SUMMARY:START -->
| Chip / RAM Tier | LLM Profiles | Image Profiles | Video Profiles | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Apple M5 Ultra · 256 GB** | ✅ 15 verified | ✅ 9 verified | ✅ 11 verified | [**✅ 35 Configs Verified**](MATRIX.md) |
| **Apple M4 Max · 128 GB** | ✅ 17 verified | ✅ 12 verified | ✅ 10 verified | [**✅ 39 Configs Verified**](MATRIX.md) |
| **Apple M5 Ultra · 96 GB** | ✅ 23 verified | ✅ 16 verified | ✅ 11 verified | [**✅ 50 Configs Verified**](MATRIX.md) |
| **Apple M1 Max · 64 GB** | ✅ 16 verified | ✅ 9 verified | ✅ 6 verified | [**✅ 31 Configs Verified**](MATRIX.md) |
| **Apple M4 Max · 36 GB** | ✅ 18 verified | ✅ 9 verified | ✅ 5 verified | [**✅ 32 Configs Verified**](MATRIX.md) |
| **Apple M6 · 32 GB** | ✅ 15 verified | ✅ 11 verified | ✅ 7 verified | [**✅ 33 Configs Verified**](MATRIX.md) |
| **Apple M2 Max · 32 GB** | ✅ 14 verified | ✅ 8 verified | ✅ 6 verified | [**✅ 28 Configs Verified**](MATRIX.md) |
| **Apple M6 · 24 GB** | ✅ 12 verified | ✅ 13 verified | ✅ 6 verified | [**✅ 31 Configs Verified**](MATRIX.md) |
| **Apple M4 Pro · 24 GB** | ✅ 17 verified | ✅ 9 verified | ✅ 3 verified | [**✅ 29 Configs Verified**](MATRIX.md) |
| **Apple M4 · 24 GB** | ✅ 12 verified | ✅ 8 verified | ✅ 1 verified | [**✅ 21 Configs Verified**](MATRIX.md) |
| **Apple M6 · 16 GB** | ✅ 22 verified | ✅ 6 verified | ✅ 1 verified | [**✅ 29 Configs Verified**](MATRIX.md) |
| **Apple M4 · 16 GB** | ✅ 14 verified | ✅ 7 verified | ✅ 1 verified | [**✅ 22 Configs Verified**](MATRIX.md) |
| **Apple M1 Pro · 16 GB** | ✅ 4 verified | ✅ 6 verified | ✅ 1 verified | [**✅ 11 Configs Verified**](MATRIX.md) |
| **M3 / M5 Ultra · 512 GB** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | Needed for pure-RAM 4-bit 552B / 753B / 816B |
| **M2 Ultra · 192 GB** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | Cross-gen 800 GB/s bandwidth & Hy4-Flash 224B scaling |
<!-- M2M:HW_MATRIX_SUMMARY:END -->

---

## Repository Structure

```text
Model2Metal/
├── models/
│   ├── llm/          # 11 frontier LLM directories (4-section datasheet README, meta.yaml, profiles/)
│   ├── image/        # 5 frontier Image directories (FLUX.2-klein-4B/9B, MiniMax H3-Image, Qwen-Image-2.1/Turbo, Z-Image-Turbo)
│   └── video/        # 2 frontier Video directories (MiniMax H3 + pi-H3 1.5, Wan2.2-T2V-A14B)
├── machines/         # Full-machine M2M-OCP 100% tri-state certification ledgers (`<chip>-<ram>g.yaml`)
├── model2metal/
│   ├── cli.py        # `m2m` CLI (quickstart, detect, recommend, deploy, bench, certify, charts, leaderboard, challenge)
│   ├── bench/        # Zero-dependency tri-modal benchmark suite (`llm | image | video`), vm_stat zero-swap & thermal audit
│   ├── certify.py    # M2M-OCP 5-Gate profile certification & full-machine grand-slam ledger verifier
│   ├── charts.py     # Pure-stdlib Apple Silicon Lab Telemetry Datasheet vector SVG generator
│   └── patches/      # Importable MPS/MLX optimization patches
├── docs/
│   ├── charts/       # Auto-generated light/dark adaptive vector SVG datasheets (`< 30 KB`)
│   ├── laws/         # The 5 empirical Apple Silicon inference laws
│   └── OPTIMIZATION_AND_CERTIFICATION.md  # Authoritative M2M-OCP v2 physical measurement & 5-Gate spec
├── scripts/          # Leaderboard/Matrix/README auto-sync generator, schema/AST validator, evidence sanitizer, SOTA radar
├── CONTRIBUTORS.md   # Auto-generated permanent contributor & Pomavia Lab verification ledger
├── MATRIX.md         # Auto-generated 2D Chip × RAM × Model lookup & Three-Point Baseline Ruler
├── LEADERBOARD.md    # Auto-generated from models/*/*/profiles/*.yaml
└── README*.md        # Bilingual homepages with CI-verified auto-synced badges, What's New, headlines & hardware matrix
```

---

## License & Acknowledgments

Licensed under **Apache 2.0**.  
Official bare-metal Apple Silicon reproduction is performed by **[Pomavia Lab](https://pomavia.com)**. Initial M5 Ultra 256 GB profiles and original MPS/MLX patches contributed by [**@hiddendevj**](https://github.com/hiddendevj); see **[CONTRIBUTORS.md](CONTRIBUTORS.md)** for the complete permanent contributor ledger.
