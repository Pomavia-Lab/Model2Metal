# Model2Metal Leaderboard

> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).
> Verified in CI on every Pull Request (`m2m leaderboard --check`). Do not hand-edit.

- **Operating Model**: **Community Submission + [Pomavia Lab](https://pomavia.com) Bare-Metal Reproduction** (`用户提交 + Pomavia Lab 真机复现测试`)
- **2D Hardware × Model Matrix**: **[MATRIX.md](MATRIX.md)** — quick lookup across every Apple Silicon chip & Unified Memory tier + Three-Point Baseline Ruler
- **Permanent Attribution Ledger**: **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — every verified result and `@contributor` is permanently recorded
- **Tracked Models**: `18` (`llm`, `image`, `video`)
- **Verified Hardware Profiles**: `32` (100% quality-checked, real `vm_stat` wired memory)
- **Verified Hardware Platforms**: `Apple M5 Ultra (80-core GPU) (256 GB)`
- **Submit a faster recipe or new Mac tier**: See [CONTRIBUTING.md](CONTRIBUTING.md) — submit via PR/Issue, reproduced on bare metal by **Pomavia Lab**!

## 1. Large Language Models (LLM / VLM)

Sorted by peak decode throughput (`tok/s`). `⭐` marks the recommended default profile per RAM tier.

| Model | Hardware | Mode | Engine & Quant | Peak Prefill (tok/s) | Peak Decode (tok/s) | Peak Wired | Speedup | Contributor & Lab | Profile |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.5 (DFlash Speculative + TQ4) · `MLX 4-bit + DFlash Drafter (0.86 GB)` | **5,966.0** (@32K) | **328.9** | 32.6 GB | **2.24x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-4bit-dflash-tq4`](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-256g-4bit-dflash-tq4.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.6rc1 (DFlash2 + Q4A8) · `oQ4e-MTP (4-bit gs=64) + DFlash2 (0.79 GB)` | **12,304.0** (@32K) | **308.9** | 44.1 GB | **1.55x** | [`@nnzbw`](https://github.com/nnzbw) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-oq4e-dflash2`](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq4e-dflash2.yaml) |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.6rc1 (DFlash + Q4A8) · `MLX 4-bit (gs=64) + DFlash Drafter (0.77 GB)` | **9,333.1** (@32K) | **305.3** | 32.3 GB | **1.87x** | [`@nnzbw`](https://github.com/nnzbw) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-4bit-q4a8-dflash`](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.6rc1 (M5 NAX + Q4A8) · `MLX 4-bit (gs=64)` | **9,030.1** (@32K) | **264.4** | 30.0 GB | **1.62x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-4bit-q4a8`](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.6rc1 (DFlash2 + BF16 KV) · `oQ8h (8-bit near-lossless) + DFlash2 (0.79 GB)` | **10,862.5** (@32K) | **236.3** | 68.9 GB | **1.94x** | [`@nnzbw`](https://github.com/nnzbw) · `Pomavia Lab` | [`m5-ultra-256g-oq8h-dflash2`](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq8h-dflash2.yaml) |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.3 · `MLX 4-bit + MTP` | **2,364.0** (@32K) | **168.1** | 195.9 GB | **2.36x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-4bit-mtp`](models/llm/glm-5.3-flash/profiles/m5-ultra-256g-4bit-mtp.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.3 · `MLX 4-bit` | **5,652.0** (@32K) | **147.0** | 39.1 GB | **1.56x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-4bit-tq4`](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-256g-4bit-tq4.yaml) |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.6rc1 · `oQ8e-MTP (8-bit gs=64)` | **6,181.7** (@32K) | **133.0** | 210.3 GB | **3.18x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-oq8e-mtp`](models/llm/qwen3.8-flash-next/profiles/m5-ultra-256g-oq8e-mtp.yaml) |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | M5 Ultra / 256GB | `table-offload` | oMLX 0.8.3 · `oQ2.5e-MTP (~2.5-bit)` | **3,252.0** (@32K) | **108.2** | 223.0 GB | **1.98x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-oq25e-mtp`](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-oq25e-mtp.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.3 · `oQ4e-MTP (4-bit)` | **3,381.0** (@32K) | **102.8** | 46.5 GB | **2.21x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-oq4e-mtp`](models/llm/inkling-2-mini/profiles/m5-ultra-256g-oq4e-mtp.yaml) |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.3 · `oQ4h-MTP (4-bit)` | **2,554.0** (@32K) | **77.2** | 149.8 GB | **1.67x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-oq4h-mtp`](models/llm/hy4-flash/profiles/m5-ultra-256g-oq4h-mtp.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M5 Ultra / 256GB | `pure-ram` | oMLX 0.8.3 · `MLX 4-bit (gs=64)` | **2,417.0** (@32K) | **52.1** | 43.8 GB | **1.68x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-4bit-q4a8`](models/llm/qwen3.8-27b/profiles/m5-ultra-256g-4bit-q4a8.yaml) |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | M5 Ultra / 256GB | `pure-ram` | llama.cpp b12991 (Metal 4 fa_tensor + NextN MTP) · `GGUF UD-IQ2_M (222.2 GiB + built-in NextN)` | **189.9** (@16K) | **43.2** | 252.8 GB | **28.8x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-ud-iq2-m-mtp-llamacpp`](models/llm/glm-5.3/profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | M5 Ultra / 256GB | `double-hybrid` | oMLX 0.8.3 · `Official Unquantized FP8 (510.3 GB)` | **1,023.8** (@32K) | **31.2** | 220.8 GB | **3.95x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-fp8-double-hybrid`](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-fp8-double-hybrid.yaml) |
| [**Muse-Spark-Open-816B-A42B**](models/llm/muse-spark-open-816b/) | M5 Ultra / 256GB | `pure-ram` | llama.cpp b12991 (Metal 4 fa_tensor) · `GGUF UD-IQ2_XXS (2.06 bpw)` | **662.5** (@16K) | **30.5** | 226.0 GB | **1.33x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-ud-iq2-xxs-llamacpp`](models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | M5 Ultra / 256GB | `moe-offload` | oMLX 0.8.3 · `MLX 4-bit (418.3 GB)` | **89.0** (@16K) | **2.3** | 232.8 GB | **1.53x** | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-4bit-moe-offload`](models/llm/glm-5.3/profiles/m5-ultra-256g-4bit-moe-offload.yaml) |

## 2. Image Generation (MLX `mflux` & PyTorch MPS)

Sorted by primary generation latency (seconds). All outputs visually inspected by Pomavia Lab for structure, detail, and text legibility.

| Model | Hardware | Engine & Quant | Target | Gen Time | Peak Memory | Additional Resolutions | Contributor & Lab | Profile |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M5 Ultra / 256GB | mflux 0.24.0 Resident Warm (MLX 0.32.5) · `MLX 8-bit` | `1024x1024` (4 steps) | **2.04s** | 25.0 GB | 2K: 10.12s | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-mflux-warm-8bit`](models/image/flux2-klein-4b/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M5 Ultra / 256GB | diffusers 0.43.0 + torch 2.15.0 (MPS) · `BF16` | `1024x1024` (4 steps) | **3.45s** | 50.0 GB | 2K: 17.46s, 16:9: 4.69s | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-mps-warm-bf16`](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mps-warm-bf16.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M5 Ultra / 256GB | mflux 0.24.0 Resident Warm (MLX 0.32.5) · `MLX 8-bit` | `1024x1024` (4 steps) | **3.66s** | 30.0 GB | 2K: 17.9s | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-mflux-8bit`](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mflux-8bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M5 Ultra / 256GB | mflux 0.24.0 Resident Warm (MLX 0.32.5) · `MLX 8-bit (Turbo 8-step)` | `1024x1024` (8 steps) | **5.00s** | 39.0 GB | 2K: 28.26s | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-turbo-8bit`](models/image/qwen-image-2.1/profiles/m5-ultra-256g-turbo-8bit.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M5 Ultra / 256GB | mflux 0.24.0 (MLX 0.32.5) · `MLX 8-bit / BF16` | `1024x1024` (8 steps) | **7.90s** | 36.8 GB | — | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-mflux-8bit`](models/image/z-image-turbo/profiles/m5-ultra-256g-mflux-8bit.yaml) |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | M5 Ultra / 256GB | diffusers 0.43.0 + torch 2.15.0 (MPS) · `BF16` | `2048x2048` (6 steps) | **14.60s** | 145.6 GB | 1K: 3.6s, 4K: 70.8s | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-mps-bf16-2k`](models/image/minimax-h3-image/profiles/m5-ultra-256g-mps-bf16-2k.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M5 Ultra / 256GB | mflux 0.24.0 Resident Warm (MLX 0.32.5) · `MLX 8-bit (30-step + StepCache 0.2)` | `1024x1024` (30 steps) | **16.21s** | 38.0 GB | — | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-mflux-8bit`](models/image/qwen-image-2.1/profiles/m5-ultra-256g-mflux-8bit.yaml) |

## 3. Video & Audio-Video Generation (MLX & PyTorch MPS)

Sorted by model and wall-clock generation time. Reproduced on physical Apple Silicon hardware by Pomavia Lab.

| Model | Hardware | Mode & Quant | Output Spec | Gen Time | vs Baseline | Peak Wired | Contributor & Lab | Profile |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | M5 Ultra / 256GB | `distilled` · BF16 + Online Rank-8 AdaLN Fold + pi-H3 1.5 2-step DWD | `1344x768` · 124f (5.17s) · 2 steps | **82.8s** | **27.0x** | 147.7 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-pih3-2step-dwd-5s`](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-2step-dwd-5s.yaml) |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | M5 Ultra / 256GB | `distilled` · BF16 + Online Rank-8 AdaLN Fold + pi-H3 1.5 4-step DWD | `1344x768` · 124f (5.17s) · 4 steps | **162.2s** | **13.8x** | 147.5 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-pih3-4step-dwd-5s`](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | M5 Ultra / 256GB | `distilled` · BF16 + Online Rank-8 AdaLN Fold + pi-H3 1.5 4-step Native VAE | `1344x768` · 124f (5.17s) · 4 steps | **197.0s** | **11.3x** | 136.8 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-pih3-4step-vae-5s`](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-vae-5s.yaml) |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | M5 Ultra / 256GB | `distilled` · BF16 + Online Rank-8 AdaLN Fold + pi-H3 1.5 4-step DWD | `1344x768` · 243f (10.12s) · 4 steps | **583.7s** | — | 179.7 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-pih3-4step-dwd-10s`](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-10s.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `distilled` · BF16 DiT + BF16 VAE + lightx2v 4-step Dual LoRA | `832x480` · 81f (5.06s) · 4 steps | **82.5s** | **21.4x** | 90.0 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | ⭐ [`m5-ultra-256g-lightning4-480p-bf16vae`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `distilled` · MLX 8-bit Fused Dual-LoRA DiT + BF16 VAE | `832x480` · 81f (5.06s) · 4 steps | **88.7s** | **19.9x** | 31.5 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-mlx8-seq-480p`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-mlx8-seq-480p.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `distilled` · BF16 DiT + BF16 VAE + lightx2v 4-step Dual LoRA | `1280x720` · 81f (5.06s) · 4 steps | **357.3s** | — | 109.8 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-lightning4-720p-bf16vae`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-720p-bf16vae.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `training-free-cache` · BF16 DiT + FP32 VAE (Zero-Training FirstBlockCache) | `832x480` · 81f (5.06s) · 40 steps | **819.4s** | **2.15x** | 105.0 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-fbcache-480p`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-fbcache-480p.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `training-free-cache` · BF16 DiT + FP32 VAE (TaylorSeerCache w/ blocks.* fix) | `832x480` · 81f (5.06s) · 40 steps | **843.9s** | **2.09x** | 100.9 GB | [`@hiddendevj`](https://github.com/hiddendevj) · `Pomavia Lab` | [`m5-ultra-256g-taylorseer-480p`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-taylorseer-480p.yaml) |

## 4. Hardware Coverage & Permanent Contributor Summary

| Hardware Platform | Unified Memory | Pomavia Lab Verified Profiles |
| :--- | ---: | ---: |
| Apple M5 Ultra (80-core GPU) | 256 GB | 32 |

| Contributor | Verified Profiles | Permanent Ledger |
| :--- | ---: | :--- |
| [`@hiddendevj`](https://github.com/hiddendevj) | 29 | [View in CONTRIBUTORS.md](CONTRIBUTORS.md) |
| [`@nnzbw`](https://github.com/nnzbw) | 3 | [View in CONTRIBUTORS.md](CONTRIBUTORS.md) |

---

*Submit an optimization recipe or 4-tier patch via [CONTRIBUTING.md](CONTRIBUTING.md) — **Pomavia Lab** reproduces accepted submissions on physical Apple Silicon hardware and permanently records your `@contributor` handle in [CONTRIBUTORS.md](CONTRIBUTORS.md) and [model2metal.dev](https://model2metal.dev).* 
