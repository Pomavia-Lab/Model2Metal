# Model2Metal Hardware × Model Quick-Lookup Matrix

> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).
> Verified in CI on every Pull Request (`m2m leaderboard --check`). Do not hand-edit.

- **Tracked Frontier Models**: `18` (`llm`, `image`, `video`) · **Verified Profiles**: `182`
- **Matrix Coverage**: `58` usable/smooth model-tier cells (`✅`) · `1` experimental slow-only cells (`🟠`) · `45` runnable open slots (`🟡 Pending`, PRs welcome!)
- **Navigation**: **[LEADERBOARD.md](LEADERBOARD.md)** (Full Metrics) · **[CONTRIBUTORS.md](CONTRIBUTORS.md)** (Permanent Ledger) · **[model2metal.dev](https://model2metal.dev)** (Interactive Advisor)

### Legend & Apple Silicon Hardware Constraints
- **`✅ <Peak Speed>`**: Bare-metal verified by **[Pomavia Lab](https://pomavia.com)** at practical usability speed (**🟢 Smooth / 🟡 Usable**: LLM `TG≥15 tok/s & PP@4K≥60`, Image `≤180s`, Video `≤900s`) — click to open the exact reproducible profile YAML (`*(+N)*` indicates additional companion profiles in the same tier).
- **`🟠 <Speed> (Exp)`**: Verified **Experimental / Slow** batch-only tier (LLM `TG 8–15` or `PP@4K 30–60`, Image `180–300s`, Video `900–1800s`) — never recommended for daily use and never lowers `min_ram_gb`. Configs slower than the hard floor (LLM `TG<8` or `PP@4K<30`, Image `>300s`, Video `>1800s`) are rejected by CI.
- **`🟡 Pending`**: Fits within Unified Memory (`min_ram_gb <= tier`), awaiting bare-metal verification — submit via `m2m challenge` or [CONTRIBUTING.md](CONTRIBUTING.md).
- **`—`**: Exceeds physical Unified Memory capacity for this tier.
- **Real Apple Silicon Lineup Notes**: Mac mini jumped directly from **M4 / M4 Pro → M6 (2nm)** (no M5 Mac mini); binned 32-core **M4/M5 Max** is **36 GB**; **192 GB** is exclusive to **M2 Ultra**; **512 GB** is exclusive to full 80-core **M3/M5 Ultra**.

## 1. Large Language Models (LLM / VLM)

Cells show peak single-stream decode throughput (`tok/s`) for the recommended profile in each Unified Memory bracket.

| Model | Min RAM | M1–M6 · 16–18G | M4 · 24G | M4 Pro / M5 / M6 · 24–32G | M4/M5 Pro/Max · 36–64G | M4/M5 Max · 128G | M2 Ultra · 192G | M3/M5 Ultra · 256G | M3/M5 Ultra · 512G |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | `16 GB` | [✅ **59.5 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) *(+4)* | [✅ **45.6 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-24g-4bit-dflash-q4-tq8.yaml) *(+1)* | [✅ **88.1 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-pro-24g-4bit-dflash-q4-tq4.yaml) | [✅ **144.3 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m4-max-36g-4bit-dflash-q4-b5-bf16kv.yaml) *(+2)* | 🟡 Pending | 🟡 Pending | [✅ **339.7 tok/s**](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-256g-4bit-dflash-tq4.yaml) *(+1)* | 🟡 Pending |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | `16 GB` | [✅ **115.2 tok/s**](models/llm/inkling-2-mini/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+6)* | [✅ **56.1 tok/s**](models/llm/inkling-2-mini/profiles/m4-24g-splash-ud-q3-k-xl.yaml) *(+1)* | [✅ **92.3 tok/s**](models/llm/inkling-2-mini/profiles/m4-pro-24g-splash-ud-q3-k-xl.yaml) *(+2)* | [✅ **91.0 tok/s**](models/llm/inkling-2-mini/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+2)* | 🟡 Pending | 🟡 Pending | [✅ **171.8 tok/s**](models/llm/inkling-2-mini/profiles/m5-ultra-256g-oq4e-mtp.yaml) | 🟡 Pending |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | `16 GB` | [✅ **167.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) *(+7)* | [✅ **130.5 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-24g-splash-ud-q2-k-xl-bf16state.yaml) *(+2)* | [✅ **202.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) *(+3)* | [✅ **226.2 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) *(+4)* | 🟡 Pending | 🟡 Pending | [✅ **449.7 tok/s**](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) *(+1)* | 🟡 Pending |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | `16 GB` | [✅ **62.3 tok/s**](models/llm/qwen3.8-27b/profiles/m6-16g-splash-ud-iq2-xxs-noane-16k.yaml) *(+8)* | [✅ **25.4 tok/s**](models/llm/qwen3.8-27b/profiles/m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) *(+1)* | [✅ **40.0 tok/s**](models/llm/qwen3.8-27b/profiles/m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml) *(+2)* | [✅ **65.6 tok/s**](models/llm/qwen3.8-27b/profiles/m4-max-36g-splash-ud-q4-k-xl-ane.yaml) *(+5)* | 🟡 Pending | 🟡 Pending | [✅ **154.5 tok/s**](models/llm/qwen3.8-27b/profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) *(+1)* | 🟡 Pending |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | `16 GB` | [✅ **92.3 tok/s**](models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) *(+13)* | [✅ **68.6 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-24g-splash-ud-iq3-xxs-ctx16k.yaml) *(+4)* | [✅ **110.8 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml) *(+6)* | [✅ **139.3 tok/s**](models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml) *(+2)* | 🟡 Pending | 🟡 Pending | [✅ **345.4 tok/s**](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq4e-dflash2.yaml) *(+2)* | 🟡 Pending |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | `128 GB` | — | — | — | — | 🟡 Pending | 🟡 Pending | [✅ **145.5 tok/s**](models/llm/qwen3.8-flash-next/profiles/m5-ultra-256g-oq8e-mtp.yaml) | 🟡 Pending |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | `192 GB` | — | — | — | — | — | 🟡 Pending | [✅ **78.2 tok/s**](models/llm/hy4-flash/profiles/m5-ultra-256g-oq4h-mtp.yaml) | 🟡 Pending |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | `256 GB` | — | — | — | — | — | — | [✅ **108.2 tok/s**](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-oq25e-mtp.yaml) *(+1)* | 🟡 Pending |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | `256 GB` | — | — | — | — | — | — | [✅ **46.8 tok/s**](models/llm/glm-5.3/profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) | 🟡 Pending |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | `256 GB` | — | — | — | — | — | — | [✅ **168.1 tok/s**](models/llm/glm-5.3-flash/profiles/m5-ultra-256g-4bit-mtp.yaml) | 🟡 Pending |
| [**Muse-Spark-Open-816B-A42B**](models/llm/muse-spark-open-816b/) | `256 GB` | — | — | — | — | — | — | [✅ **30.5 tok/s**](models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) | 🟡 Pending |

## 2. Image Generation

Cells show primary generation latency (seconds, lower is faster).

| Model | Min RAM | M1–M6 · 16–18G | M4 · 24G | M4 Pro / M5 / M6 · 24–32G | M4/M5 Pro/Max · 36–64G | M4/M5 Max · 128G | M2 Ultra · 192G | M3/M5 Ultra · 256G | M3/M5 Ultra · 512G |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | `16 GB` | [✅ **14.0s**](models/image/flux2-klein-4b/profiles/m6-16g-mflux-2stage-bf16.yaml) *(+3)* | [✅ **26.6s**](models/image/flux2-klein-4b/profiles/m4-24g-draw-things-i8x.yaml) *(+1)* | [✅ **20.1s**](models/image/flux2-klein-4b/profiles/m4-pro-24g-draw-things-i8x.yaml) *(+1)* | [✅ **12.0s**](models/image/flux2-klein-4b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | 🟡 Pending | 🟡 Pending | [✅ **2.04s**](models/image/flux2-klein-4b/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) | 🟡 Pending |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | `16 GB` | [✅ **28.6s**](models/image/flux2-klein-9b/profiles/m6-16g-mflux-2stage-4bit.yaml) *(+2)* | [✅ **102.6s**](models/image/flux2-klein-9b/profiles/m4-24g-mflux-2stage-8bit.yaml) *(+1)* | [✅ **59.1s**](models/image/flux2-klein-9b/profiles/m4-pro-24g-mflux-2stage-4bit.yaml) *(+1)* | [✅ **20.8s**](models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | 🟡 Pending | 🟡 Pending | [✅ **3.66s**](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mflux-8bit.yaml) *(+1)* | 🟡 Pending |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | `16 GB` | [✅ **56.7s**](models/image/qwen-image-2.1/profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) *(+1)* | [✅ **174.1s**](models/image/qwen-image-2.1/profiles/m4-24g-mflux-2stage-turbo-8bit.yaml) *(+1)* | [✅ **102.3s**](models/image/qwen-image-2.1/profiles/m4-pro-24g-mflux-2stage-turbo-4bit.yaml) *(+1)* | [✅ **31.0s**](models/image/qwen-image-2.1/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | 🟡 Pending | 🟡 Pending | [✅ **5.00s**](models/image/qwen-image-2.1/profiles/m5-ultra-256g-turbo-8bit.yaml) *(+1)* | 🟡 Pending |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | `16 GB` | [✅ **38.3s**](models/image/z-image-turbo/profiles/m6-16g-mflux-2stage-4bit.yaml) *(+3)* | [✅ **64.0s**](models/image/z-image-turbo/profiles/m4-24g-draw-things-i8x.yaml) *(+1)* | [✅ **49.8s**](models/image/z-image-turbo/profiles/m4-pro-24g-draw-things-i8x.yaml) *(+2)* | [✅ **25.9s**](models/image/z-image-turbo/profiles/m4-max-36g-draw-things-i8x.yaml) *(+1)* | 🟡 Pending | 🟡 Pending | [✅ **5.44s**](models/image/z-image-turbo/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) *(+1)* | 🟡 Pending |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | `36 GB` | — | — | — | [✅ **84.2s**](models/image/minimax-h3-image/profiles/m4-max-36g-draw-things-i4x-2k.yaml) | 🟡 Pending | 🟡 Pending | [✅ **13.2s**](models/image/minimax-h3-image/profiles/m5-ultra-256g-mps-bf16-2k.yaml) *(+1)* | 🟡 Pending |

## 3. Video & Audio-Video Generation

Cells show primary wall-clock generation time (seconds, lower is faster).

| Model | Min RAM | M1–M6 · 16–18G | M4 · 24G | M4 Pro / M5 / M6 · 24–32G | M4/M5 Pro/Max · 36–64G | M4/M5 Max · 128G | M2 Ultra · 192G | M3/M5 Ultra · 256G | M3/M5 Ultra · 512G |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | `16 GB` | [✅ **378.6s**](models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml) *(+1)* | [🟠 **1268.5s** *(Exp)*](models/video/wan2.2-t2v-a14b/profiles/m4-24g-mlx4-seq-480p-49f.yaml) | [✅ **730.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-pro-24g-mlx4-seq-480p-49f.yaml) *(+2)* | [✅ **292.2s**](models/video/wan2.2-t2v-a14b/profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml) *(+4)* | 🟡 Pending | 🟡 Pending | [✅ **82.5s**](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) *(+5)* | 🟡 Pending |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | `128 GB` | — | — | — | — | 🟡 Pending | 🟡 Pending | [✅ **162.2s**](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) *(+4)* | 🟡 Pending |

## 4. Three-Point Baseline Ruler (Out-of-Box Baseline → Model2Metal Tuned → Apple Silicon Roofline)

Every verified profile is anchored against **three points** on the same physical Mac: **① Out-of-Box Stock Baseline**, **② Model2Metal Tuned Result**, and **③ Apple Silicon Physical Roofline Ceiling** (`model2metal/roofline.py`).

### 4.1a LLM / VLM — Flagship 256 GB (Apple M5 Ultra)

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M5 Ultra / 256GB | `163.3` tok/s *(Stock oMLX)* | **449.7** tok/s | **2.75×** | `962.0` tok/s (`46.7%` Kernel Bound) | ⭐ [`m5-ultra-256g-4bit-q4a8-dflash`](models/llm/qwen3.6-35b-a3b/profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M5 Ultra / 256GB | `198.9` tok/s *(Stock oMLX)* | **345.4** tok/s | **1.74×** | `559.7` tok/s (`61.7%` Near-Peak) | ⭐ [`m5-ultra-256g-oq4e-dflash2`](models/llm/qwen4-35b-a3b/profiles/m5-ultra-256g-oq4e-dflash2.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M5 Ultra / 256GB | `147.0` tok/s *(Stock oMLX)* | **339.7** tok/s | **2.31×** | `1,042.4` tok/s (`32.6%` Kernel Bound) | ⭐ [`m5-ultra-256g-4bit-dflash-tq4`](models/llm/gemma-4-26b-a4b/profiles/m5-ultra-256g-4bit-dflash-tq4.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M5 Ultra / 256GB | `46.5` tok/s *(Stock oMLX)* | **171.8** tok/s | **3.69×** | `728.5` tok/s (`23.6%` Kernel Bound) | ⭐ [`m5-ultra-256g-oq4e-mtp`](models/llm/inkling-2-mini/profiles/m5-ultra-256g-oq4e-mtp.yaml) |
| [**GLM-5.3-Flash**](models/llm/glm-5.3-flash/) | M5 Ultra / 256GB | `71.2` tok/s *(Stock oMLX)* | **168.1** tok/s | **2.36×** | `222.5` tok/s (`75.6%` Roofline) | ⭐ [`m5-ultra-256g-4bit-mtp`](models/llm/glm-5.3-flash/profiles/m5-ultra-256g-4bit-mtp.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M5 Ultra / 256GB | `50.8` tok/s *(Stock oMLX)* | **154.5** tok/s | **3.04×** | `253.9` tok/s (`60.8%` Near-Peak) | ⭐ [`m5-ultra-256g-4bit-q4a8-dflash2`](models/llm/qwen3.8-27b/profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) |
| [**Qwen3.8-Flash-Next**](models/llm/qwen3.8-flash-next/) | M5 Ultra / 256GB | `41.8` tok/s *(Stock oMLX)* | **145.5** tok/s | **3.48×** | `310.1` tok/s (`46.9%` Kernel Bound) | ⭐ [`m5-ultra-256g-oq8e-mtp`](models/llm/qwen3.8-flash-next/profiles/m5-ultra-256g-oq8e-mtp.yaml) |
| [**DeepSeek-V4.1-Flash**](models/llm/deepseek-v4.1-flash/) | M5 Ultra / 256GB | `54.9` tok/s *(Stock oMLX)* | **108.2** tok/s | **1.98×** | `143.4` tok/s (`75.4%` Roofline) | ⭐ [`m5-ultra-256g-oq25e-mtp`](models/llm/deepseek-v4.1-flash/profiles/m5-ultra-256g-oq25e-mtp.yaml) |
| [**Hy4-Flash (224B MoE + Engram)**](models/llm/hy4-flash/) | M5 Ultra / 256GB | `46.2` tok/s *(Stock oMLX)* | **78.2** tok/s | **1.69×** | `196.7` tok/s (`39.8%` Kernel Bound) | ⭐ [`m5-ultra-256g-oq4h-mtp`](models/llm/hy4-flash/profiles/m5-ultra-256g-oq4h-mtp.yaml) |
| [**GLM-5.3 (753B MoE)**](models/llm/glm-5.3/) | M5 Ultra / 256GB | `1.5` tok/s *(Stock oMLX)* | **46.8** tok/s | **31.2×** | `118.3` tok/s (`39.6%` Kernel Bound) | ⭐ [`m5-ultra-256g-ud-iq2-m-mtp-llamacpp`](models/llm/glm-5.3/profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) |
| [**Muse-Spark-Open-816B-A42B**](models/llm/muse-spark-open-816b/) | M5 Ultra / 256GB | `22.9` tok/s *(llama.cpp)* | **30.5** tok/s | **1.33×** | `83.0` tok/s (`36.8%` Kernel Bound) | ⭐ [`m5-ultra-256g-ud-iq2-xxs-llamacpp`](models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) |

### 4.1b LLM / VLM — Mainstream 24 GB (Apple M4 Pro & Apple M4, Zero `sudo`)

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M4 Pro (16-core GPU) / 24GB | `58.5` tok/s *(Ollama)* | **202.2** tok/s | **3.46×** | `464.1` tok/s (`43.6%` Kernel Bound) | ⭐ [`m4-pro-24g-splash-ud-iq3-xxs`](models/llm/qwen3.6-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M4 (10-core GPU) / 24GB | `32.8` tok/s *(Ollama)* | **130.5** tok/s | **3.98×** | `235.6` tok/s (`55.4%` Kernel Bound) | ⭐ [`m4-24g-splash-ud-q2-k-xl-bf16state`](models/llm/qwen3.6-35b-a3b/profiles/m4-24g-splash-ud-q2-k-xl-bf16state.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M4 Pro (16-core GPU) / 24GB | `45.2` tok/s *(llama.cpp)* | **110.8** tok/s | **2.45×** | `274.1` tok/s (`40.4%` Kernel Bound) | ⭐ [`m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4`](models/llm/qwen4-35b-a3b/profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M4 Pro (16-core GPU) / 24GB | `19.6` tok/s *(Ollama)* | **92.3** tok/s | **4.71×** | `186.4` tok/s (`49.5%` Kernel Bound) | ⭐ [`m4-pro-24g-splash-ud-q3-k-xl`](models/llm/inkling-2-mini/profiles/m4-pro-24g-splash-ud-q3-k-xl.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M4 Pro (16-core GPU) / 24GB | `53.9` tok/s *(Ollama)* | **88.1** tok/s | **1.64×** | `127.3` tok/s (`69.2%` Near-Peak) | ⭐ [`m4-pro-24g-4bit-dflash-q4-tq4`](models/llm/gemma-4-26b-a4b/profiles/m4-pro-24g-4bit-dflash-q4-tq4.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M4 (10-core GPU) / 24GB | `27.9` tok/s *(llama.cpp)* | **68.6** tok/s | **2.46×** | `120.5` tok/s (`56.9%` Kernel Bound) | ⭐ [`m4-24g-splash-ud-iq3-xxs-ctx16k`](models/llm/qwen4-35b-a3b/profiles/m4-24g-splash-ud-iq3-xxs-ctx16k.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M4 (10-core GPU) / 24GB | `15.5` tok/s *(Ollama)* | **56.1** tok/s | **3.63×** | `81.9` tok/s (`68.5%` Near-Peak) | ⭐ [`m4-24g-splash-ud-q3-k-xl`](models/llm/inkling-2-mini/profiles/m4-24g-splash-ud-q3-k-xl.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M4 (10-core GPU) / 24GB | `26.7` tok/s *(Ollama)* | **45.6** tok/s | **1.71×** | `56.0` tok/s (`81.5%` Roofline) | ⭐ [`m4-24g-4bit-dflash-q4-tq8`](models/llm/gemma-4-26b-a4b/profiles/m4-24g-4bit-dflash-q4-tq8.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M4 Pro (16-core GPU) / 24GB | `11.1` tok/s *(Ollama)* | **40.0** tok/s | **3.60×** | `64.2` tok/s (`62.3%` Near-Peak) | ⭐ [`m4-pro-24g-splash-ud-q3-k-xl-no-ane`](models/llm/qwen3.8-27b/profiles/m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M4 (10-core GPU) / 24GB | `6.3` tok/s *(Ollama)* | **25.4** tok/s | **4.00×** | `28.2` tok/s (`90.1%` Roofline) | ⭐ [`m4-24g-splash-ud-q3-k-xl-ane-bf16state`](models/llm/qwen3.8-27b/profiles/m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) |

### 4.1c LLM / VLM — Additional Verified Mac Tiers

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M4 Max (32-core GPU) / 36GB | `78.0` tok/s *(Ollama)* | **226.2** tok/s | **2.90×** | `531.9` tok/s (`42.5%` Kernel Bound) | ⭐ [`m4-max-36g-splash-ud-q4-k-xl-ctx64k`](models/llm/qwen3.6-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M6 (12-core GPU) / 16GB | `62.0` tok/s *(Ollama)* | **167.7** tok/s | **2.70×** | `412.4` tok/s (`40.7%` Kernel Bound) | ⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-noane`](models/llm/qwen3.6-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M4 Max (32-core GPU) / 36GB | `76.7` tok/s *(Ollama)* | **144.3** tok/s | **1.88×** | `223.9` tok/s (`64.4%` Near-Peak) | ⭐ [`m4-max-36g-4bit-dflash-q4-b5-bf16kv`](models/llm/gemma-4-26b-a4b/profiles/m4-max-36g-4bit-dflash-q4-b5-bf16kv.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M4 Max (32-core GPU) / 36GB | `62.3` tok/s *(llama.cpp)* | **139.3** tok/s | **2.24×** | `291.6` tok/s (`47.8%` Kernel Bound) | ⭐ [`m4-max-36g-splash-ud-q4-k-xl-27800m`](models/llm/qwen4-35b-a3b/profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M6 (12-core GPU) / 16GB | `28.1` tok/s *(Ollama)* | **115.2** tok/s | **4.09×** | `184.1` tok/s (`62.6%` Near-Peak) | ⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-noane`](models/llm/inkling-2-mini/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) |
| [**Qwen3.6-35B-A3B**](models/llm/qwen3.6-35b-a3b/) | M4 (10-core GPU) / 16GB | `41.3` tok/s *(Ollama)* | **104.2** tok/s | **2.52×** | `250.4` tok/s (`41.6%` Kernel Bound) | ⭐ [`m4-16g-splash-ud-iq2-xxs-bf16state`](models/llm/qwen3.6-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M6 (12-core GPU) / 16GB | `47.9` tok/s *(llama.cpp)* | **92.3** tok/s | **1.93×** | `179.1` tok/s (`51.5%` Kernel Bound) | ⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4`](models/llm/qwen4-35b-a3b/profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M4 Max (32-core GPU) / 36GB | `34.2` tok/s *(Ollama)* | **91.0** tok/s | **2.66×** | `181.3` tok/s (`50.2%` Kernel Bound) | ⭐ [`m4-max-36g-splash-ud-q4-k-xl-ctx64k`](models/llm/inkling-2-mini/profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M4 Max (32-core GPU) / 36GB | `18.8` tok/s *(Ollama)* | **65.6** tok/s | **3.49×** | `88.5` tok/s (`74.1%` Near-Peak) | ⭐ [`m4-max-36g-splash-ud-q4-k-xl-ane`](models/llm/qwen3.8-27b/profiles/m4-max-36g-splash-ud-q4-k-xl-ane.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M6 (12-core GPU) / 16GB | `14.4` tok/s *(Ollama)* | **62.3** tok/s | **4.32×** | `79.8` tok/s (`78.1%` Roofline) | ⭐ [`m6-16g-splash-ud-iq2-xxs-noane-16k`](models/llm/qwen3.8-27b/profiles/m6-16g-splash-ud-iq2-xxs-noane-16k.yaml) |
| [**Inkling-2-Mini**](models/llm/inkling-2-mini/) | M4 (10-core GPU) / 16GB | `16.9` tok/s *(Ollama)* | **62.1** tok/s | **3.67×** | `110.6` tok/s (`56.2%` Kernel Bound) | ⭐ [`m4-16g-splash-ud-iq2-xxs-ctx32k`](models/llm/inkling-2-mini/profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M6 (12-core GPU) / 16GB | `50.7` tok/s *(Ollama)* | **59.5** tok/s | **1.17×** | `89.0` tok/s (`66.9%` Near-Peak) | ⭐ [`m6-16g-llamacpp-ud-iq2-xxs-ngram`](models/llm/gemma-4-26b-a4b/profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) |
| [**Qwen4-35B-A3B**](models/llm/qwen4-35b-a3b/) | M4 (10-core GPU) / 16GB | `32.0` tok/s *(llama.cpp)* | **58.3** tok/s | **1.82×** | `125.9` tok/s (`46.3%` Kernel Bound) | ⭐ [`m4-16g-splash-ud-iq2-xxs-ple256-ctx16k`](models/llm/qwen4-35b-a3b/profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml) |
| [**Gemma-4-26B-A4B**](models/llm/gemma-4-26b-a4b/) | M4 (10-core GPU) / 16GB | `33.0` tok/s *(Ollama)* | **36.3** tok/s | **1.10×** | `62.5` tok/s (`58.1%` Kernel Bound) | ⭐ [`m4-16g-llamacpp-ud-iq2-xxs-ngram`](models/llm/gemma-4-26b-a4b/profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) |
| [**Qwen3.8-27B**](models/llm/qwen3.8-27b/) | M4 (10-core GPU) / 16GB | `8.2` tok/s *(Ollama)* | **27.0** tok/s | **3.27×** | `37.1` tok/s (`72.7%` Near-Peak) | ⭐ [`m4-16g-splash-ud-iq2-xxs-ane-bf16state`](models/llm/qwen3.8-27b/profiles/m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml) |

### 4.2a Image & Video — Flagship 256 GB (Apple M5 Ultra)

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M5 Ultra / 256GB | `2.40s` *(Stock mflux)* | **2.04s** | **1.18×** | `1.52s` floor (`74.5%` Near-Peak) | ⭐ [`m5-ultra-256g-mflux-warm-8bit`](models/image/flux2-klein-4b/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M5 Ultra / 256GB | `5.70s` *(Stock mflux)* | **3.66s** | **1.56×** | `2.64s` floor (`72.0%` Near-Peak) | ⭐ [`m5-ultra-256g-mflux-8bit`](models/image/flux2-klein-9b/profiles/m5-ultra-256g-mflux-8bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M5 Ultra / 256GB | `26.60s` *(PyTorch MPS)* | **5.00s** | **5.32×** | `3.84s` floor (`76.8%` Compute Peak) | ⭐ [`m5-ultra-256g-turbo-8bit`](models/image/qwen-image-2.1/profiles/m5-ultra-256g-turbo-8bit.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M5 Ultra / 256GB | `8.90s` *(Stock mflux)* | **5.44s** | **1.64×** | `4.31s` floor (`79.3%` Compute Peak) | ⭐ [`m5-ultra-256g-mflux-warm-8bit`](models/image/z-image-turbo/profiles/m5-ultra-256g-mflux-warm-8bit.yaml) |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | M5 Ultra / 256GB | `15.70s` *(PyTorch MPS)* | **13.18s** | **1.19×** | `11.15s` floor (`84.6%` Compute Peak) | ⭐ [`m5-ultra-256g-mps-bf16-2k`](models/image/minimax-h3-image/profiles/m5-ultra-256g-mps-bf16-2k.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M5 Ultra / 256GB | `1765.30s` *(PyTorch MPS)* | **82.50s** | **21.4×** | `59.23s` floor (`71.8%` Near-Peak) | ⭐ [`m5-ultra-256g-lightning4-480p-bf16vae`](models/video/wan2.2-t2v-a14b/profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) |
| [**MiniMax H3 (+ Lakonik/pi-H3 1.5)**](models/video/minimax-h3/) | M5 Ultra / 256GB | `2232.00s` *(Official Stock)* | **162.20s** | **13.8×** | `129.11s` floor (`79.6%` Compute Peak) | ⭐ [`m5-ultra-256g-pih3-4step-dwd-5s`](models/video/minimax-h3/profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) |

### 4.2b Image & Video — Mainstream 24 GB (Apple M4 Pro & Apple M4, Zero-Swap)

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M4 Pro (16-core GPU) / 24GB | `36.42s` *(PyTorch MPS)* | **20.12s** | **1.81×** | `14.51s` floor (`72.1%` Near-Peak) | ⭐ [`m4-pro-24g-draw-things-i8x`](models/image/flux2-klein-4b/profiles/m4-pro-24g-draw-things-i8x.yaml) |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M4 (10-core GPU) / 24GB | `65.42s` *(PyTorch MPS)* | **26.61s** | **2.46×** | `19.08s` floor (`71.7%` Near-Peak) | ⭐ [`m4-24g-draw-things-i8x`](models/image/flux2-klein-4b/profiles/m4-24g-draw-things-i8x.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M4 Pro (16-core GPU) / 24GB | `151.62s` *(PyTorch MPS)* | **49.83s** | **3.04×** | `35.93s` floor (`72.1%` Near-Peak) | ⭐ [`m4-pro-24g-draw-things-i8x`](models/image/z-image-turbo/profiles/m4-pro-24g-draw-things-i8x.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M4 Pro (16-core GPU) / 24GB | `239.75s` *(PyTorch MPS)* | **59.11s** | **4.06×** | `42.62s` floor (`72.1%` Near-Peak) | ⭐ [`m4-pro-24g-mflux-2stage-4bit`](models/image/flux2-klein-9b/profiles/m4-pro-24g-mflux-2stage-4bit.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M4 (10-core GPU) / 24GB | `208.33s` *(PyTorch MPS)* | **64.05s** | **3.25×** | `45.92s` floor (`71.7%` Near-Peak) | ⭐ [`m4-24g-draw-things-i8x`](models/image/z-image-turbo/profiles/m4-24g-draw-things-i8x.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M4 Pro (16-core GPU) / 24GB | `113.24s` *(Stock mflux)* | **102.27s** | **1.11×** | `73.74s` floor (`72.1%` Near-Peak) | ⭐ [`m4-pro-24g-mflux-2stage-turbo-4bit`](models/image/qwen-image-2.1/profiles/m4-pro-24g-mflux-2stage-turbo-4bit.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M4 (10-core GPU) / 24GB | `314.50s` *(PyTorch MPS)* | **102.58s** | **3.07×** | `73.55s` floor (`71.7%` Near-Peak) | ⭐ [`m4-24g-mflux-2stage-8bit`](models/image/flux2-klein-9b/profiles/m4-24g-mflux-2stage-8bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M4 (10-core GPU) / 24GB | `190.11s` *(Stock mflux)* | **174.06s** | **1.09×** | `124.80s` floor (`71.7%` Near-Peak) | ⭐ [`m4-24g-mflux-2stage-turbo-8bit`](models/image/qwen-image-2.1/profiles/m4-24g-mflux-2stage-turbo-8bit.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M4 Pro (16-core GPU) / 24GB | — | **730.20s** | — | `526.47s` floor (`72.1%` Near-Peak) | ⭐ [`m4-pro-24g-mlx4-seq-480p-49f`](models/video/wan2.2-t2v-a14b/profiles/m4-pro-24g-mlx4-seq-480p-49f.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M4 (10-core GPU) / 24GB | — | **1268.46s** | — | `909.49s` floor (`71.7%` Near-Peak) | 🟠 [`m4-24g-mlx4-seq-480p-49f`](models/video/wan2.2-t2v-a14b/profiles/m4-24g-mlx4-seq-480p-49f.yaml) |

### 4.2c Image & Video — Additional Verified Mac Tiers

| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M4 Max (32-core GPU) / 36GB | `14.63s` *(PyTorch MPS)* | **12.02s** | **1.22×** | `7.14s` floor (`59.4%` Kernel Bound) | ⭐ [`m4-max-36g-draw-things-i8x`](models/image/flux2-klein-4b/profiles/m4-max-36g-draw-things-i8x.yaml) |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M6 (12-core GPU) / 16GB | `112.76s` *(PyTorch MPS)* | **13.96s** | **8.08×** | `10.22s` floor (`73.2%` Near-Peak) | ⭐ [`m6-16g-mflux-2stage-bf16`](models/image/flux2-klein-4b/profiles/m6-16g-mflux-2stage-bf16.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M4 Max (32-core GPU) / 36GB | `168.85s` *(PyTorch MPS)* | **20.76s** | **8.13×** | `13.45s` floor (`64.8%` Near-Peak) | ⭐ [`m4-max-36g-draw-things-i8x`](models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M4 Max (32-core GPU) / 36GB | `62.65s` *(Stock mflux)* | **25.89s** | **2.42×** | `20.25s` floor (`78.2%` Compute Peak) | ⭐ [`m4-max-36g-draw-things-i8x`](models/image/z-image-turbo/profiles/m4-max-36g-draw-things-i8x.yaml) |
| [**FLUX.2-klein-4B**](models/image/flux2-klein-4b/) | M4 (10-core GPU) / 16GB | `123.09s` *(PyTorch MPS)* | **27.33s** | **4.50×** | `19.60s` floor (`71.7%` Near-Peak) | ⭐ [`m4-16g-draw-things-i8x`](models/image/flux2-klein-4b/profiles/m4-16g-draw-things-i8x.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M6 (12-core GPU) / 16GB | `430.04s` *(PyTorch MPS)* | **28.60s** | **15.0×** | `19.25s` floor (`67.3%` Near-Peak) | ⭐ [`m6-16g-mflux-2stage-4bit`](models/image/flux2-klein-9b/profiles/m6-16g-mflux-2stage-4bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M4 Max (32-core GPU) / 36GB | `52.20s` *(Stock mflux)* | **30.97s** | **1.69×** | `18.09s` floor (`58.4%` Kernel Bound) | ⭐ [`m4-max-36g-draw-things-i8x`](models/image/qwen-image-2.1/profiles/m4-max-36g-draw-things-i8x.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M6 (12-core GPU) / 16GB | `480.00s` *(PyTorch MPS)* | **38.29s** | **12.5×** | `28.95s` floor (`75.6%` Compute Peak) | ⭐ [`m6-16g-mflux-2stage-4bit`](models/image/z-image-turbo/profiles/m6-16g-mflux-2stage-4bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M6 (12-core GPU) / 16GB | `194.94s` *(Stock mflux)* | **56.71s** | **3.44×** | `25.75s` floor (`45.4%` Kernel Bound) | ⭐ [`m6-16g-mflux-lowram-turbo-8bit`](models/image/qwen-image-2.1/profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) |
| [**Z-Image-Turbo**](models/image/z-image-turbo/) | M4 (10-core GPU) / 16GB | `653.44s` *(PyTorch MPS)* | **74.41s** | **8.78×** | `53.35s` floor (`71.7%` Near-Peak) | ⭐ [`m4-16g-draw-things-i8x`](models/image/z-image-turbo/profiles/m4-16g-draw-things-i8x.yaml) |
| [**MiniMax H3-Image**](models/image/minimax-h3-image/) | M4 Max (32-core GPU) / 36GB | — | **84.16s** | — | `50.58s` floor (`60.1%` Near-Peak) | ⭐ [`m4-max-36g-draw-things-i4x-2k`](models/image/minimax-h3-image/profiles/m4-max-36g-draw-things-i4x-2k.yaml) |
| [**FLUX.2-klein-9B**](models/image/flux2-klein-9b/) | M4 (10-core GPU) / 16GB | `389.12s` *(PyTorch MPS)* | **103.99s** | **3.74×** | `74.56s` floor (`71.7%` Near-Peak) | ⭐ [`m4-16g-mflux-2stage-4bit`](models/image/flux2-klein-9b/profiles/m4-16g-mflux-2stage-4bit.yaml) |
| [**Qwen-Image-2.1 & Turbo**](models/image/qwen-image-2.1/) | M4 (10-core GPU) / 16GB | — | **194.29s** | — | `139.31s` floor (`71.7%` Near-Peak) | 🟠 [`m4-16g-mflux-lowram-turbo-4bit`](models/image/qwen-image-2.1/profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M4 Max (32-core GPU) / 36GB | `644.83s` *(PyTorch MPS)* | **292.18s** | **2.21×** | `149.60s` floor (`51.2%` Kernel Bound) | ⭐ [`m4-max-36g-draw-things-i8x-512p-49f`](models/video/wan2.2-t2v-a14b/profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M6 (12-core GPU) / 16GB | `1252.24s` *(Stock Baseline)* | **378.59s** | **3.31×** | `199.52s` floor (`52.7%` Kernel Bound) | ⭐ [`m6-16g-mlx3-4stage-480p-49f`](models/video/wan2.2-t2v-a14b/profiles/m6-16g-mlx3-4stage-480p-49f.yaml) |
| [**Wan2.2-T2V-A14B**](models/video/wan2.2-t2v-a14b/) | M4 (10-core GPU) / 16GB | — | **1252.24s** | — | `897.86s` floor (`71.7%` Near-Peak) | 🟠 [`m4-16g-mlx3-4stage-480p-49f`](models/video/wan2.2-t2v-a14b/profiles/m4-16g-mlx3-4stage-480p-49f.yaml) |

---

*Own an unverified Apple Silicon tier (`🟡 Pending`)? Submit a reproducible profile via [CONTRIBUTING.md](CONTRIBUTING.md) or `m2m challenge` — **Pomavia Lab** reproduces accepted entries on bare metal and permanently records your `@handle` in [CONTRIBUTORS.md](CONTRIBUTORS.md).*
