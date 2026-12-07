<div align="center">

<a href="https://model2metal.dev">
  <img src="docs/assets/og-banner.jpg" alt="Model2Metal — Find the Exact Mac for Local AI" width="840" />
</a>

# ⚡ Model2Metal

### Pushing Frontier AI Models to the Bare Metal on Apple Silicon

**Community-submitted optimization recipes & MPS/MLX patches, bare-metal reproduced by [Pomavia Lab](https://pomavia.com), and permanently recorded for every contributor.**

[![Website](https://img.shields.io/badge/Website-model2metal.dev-0ea5e9.svg)](https://model2metal.dev)
[![Verification Lab](https://img.shields.io/badge/Hardware_Lab-Pomavia_Lab-10b981.svg)](https://pomavia.com)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)
[![Models](https://img.shields.io/badge/Models-18_Frontier_Models-brightgreen.svg)](LEADERBOARD.md)
[![Profiles](https://img.shields.io/badge/Pomavia_Verified-32_Configs-orange.svg)](CONTRIBUTORS.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-ff69b4.svg)](CONTRIBUTING.md)

[**🌐 Live Interactive Leaderboard (model2metal.dev)**](https://model2metal.dev) · [English](README.md) · [简体中文](README.zh-CN.md) · [Leaderboard](LEADERBOARD.md) · **[Hardware Matrix](MATRIX.md)** · [Permanent Contributor Ledger](CONTRIBUTORS.md) · [5 Apple Silicon Laws](docs/laws/01-system-baseline.md) · [Submit Recipe / Patch](CONTRIBUTING.md)

</div>

---

## Why Model2Metal?

Apple Silicon optimization knowledge is scattered across hundreds of Reddit threads, Discord messages, and outdated M1–M3 blog posts. Worse, many old tricks **actively hurt performance on M4/M5** (for example, Dual-ANE prefill is up to **57% slower** than M5 `Q4A8` GPU prefill, and blind KV quantization slows down MLA/GDN models by **10%–38%**).

**Model2Metal** is an executable, model-centric open-source registry where **every frontier model gets its own directory** containing:
- **Verified hardware profiles (`profiles/*.yaml`)** — exact engine flags, one-click `omlx-recipe` strings, `llama-server` / `mflux` / `diffusers` commands, peak wired memory, and quality-check proof.
- **Original Apple Silicon patches (`model2metal/patches/`)** — drop-in Python fixes for real macOS Metal/MPS blockers (like the `MPSGraph INT_MAX` crash in `pi-H3 1.5` and 95 KB online AdaLN rank-8 folding that saves **26 GB RAM**).
- **One CLI (`m2m`)** — detect your Mac's chip & RAM, recommend models that fit, inspect recipes, tune `iogpu.wired_limit_mb`, and validate community PRs.

---

## Operating Model: Community Submission + Pomavia Lab Verification

Model2Metal runs on a strict **Community Submission + Hardware Lab Verification** workflow so every benchmark is zero-hype, hardware-reproducible, and fairly credited:

1. **Community Submission (`m2m challenge` / PR / Issue)**: Developers submit optimization recipes, quantization configs, or 4-tier code/kernel patches (`Engine Recipe` · `python-hook` · `weight-surgery` · `metal-kernel / git-diff`). Even if you don't own a 256 GB or 512 GB Mac Studio, you can submit recipes or patches for lab verification.
2. **Pomavia Lab Bare-Metal Reproduction**: **[Pomavia Lab](https://pomavia.com)** serves as the official bare-metal Apple Silicon testing lab for Model2Metal. Every accepted submission is reproduced on physical Apple Silicon hardware (`cold-cache`, `vm_stat` wired RAM audit, `iostat` NVMe swap verification, and mandatory `3/3` output quality checks).
3. **Permanent Record & Attribution**: Once reproduced by Pomavia Lab, both the verified benchmark result (`verified_by: Pomavia Lab`) and the submitting developer's `@contributor` handle are **permanently recorded** in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), [`LEADERBOARD.md`](LEADERBOARD.md), `models/*/*/profiles/*.yaml`, and [model2metal.dev](https://model2metal.dev) — even if a later breakthrough sets an even faster record.

---

## Headline Results (Verified on Apple M5 Ultra 256 GB)

### Frontier LLMs (Pure-RAM & >256 GB Hybrid SSD)

| Model | Engine & Winning Recipe | Peak PP | Peak TG | Long-Ctx TG | Peak Wired | Directory |
|---|---|---:|---:|---:|---:|---|
| **`Gemma-4-26B-A4B`** *(26B MoE, 4-bit)* | oMLX `0.8.5 DFlash(b9)+TQ4` | **7,245 tok/s** | **328.9 tok/s** *(+19.6% vs 0.8.3)* | 64K: `122.3` *(+56%)* | 32.6 GB | [`models/llm/gemma-4-26b-a4b`](models/llm/gemma-4-26b-a4b) |
| **`Qwen4-35B-A3B`** *(35B MoE, `oQ4e` / `oQ8h`)* | oMLX `0.8.6rc1 Q4A8(m64)+DFlash2+BF16 KV` | **12,660 tok/s** *(@16K)* | **308.9 tok/s** *(B4: 494; oQ8h: 236)* | 64K: `245.5` | 44.1 GB | [`models/llm/qwen4-35b-a3b`](models/llm/qwen4-35b-a3b) |
| **`Qwen3.6-35B-A3B`** *(35B MoE, 4-bit)* | oMLX `0.8.6rc1 Q4A8(m64)+DFlash+BF16 KV` | **11,046 tok/s** *(@16K)* | **305.3 tok/s** *(+68.6%; B4: 497)* | 64K: `195.9` | 32.3 GB | [`models/llm/qwen3.6-35b-a3b`](models/llm/qwen3.6-35b-a3b) |
| **`Qwen3.8-Flash-Next`** *(180B, 8-bit near-lossless)* | oMLX `0.8.6rc1 Q8A8(m64)+TQ8+MTP5` | **6,182 tok/s** *(@32K, +10.7% @64K)* | **133.0 tok/s** *(B4: 157, +28.7%)* | 128K: `92.3` | 210.3 GB | [`models/llm/qwen3.8-flash-next`](models/llm/qwen3.8-flash-next) |
| **`DeepSeek-V4.1-Flash`** *(552B MoE, `oQ2.5e-mtp`)* | oMLX `Engram-SSD+Q4A8(m64)+CED+BF16 KV+MTP5` | **3,252 tok/s** *(+98%)* | **108.2 tok/s** *(+97%)* | 64K: `108.2` | 223.0 GB | [`models/llm/deepseek-v4.1-flash`](models/llm/deepseek-v4.1-flash) |
| **`DeepSeek-V4.1-Flash-1017`** *(510 GB Official FP8!)* | oMLX 5-Tech Double-Hybrid (`Engram+MoE 0.70+A8+CED+MTP5`) | **1,031 tok/s** | **31.2 tok/s** *(+395%)* | 32K: `26.3` | 220.8 GB | [`models/llm/deepseek-v4.1-flash`](models/llm/deepseek-v4.1-flash) |
| **`GLM-5.3-Flash`** *(320B MoE, 4-bit)* | oMLX `Pure-RAM+MTP5+TQ8` | **2,374 tok/s** *(+136%)* | **168.1 tok/s** | 128K: `155.9` | 195.9 GB | [`models/llm/glm-5.3-flash`](models/llm/glm-5.3-flash) |
| **`Muse-Spark-Open-816B`** *(820B, `UD-IQ2_XXS`)* | llama.cpp Metal 4 `-b 8192 -ub 8192 -ctk f16 -lm mmap` | **711.9 tok/s** *(+33%)* | **30.5 tok/s** | 80K: `24.1` *(0-swap)* | 226.0 GB | [`models/llm/muse-spark-open-816b`](models/llm/muse-spark-open-816b) |

### Frontier Image & Video Generation (All Outputs Visually Verified)

| Model | Task | Winning Recipe | Latency | Speedup | Peak Wired | Directory |
|---|---|---|---:|---:|---:|---|
| **`MiniMax H3-Image`** | Image (T2I) | diffusers MPS BF16 (6 steps, no CFG) | **3.6s** (1K) · **14.6s** (2K) · **70.8s** (4K) | Native 6-step | 145.6 GB | [`models/image/minimax-h3-image`](models/image/minimax-h3-image) |
| **`FLUX.2-klein-9B`** | Image (T2I) | diffusers MPS warm / mflux MLX 8-bit | **3.45s** (MPS) · **5.7s** (MLX 8-bit) | 4-step (5× less RAM in MLX 2K) | **20.0 GB** *(MLX)* | [`models/image/flux2-klein-9b`](models/image/flux2-klein-9b) |
| **`Z-Image-Turbo`** | Image (T2I) | mflux MLX 8-bit / BF16 (8–9 steps) | **7.9–8.9s** (1K) · **10.8s** (16:9) | 8–9 steps | 31.4–36.8 GB | [`models/image/z-image-turbo`](models/image/z-image-turbo) |
| **`Qwen-Image-2.1 / Turbo`** | Image (T2I) | mflux MLX 8-bit (+22% vs MPS) | **21.1s** (Std) · **11.4s / 35.2s** (Turbo 1K/2K) | **3.0×** (2K Turbo) | ~33 GB | [`models/image/qwen-image-2.1`](models/image/qwen-image-2.1) |
| **`MiniMax H3 + pi-H3 1.5`** | Video + 32 kHz Audio | **AdaLN Fold (-26 GB) + 16K Chunked DWD** | **82.8s** (2-step) · **162.2s** (4-step) · **583.7s** (10.1s!) | **13.8× – 27.0×** *(vs 37.2m)* | 147.5 GB | [`models/video/minimax-h3`](models/video/minimax-h3) |
| **`Wan2.2-T2V-A14B`** | Video (T2V) | **`lightx2v` 4-step Dual-LoRA + BF16 VAE** | **82.5s** (480p) · **357.3s** (720p HD) | **21.4×** *(vs 29.4m)* | **90.0 GB** (480p) / **109.8 GB** (720p) | [`models/video/wan2.2-t2v-a14b`](models/video/wan2.2-t2v-a14b) |

> Full 32-profile breakdown across all 18 models: see **[LEADERBOARD.md](LEADERBOARD.md)** and the 2D Chip × RAM lookup **[MATRIX.md](MATRIX.md)**.

---

## Quick Start (`m2m` CLI)

```bash
git clone https://github.com/Pomavia-Lab/Model2Metal.git
cd Model2Metal
pip install -e .

# 1. Detect your Mac chip, RAM, wired memory limit & NVMe headroom
m2m detect

# 2. See every model & winning recipe that fits your Mac (or simulate any RAM tier!)
m2m recommend
m2m recommend --ram 128 --category video

# 3. Inspect a model's full recipes, omlx-recipe strings, and launch commands
m2m show deepseek-v4.1-flash
m2m show minimax-h3

# 4. Generate safe sysctl wired-memory commands for your RAM tier
m2m sys-tune --ram 256
```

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

We lit up **Apple M5 Ultra 256 GB** first. See the auto-generated 2D **Chip × RAM × Model** quick-lookup table & Three-Point Baseline Ruler in **[MATRIX.md](MATRIX.md)**! **Your Mac is the missing piece!** Submit a single YAML profile via PR in 3 minutes (see [CONTRIBUTING.md](CONTRIBUTING.md)) and get credited on [LEADERBOARD.md](LEADERBOARD.md):

| Chip / RAM Tier | LLM Profiles | Image Profiles | Video Profiles | Status |
|---|:---:|:---:|:---:|---|
| **M5 Ultra · 256 GB** | ✅ 16 verified | ✅ 7 verified | ✅ 9 verified | **Reference Baseline** |
| **M5 Ultra · 512 GB** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | Needed for full 4-bit 552B / 753B / 1T |
| **M4 Max / M5 Max · 128 GB** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | High demand (`Wan2.2` 720p BF16 VAE fits!) |
| **M4 Pro / Max · 48–64 GB** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | High demand (`Qwen-Image-2.1`, `Z-Image-Turbo`) |
| **M4 · 16–32 GB** | 🟡 PR Welcome | 🟡 PR Welcome | — | High demand (`FLUX.2-klein-9B`, `Gemma-4`, `Qwen3.8-27B`) |
| **M1 / M2 / M3 Max & Ultra** | 🟡 PR Welcome | 🟡 PR Welcome | 🟡 PR Welcome | Compare ANE vs GPU & cross-gen scaling |

---

## Repository Structure

```text
Model2Metal/
├── models/
│   ├── llm/          # 11 frontier LLM directories (each with README, meta.yaml, profiles/)
│   ├── image/        # 5 frontier Image directories (FLUX.2-klein-4B/9B, MiniMax H3-Image, Qwen-Image-2.1/Turbo, Z-Image-Turbo)
│   └── video/        # 2 frontier Video directories (MiniMax H3 + pi-H3 1.5, Wan2.2-T2V-A14B)
├── model2metal/
│   ├── cli.py        # `m2m` CLI (detect, list, recommend, show, sys-tune, validate, leaderboard)
│   ├── patches/      # Importable MPS/MLX optimization patches
│   └── bench/        # Wired memory sampler & deterministic quality checkers
├── docs/laws/        # The 5 empirical Apple Silicon inference laws
├── scripts/          # Leaderboard, Matrix & contributor ledger generator, schema/AST validator, SOTA radar
├── CONTRIBUTORS.md   # Auto-generated permanent contributor & Pomavia Lab verification ledger
├── MATRIX.md         # Auto-generated 2D Chip × RAM × Model lookup & Three-Point Baseline Ruler
└── LEADERBOARD.md    # Auto-generated from models/*/*/profiles/*.yaml
```

---

## License & Acknowledgments

Licensed under **Apache 2.0**.  
Official bare-metal Apple Silicon reproduction is performed by **[Pomavia Lab](https://pomavia.com)**. Initial M5 Ultra 256 GB profiles and original MPS/MLX patches contributed by [**@hiddendevj**](https://github.com/hiddendevj) — see **[CONTRIBUTORS.md](CONTRIBUTORS.md)** for the permanent contributor ledger.
