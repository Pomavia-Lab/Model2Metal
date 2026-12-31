# MiniMax H3-Image — Apple Silicon Battle-Report Datasheet

> **Slug**: `minimax-h3-image` · **Modality**: Image Generation · **Architecture**: `68.7 GB DiT + 66.7 GB Qwen3-VL Text Encoder (6-step no-CFG)` · **Upstream**: `MiniMaxAI/MiniMax-H3-Image` · **License**: `MiniMax Community` · **Min Unified Memory**: **`24 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`24 GB` Unified Memory** minimum · `18` verified profiles across `7` Mac tiers (`M6 (12-core GPU) / 24GB`, `M6 (12-core GPU) / 32GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M4 Max (40-core GPU) / 128GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 24GB [**36.04s**](profiles/m6-24g-draw-things-i4x-1k.yaml) → M5 Ultra / 256GB [**13.18s**](profiles/m5-ultra-256g-mps-bf16-2k.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy minimax-h3-image --dry-run
m2m deploy minimax-h3-image
m2m run minimax-h3-image
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/minimax-h3-image/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/minimax-h3-image/attribution-waterfall-light.svg" />
    <img alt="MiniMax H3-Image Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/minimax-h3-image/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/minimax-h3-image/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/minimax-h3-image/pareto-and-context-light.svg" />
    <img alt="MiniMax H3-Image Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/minimax-h3-image/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`22` active verified profiles** across **`8` Apple Silicon tiers** · Min Unified Memory: **`24 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `2048x2048` · 6 steps | **13.18s** `warm · v1.0` | 145.7 GB | **1.19× vs Stock** · `+11% Pure Opt` | `84.6%` | <a id="result-feabf4409c43b9257753d825"></a>⭐ [`m5-ultra-256g-mps-bf16-2k`](profiles/m5-ultra-256g-mps-bf16-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-feabf4409c43b9257753d825) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `2048x2048` · 6 steps | **31.31s** `2-stage e2e · v1.0` | 82.9 GB | **0.50× vs Stock** | `68.6%` | <a id="result-cb17174da2c8c20fc2fa59bf"></a>[`m5-ultra-256g-mps-bf16-2k-te-offload`](profiles/m5-ultra-256g-mps-bf16-2k-te-offload.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-cb17174da2c8c20fc2fa59bf) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 6 steps | **32.13s** `warm · v2.0` | 19.5 GB | **6.48× vs Stock** | `32.8%` | <a id="result-1caa785930ec1afe43ce6024"></a>⭐ [`m4-max-128g-draw-things-i8x-1k`](profiles/m4-max-128g-draw-things-i8x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-1caa785930ec1afe43ce6024) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `1024x1024` · 6 steps | **30.98s** `warm · v2.0` | 14.4 GB | **6.72× vs Stock** | `33.9%` | <a id="result-70555bf052d9cb53d708f97b"></a>[`m4-max-128g-draw-things-i4x-1k`](profiles/m4-max-128g-draw-things-i4x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-70555bf052d9cb53d708f97b) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **60.81s** `warm · v2.0` | 14.1 GB | **3.38× vs Stock** | `66.7%` | <a id="result-64b0f49c69ea30a902db9e75"></a>[`m4-max-128g-draw-things-i4x-2k`](profiles/m4-max-128g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-64b0f49c69ea30a902db9e75) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `2048x2048` · 6 steps | **62.22s** `warm · v2.0` | 13.8 GB | **3.30× vs Stock** · `-2% Pure Opt` | `65.0%` | <a id="result-6781c93b822d25da70c5d834"></a>[`m4-max-128g-draw-things-i8x-2k`](profiles/m4-max-128g-draw-things-i8x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-6781c93b822d25da70c5d834) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `2048x2048` · 6 steps | **20.78s** `warm · v2.0` | 38.5 GB | **6.19× vs Stock** · `+197% Pure Opt` | `51.8%` | <a id="result-5b088be1d78d6e7c9d853f5d"></a>⭐ [`m5-ultra-96g-draw-things-i8x-2k`](profiles/m5-ultra-96g-draw-things-i8x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-5b088be1d78d6e7c9d853f5d) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 6 steps | **13.81s** `warm · v2.0` | 37.9 GB | **9.32× vs Stock** | `20.3%` | <a id="result-3cec4e3d7b7597822808ee9f"></a>[`m5-ultra-96g-draw-things-i8x-1k`](profiles/m5-ultra-96g-draw-things-i8x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-3cec4e3d7b7597822808ee9f) |
| M5 Ultra / 96GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **19.09s** `warm · v2.0` | 30.9 GB | **6.74× vs Stock** | `56.4%` | <a id="result-627cce8922b354d7dbd12a61"></a>[`m5-ultra-96g-draw-things-i4x-2k`](profiles/m5-ultra-96g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-627cce8922b354d7dbd12a61) |
| M5 Ultra / 96GB | `BF16/FP16` | PyTorch 2.16.0 MPS + … · `BF16` | `2048x2048` · 6 steps | **61.68s** `2-stage e2e · v2.0` | 78.2 GB | **2.09× vs Stock** | `17.5%` | <a id="result-fedcac3768915896804f7350"></a>[`m5-ultra-96g-mps-bf16-2stage-2k`](profiles/m5-ultra-96g-mps-bf16-2stage-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-fedcac3768915896804f7350) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `1024x1024` · 6 steps | **56.51s** `warm · v1.1` | 12.0 GB | **1.08× vs Stock** | `43.6%` | <a id="result-20e581cd9fcdf5854b0b688f"></a>⭐ [`m1-max-64g-draw-things-i4x-1k`](profiles/m1-max-64g-draw-things-i4x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-20e581cd9fcdf5854b0b688f) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 6 steps | **60.79s** `warm · v1.1` | 12.3 GB | **1.00× vs Stock** | `40.4%` | <a id="result-7ad3697a86eaf50116db816e"></a>[`m1-max-64g-draw-things-i8x-1k`](profiles/m1-max-64g-draw-things-i8x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-7ad3697a86eaf50116db816e) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **195.41s** `warm · v1.1` | 13.0 GB | **1.03× vs Stock** | `48.7%` | <a id="result-07679b13a44a0dfab4d3e622"></a>🟠 [`m1-max-64g-draw-things-i4x-2k`](profiles/m1-max-64g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-07679b13a44a0dfab4d3e622) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `2048x2048` · 6 steps | **200.95s** `warm · v1.1` | 10.6 GB | **1.00× vs Stock** | `47.4%` | <a id="result-0100a49af64a42db7320a497"></a>🟠 [`m1-max-64g-draw-things-i8x-2k`](profiles/m1-max-64g-draw-things-i8x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-0100a49af64a42db7320a497) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **84.16s** `warm · v1.1` | 13.2 GB | **1.03× vs Stock** | `60.1%` | <a id="result-2272748d191d67c1745d83d8"></a>⭐ [`m4-max-36g-draw-things-i4x-2k`](profiles/m4-max-36g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-2272748d191d67c1745d83d8) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `1024x1024` · 6 steps | **64.91s** `warm · v1.1` | 10.9 GB | **1.00× vs Stock** · `+7% Pure Opt` | `27.4%` | <a id="result-e08783c3fbf828cc9e7eea0f"></a>⭐ [`m2-max-32g-draw-things-i4x-1k`](profiles/m2-max-32g-draw-things-i4x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-e08783c3fbf828cc9e7eea0f) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **165.00s** `warm · v1.1` | 10.3 GB | **1.00× vs Stock** | `41.9%` | <a id="result-d3022d5ac500e93a0019adf8"></a>[`m2-max-32g-draw-things-i4x-2k`](profiles/m2-max-32g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-d3022d5ac500e93a0019adf8) |
| M6 (12-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `1024x1024` · 6 steps | **45.93s** `warm · v2.0` | 11.9 GB | **1.00× vs Stock** | `41.0%` | <a id="result-8f2aa456372f6f1dec010118"></a>⭐ [`m6-32g-draw-things-i4x-1k`](profiles/m6-32g-draw-things-i4x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-8f2aa456372f6f1dec010118) |
| M6 (12-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **106.83s** `warm · v2.0` | 12.4 GB | **1.00× vs Stock** | `67.8%` | <a id="result-f6925bdff70edb76fb56eeb3"></a>[`m6-32g-draw-things-i4x-2k`](profiles/m6-32g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-f6925bdff70edb76fb56eeb3) |
| M6 (12-core GPU) / 24GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `1024x1024` · 6 steps | **36.04s** `warm · v2.0` | 3.9 GB | **1.00× vs Stock** | `72.2%` | <a id="result-036932711043478da1854624"></a>⭐ [`m6-24g-draw-things-i4x-1k`](profiles/m6-24g-draw-things-i4x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-036932711043478da1854624) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 6 steps | **54.41s** `warm · v2.0` | 3.5 GB | **1.00× vs Stock** | `72.2%` | <a id="result-c98c8f6284f027bbb86d2924"></a>[`m6-24g-draw-things-i8x-1k`](profiles/m6-24g-draw-things-i8x-1k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-c98c8f6284f027bbb86d2924) |
| M6 (12-core GPU) / 24GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `2048x2048` · 6 steps | **85.43s** `warm · v2.0` | 3.4 GB | **1.00× vs Stock** | `72.2%` | <a id="result-c770a8b61599afe63cd65383"></a>[`m6-24g-draw-things-i4x-2k`](profiles/m6-24g-draw-things-i4x-2k.yaml) · [Result](https://model2metal.dev/models/minimax-h3-image/?utm_source=github&utm_medium=model_readme#result-c770a8b61599afe63cd65383) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16` | `BF16/FP16` | `BF16` | `1.0000` | `0.0000` | `PASS` | Lossless BF16 reference across 3 fixed seed=42 prompts at 1024x1024 (MiniMaxAI/MiniMax-H3-Image). |
| `draw-things-i8x` | `8-bit` | `i8x` | `0.8619` | `0.0855` | `PASS` | 8-bit block-32 (i8x) DiT + 8-bit Qwen3-VL TE measured on M5 Ultra 256GB vs MiniMaxAI/MiniMax-H3-Image BF16 reference at 1024x1024. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Undisputed #1 open-weights image model on 256 GB M5 Ultra — **fastest AND highest quality at 2K–4K** with perfect Chinese + English typography!

| Precision | Resolution | Steps | Gen Time | Peak Wired | Quality |
|---|---|---:|---:|---:|---|
| **BF16 (Recommended)** | **1024×1024** *(min_area=1024)* | 6 | **3.6 s** | 145.6 GB | Crisp CJK+EN |
| **BF16 (Recommended)** | **2048×2048** | 6 | **14.6 s** | 145.6 GB | Photorealistic, exact calligraphy |
| BF16 | **4096×4096 (16 MP)** | 6 | **70.8 s** | 151.6 GB | Native 4K details, no upscaler |
| FP16 | 2048×2048 | 6 | 15.7 s | 144.0 GB | Slower than BF16 on M5 — stick to BF16 |

### E-002 Engineering Traceability & 128 GB Mac Unlock (2026-12-08)

- **256 GB Resident Warm Steady-State**: Post-JIT warm median drops `2048x2048` 6-step `-9.7%` (`14.6s -> 13.18s`, `[13.15, 13.18, 13.18]`, `84.6%` Compute Roofline) and `1024x1024` `-6.1%` (`3.6s -> 3.38s`).
- **128 GB M4/M5 Max Unlock (`run_h3_offload_or_warm.py` / `enable_two_stage_mps_offload`)**: Overriding `_execution_device -> mps` and keeping the 62 GB Qwen3-VL `text_encoder` and 62 GB DiT mutually exclusive on MPS slashes Peak Wired **-43.1%** (`145.7 -> 82.9 GB`, `31.31s` incl. 62 GB staging, `NaN=False`), unlocking 2K generation on 128 GB Macs.

### Apple M4 Max 36GB Cross-Tier Unlock (E-008 · `min_ram_gb: 128 -> 36`, Zero-Sudo)

- **World-First 36 GB Zero-Swap Unlock (`m4-max-36g-draw-things-i4x-2k.yaml`)**: `Draw Things CLI v26.1128.0` (`minimax_h3_image_i4x.ckpt` `25.95 GB` + `qwen_3_vl_32b_50_i8x.ckpt` `26.55 GB` + `minimax_h3_image_vae_f16.ckpt` `1.17 GB`) runs 100% zero-sudo and **zero-swap (`swapouts_delta = 0`)** on a 36 GB Mac Studio M4 Max in only **`13.23 GB` peak Wired**:
  - **2K (`2048x2048`, 6 steps, 3-seed verified)**: **`84.16s`** (`cold 86.87s`, `[86.87, 84.14, 84.19]`, `nan=False`, `std=65.57`, **Usable `<=180s`**!).
  - **1K (`1024x1024`)**: **`58.47s`** (`12.18 GB` Wired, `sw=0`).
  - **Native 4K 16MP (`4096x4096`)**: **`398.88s`** (`6.6 min`, `11.97 GB` Wired, `std=67.37`, `sw=0`).
- **4D Cost Disclosure**: Replaces BF16 MPS (`82.9–145.7 GB` Wired) with `4-bit S` DiT quantization + pruned 50-layer `Qwen3-VL-32B` `i8x` TE via closed free Draw Things CLI (`53.7 GB` disk), cutting minimum RAM `3.55x` (`128 -> 36 GB`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **1K Daily Best + 64GB-Exclusive 8-Bit `i8x` Upgrade**: On M1 Max's 512-bit `400 GB/s` bus, `Draw Things CLI v26.1128.0` **`i4x 1K`** renders in **`56.51s`** (`11.96 GB` Wired, `sw=0`, Usable — beating 32C M4 Max 36GB `58.47s`!), and 64GB-exclusive **`i8x 1K` (32 GB 8-bit S DiT)** renders in **`60.79s`** (`12.29 GB` Wired, `sw=0`, only `+4.28s` for 8-bit precision!).
- **2K Experimental Companions**: `2048x2048` completes strictly zero-swap in **`195.41s` (`i4x`, `13.00 GB`)** and **`200.95s` (`i8x`, `10.63 GB`)** (`180-300s` Experimental tier, `recommended: false`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · World-First `36 GB -> 32 GB` Usable Unlock!)

- **Zero-Sudo 1K & 2K Both Enter Usable `<=180s` (`min_ram_gb: 36 -> 32`)**: `Draw Things CLI v26.1128.0 i4x` renders **1K in `64.91s`** (`cold 68.93s`, `10.94 GB` Wired, `sw=0`) AND **2K (`2048x2048`) in `165.00s`** (`3-seed [163.85, 166.07, 163.92]`, `10.32 GB` Wired, `sw=0`) — beating 64GB M1 Max 24c's 2K (`195.41s`) by **`-15.6%`**! Negative ablation: 8-bit `i8x` (`32 GiB` ckpt) triggers `41,864` swaps during 32GB cold load and is excluded.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, Zero-Sudo)

- **1K & 2K Both Zero-Swap Usable (`m6-32g-draw-things-i4x-1k.yaml` / `2k.yaml`)**: `Draw Things CLI v26.1128.0 i4x` renders **1K (`1024x1024`) in `45.93s`** (`11.90 GB` Wired, `0` swap, **`1.41x` faster than 30C M2 Max 32GB's `64.91s`**) and **2K (`2048x2048`) in `106.83s`** (`12.45 GB` Wired, `0` swap, **`1.54x` faster than M2 Max 32GB**, solidly Usable `<=180s`).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, Zero-Sudo)

- **8-Bit Smooth 1K & 1-Minute 2K Champions**: `Draw Things CLI i8x` renders 1K in **Smooth `32.14s`** (`19.54 GB` Wired, `0` swap; `i4x` `30.98s`) and native 2K (`2048x2048`) in **`62.22s`** (`13.81 GB`, `0` swap; `i4x` `60.81s`, `-27%` faster than 32C M4 Max 36GB `84.16s`).
- **128 GB Unified-RAM Negative Ablation**: Keeping both 66.7 GB Qwen3-VL TE and 66.3 GB BF16 DiT resident via PyTorch `.to('cpu')` exceeds 128 GB physical memory (~140 GB total), triggering **`4.02M–4.07M` swapouts** (`205–208s`), confirming why quantized Draw Things (`i8x/i4x`) or strict process-evict loading is required for zero-swap on 128 GB Macs.
### Apple M6 24GB Historic Cross-Tier Unlock (E-014 · `32 GB -> 24 GB` Zero-Sudo Smooth!)

- **34B Flagship Unlocked Smooth Zero-Swap on 24GB (`m6-24g-draw-things-i4x-1k`)**: Leveraging `Draw Things CLI v26.1128.0` layer-wise Metal streaming on `macOS 27.3`, `1024x1024 i4x` renders in **`36.04s warm <=45s Smooth`** (`44.04s` cold, `3.86 GB` Wired, `0` swap — bit-for-bit identical PNG SHA-256 to M6 32GB E-012 while **`+27.5%` faster** and `1.80x` faster than M2 Max 32GB!), officially lowering `min_ram_gb: 32 -> 24`.
- **First-Ever 24GB 8-Bit & Native 2K Unlocks**: `i8x` 8-bit 1K finishes zero-swap in **`54.41s warm`** (`3.51 GB` Wired, visually cleaner typography than `i4x`), and native `2048x2048` 2K `i4x` finishes in **`85.43s warm`** (`3.42 GB` Wired, `+25.0%` faster than M6 32GB!).

### Apple M5 Ultra 96GB Historic Zero-Sudo Lossless BF16 2K Unlock (E-016 · 80-core Apple10 NAX GPU)

- **World-First 96GB Zero-Sudo 100% Lossless BF16 Native 2K (`m5-ultra-96g-mps-bf16-2stage-2k` via [`run_h3_2stage.py`](run_h3_2stage.py))**: On Unified Memory, PyTorch single-process `.to('cpu')` does not release physical RAM, leaving both the 62.15 GiB Qwen3-VL TE and 61.74 GiB DiT resident (~124 GiB) and triggering **`4,738,558` swapouts (`128.71s`)** even with `sudo`. Our true 2-Stage subprocess isolation streams only the active 50 layers of Qwen3-VL (skipping vision tower, layers 50–63, and `lm_head` with `max_abs_diff = 0.0`, saving `15.27 GiB`) with `MADV_DONTNEED`, exits cleanly so XNU reclaims 100% of Stage 1 RAM, then runs BF16 DiT + VAE in Stage 2: **`61.68s` end-to-end (`2.09x` faster than single-process TE-offload!), `78.20 GB` peak Wired, `0` swap, pixel-identical `SSIM = 1.0000 / LPIPS = 0.0000 / max_abs_px_diff = 0.0`**.
- **20.8-Second 2K Daily Champion & 1K/i4x Companions**: `Draw Things CLI i8x` renders native `2048x2048` 2K in **`20.78s` warm** (`38.52 GB` Wired, `0` swap, 🟢 Smooth), `1024x1024` 1K in **`13.81s`** (`37.85 GB`), and `i4x` 2K in **`19.09s`** (`30.89 GB`).
