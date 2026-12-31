# Wan2.2-T2V-A14B — Apple Silicon Battle-Report Datasheet

> **Slug**: `wan2.2-t2v-a14b` · **Modality**: Video & Audio-Video Generation · **Architecture**: `Dual 14B MoE Video DiT (28B total, 81f @ 16fps)` · **Upstream**: `Wan-AI/Wan2.2-T2V-A14B-Diffusers` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `25` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**378.6s**](profiles/m6-16g-mlx3-4stage-480p-49f.yaml) → M5 Ultra / 256GB [**82.50s**](profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy wan2.2-t2v-a14b --dry-run
m2m deploy wan2.2-t2v-a14b
m2m run wan2.2-t2v-a14b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `12.2 min` @ 49f Usable / `24.2 min` @ 81f Exp · `M4` `21.1 min` @ 49f Exp, `11–13 GB` Wired, zero swap)**: Uses [`wan22_mlx_24gb.py`](wan22_mlx_24gb.py) (`--bits 4` or `--bits 6`) to eliminate PyTorch MPS's 14.85M swapouts. (M4 24GB 81f clips exceed the 30-minute usability gate at `41.9 min` and are documented below as negative ablations rather than admitted profiles.)

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/wan2.2-t2v-a14b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/wan2.2-t2v-a14b/attribution-waterfall-light.svg" />
    <img alt="Wan2.2-T2V-A14B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/wan2.2-t2v-a14b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/wan2.2-t2v-a14b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/wan2.2-t2v-a14b/pareto-and-context-light.svg" />
    <img alt="Wan2.2-T2V-A14B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/wan2.2-t2v-a14b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`50` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `832x480` · 81f (5.06s) · 4 steps | **82.5s** `warm · v1.0` | 90.0 GB | **21.4× vs Stock** · `+923% Pure Opt` | `71.8%` | <a id="result-0fcca9dc78225400fa9c1a5b"></a>⭐ [`m5-ultra-256g-lightning4-480p-bf16vae`](profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-0fcca9dc78225400fa9c1a5b) |
| M5 Ultra / 256GB | `8-bit` | Native MLX 0.32.5 · `MLX 8-bit` | `832x480` · 81f (5.06s) · 4 steps | **88.7s** `2-stage e2e · v1.0` | 31.5 GB | **19.9× vs Stock** | `67.4%` | <a id="result-63ae245292b4c6f864613578"></a>[`m5-ultra-256g-mlx8-seq-480p`](profiles/m5-ultra-256g-mlx8-seq-480p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-63ae245292b4c6f864613578) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `1280x720` · 81f (5.06s) · 4 steps | **357.3s** `warm · v1.0` | 109.8 GB | **11.1× vs Stock** | `75.5%` | <a id="result-4ba3aef00c92f686fd37f72d"></a>[`m5-ultra-256g-lightning4-720p-bf16vae`](profiles/m5-ultra-256g-lightning4-720p-bf16vae.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-4ba3aef00c92f686fd37f72d) |
| M5 Ultra / 256GB | `8-bit` | Native MLX 0.32.5 · `MLX 8-bit` | `1280x720` · 81f (5.06s) · 4 steps | **373.7s** `warm · v1.0` | 99.8 GB | **10.7× vs Stock** | `72.2%` | <a id="result-c608e737d9fab5f6703407ac"></a>[`m5-ultra-256g-mlx8-dual-720p`](profiles/m5-ultra-256g-mlx8-dual-720p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-c608e737d9fab5f6703407ac) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `832x480` · 81f (5.06s) · 40 steps | **819.4s** `warm · v1.0` | 105.0 GB | **2.15× vs Stock** | `64.8%` | <a id="result-119d9103ff8b8c2a0b4238af"></a>[`m5-ultra-256g-fbcache-480p`](profiles/m5-ultra-256g-fbcache-480p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-119d9103ff8b8c2a0b4238af) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `832x480` · 81f (5.06s) · 40 steps | **843.9s** `warm · v1.0` | 100.9 GB | **2.09× vs Stock** | `62.9%` | <a id="result-bcae82fbbe1f5c4768393df4"></a>[`m5-ultra-256g-taylorseer-480p`](profiles/m5-ultra-256g-taylorseer-480p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-bcae82fbbe1f5c4768393df4) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **228.1s** `2-stage e2e · v2.0` | 12.9 GB | **1.54× vs Stock** · `+33% Pure Opt` | `47.3%` | <a id="result-c792dc5ede369fbca115b3a2"></a>⭐ [`m4-max-128g-draw-things-i8x-448p-49f`](profiles/m4-max-128g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-c792dc5ede369fbca115b3a2) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 49f (3.06s) · 4 steps | **265.2s** `2-stage e2e · v2.0` | 13.0 GB | **1.32× vs Stock** · `+15% Pure Opt` | `45.1%` | <a id="result-3136b171d01b8edc0c19afb9"></a>[`m4-max-128g-draw-things-i8x-512p-49f`](profiles/m4-max-128g-draw-things-i8x-512p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-3136b171d01b8edc0c19afb9) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **303.8s** `2-stage e2e · v2.0` | 22.7 GB | **1.15× vs Stock** | `37.2%` | <a id="result-278f69c4b1e85b7852ee769c"></a>[`m4-max-128g-mlx8-dual-480p-49f`](profiles/m4-max-128g-mlx8-dual-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-278f69c4b1e85b7852ee769c) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 81f (5.06s) · 4 steps | **453.1s** `2-stage e2e · v2.0` | 15.2 GB | **1.35× vs Stock** · `+31% Pure Opt` | `44.8%` | <a id="result-ca23fd887f054bfa14bea930"></a>[`m4-max-128g-draw-things-i8x-448p-81f`](profiles/m4-max-128g-draw-things-i8x-448p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-ca23fd887f054bfa14bea930) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 81f (5.06s) · 4 steps | **568.6s** `2-stage e2e · v2.0` | 15.4 GB | **1.07× vs Stock** · `+4% Pure Opt` | `43.2%` | <a id="result-db575d17db7df7f518a66d64"></a>[`m4-max-128g-draw-things-i8x-512p-81f`](profiles/m4-max-128g-draw-things-i8x-512p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-db575d17db7df7f518a66d64) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `832x480` · 81f (5.06s) · 4 steps | **592.4s** `2-stage e2e · v2.0` | 23.6 GB | **1.03× vs Stock** | `39.1%` | <a id="result-4f10174866542dd9be61efbd"></a>[`m4-max-128g-mlx8-dual-480p-81f`](profiles/m4-max-128g-mlx8-dual-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-4f10174866542dd9be61efbd) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1280x704` · 49f (3.06s) · 4 steps | **873.5s** `2-stage e2e · v2.0` | 19.1 GB | **1.18× vs Stock** · `+20% Pure Opt` | `46.2%` | <a id="result-de7f4d75998d35fcd860e0fe"></a>[`m4-max-128g-draw-things-i8x-704p-49f`](profiles/m4-max-128g-draw-things-i8x-704p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-de7f4d75998d35fcd860e0fe) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `1280x720` · 49f (3.06s) · 4 steps | **1045.5s** `2-stage e2e · v2.0` | 36.7 GB | **0.99× vs Stock** | `39.6%` | <a id="result-a5ba9709c745f494c2978587"></a>🟠 [`m4-max-128g-mlx8-dual-720p-49f`](profiles/m4-max-128g-mlx8-dual-720p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-a5ba9709c745f494c2978587) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **37.5s** `2-stage e2e · v2.0` | 36.0 GB | **1.59× vs Stock** · `+36% Pure Opt` | `75.9%` | <a id="result-8014bf8d96e82359002c0ce4"></a>⭐ [`m5-ultra-96g-draw-things-i8x-448p-49f`](profiles/m5-ultra-96g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-8014bf8d96e82359002c0ce4) |
| M5 Ultra / 96GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **51.2s** `2-stage e2e · v2.0` | 63.0 GB | **1.09× vs Stock** | `59.0%` | <a id="result-3a34087800d39cb831a776cc"></a>[`m5-ultra-96g-mlx8-dual-int8qmm-480p-49f`](profiles/m5-ultra-96g-mlx8-dual-int8qmm-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-3a34087800d39cb831a776cc) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 81f (5.06s) · 4 steps | **68.6s** `2-stage e2e · v2.0` | 37.8 GB | **1.34× vs Stock** | `78.6%` | <a id="result-fc238b3972836df37191d25a"></a>[`m5-ultra-96g-draw-things-i8x-512p-81f`](profiles/m5-ultra-96g-draw-things-i8x-512p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-fc238b3972836df37191d25a) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1280x704` · 49f (3.06s) · 4 steps | **100.7s** `2-stage e2e · v2.0` | 39.9 GB | **1.64× vs Stock** | `76.2%` | <a id="result-a09717f49fb95235e1510c0b"></a>[`m5-ultra-96g-draw-things-i8x-704p-49f`](profiles/m5-ultra-96g-draw-things-i8x-704p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-a09717f49fb95235e1510c0b) |
| M5 Ultra / 96GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `1280x720` · 49f (3.06s) · 4 steps | **164.7s** `2-stage e2e · v2.0` | 33.6 GB | **2.07× vs Stock** | `47.6%` | <a id="result-60215ccbc8445d951fad2af1"></a>[`m5-ultra-96g-mlx8-3stage-int8qmm-720p-49f`](profiles/m5-ultra-96g-mlx8-3stage-int8qmm-720p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-60215ccbc8445d951fad2af1) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1280x704` · 81f (5.06s) · 4 steps | **183.0s** `2-stage e2e · v2.0` | 43.4 GB | **1.93× vs Stock** | `79.1%` | <a id="result-221cd00bc00bf0b8957b23b8"></a>[`m5-ultra-96g-draw-things-i8x-704p-81f`](profiles/m5-ultra-96g-draw-things-i8x-704p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-221cd00bc00bf0b8957b23b8) |
| M5 Ultra / 96GB | `8-bit` | Native MLX 0.33.0 Video · `MLX 8-bit` | `1280x720` · 81f (5.06s) · 4 steps | **353.9s** `2-stage e2e · v2.0` | 39.6 GB | **0.96× vs Stock** | `43.8%` | <a id="result-cdb36cd62a5298283f31aaba"></a>[`m5-ultra-96g-mlx8-3stage-int8qmm-720p-81f`](profiles/m5-ultra-96g-mlx8-3stage-int8qmm-720p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-cdb36cd62a5298283f31aaba) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **587.5s** `2-stage e2e · v1.1` | 7.9 GB | **2.45× vs Stock** · `+16% Pure Opt` | `42.9%` | <a id="result-22c8d33d56d4c0c15aa2b3b9"></a>⭐ [`m1-max-64g-draw-things-i8x-448p-49f`](profiles/m1-max-64g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-22c8d33d56d4c0c15aa2b3b9) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Native MLX Video · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **682.0s** `2-stage e2e · v1.1` | 14.6 GB | **2.11× vs Stock** · `+0% Pure Opt` | `39.1%` | <a id="result-df259b60b796c2091c47d8f0"></a>[`m1-max-64g-mlx8-fp16-480p-49f`](profiles/m1-max-64g-mlx8-fp16-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-df259b60b796c2091c47d8f0) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 81f (5.06s) · 4 steps | **1149.3s** `2-stage e2e · v1.1` | 9.7 GB | **1.58× vs Stock** · `+16% Pure Opt` | `41.0%` | <a id="result-763e5801e5727ba94bbf5fc1"></a>🟠 [`m1-max-64g-draw-things-i8x-448p-81f`](profiles/m1-max-64g-draw-things-i8x-448p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-763e5801e5727ba94bbf5fc1) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | Native MLX Video · `MLX 4-bit` | `832x480` · 81f (5.06s) · 4 steps | **1335.0s** `2-stage e2e · v1.1` | 14.6 GB | **1.36× vs Stock** · `+1% Pure Opt` | `40.4%` | <a id="result-ef173350a15fa6cf1b260f29"></a>🟠 [`m1-max-64g-mlx4-fp16-480p-81f`](profiles/m1-max-64g-mlx4-fp16-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-ef173350a15fa6cf1b260f29) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 49f (3.06s) · 4 steps | **292.2s** `2-stage e2e · v1.1` | 11.6 GB | **2.21× vs Stock** · `+30% Pure Opt` | `51.2%` | <a id="result-6d555ef35b8113dc6e5b4b73"></a>⭐ [`m4-max-36g-draw-things-i8x-512p-49f`](profiles/m4-max-36g-draw-things-i8x-512p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-6d555ef35b8113dc6e5b4b73) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Native MLX 0.32.5 · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **385.9s** `2-stage e2e · v1.1` | 15.0 GB | **1.67× vs Stock** | `36.5%` | <a id="result-79af66a73e54818a2ef42376"></a>[`m4-max-36g-mlx8-seq-480p-49f`](profiles/m4-max-36g-mlx8-seq-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-79af66a73e54818a2ef42376) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 81f (5.06s) · 4 steps | **650.3s** `2-stage e2e · v1.1` | 15.0 GB | **1.17× vs Stock** | `47.1%` | <a id="result-8afda9600f9a7af78774f644"></a>[`m4-max-36g-draw-things-i8x-512p-81f`](profiles/m4-max-36g-draw-things-i8x-512p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-8afda9600f9a7af78774f644) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Native MLX 0.32.5 · `MLX 8-bit` | `832x480` · 81f (5.06s) · 4 steps | **769.4s** `2-stage e2e · v1.1` | 14.8 GB | **1.00× vs Stock** | `37.5%` | <a id="result-7eabcd98f8c98ef2f756f961"></a>[`m4-max-36g-mlx8-seq-480p-81f`](profiles/m4-max-36g-mlx8-seq-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-7eabcd98f8c98ef2f756f961) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Native MLX 0.32.5 · `MLX 8-bit` | `1280x720` · 49f (3.06s) · 4 steps | **1354.8s** `2-stage e2e · v1.1` | 15.2 GB | **1.00× vs Stock** | `38.2%` | <a id="result-a0aa0b26fbfa073fe345f1a4"></a>🟠 [`m4-max-36g-mlx8-seq-720p-49f`](profiles/m4-max-36g-mlx8-seq-720p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-a0aa0b26fbfa073fe345f1a4) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **433.6s** `2-stage e2e · v1.1` | 9.0 GB | **3.17× vs Stock** · `+16% Pure Opt` | `42.3%` | <a id="result-1aa943e6fdfdf76541d18764"></a>⭐ [`m2-max-32g-draw-things-i8x-448p-49f`](profiles/m2-max-32g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-1aa943e6fdfdf76541d18764) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Native MLX Video · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **528.4s** `2-stage e2e · v1.1` | 14.3 GB | **2.60× vs Stock** · `+31% Pure Opt` | `36.7%` | <a id="result-a79a9611db898c5669f4da69"></a>[`m2-max-32g-mlx8-fp16-480p-49f`](profiles/m2-max-32g-mlx8-fp16-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-a79a9611db898c5669f4da69) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 81f (5.06s) · 4 steps | **913.4s** `2-stage e2e · v1.1` | 9.4 GB | **1.00× vs Stock** · `+13% Pure Opt` | `37.7%` | <a id="result-c20a865635c0c94c16de6c12"></a>🟠 [`m2-max-32g-draw-things-i8x-448p-81f`](profiles/m2-max-32g-draw-things-i8x-448p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-c20a865635c0c94c16de6c12) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Native MLX Video · `MLX 8-bit` | `832x480` · 81f (5.06s) · 4 steps | **1036.3s** `2-stage e2e · v1.1` | 14.3 GB | **1.00× vs Stock** · `+4% Pure Opt` | `37.7%` | <a id="result-a6e17ec2e58b9617029b455f"></a>🟠 [`m2-max-32g-mlx8-fp16-480p-81f`](profiles/m2-max-32g-mlx8-fp16-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-a6e17ec2e58b9617029b455f) |
| M6 (12-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **261.3s** `2-stage e2e · v2.0` | 7.7 GB | **1.51× vs Stock** · `+33% Pure Opt` | `73.7%` | <a id="result-70b16652de024ce5e19eafe3"></a>⭐ [`m6-32g-draw-things-i8x-448p-49f`](profiles/m6-32g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-70b16652de024ce5e19eafe3) |
| M6 (12-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 49f (3.06s) · 4 steps | **284.3s** `2-stage e2e · v2.0` | 9.6 GB | **1.39× vs Stock** · `+22% Pure Opt` | `75.1%` | <a id="result-580711889da35cb80791a029"></a>[`m6-32g-draw-things-i8x-512p-49f`](profiles/m6-32g-draw-things-i8x-512p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-580711889da35cb80791a029) |
| M6 (12-core GPU) / 32GB | `8-bit` | Native MLX Video · `MLX 8-bit` | `832x480` · 49f (3.06s) · 4 steps | **347.1s** `2-stage e2e · v2.0` | 14.1 GB | **1.14× vs Stock** | `58.5%` | <a id="result-d38ddb4b1cd57be2cee93e7b"></a>[`m6-32g-mlx8-int8qmm-480p-49f`](profiles/m6-32g-mlx8-int8qmm-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-d38ddb4b1cd57be2cee93e7b) |
| M6 (12-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 81f (5.06s) · 4 steps | **436.0s** `2-stage e2e · v2.0` | 8.8 GB | **1.60× vs Stock** | `82.9%` | <a id="result-ea976a6e3487dfada4dae3e8"></a>[`m6-32g-draw-things-i8x-448p-81f`](profiles/m6-32g-draw-things-i8x-448p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-ea976a6e3487dfada4dae3e8) |
| M6 (12-core GPU) / 32GB | `8-bit` | Native MLX Video · `MLX 8-bit` | `832x480` · 81f (5.06s) · 4 steps | **696.7s** `2-stage e2e · v2.0` | 14.1 GB | **1.00× vs Stock** | `59.0%` | <a id="result-fecc300a2477436e88ed9ce2"></a>[`m6-32g-mlx8-int8qmm-480p-81f`](profiles/m6-32g-mlx8-int8qmm-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-fecc300a2477436e88ed9ce2) |
| M4 (10-core GPU) / 24GB | `4-bit` | mlx-video + … · `MLX 4-bit` | `832x480` · 49f (3.06s) · 4 steps | **1268.5s** `2-stage e2e · v1.0` | 11.3 GB | **1.95× vs Stock** | `71.7%` | <a id="result-bcaef8a1956e1f54baec3712"></a>🟠 [`m4-24g-mlx4-seq-480p-49f`](profiles/m4-24g-mlx4-seq-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-bcaef8a1956e1f54baec3712) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | Native MLX 0.32.5 · `MLX 4-bit` | `832x480` · 49f (3.06s) · 4 steps | **730.2s** `2-stage e2e · v1.0` | 13.4 GB | **2.60× vs Stock** · `+99% Pure Opt` | `72.1%` | <a id="result-17a4e621286153a3c1048caf"></a>⭐ [`m4-pro-24g-mlx4-seq-480p-49f`](profiles/m4-pro-24g-mlx4-seq-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-17a4e621286153a3c1048caf) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | Native MLX 0.32.5 · `MLX 4-bit` | `832x480` · 81f (5.06s) · 4 steps | **1453.9s** `2-stage e2e · v1.0` | 13.3 GB | **1.31× vs Stock** | `72.1%` | <a id="result-eea80373d73a101b365171cd"></a>🟠 [`m4-pro-24g-mlx4-seq-480p`](profiles/m4-pro-24g-mlx4-seq-480p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-eea80373d73a101b365171cd) |
| M4 Pro (16-core GPU) / 24GB | `6-bit` | Native MLX 0.32.5 · `MLX 6-bit` | `832x480` · 81f (5.06s) · 4 steps | **1469.9s** `2-stage e2e · v1.0` | 13.3 GB | **1.29× vs Stock** | `72.1%` | <a id="result-c8579b6e256ac3fa11935a74"></a>🟠 [`m4-pro-24g-mlx6-seq-480p`](profiles/m4-pro-24g-mlx6-seq-480p.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-c8579b6e256ac3fa11935a74) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **224.9s** `2-stage e2e · v2.0` | 7.2 GB | **1.71× vs Stock** · `+48% Pure Opt` | `72.2%` | <a id="result-e10317565d095967959de062"></a>⭐ [`m6-24g-draw-things-i8x-448p-49f`](profiles/m6-24g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-e10317565d095967959de062) |
| M6 (12-core GPU) / 24GB | `4-bit` | Native MLX Video · `MLX 4-bit` | `832x480` · 49f (3.06s) · 4 steps | **332.5s** `2-stage e2e · v2.0` | 13.7 GB | **1.15× vs Stock** | `72.2%` | <a id="result-ef66325765e1a37583d763df"></a>[`m6-24g-mlx4-int8qmm-480p-49f`](profiles/m6-24g-mlx4-int8qmm-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-ef66325765e1a37583d763df) |
| M6 (12-core GPU) / 24GB | `6-bit` | Native MLX Video · `MLX 6-bit` | `832x480` · 49f (3.06s) · 4 steps | **341.4s** `2-stage e2e · v2.0` | 13.6 GB | **1.12× vs Stock** | `72.2%` | <a id="result-5201bd84d1c4089312c8c26a"></a>[`m6-24g-mlx6-int8qmm-480p-49f`](profiles/m6-24g-mlx6-int8qmm-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-5201bd84d1c4089312c8c26a) |
| M6 (12-core GPU) / 24GB | `4-bit` | Native MLX Video · `MLX 4-bit` | `832x480` · 81f (5.06s) · 4 steps | **665.2s** `2-stage e2e · v2.0` | 13.6 GB | **2.19× vs Stock** | `72.2%` | <a id="result-504c46855625d1bc6fbf3368"></a>[`m6-24g-mlx4-int8qmm-480p-81f`](profiles/m6-24g-mlx4-int8qmm-480p-81f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-504c46855625d1bc6fbf3368) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `832x448` · 49f (3.06s) · 4 steps | **942.4s** `2-stage e2e · v2.0` | 6.4 GB | — | `72.1%` | <a id="result-40abc849451ef78e45baa628"></a>🟠 [`m1-pro-16g-draw-things-i8x-448p-49f`](profiles/m1-pro-16g-draw-things-i8x-448p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-40abc849451ef78e45baa628) |
| M4 (10-core GPU) / 16GB | `3-bit` | mlx-video + … · `MLX 3-bit` | `832x480x49f` · —f · 4 steps | **1252.2s** `2-stage e2e · v1.1` | 6.1 GB | **1.03× vs Stock** | `71.7%` | <a id="result-cbc09d8caf2e9f4b3d896f46"></a>🟠 [`m4-16g-mlx3-4stage-480p-49f`](profiles/m4-16g-mlx3-4stage-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-cbc09d8caf2e9f4b3d896f46) |
| M6 (12-core GPU) / 16GB | `3-bit` | mlx-video + … · `MLX 3-bit` | `832x480x49f` · —f · 4 steps | **378.6s** `2-stage e2e · v1.1` | 6.6 GB | **1.04× vs Stock** | `52.7%` | <a id="result-4a7b13b31a5608a1ca43d96e"></a>⭐ [`m6-16g-mlx3-4stage-480p-49f`](profiles/m6-16g-mlx3-4stage-480p-49f.yaml) · [Result](https://model2metal.dev/models/wan2.2-t2v-a14b/?utm_source=github&utm_medium=model_readme#result-4a7b13b31a5608a1ca43d96e) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16` | `BF16/FP16` | `BF16` | `1.0000` | `0.0000` | `PASS` | Lossless BF16 Dual-LoRA reference across 3 fixed seed=42 video prompts (Wan-AI/Wan2.2-T2V-A14B-Diffusers). |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | `0.9025` | `0.1047` | `PASS` | MLX 8-bit Fused Dual-LoRA DiT measured on M5 Ultra 256GB vs Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 reference across 3 fixed seed=42 prompts. |
| `i8x` | `8-bit` | `i8x` | `0.9212` | `0.0996` | `PASS` | 8-bit symmetric block (gs=64, i8x) DiT quantization measured on M5 Ultra 256GB vs Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 reference. |
| `mlx-6bit` | `6-bit` | `MLX 6-bit` | `0.8903` | `0.1208` | `PASS` | MLX 6-bit (gs=64) Fused Dual-LoRA DiT measured on M5 Ultra 256GB vs Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 reference. |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | `0.8049` | `0.2248` | `PASS` | MLX 4-bit (gs=32) Fused Dual-LoRA DiT measured on M5 Ultra 256GB vs Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 reference. |
| `mlx-3bit` | `3-bit` | `MLX 3-bit` | `0.8078` | `0.2466` | `PASS` | MLX 3-bit (gs=64) pre-fused 4-step LightX2V DiT measured on M5 Ultra 256GB vs Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 reference across 3 fixed seed=42 prompts. |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `wan22_mlx_lora_fusion` | `weight_surgery` | `0.9025` | `0.1047` | `PASS` | Pre-quantization BF16 Dual-LoRA fusion + 1,095-key Diffusers->MLX WanModel bridge verified on M5 Ultra 256GB vs BF16 reference. |
| `bf16_to_fp16` | `weight_surgery` | `0.9402` | `0.0743` | `PASS` | Apple7/8 native FP16 scales/compute cast on MLX 8-bit Dual-LoRA DiT vs BF16 reference on M5 Ultra 256GB. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Complete 7-configuration sweep on **Apple M5 Ultra 256 GB** (`81 frames = 5.06s @ 16fps`):

| Mode | Resolution | Steps / CFG | VAE | Gen Time | Speedup | Peak Wired |
|---|---|---:|---|---:|---:|---:|
| Official Baseline | 832×480 | 40 / 4.0+3.0 | FP32 | 1,765.3 s (29.4m) | 1.0× | 99.5 GB |
| Training-free `TaylorSeerCache` *(regex fixed)* | 832×480 | 40 / 4.0+3.0 | FP32 | 843.9 s (14.1m) | **2.09×** | 100.9 GB |
| **Training-free `FirstBlockCache` (No-LoRA Best)** | 832×480 | 40 / 4.0+3.0 | FP32 | **819.4 s (13.7m)** | **2.15×** | 105.0 GB |
| `lightx2v` 8-step Dual-LoRA | 832×480 | 8 / 1.0 | FP32 | 170.8 s (2.8m) | **10.3×** | 99.5 GB |
| `lightx2v` 4-step Dual-LoRA + FP32 VAE | 832×480 | 4 / 1.0 | FP32 | 89.1 s (1.5m) | **19.8×** | 100.6 GB |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 480p)** | 832×480 | 4 / 1.0 | **BF16** | **82.5 s (1.4m)** | **21.4×** | **90.0 GB** |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 720p)** | **1280×720** | 4 / 1.0 | **BF16** | **357.3 s (6.0m)** | — | **109.8 GB** |

### E-002 Engineering Traceability & Dual-Resident MLX 8-bit Trade-off (2026-12-08)

- **Dual-Resident MLX 8-bit (`run_mlx.py` with hoisted cross-KV)**: Keeps both fused 14B 8-bit DiTs resident with zero mid-render disk swap: `480p` `92.75s` (`36.86 GiB` MLX / `73.17 GB` Wired) and `720p` **`373.69s`** (`45.06 GiB` MLX / `99.81 GB` Wired, `-10.0 GB` vs MPS BF16 `109.8 GB`, `NaN=False`, `std=37.22`). Speed primary remains PyTorch MPS BF16 (`82.5s` / `357.3s`); MLX 8-bit serves 64/128 GB low-RAM tiers.

### E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Zero-Swap Cliff (`models/video/wan2.2-t2v-a14b/wan22_mlx_24gb.py`, `min_ram_gb: 24`)**: Running UMT5-XXL -> High-Noise 14B -> Low-Noise 14B -> BF16 Tiled 3D VAE strictly sequentially with `mx.set_cache_limit(1 GB)` replaces PyTorch MPS sequential offload (`load=303s + gen=1598s = 1901.0s`, **`14.85M` swapouts**) with **`37x` faster load (`8.1–8.5s`)** and **zero swap**:
  - **MLX 6-bit (24 GB High-Precision Zero-Swap Champion)**: `12.27 GB`/expert, `peak_mlx=18.29 GB`, `13.29 GB` Wired, **`swapouts=0`**, `832x480 x 81f` in **`1469.94s`** (only `+1.1%` vs 4-bit, higher contrast `std=58.76` & motion `5.742`).
  - **MLX 4-bit (Fastest / Compact)**: `8.20 GB`/expert, `peak_mlx=15.02 GB`, `13.33 GB` Wired, **`swapouts=0`**, `81f` in **`1453.88s`** (`49f` 3s preview in **`730.20s`**).
  - **Negative Ablation (MLX 8-bit)**: `15.78 GB`/expert pushes `peak_mlx` to `21.57 GB`, crossing the 24 GB cliff and triggering **`3,368,474` swapouts**—rejected on 24 GB Macs.

### E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Exact 24 GB Zero-Swap Cliff Reproduced (`m4-24g-mlx4-seq-480p-49f.yaml` Experimental; 81f archived below as >30 min unusable)**: `wan22_mlx_24gb.py` cuts cold load **`40.3x`** (`385.13s -> 9.56s`) and eliminates PyTorch MPS's **`14.89M` swapouts** (`2861.13s` total):
  - **MLX 4-bit 49f (Admitted Experimental 3s Profile)**: `832x480 x 49f` in **`1268.46s`** (`21.1 min`, `12.63 GB` MLX / `11.26 GB` Wired, `swapouts=0`, `std=44.66 / mot=4.884`, `tier_recommended: false`).
  - **81f Usability Gate Archive (Rejected >30 min)**: `81f` 4-bit (`2512.29s`, `41.9 min`) and 6-bit (`2543.43s`, `42.4 min`) run zero-swap (`15.02–18.29 GB` MLX) but exceed the 30-minute hard usability ceiling and are intentionally excluded from admitted YAML profiles.
  - **Negative Ablation (MLX 8-bit)**: `peak_mlx=21.57 GB` again triggers **`3,238,118` swapouts** and is rejected on 24 GB Macs.

#### Mac mini M4 16GB (E-006 · Experimental `experimental` Profile — `min_ram_gb` Kept at `24 GB`)

- **Out-of-Box Baseline**: `PyTorch 2.15 MPS` sequential CPU offload **OOM-crashes on 16GB** while loading shard `8/12` (`2.75M` swapouts).
- **Experimental 16GB Unlock ([`m4-16g-mlx3-4stage-480p-49f.yaml`](profiles/m4-16g-mlx3-4stage-480p-49f.yaml))**: [`wan22_mlx_16gb.py`](wan22_mlx_16gb.py) fuses LightX2V rank-64 LoRA shard-by-shard (`<2.5 GB` conversion RAM) and isolates all 4 stages (`UMT5-XXL -> High-Noise 14B -> Low-Noise 14B -> Tiled 3D VAE`) in clean OS subprocesses. At **`3-bit 49f` (`832×480`, 3s)**, Peak MLX drops to **`11.00 GiB`** (inside 16GB's `11.84 GiB` Metal limit) / **`6.08 GB` Wired** in **`1306.9s` (`21.8 min`)**, cutting swap `-99.1%` vs 4-bit (`1.28M -> 11,668` one-time Stage-1 UMT5 pages, ~`186 MB`). `6-bit 49f` hits the 16GB cliff (`15.58 GiB`, `2.56M` swaps).
- **4D Cost Decision**: Because Stage 1 still triggers ~`186 MB` one-time UMT5 swap and takes `21.8 min` per 3s clip, `meta.yaml` keeps `min_ram_gb: 24` and ships `m4-16g-mlx3-4stage-480p-49f.yaml` explicitly as an experimental `low-ram` profile (`tier_recommended: false`).

### Apple M6 16GB Bare-Metal Verification (E-007) — `min_ram_gb: 24 -> 16` Legally Unlocked

- **From Experimental to Usable Video (`3.31x` Faster than M4 16GB)**: On `Apple M6 16GB` (12-core NAX GPU), `wan22_mlx_16gb.py` (`3-bit`, 4-stage OS subprocess isolation, `832x480` 49f 3.06s clip) finishes in **`378.59s` gen (`6.3 min`) / `482.57s` total (`8.0 min`)** (`te=95.3s`, `dit=337.4s`, `vae=41.2s`, `Peak MLX = 11.00 GiB` inside `11.84 GiB` Metal cap, `6.62 GB` Wired, `nan=False, std=53.78, motion_diff=5.686`) — **`3.31x`** faster than M4 16GB (`1,252.2s` experimental) and **`1.93x` faster than 16-core M4 Pro 24GB 4-bit 49f (`730.2s`)**, legally satisfying the `<=900s` Usable video gate (`min_ram_gb: 24 -> 16`).
- **4D Cost & Swap Boundary Disclosure**: `3-bit 49f` incurs `44,436` one-time Stage-1 `UMT5-XXL` BF16 swapouts (~`700 MB`) while Stages 2-4 (Dual 14B DiT + Tiled 3D VAE) run cleanly inside Metal memory. `3-bit 81f` (`746.4s` gen, `1.58M` swaps), `4-bit 49f` (`394.5s`, `1.61M` swaps), and `4-bit 81f` (`763.2s`, `2.22M` swaps) are excluded from primary profiles due to heavy swap pressure.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Out-of-Box Baseline**: `PyTorch 2.15 MPS` sequential CPU offload (`480p 49f`, LightX2V 4-step) takes **`887.95s` total** (`load=242.9s + gen=644.8s`) and triggers **`13,936,959` swapouts**.
- **Speed Champion (`Draw Things CLI v26.1128.0 i8x + Verified Lightning v1.1`)**:
  - **`832x512` (`+6.7%` more pixels than 480p for 64px alignment)**: **`49f = 292.18s` (`4.9 min`, `3.04x` MPS total, `11.59 GB` Wired, `sw=0`)** and **full 5.06s `81f = 650.33s` (`10.8 min`, Usable `<=900s`, `14.97 GB` Wired, `sw=0`)** (`832x448` preset runs `244.11s` / `515.16s`).
  - **Critical LoRA Gate Discovery**: Custom `--config-json` `loras[]` **must include `"version": "wan_v2.1_14b"`** — omitting it causes Draw Things CLI to silently skip Lightning LoRAs (`std` collapses `60.1 -> 12.2–22.3`, `motion_diff 4.44 -> 1.2–1.6`).
- **36GB-Exclusive Pure Open-Source 8-bit Unlock (`wan22_mlx_24gb.py --bits 8`)**: Unlike 24GB Macs (where MLX 8-bit triggered `3.37M` swaps), 36GB M4 Max runs near-lossless 8-bit strictly **zero-swap** (`peak_mlx=19.18–24.25 GB` inside `28.08 GiB` cap): **`480p 49f = 385.9s`** (`Q4 380.7s`), **full 5.06s `480p 81f = 769.4s` (`12.8 min`, Usable `<=900s`, `Q4 762.5s / Q6 773.0s`)**, and **native `1280x720 49f = 1354.8s` (`22.6 min` Exp, strictly `sw=0` vs Draw Things `1280x704` `1011.9s` with `59,752` swaps)**.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Speed Champion (`m1-max-64g-draw-things-i8x-448p-49f.yaml`)**: `Draw Things CLI v26.1128.0 i8x + Verified Lightning v1.1` renders `832x448 49f` in **`587.55s` (`9.8 min`, `7.94 GB` Wired, `sw=0`, Usable `<=900s`)** — **`2.45x`** faster than PyTorch MPS gen (`1437.81s`, `1656.0s` total, `11.13M` swaps). `832x512 49f` runs `682.75s`; `832x448 81f` runs `1149.33s` (Experimental); `1280x704 49f` hit `63%` at `1858.3s` and was early-stopped (`>1800s` Unusable).
- **Level-4 Apple7 FP16 Surgery Rescues Pure Open-Source MLX (`m1-max-64g-mlx8-fp16-480p-49f.yaml`)**: Adding `--dtype fp16` to `wan22_mlx_24gb.py` slashes near-lossless 8-bit `480p 49f` **`-24.9%`** (`908.57s -> 681.97s`, `14.63 GB` Wired, `sw=0`, Usable — matching Draw Things `512p 682.75s` and `2.11x` MPS!), and rescues `4-bit FP16 81f (5s)` from **`1814.09s` (Unusable)** down to **`1335.00s` (`-26.4%`, Experimental, beating DT `512p 81f 1343.66s`)**.

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Speed Champion (`m2-max-32g-draw-things-i8x-448p-49f.yaml`)**: `Draw Things CLI v26.1128.0 i8x` + Verified Lightning v1.1 renders `832x448 x 49f` in **`433.61s` (`7.2 min`, `9.00 GB` Wired, `sw=0`, Usable)** — **`3.17x`** faster than PyTorch MPS total (`1374.41s / 13.94M swaps`); `832x512 49f = 504.72s`, `832x448 81f = 913.42s` (Experimental).
- **Pure Open-Source Level-4 Apple8 FP16 (`m2-max-32g-mlx8-fp16-480p-49f.yaml`)**: `--dtype fp16` cuts DiT `-26.5%` (`623.2 -> 458.2s`), delivering near-lossless **8-bit 480p 49f in `528.42s` gen (`538.14s` total, `14.28 GB` Wired, `sw=0`)** — matching 4-bit (`525.90s`) within `+0.48%` and beating MPS `2.55x`; `8-bit 81f = 1036.34s` (Experimental).
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, Zero-Sudo)

- **All 5 Profiles Zero-Swap Usable `<=900s` — Beating 32C M4 Max 36GB!** `Draw Things CLI v26.1128.0 i8x` + verified Lightning v1.1 (`version="wan_v2.1_14b"`) renders **`832x448 x 49f` in `261.26s`** (`7.71 GB` Wired, `1.66x` M2 Max), **`832x512 x 49f` in `284.26s`** (`9.55 GB` Wired, **beating 32-core M4 Max 36GB `292.18s`!**), and **5s `832x448 x 81f` in `435.97s`** (`8.78 GB` Wired, `2.09x` M2 Max).
- **Pure Open-Source `MLX 0.33.0 INT8_QMM=1`**: `Blaizzy/mlx-video` + `MLX_ENABLE_INT8_QMM=1` cuts 8-bit `480p 49f` **`-12.1%`** (`395.15s -> 347.15s`, `14.09 GB` Wired, `0` swap — **beating M4 Max `mlx-video` `380.7s`!**) and runs 5s `480p 81f` in `696.72s` (`14.11 GB`, `0` swap). Negative ablations: Stock PyTorch MPS OOM-kills (`exit -9`); MLX `720p 49f` swaps `52.4K` (`1,227s`) and is excluded.

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · World-First Non-Ultra Zero-Swap Usable HD!)

- **Speed & HD Champion (`Draw Things CLI v26.1128.0 i8x` + Verified Lightning v1.1)**: Renders `832x448 x 49f` in **`228.05s` (`3.80 min`)**, `512p 49f` in **`265.22s`**, `448p 81f` in **`453.10s`**, `512p 81f` in **`568.64s`**, and achieves the **world's first non-Ultra zero-swap Usable (`<=900s`) HD render at `1280x704 x 49f` in `873.54s` (`14.56 min`, `19.10 GB` Wired, `0` swap)**.
- **Pure Open-Source Native MLX Dual-Resident 8-Bit**: Keeps both fused 14B experts resident (`22.7–23.6 GB` Wired, `0` swap), finishing `480p 49f` in **`303.80s`**, `480p 81f` in **`592.35s`**, and `720p 49f` in **`1,045.55s`** (Experimental) — outperforming same-machine PyTorch MPS BF16 (`350.85s` / `610.96s` with `2K–3K` swaps) while saving `~41 GB` Wired. (`720p 81f` exceeds `1800s` unusable gate and is excluded.)
### Apple M6 24GB Bare-Metal Verification (E-014 · Giant-Killer 224.9s & 6-Bit/81f Zero-Swap)

- **Beats 40-Core M4 Max 128GB (`m6-24g-draw-things-i8x-448p-49f`)**: `Draw Things i8x + Verified Lightning v1.1` renders `832x448 x 49f` in **`224.90s` (`3.75 min`)** with `7.15 GB` Wired and `0` swap — beating M4 Max 128GB (`228.1s`) and running **`3.25x` faster than M4 Pro 24GB (`730.2s`)**! (24GB swap boundary: DT `512p 49f` swaps `41.7K` and `448p 81f` swaps `112.9K` -> excluded.)
- **Open-Source MLX 6-Bit Unlock & Only 24GB Zero-Swap 81f Usable Champion**: `MLX 0.33.0 INT8_QMM=1` unlocks **6-bit `480p 49f`** zero-swap at **`341.44s`** (beating M6 32GB 8-bit MLX `347.2s`; MLX 8-bit swaps `1.39M` pages on 24GB), cuts 4-bit 49f **`-13.4%`** (`383.85s -> 332.47s`), and makes **`MLX 4-bit 480p 81f`** (`665.17s` / `11.09 min`, `13.63 GB` Wired, `0` swap) the **only zero-swap 5-second Usable profile on 24GB** (`2.19x` faster than M4 Pro 24GB `1,453.9s` Experimental!).

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, Zero-Sudo HD Smooth!)

- **37.6-Second 448p & 100.7-Second 704p HD Champions (`Draw Things CLI i8x` + Verified Lightning v1.1)**: Renders `832x448 x 49f` in **`37.55s`** (`36.03 GB` Wired, `0` swap, `1.59x` Stock), `832x512 x 81f` (5s) in **`68.60s`** (`37.78 GB`), **`1280x704 x 49f` HD in 🟢 Smooth `100.71s`** (`39.85 GB`), and `1280x704 x 81f` (5s HD) in **`183.03s`** (`43.41 GB`, `1.93x` Stock) — all strictly zero-swap.
- **Open-Source MLX 8-Bit NAX Dual-Resident & 3-Stage 720p Isolation**: `MLX 0.33.0 INT8_QMM=1` dual-resident renders `480p 49f` in **`51.17s`** (`63.00 GB` Wired); for true `1280x720` HD, dual-resident/single-process sequential runs breach 96 GB (`532,882` swaps at 81f), whereas strict 3-Stage subprocess isolation cuts peak Wired by **`-51.7` to `-58.9 GB`** to **`33.59 GB` (`720p 49f` in 🟢 Smooth `164.73s`)** and **`39.57 GB` (`720p 81f` in `353.88s`)** with `0` swap.
