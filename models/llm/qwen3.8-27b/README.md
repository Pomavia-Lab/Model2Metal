# Qwen3.8-27B — Apple Silicon Battle-Report Datasheet

> **Slug**: `qwen3.8-27b` · **Modality**: LLM / VLM · **Architecture**: `27B Dense (Native Multimodal)` · **Upstream**: `mlx-community/Qwen3.8-27B-4bit` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `27` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 26.4+)` · Apple `M1/M3+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**41.0 tok/s**](profiles/m6-16g-splash-ud-iq2-xxs-noane-16k.yaml) → M5 Ultra / 256GB [**154.5 tok/s**](profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy qwen3.8-27b --dry-run
m2m deploy qwen3.8-27b
m2m run qwen3.8-27b
m2m verify qwen3.8-27b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `40.0 tok/s` · `M4` `25.4 tok/s`, zero `sudo`, `4.00×` vs Ollama)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL \
    --language-only --disable-ane --state-format bf16 --max-memory 18G --host 127.0.0.1 --port 8000
  m2m verify qwen3.8-27b
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.8-27b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.8-27b/attribution-waterfall-light.svg" />
    <img alt="Qwen3.8-27B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/qwen3.8-27b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.8-27b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.8-27b/pareto-and-context-light.svg" />
    <img alt="Qwen3.8-27B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/qwen3.8-27b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`34` active verified profiles** across **`12` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **154.5** `v1 (peak)` | **2,788.3** (@4K) | — | 31.7 GB | **3.04× vs Stock** · `+197% Pure Opt` | `60.8%` | <a id="result-bb7ebb08ee08a094758049a2"></a>⭐ [`m5-ultra-256g-4bit-q4a8-dflash2`](profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-bb7ebb08ee08a094758049a2) |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.3 · `MLX 4-bit` | **52.1** `v1 (peak)` | **2,557.0** (@4K) | — | 43.8 GB | **1.03× vs Stock** | `61.2%` | <a id="result-a7034f9ea39f322f1049066b"></a>[`m5-ultra-256g-4bit-q4a8`](profiles/m5-ultra-256g-4bit-q4a8.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-a7034f9ea39f322f1049066b) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `MLX 4-bit` | **85.4** `v2 (5-task avg)` | **540.6** (@4K) | `7.66s` | 35.2 GB | **3.72× vs Stock** · `+11% Pure Opt` | `60.6%` | <a id="result-fbd79295a5ff094c2d7ec1b9"></a>⭐ [`m4-max-128g-splash-mlx-4bit-ane-64k`](profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-fbd79295a5ff094c2d7ec1b9) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **70.4** `v2 (5-task avg)` | **528.9** (@4K) | `7.83s` | 37.2 GB | **3.06× vs Stock** · `-19% Pure Opt` | `56.8%` | <a id="result-7ef93c07bf2fd79202e0a5ee"></a>[`m4-max-128g-splash-ud-q4-k-xl-ane-64k`](profiles/m4-max-128g-splash-ud-q4-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-7ef93c07bf2fd79202e0a5ee) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Splash 1.9.1 · `MLX 8-bit` | **58.4** `v2 (5-task avg)` | **536.4** (@4K) | `7.72s` | 48.5 GB | **2.54× vs Stock** · `+96% Pure Opt` | `71.9%` | <a id="result-606d2c6151a7b998c09116e9"></a>[`m4-max-128g-splash-mlx-8bit-ane-64k`](profiles/m4-max-128g-splash-mlx-8bit-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-606d2c6151a7b998c09116e9) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `MLX 4-bit` | **226.8** `v2 (5-task avg)` | **3,561.9** (@4K) | `1.17s` | 66.2 GB | **2.15× vs Stock** | `75.0%` | <a id="result-e75312004a34293607a2750f"></a>⭐ [`m5-ultra-96g-splash-mlx-4bit-noane-256k`](profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-e75312004a34293607a2750f) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **207.2** `v2 (5-task avg)` | **2,265.7** (@4K) | `1.83s` | 67.4 GB | **1.96× vs Stock** | `75.1%` | <a id="result-370121a28e3972a3f312902d"></a>[`m5-ultra-96g-splash-ud-q4-k-xl-noane-256k`](profiles/m5-ultra-96g-splash-ud-q4-k-xl-noane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-370121a28e3972a3f312902d) |
| M5 Ultra / 96GB | `8-bit` | Splash 1.9.1 · `MLX 8-bit` | **146.4** `v2 (5-task avg)` | **2,758.2** (@4K) | `1.51s` | 80.3 GB | **1.39× vs Stock** | `75.1%` | <a id="result-8afedf896d161e4ef2f2d52c"></a>[`m5-ultra-96g-splash-mlx-8bit-noane-256k`](profiles/m5-ultra-96g-splash-mlx-8bit-noane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-8afedf896d161e4ef2f2d52c) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **24.7** `v1.1 (avg)` | **124.8** (@4K) | `34.54s` | 26.7 GB | **2.35× vs Stock** · `+31% Pure Opt` | `53.6%` | <a id="result-94e6f35780f6333cb2daa982"></a>⭐ [`m1-max-64g-4bit-fp16-dflash2`](profiles/m1-max-64g-4bit-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-94e6f35780f6333cb2daa982) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `MLX 8-bit` | **23.3** `v1.1 (avg)` | **120.2** (@4K) | `34.54s` | 40.4 GB | **2.10× vs Stock** · `+24% Pure Opt` | `78.2%` | <a id="result-39d252231f7f4fcee337409f"></a>[`m1-max-64g-8bit-fp16-dflash2`](profiles/m1-max-64g-8bit-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-39d252231f7f4fcee337409f) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_XL` | **53.6** `v1.1 (avg)` | **469.2** (@4K) | `8.83s` | 27.8 GB | **2.87× vs Stock** · `+29% Pure Opt` | `60.6%` | <a id="result-31ca04cbae4be1f05d444080"></a>⭐ [`m4-max-36g-splash-ud-q4-k-xl-ane`](profiles/m4-max-36g-splash-ud-q4-k-xl-ane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-31ca04cbae4be1f05d444080) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **53.7** `v1.1 (avg)` | **219.9** (@4K) | `18.68s` | 26.3 GB | **2.87× vs Stock** · `+137% Pure Opt` | `58.9%` | <a id="result-ba06fb329c1c3969b591fe1c"></a>[`m4-max-36g-omlx-4bit-dflash2-q4-fixed`](profiles/m4-max-36g-omlx-4bit-dflash2-q4-fixed.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-ba06fb329c1c3969b591fe1c) |
| M4 Max (32-core GPU) / 36GB | `5-bit` | Splash v1.8.0 · `GGUF UD-Q5_K_XL` | **51.6** `v1.1 (avg)` | **468.5** (@4K) | `8.82s` | 30.0 GB | **2.76× vs Stock** · `+24% Pure Opt` | `61.4%` | <a id="result-8cdbcaa3eba74d650d54f940"></a>[`m4-max-36g-splash-ud-q5-k-xl-ane`](profiles/m4-max-36g-splash-ud-q5-k-xl-ane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-8cdbcaa3eba74d650d54f940) |
| M4 Max (32-core GPU) / 36GB `sudo` | `8-bit` | Splash v1.8.0 · `GGUF Q8_0` | **44.0** `v1.1 (avg)` | **225.3** (@4K) | `18.39s` | 35.1 GB | **3.10× vs Stock** · `+5% Pure Opt` | `70.6%` | <a id="result-fbfe185c68b7718c4537bf6d"></a>[`m4-max-36g-splash-q8-0-sudo`](profiles/m4-max-36g-splash-q8-0-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-fbfe185c68b7718c4537bf6d) |
| M4 Max (32-core GPU) / 36GB | `6-bit` | Splash v1.8.0 · `GGUF UD-Q6_K_XL` | **42.0** `v1.1 (avg)` | **223.8** (@4K) | `18.67s` | 31.5 GB | **2.25× vs Stock** · `+1% Pure Opt` | `51.9%` | <a id="result-638a8d54685f7790a7af4f71"></a>[`m4-max-36g-splash-ud-q6-k-xl-27800m`](profiles/m4-max-36g-splash-ud-q6-k-xl-27800m.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-638a8d54685f7790a7af4f71) |
| M4 Max (32-core GPU) / 36GB `sudo` | `6-bit` | Splash v1.8.0 · `GGUF UD-Q6_K_XL` | **41.6** `v1.1 (avg)` | **470.9** (@4K) | `8.81s` | 33.1 GB | **2.22× vs Stock** | `56.1%` | <a id="result-588554d16d7330866a0ce58c"></a>[`m4-max-36g-splash-ud-q6-k-xl-ane-sudo`](profiles/m4-max-36g-splash-ud-q6-k-xl-ane-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-588554d16d7330866a0ce58c) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **31.6** `v1.1 (avg)` | **159.2** (@4K) | `26.08s` | 26.8 GB | **2.27× vs Stock** · `+52% Pure Opt` | `81.5%` | <a id="result-899bcf383bffe8aaed5692a7"></a>⭐ [`m2-max-32g-4bit-fp16-dflash2-fixed`](profiles/m2-max-32g-4bit-fp16-dflash2-fixed.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-899bcf383bffe8aaed5692a7) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **29.3** `v1.1 (avg)` | **159.2** (@4K) | `26.07s` | 27.1 GB | **2.11× vs Stock** · `+41% Pure Opt` | `81.6%` | <a id="result-f792c9e571f49628bd1c0643"></a>[`m2-max-32g-4bit-fp16-dflash2-64k`](profiles/m2-max-32g-4bit-fp16-dflash2-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-f792c9e571f49628bd1c0643) |
| M2 Max (30-core GPU) / 32GB `sudo` | `6-bit` | oMLX 0.8.6rc2 · `MLX oQ6 6-bit` | **14.9** `v1.1 (avg)` | **159.6** (@4K) | `26.01s` | 31.6 GB | **1.07× vs Stock** · `+0% Pure Opt` | `76.7%` | <a id="result-341243203cbdc16ce661c526"></a>🟠 [`m2-max-32g-oq6-fp16-ss-sudo`](profiles/m2-max-32g-oq6-fp16-ss-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-341243203cbdc16ce661c526) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `MLX 4-bit` | **39.5** `v2 (5-task avg)` | **564.3** (@4K) | `7.40s` | 27.4 GB | **4.96× vs Stock** · `+33% Pure Opt` | `79.5%` | <a id="result-716659c292cf6ba57c28b7e1"></a>⭐ [`m6-32g-splash-mlx-4bit-ane-64k`](profiles/m6-32g-splash-mlx-4bit-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-716659c292cf6ba57c28b7e1) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `GGUF UD-Q4_K_XL` | **37.6** `v2 (5-task avg)` | **659.2** (@4K) | `6.28s` | 27.6 GB | **4.72× vs Stock** · `+1% Pure Opt` | `78.1%` | <a id="result-04dcb90eabb5a4ef64e89b54"></a>[`m6-32g-splash-ud-q4-k-xl-ane-64k`](profiles/m6-32g-splash-ud-q4-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-04dcb90eabb5a4ef64e89b54) |
| M6 (12-core GPU) / 32GB | `5-bit` | Splash 1.9.0 · `GGUF UD-Q5_K_XL` | **30.8** `v2 (5-task avg)` | **530.6** (@4K) | `7.87s` | 27.6 GB | **3.88× vs Stock** · `-5% Pure Opt` | `78.5%` | <a id="result-f5df59f6c15970951e5d8886"></a>[`m6-32g-splash-ud-q5-k-xl-ane-32k`](profiles/m6-32g-splash-ud-q5-k-xl-ane-32k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-f5df59f6c15970951e5d8886) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **25.4** `v1 (peak)` | **168.1** (@4K) | — | 19.1 GB | **4.03× vs Stock** · `+30% Pure Opt` | `90.1%` | <a id="result-4627d8dd75b78fabd5381f27"></a>⭐ [`m4-24g-splash-ud-q3-k-xl-ane-bf16state`](profiles/m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-4627d8dd75b78fabd5381f27) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **22.7** `v1 (peak)` | **166.8** (@4K) | — | 18.8 GB | **3.60× vs Stock** | `71.8%` | <a id="result-c1ecb2294632b84931009f70"></a>[`m4-24g-splash-ud-iq3-xxs-ane-bf16state`](profiles/m4-24g-splash-ud-iq3-xxs-ane-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-c1ecb2294632b84931009f70) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **40.0** `v1 (peak)` | **114.7** (@4K) | — | 19.0 GB | **3.60× vs Stock** | `62.3%` | <a id="result-08b63c2772af05e9e52f4ac7"></a>⭐ [`m4-pro-24g-splash-ud-q3-k-xl-no-ane`](profiles/m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-08b63c2772af05e9e52f4ac7) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **39.7** `v1 (peak)` | **278.1** (@4K) | — | 19.2 GB | **3.58× vs Stock** · `+9% Pure Opt` | `55.2%` | <a id="result-9679dee3414579ba9a5893e4"></a>[`m4-pro-24g-splash-ud-iq3-xxs-ane`](profiles/m4-pro-24g-splash-ud-iq3-xxs-ane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-9679dee3414579ba9a5893e4) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **33.0** `v1 (peak)` | **274.0** (@4K) | — | 19.2 GB | **2.97× vs Stock** | `51.4%` | <a id="result-c13eb1d7dc5e16aefb7f8d5c"></a>[`m4-pro-24g-splash-ud-q3-k-xl-ane-bf16state`](profiles/m4-pro-24g-splash-ud-q3-k-xl-ane-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-c13eb1d7dc5e16aefb7f8d5c) |
| M6 (12-core GPU) / 24GB | `3-bit` | Splash 1.9.1 · `GGUF UD-IQ3_XXS` | **44.6** `v2 (5-task avg)` | **604.8** (@4K) | `6.79s` | 19.9 GB | **3.68× vs Stock** · `+2% Pure Opt` | `79.8%` | <a id="result-71ad218ec8dc2fa59390101d"></a>⭐ [`m6-24g-splash-ud-iq3-xxs-ane-32k`](profiles/m6-24g-splash-ud-iq3-xxs-ane-32k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-71ad218ec8dc2fa59390101d) |
| M6 (12-core GPU) / 24GB | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **43.6** `v2 (5-task avg)` | **322.1** (@4K) | `12.93s` | 19.2 GB | **3.60× vs Stock** · `+372% Pure Opt` | `79.5%` | <a id="result-7b9d5a80dfaf7acecad1b5fa"></a>[`m6-24g-splash-ud-iq4-xs-noane-8k`](profiles/m6-24g-splash-ud-iq4-xs-noane-8k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-7b9d5a80dfaf7acecad1b5fa) |
| M6 (12-core GPU) / 24GB | `3-bit` | Splash 1.9.1 · `GGUF UD-Q3_K_XL` | **43.1** `v2 (5-task avg)` | **594.9** (@4K) | `6.99s` | 19.5 GB | **3.56× vs Stock** · `-2% Pure Opt` | `80.0%` | <a id="result-99f6ba6aa4c77fbb322aad03"></a>[`m6-24g-splash-ud-q3-k-xl-ane-8k`](profiles/m6-24g-splash-ud-q3-k-xl-ane-8k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-99f6ba6aa4c77fbb322aad03) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XS` | **17.1** `v1.1 (avg)` | **68.6** (@4K) | `70.38s` | 12.2 GB | **2.09× vs Stock** | `54.4%` | <a id="result-f0730e6bc0f7fc46c0a061d8"></a>[`m4-16g-splash-ud-iq2-xs-noane`](profiles/m4-16g-splash-ud-iq2-xs-noane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-f0730e6bc0f7fc46c0a061d8) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XS` | **40.0** `v1.1 (avg)` | **304.5** (@4K) | — | 12.7 GB | **2.78× vs Stock** · `+10% Pure Opt` | `57.5%` | <a id="result-669f1457d8b5446edfdef12d"></a>[`m6-16g-splash-ud-iq2-xs-noane`](profiles/m6-16g-splash-ud-iq2-xs-noane.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-669f1457d8b5446edfdef12d) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_S` | **39.2** `v1.1 (avg)` | **316.9** (@4K) | — | 13.7 GB | **2.72× vs Stock** · `+8% Pure Opt` | `55.8%` | <a id="result-cb224213c871d1259358d587"></a>[`m6-16g-splash-ud-iq2-s-noane-sudo`](profiles/m6-16g-splash-ud-iq2-s-noane-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-cb224213c871d1259358d587) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XS` | **36.4** `v1.1 (avg)` | **582.0** (@4K) | — | 13.8 GB | **2.53× vs Stock** | `52.4%` | <a id="result-69cb92e19eeabc4fedffa74a"></a>[`m6-16g-splash-ud-iq2-xs-ane-sudo`](profiles/m6-16g-splash-ud-iq2-xs-ane-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-27b/?utm_source=github&utm_medium=model_readme#result-69cb92e19eeabc4fedffa74a) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).

| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | **100.0%** (±5.1%) | C 100.0% · T 100.0% · R 100.0% · I 100.0% | `0.0000` | `100.0%` | `0.0%` | 🟢 Near-Lossless |
| `q8-0` | `8-bit` | `GGUF Q8_0` | **99.5%** (±5.1%) | C 100.0% · T 100.0% · R 98.9% · I 99.3% | `0.0135` | `98.1%` | `0.0%` | 🟢 Near-Lossless |
| `mlx-oq6` | `6-bit` | `oQ6` | **99.2%** (±5.2%) | C 97.4% · T 99.2% · R 100.0% · I 100.0% | `0.0485` | `96.8%` | `0.0%` | 🟢 High Fidelity |
| `ud-q6-k-xl` | `6-bit` | `GGUF UD-Q6_K_XL` | **99.1%** (±5.1%) | C 97.4% · T 100.0% · R 100.0% · I 99.1% | `0.0084` | `98.9%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q5-k-xl` | `5-bit` | `GGUF UD-Q5_K_XL` | **97.2%** (±5.2%) | C 89.7% · T 100.0% · R 100.0% · I 99.1% | `0.0149` | `97.8%` | `0.0%` | 🟢 High Fidelity |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | **92.1%** (±5.4%) | C 76.9% · T 96.8% · R 97.8% · I 96.9% | `0.1757` | `89.9%` | `0.0%` | 🟡 Moderate Loss |
| `ud-q4-k-xl` | `4-bit` | `GGUF UD-Q4_K_XL` | **99.6%** (±5.1%) | C 100.0% · T 100.0% · R 100.0% · I 98.2% | `0.0239` | `96.6%` | `0.0%` | 🟢 Near-Lossless |
| `ud-iq4-xs` | `4-bit` | `GGUF UD-IQ4_XS` | **99.4%** (±5.1%) | C 97.4% · T 100.0% · R 100.0% · I 100.0% | `0.0445` | `94.4%` | `0.0%` | 🟢 High Fidelity |
| `ud-q3-k-xl` | `3-bit` | `GGUF UD-Q3_K_XL` | **98.1%** (±5.2%) | C 97.4% · T 97.6% · R 100.0% · I 97.3% | `0.0749` | `92.3%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq3-xxs` | `3-bit` | `GGUF UD-IQ3_XXS` | **96.2%** (±5.2%) | C 84.6% · T 100.0% · R 100.0% · I 100.0% | `0.1426` | `88.5%` | `0.0%` | 🟡 Moderate Loss |
| `ud-iq2-s` | `2-bit` | `GGUF UD-IQ2_S` | **97.1%** (±5.2%) | C 92.3% · T 100.0% · R 98.9% · I 97.3% | `0.2254` | `84.6%` | `0.0%` | 🟠 Noticeable Loss |
| `ud-iq2-xs` | `2-bit` | `GGUF UD-IQ2_XS` | **93.0%** (±5.3%) | C 79.5% · T 100.0% · R 97.8% · I 94.9% | `0.2923` | `81.5%` | `0.0%` | 🟠 Noticeable Loss |
| `ud-iq2-xxs` | `2-bit` | `GGUF UD-IQ2_XXS` | **93.0%** (±5.4%) | C 84.6% · T 100.0% · R 94.4% · I 93.1% | `0.3464` | `80.4%` | `0.0%` | ❌ FAIL |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `splash_weights_auto` | `splash_weights_auto` | `0.0000` | — | — | `-0.7 pp` | `PASS` | Splash --weights auto vs original on ud-q4-k-xl: BFCL+IFEval delta -0.74 pp (BFCL 91.4% vs 91.4%, IFEval 80.6% vs 82.1%), logit_kld_delta=0.0, trunc=0.00%. |
| `int8_kv` | `kv_quant` | `0.0000` | `100.0%` | `100.0%` | `IFEval@16K +10.0 pp` | `PASS` | int8_kv on M5 Ultra 256GB (ud-q4-k-xl): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 95.0% (10.0 pp), logit_kld_delta=3.8e-05. |
| `bf16_to_fp16` | `weight_surgery` | `0.0105` | `100.0%` | `100.0%` | `0 clamped` | `PASS` | Apple7/8 BF16->FP16 cast (1682 tensors, 0 clamped): KLD delta 0.010511, 16K/32K 3-Needle 100.0%/100.0%. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Headline proof of M5 Law 02: pure GPU M5 `Q4A8(m64)` hits **`2,768.6 tok/s`** PP@2K (**+57.1%** faster than 10-round calibrated Dual-ANE `1,762.5 tok/s`), **`52.1 tok/s`** TG, and **`156.5 tok/s`** Batch-4.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **Drafter Quantization Law on Large 3.85 GB 5120-dim Drafter**: Attaching `incoai/Qwen3.8-27B-DFlash2` (`block=8`) + `omlx_kv_roll_fix.py` on `oMLX 0.8.6rc1` shows dramatic bandwidth liberation as the drafter is quantized (target 27B Dense output remains 100% rejection-sampled lossless, `3/3` passed):
  - Single-step `0.8.6rc1` coding: `44.8 tok/s` (`0.8.3` synth `52.1`)
  - `DFlash2 BF16` (`3.85 GB`): `119.7 tok/s`
  - `DFlash2 Q8 (gs=64)` (`~1.9 GB`): `137.2 tok/s`
  - **`DFlash2 Q4 (gs=64)` (`~0.96 GB`): `154.5 tok/s` (2.96x vs 0.8.3, `C=4 300.2` +91.8%, `TG@64K 124.1` 2.98x, Wired `25.3-31.7 GB` down from `43.8 GB`)**.

### E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **M4 vs M5 Law 02 Inversion (`ANE FFN` = `+136.4%` PP@4K)**: Unlike M5 Ultra (GPU NAX beats ANE), on non-NAX Apple M4 Pro (16c GPU, `273 GB/s`), enabling `Splash v1.7.8` ANE FFN on `UD-IQ3_XXS + DFlash2` jumps `PP@4K` **`+136.4%`** (`113.2 -> 267.7 tok/s`, `PP@16K 248.8`) and reaches **`36.5 tok/s` `TG@4K`** (`32.3 C=1`, `46.5 C=4`, **`3.27x`** vs Ollama `11.1 tok/s`, `50.8%` DRAM Roofline) in **`19.29 GB` Wired / `swapouts=0`** (`3/3` passed).
- **Higher-Precision 3.6-bit Trade-off (`--disable-ane`)**: `UD-Q3_K_XL` with ANE enabled fails startup (`130 MiB` KV left); passing `--disable-ane` frees ANE scratch to fit `UD-Q3_K_XL + DFlash2` in `19.14 GB` Wired (`swapouts=0`), sustaining **`38.3 tok/s` `TG@16K`** (`162.9 GB/s`, `59.7%` DRAM Roofline) at lower prefill (`113.2 PP@4K`).

### E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Roofline Breakthrough (`89.9%` DRAM Ceiling, `m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml`)**: `Splash v1.8.0` automatic smaller-ANE-split retry + **`--state-format bf16`** (halving Gated DeltaNet recurrent state from FP32) simultaneously unlocks **`UD-Q3_K_XL` + full 16-core ANE FFN + `16K` context** zero-swap on base M4: **`TG@1K 25.37 tok/s`** (**`4.00x`** Ollama `6.34`, **`107.9 GB/s` = `89.9%` DRAM Roofline**), **`PP@4K 168.13`** (**`+146.7%`** vs `--disable-ane` `68.16`, beating M4 Pro's `+136.4%` relative ANE gain), **`TG@16K 22.51`**, and **`C=4 27.09` (`+29.4%` vs `fp32` state `20.94`, which OOMed at 16K)** at `19.10 GB` Wired (`3/3` pass).
- **Concurrency Companion (`m4-24g-splash-ud-iq3-xxs-ane-bf16state.yaml`)**: `--state-format bf16` lifts `TG@16K +14.8%` (`18.87 -> 21.67`) and `C=4` to **`29.20 tok/s`** (`71.8%` Roofline, `18.79 GB` Wired).
- **Negative Ablation**: `oMLX 0.8.6rc1` Dual-ANE trace confirmed `operations = 0` on `Qwen3.8-27B 4-bit` (`PP@4K 65.6`, `16K` OOM at `19.37 GB`).

### E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **`--state-format bf16` Memory Mechanism & 3.6-bit + ANE Unlock (`Splash v1.8.0`)**: Startup diagnostics confirm `UD-Q3_K_XL` + ANE On requires `339.62 MiB` per lane in `fp32` state (failing `memory_audit` against the `842.62 MiB` dynamic budget). Switching to **`--state-format bf16`** cuts lane state **`-42.5%`** to `195 MiB`, unlocking zero-swap `3.6-bit + 16C ANE` on M4 Pro 24 GB:
  - **`m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml` (`--disable-ane --state-format bf16`, Near-Roofline)**: Lifts `TG@4K` **`+13.9%`** (`35.1 -> 39.97 tok/s`), crosses **`50.14 tok/s` `C=4` (`+7.8%`)**, `TG@16K 37.25` (`170.2 GB/s` = **`62.3%` DRAM Roofline**, `19.02 GB` Wired, `3/3` pass).
  - **`m4-pro-24g-splash-ud-iq3-xxs-ane.yaml` (`ANE On`)**: Lifts `TG@4K` **`+8.9%`** (`36.45 -> 39.70 tok/s`), `PP@4K 278.09`, `PP@16K 254.65`, `TG@16K 37.05`, `C=4 46.42` (`47.56` w/ `bf16` state; `150.7 GB/s`, `55.2%` Roofline, `19.16 GB` Wired, `3/3` pass).
  - **`m4-pro-24g-splash-ud-q3-k-xl-ane-bf16state.yaml` (New Unlock)**: Unlocks `3.6-bit + 16C ANE` at **`PP@4K 274.03` (`+138.8%` vs no-ANE)**, `TG@4K 33.00`, `C=4 42.97` (`19.19 GB` Wired, `3/3` pass; max single-request context `16,369` tokens).

#### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 27B Dense from `24 GB -> 16 GB` with **zero swap** (`3/3` pass) on `macOS 27.2.1` zero-sudo:

| Profile / Baseline | Engine & Flags | PP@4K | TG@1K / 4K / 16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-IQ2_S` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails; llama.cpp `8.12`) | `61.0` *(1K)* | `8.1 / FAIL / —` | — | `10.11 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml) ★ | Splash 1.8.0 + 16C ANE + `--state-format bf16` | **`171.8`** (`2.91×`) | `26.3 / 27.0 / —` | `18.3` | `12.38 GB` | `87.2 GB/s` (`72.7%` Near-Peak) |
| [`m4-16g-splash-ud-iq2-xxs-noane-16k.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-noane-16k.yaml) | Splash 1.8.0 + `--disable-ane --weights auto --max-cache-disk 0` | `67.7` | `26.8 / 24.0 / 21.1` | **`23.6`** (`+29.5%`) | `12.14 GB` | `86.6 GB/s` (`72.2%` Near-Peak) |
| [`m4-16g-splash-ud-iq2-xs-noane.yaml`](profiles/m4-16g-splash-ud-iq2-xs-noane.yaml) | Splash 1.8.0 `UD-IQ2_XS` (`10.5 GB`) + `--disable-ane --weights auto` | `68.6` | `23.1 / 18.9 / —` | `22.5` | `12.20 GB` | `88.2 GB/s` (`73.5%` Near-Peak) |

- **Exact 16GB Boundary**: `UD-IQ3_XXS` (`14.47 GB`), `UD-Q2_K_XL` (`13.33 GB`), and `UD-IQ2_S` (`11.94 GB`, just `288 MiB` over Splash's `10.84 GiB` cap) cleanly fail memory planning. Disabling ANE trades `PP@4K` (`171.8 -> 67.7`) to unlock full `16K` context + `+29.5%` C=4 on `UD-IQ2_XXS`, and unlocks higher-precision `UD-IQ2_XS`.

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 18.85 TFLOPS BF16, 153.0 GB/s, macOS 27.2.1)` — leaps 27B Dense from M4 16GB `Usable` (`27.0 tok/s`) straight into **`Smooth`** (`62.3-64.1 tok/s`)!
- **Why M6 Jumps 2.3x on 27B Dense**: M6's per-core NAX cuts 16-row speculative verification cost to `102.3 ms` (vs `82.0 ms` for 2 rows), driving DFlash2 acceptance to **`7.1 tok/cycle`**. Zero-`sudo` `UD-IQ2_XXS --disable-ane` unlocks full `16K` (`TG@4K 62.3`, `TG@16K 56.9`, `PP@4K 311.0` = `4.59x` M4 GPU, `78.1%` Roofline Optimal; `ctx16K` hits `64.1 TG@1K / 54.0 C=4`), while enabling 16C ANE boosts `PP@4K` **`+82.3%` (`566.9 tok/s`)** for `<=4K` prompts; `UD-IQ2_XS no-ANE` hits `54.9 TG@4K` (`78.9%` Roofline).
- **Dual-Mode & Boundary Audit**: Raising `iogpu.wired_limit_mb=13824` (`12800M`) zero-swap unlocks both **`UD-IQ2_S`** (`49K` context, `58.3 TG@1K / 57.1 TG@4K / 54.9 TG@16K`, **`83.0%` DRAM Roofline**) and **`UD-IQ2_XS + 16C ANE`** (`57K` context, **`582.0 PP@4K`**), and surges `UD-IQ2_XXS` `C=4` `+50.1%` (`44.8 -> 67.2`). `UD-Q2_K_XL` (`12,176 MiB` static weights) cleanly fails memory planning even at `12800M`; `uzu 0.7.13` failed to load local mirrors (`can not get encoding config`); `--kv-format nvfp4` is rejected (`takes int8 or bf16`).

### Cross-macOS & M1/M2 Compatibility Companion Profile (`macOS 14+` / `M1+`)

- `16GB M6`: [`m6-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m6-16g-llamacpp-ud-iq2-xxs.yaml) (`min_macos: "14.0"`, `min_chip: "m1"`, `role_tag: compat`) — bare-metal verified zero-swap `llama.cpp` companion at `15.7 tok/s` TG / `226.3` PP@4K (`10.08 GB` Wired, `Usable`, `3/3` quality) for Macs that cannot run Splash (`macOS 26.4+ · M3+`).

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Zero-Sudo Dual-Engine Champions**:
  - **`Splash v1.8.0` `UD-Q4_K_XL + 16C ANE + BF16 State (64K)`**: **`PP@4K 469.2–473.5`** (`+110%` vs GPU-only, `2.50x` Ollama `189.5`), **`TG@4K 65.6`** (`no-ANE 64K 70.3`), **`C=4 77.7–79.6`** (`304.0 GB/s = 74.1%` Roofline), zero-swap. `UD-Q5_K_XL + ANE` holds `468.5 PP@4K / 66.0 TG@4K / 77.4 C=4`; raising `--max-memory` to `27800M` (still zero-sudo) unlocks **`UD-Q6_K_XL`** at `65.3 TG@16K / 60.4 C=4` (`80.7%` Roofline).
  - **`oMLX 0.8.6rc1` `4-bit + DFlash2 Q4 (fixed b=8)`**: Single-stream king & macOS 15+ compatible tier at **`78.0 TG@4K`** (`4.15x` Ollama `18.8`, `350.8 GB/s = 85.6%` Roofline) and `66.6 TG@32K` zero-swap.
- **Optional `sudo 32 GiB` (`wired_limit_mb=32768`, `31800M`) High-Precision Unlocks**:
  - **`Q8_0` 8-bit 27B Dense Smooth Unlock (`m4-max-36g-splash-q8-0-sudo.yaml`)**: **`50.1 TG@1K / 49.5 TG@4K / 55.3 TG@16K`** (`4.35x` llama.cpp Q8_0 `12.7`), saturating **`363.6 GB/s` (`88.7%` of `410 GB/s` — matching bare-metal `363.05 GB/s` physical DRAM ceiling!)**, zero-swap.
  - **`UD-Q6_K_XL + 16C ANE + 32K`**: Lifts `PP@4K` `+110.4%` (`223.8 -> 470.9`), `PP@16K 434.2`, `TG@1K 56.1`, `C=4 62.8` zero-swap.
- **Negative Ablation**: Enabling `oMLX` `qwen35_ane_prefill_enabled=True` triggered **`690,799` swapouts** (`W=33.68G`, `PP@4K` only `280.9`) and must remain disabled.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Level-4 Apple7 `BF16 -> FP16` Surgery (`m1-max-64g-4bit-fp16-dflash2.yaml`)**: Because Apple7 lacks hardware BF16 ALU (`4-bit QMM FP16 +39.4%` vs BF16), casting ONLY the base 27B checkpoint to FP16 (keeping `incoai/Qwen3.8-27B-DFlash2` in BF16 since drafter residuals reach `1.6e5`) boosts **`PP@4K 80.0 -> 124.8 (+56.0%)`**, **`TG@4K = 33.1`**, **`TG@16K = 33.3`**, **`TG@32K 22.0 -> 29.1 (+32.3%`, fixed `b=8` `31.4`)**, and **`C4 = 28.2 (+14.6%)`** (`3.17x` Ollama `10.5`, `W=26.68 GB`, `sw=0`, Usable per `PP@4K < 150`).
- **Zero-Sudo Near-Lossless 8-Bit (`m1-max-64g-8bit-fp16-dflash2.yaml`)**: FP16 base cast lifts 8-bit `PP@4K +41.2%` (`85.1 -> 120.2`), `TG@4K +18.9%` (`19.6 -> 23.3`), and **`C4 +22.5%` (`24.4 -> 29.9`, beating 4-bit C=4!)** in `40.37 GB` Wired (`sw=0`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **First Non-Splash Mac to Enter Smooth on 27B Dense (`m2-max-32g-4bit-fp16-dflash2-fixed.yaml`)**: Built-in zero-disk-copy `activation_fp16_enabled` rockets `PP@4K +48.9%` (`106.9 -> 159.2 >= 150` Smooth floor!) while `DFlash2 Q4 (fixed b=8)` delivers **`C1=31.7 / TG@1K=40.9 / TG@4K=31.4 / TG@32K=30.6 / C4=40.1`** (`327.2 GB/s = 81.8%` DRAM Roofline!, `2.28x–2.94x` Ollama `13.9`, `26.78 GB` Wired zero-swap).
- **64K Verified & Sudo 28G 6-Bit**: Adaptive `b=8` verifies full **64K zero-swap** (`TG@64K=27.1`, `27.05 GB`). Under `sudo iogpu.wired_limit_mb=28672`, `oQ6` single-step clears zero-sudo's `22.3K` swaps to `0` (`14.9 C1 / 34.5 C4`, `76.7%` Roofline, `31.59 GB`, Experimental `<15 tok/s`); `oQ6 + DFlash2` (`353K` swaps) and `llama.cpp Q6/Q8` (`0/3`) are excluded.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, 170 GB/s, Zero-Sudo)

- **4.96x Giant-Killer (`m6-32g-splash-mlx-4bit-ane-64k.yaml`)**: Turns unusable Stock `llama.cpp` (`7.95 tok/s`, Red `<8`) into Smooth 64K **`39.46 avg / 52.74 peak / 564.30 PP@4K (694.26 @ 32K) / 64.26 TG@32K / 48.05 TG@64K / 108.74 C=4 (+40% vs 32C M4 Max 36GB!)`** (`27.36 GB` Wired, `0` swap, `79.5%` Roofline).
- **ANE Doubling, `MLX 0.33.0 INT8_QMM=1`, & Zero-Sudo 5-Bit Smooth**: Enabling ANE doubles GGUF `UD-Q4_K_XL` `PP@4K` (`327.3 -> 659.2`, `+101%`); bare `mlx-lm` (`MLX 0.33.0`) `MLX_ENABLE_INT8_QMM=1` boosts Dense 27B `PP@4K +32.7%` (`256.2 -> 340.0`); `UD-Q5_K_XL + ANE` unlocks **zero-sudo 5-bit Smooth at `30.84 avg / 40.79 peak / 44.93 TG@32K / 79.96 C=4`** (`27.65 GB`, `0` swap).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **Dense 27B Champion (`m4-max-128g-splash-mlx-4bit-ane-64k`)**: Enabling 16-core ANE boosts `PP@4K` by **`+81.4%`** (`296.6 -> 540.6 tok/s`, `1.98x` oMLX `273.0`). `Splash 1.9.1` `MLX 4-bit` beats GGUF Q4 by `+21.3%` (`85.39` vs `70.37`) and hits **`85.39` avg (`3.72x` Stock!) / `124.38` peak / `73.41` TG@64K / `133.90` C=4** (`35.21 GB`, `0` swap).
- **Near-Lossless 8-Bit Smooth Companion**: `MLX 8-bit + ANE` sustains Smooth **`58.35` avg / `79.72` peak / `536.4` PP@4K / `50.32` TG@64K / `111.87` C=4** (`48.48 GB`, `0` swap, `2.54x` Stock 4-bit!).
### Apple M6 24GB Bare-Metal Verification (E-014 · 12C NAX / Full 170 GB/s / Zero-Sudo)

- **24GB Dense 27B 32K Champion (`m6-24g-splash-ud-iq3-xxs-ane-32k`)**: `16C ANE` boosts `PP@4K` by **`+95.5%`** (`309.4 -> 604.8 tok/s`, `2.17x` M4 Pro 24GB) while sustaining **`44.59 avg / 59.98 peak / 62.44 TG@16K / 43.54 TG@32K / 94.85 C=4`** (`3.68x` Stock, `79.8%` Roofline, `19.93 GB` Wired zero-swap).
- **First-Ever 24GB Zero-Sudo 4-Bit 27B Dense Smooth Unlock (`m6-24g-splash-ud-iq4-xs-noane-8k`)**: Disabling ANE reclaims ~800 MB Metal scratch to fit `14.35 GB` `UD-IQ4_XS` zero-swap at **`43.59 avg / 55.75 peak / 67.96 TG@4K / 70.63 C=4`** (`79.5%` Roofline, 8K cap; `Splash MLX 4-bit` exceeds the `17.99 GB` hard cap and `oMLX DFlash` returns HTTP 507). `UD-Q3_K_XL + ANE` (`8K`) hits `43.15 avg / 594.9 PP@4K (+92.6%) / 82.60 C=4`.

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 99.3% Measured DRAM Saturation)

- **Dense 27B 256K Champion (`m5-ultra-96g-splash-mlx-4bit-noane-256k`)**: `Splash 1.9.1` `MLX 4-bit` (No-ANE) + lossless BF16 KV hits **`226.80` avg (`2.15x` Stock) / `296.14` peak / `3,561.9` PP@4K / `175.83` TG@256K / `522.80` C=4** (`66.20 GB` Wired, `0` swap), achieving **`921.3 GB/s` effective DRAM bandwidth (`99.3%` of measured `927.9 GB/s` / `75.0%` theoretical `1,228 GB/s`)**.
- **8-Bit / Dynamic GGUF Companions & Negative Ablation**: `MLX 8-bit` hits **`146.43` avg / `136.58` TG@256K / `389.29` C=4** (`80.27 GB`, `922.7 GB/s` = `99.4%` measured DRAM Roofline); `UD-Q4_K_XL` reaches **`207.20` avg / `176.18` TG@256K / `488.29` C=4** (`67.44 GB`). Negative ablation: `oMLX 0.8.8` `MLX 8-bit + DFlash2` hit `105.70 avg` with **`20.0%` n-gram loop rate** and was strictly rejected.
