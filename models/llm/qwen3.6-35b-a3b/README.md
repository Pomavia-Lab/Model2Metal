# Qwen3.6-35B-A3B — Apple Silicon Battle-Report Datasheet

> **Slug**: `qwen3.6-35b-a3b` · **Modality**: LLM / VLM · **Architecture**: `35B MoE (3B active, Hybrid GDN)` · **Upstream**: `mlx-community/Qwen3.6-35B-A3B-4bit` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `27` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 26.4+)` · Apple `M1/M3+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**131.4 tok/s**](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) → M5 Ultra / 256GB [**449.7 tok/s**](profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy qwen3.6-35b-a3b --dry-run
m2m deploy qwen3.6-35b-a3b
m2m run qwen3.6-35b-a3b
m2m verify qwen3.6-35b-a3b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `202.2–203.1 tok/s` · `M4` `130.5 tok/s`, zero `sudo`)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ3_XXS \
    --language-only --max-memory 18G --host 127.0.0.1 --port 8000
  # Connect Cherry Studio / Chatbox to http://127.0.0.1:8000/v1, then verify live speed:
  m2m verify qwen3.6-35b-a3b
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.6-35b-a3b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.6-35b-a3b/attribution-waterfall-light.svg" />
    <img alt="Qwen3.6-35B-A3B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/qwen3.6-35b-a3b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.6-35b-a3b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.6-35b-a3b/pareto-and-context-light.svg" />
    <img alt="Qwen3.6-35B-A3B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/qwen3.6-35b-a3b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`39` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **449.7** `v1 (peak)` | **11,041.1** (@4K) | — | 31.5 GB | **2.75× vs Stock** · `+70% Pure Opt` | `46.7%` | <a id="result-95067a6c2c83dc5e338a1139"></a>⭐ [`m5-ultra-256g-4bit-q4a8-dflash`](profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-95067a6c2c83dc5e338a1139) |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 (M5 NAX + Q4A8) · `MLX 4-bit` | **264.4** `v1 (peak)` | **5,037.0** (@4K) | — | 30.0 GB | **1.62× vs Stock** | `36.0%` | <a id="result-83617d43f37de356dd38f474"></a>[`m5-ultra-256g-4bit-q4a8`](profiles/m5-ultra-256g-4bit-q4a8.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-83617d43f37de356dd38f474) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `MLX 4-bit` | **349.3** `v2 (5-task avg)` | **2,453.2** (@4K) | `1.67s` | 29.0 GB | **3.64× vs Stock** · `+37% Pure Opt` | `47.7%` | <a id="result-485e727197971f13bf4da7ee"></a>⭐ [`m4-max-128g-splash-mlx-4bit-ane-64k`](profiles/m4-max-128g-splash-mlx-4bit-ane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-485e727197971f13bf4da7ee) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **297.2** `v2 (5-task avg)` | **2,437.2** (@4K) | `1.68s` | 31.7 GB | **3.10× vs Stock** · `+17% Pure Opt` | `44.6%` | <a id="result-5cb4c49ea39d0d9db0e927a8"></a>[`m4-max-128g-splash-ud-q4-k-xl-noane-64k`](profiles/m4-max-128g-splash-ud-q4-k-xl-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-5cb4c49ea39d0d9db0e927a8) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Splash 1.9.1 · `MLX 8-bit` | **239.0** `v2 (5-task avg)` | **2,430.9** (@4K) | `1.68s` | 46.3 GB | **2.49× vs Stock** · `+19% Pure Opt` | `58.6%` | <a id="result-de2bb11edf914cf579ce4f2f"></a>[`m4-max-128g-splash-mlx-8bit-noane-64k`](profiles/m4-max-128g-splash-mlx-8bit-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-de2bb11edf914cf579ce4f2f) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `MLX 4-bit` | **676.9** `v2 (5-task avg)` | **20,034.1** (@4K) | `0.20s` | 42.7 GB | **1.82× vs Stock** · `+39% Pure Opt` | `57.5%` | <a id="result-7b83e58c7a4458fb3714adf8"></a>⭐ [`m5-ultra-96g-splash-mlx-4bit-noane-256k`](profiles/m5-ultra-96g-splash-mlx-4bit-noane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-7b83e58c7a4458fb3714adf8) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **571.2** `v2 (5-task avg)` | **15,932.9** (@4K) | `0.26s` | 44.0 GB | **1.54× vs Stock** · `+17% Pure Opt` | `58.1%` | <a id="result-5b382cd7503def442fbda077"></a>[`m5-ultra-96g-splash-ud-q4-k-xl-ane-256k`](profiles/m5-ultra-96g-splash-ud-q4-k-xl-ane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-5b382cd7503def442fbda077) |
| M5 Ultra / 96GB | `8-bit` | Splash 1.9.1 · `MLX 8-bit` | **454.2** `v2 (5-task avg)` | **16,020.2** (@4K) | `0.26s` | 60.2 GB | **1.22× vs Stock** | `65.4%` | <a id="result-8ab401331d1ad7386f89cede"></a>[`m5-ultra-96g-splash-mlx-8bit-ane-256k`](profiles/m5-ultra-96g-splash-mlx-8bit-ane-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-8ab401331d1ad7386f89cede) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **101.2** `v1.1 (avg)` | **874.0** (@4K) | `4.76s` | 29.3 GB | **1.98× vs Stock** · `+9% Pure Opt` | `55.9%` | <a id="result-d42f35040d5525243222be4b"></a>⭐ [`m1-max-64g-4bit-fp16-dflash2`](profiles/m1-max-64g-4bit-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d42f35040d5525243222be4b) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `MLX 8-bit` | **91.3** `v1.1 (avg)` | **865.4** (@4K) | `4.79s` | 46.6 GB | **2.00× vs Stock** · `+21% Pure Opt` | `63.9%` | <a id="result-d2b08e5210f69c4d0efe8f2a"></a>[`m1-max-64g-8bit-fp16-dflash2`](profiles/m1-max-64g-8bit-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d2b08e5210f69c4d0efe8f2a) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_XL` | **202.8** `v1.1 (avg)` | **1,919.8** (@4K) | `2.15s` | 28.5 GB | **2.61× vs Stock** · `+32% Pure Opt` | `38.1%` | <a id="result-5edf0835615fd17a212109f6"></a>⭐ [`m4-max-36g-splash-ud-q4-k-xl-ctx64k`](profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-5edf0835615fd17a212109f6) |
| M4 Max (32-core GPU) / 36GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **216.9** `v1.1 (avg)` | **1,905.8** (@4K) | `2.15s` | 18.8 GB | **2.80× vs Stock** · `+41% Pure Opt` | `31.1%` | <a id="result-5a966c861d78f5a4e797f4c4"></a>[`m4-max-36g-splash-ud-iq3-xxs`](profiles/m4-max-36g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-5a966c861d78f5a4e797f4c4) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Splash v1.8.0 · `GGUF MXFP4_MOE` | **198.4** `v1.1 (avg)` | **1,919.1** (@4K) | `2.14s` | 27.5 GB | **2.56× vs Stock** · `+29% Pure Opt` | `34.6%` | <a id="result-95a9885986407a40bc674749"></a>[`m4-max-36g-splash-mxfp4-ane`](profiles/m4-max-36g-splash-mxfp4-ane.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-95a9885986407a40bc674749) |
| M4 Max (32-core GPU) / 36GB `sudo` | `5-bit` | Splash v1.8.0 · `GGUF UD-Q5_K_XL` | **190.5** `v1.1 (avg)` | **1,926.8** (@4K) | `2.13s` | 32.2 GB | **2.45× vs Stock** · `+9% Pure Opt` | `42.7%` | <a id="result-6a408a74f740b89832214cc9"></a>[`m4-max-36g-splash-ud-q5-k-xl-sudo`](profiles/m4-max-36g-splash-ud-q5-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-6a408a74f740b89832214cc9) |
| M4 Max (32-core GPU) / 36GB `sudo` | `6-bit` | Splash v1.8.0 · `GGUF UD-Q6_K` | **183.9** `v1.1 (avg)` | **1,928.5** (@4K) | `2.13s` | 34.4 GB | **2.37× vs Stock** · `+19% Pure Opt` | `44.0%` | <a id="result-658f37a45aad48937efeb607"></a>[`m4-max-36g-splash-ud-q6-k-sudo`](profiles/m4-max-36g-splash-ud-q6-k-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-658f37a45aad48937efeb607) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **134.7** `v1.1 (avg)` | **1,084.2** (@4K) | `3.79s` | 27.7 GB | **2.30× vs Stock** · `+31% Pure Opt` | `58.5%` | <a id="result-3a71a9038d36ec9e43c40c91"></a>⭐ [`m2-max-32g-4bit-fp16-dflash2-q8`](profiles/m2-max-32g-4bit-fp16-dflash2-q8.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-3a71a9038d36ec9e43c40c91) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **117.0** `v1.1 (avg)` | **1,081.5** (@4K) | `3.80s` | 27.0 GB | **2.00× vs Stock** · `+13% Pure Opt` | `48.9%` | <a id="result-713deec64b4533cbe8b904ab"></a>[`m2-max-32g-4bit-fp16-singlestep-c4`](profiles/m2-max-32g-4bit-fp16-singlestep-c4.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-713deec64b4533cbe8b904ab) |
| M2 Max (30-core GPU) / 32GB `sudo` | `5-bit` | llama.cpp b13304 · `GGUF UD-Q5_K_XL` | **65.5** `v1.1 (avg)` | **923.6** (@4K) | `4.46s` | 29.9 GB | **1.12× vs Stock** · `+4% Pure Opt` | `33.6%` | <a id="result-2c42fbda7607ae39580230d1"></a>[`m2-max-32g-llamacpp-ud-q5-k-xl-sudo`](profiles/m2-max-32g-llamacpp-ud-q5-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-2c42fbda7607ae39580230d1) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `MLX 4-bit` | **167.7** `v2 (5-task avg)` | **3,968.0** (@4K) | `1.03s` | 26.1 GB | **3.69× vs Stock** · `+52% Pure Opt` | `63.5%` | <a id="result-0dcd3c7f35b62e3c0f12e17e"></a>⭐ [`m6-32g-splash-mlx-4bit-noane-64k`](profiles/m6-32g-splash-mlx-4bit-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-0dcd3c7f35b62e3c0f12e17e) |
| M6 (12-core GPU) / 32GB | `3-bit` | Splash 1.9.0 · `GGUF UD-IQ3_XXS` | **178.3** `v2 (5-task avg)` | **2,600.9** (@4K) | `1.58s` | 19.8 GB | **3.92× vs Stock** · `+34% Pure Opt` | `53.3%` | <a id="result-339cf1d401d9053a0e7edaba"></a>[`m6-32g-splash-ud-iq3-xxs-noane-64k`](profiles/m6-32g-splash-ud-iq3-xxs-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-339cf1d401d9053a0e7edaba) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `GGUF UD-IQ4_XS` | **143.2** `v2 (5-task avg)` | **2,761.0** (@4K) | `1.49s` | 26.0 GB | **3.15× vs Stock** · `+8% Pure Opt` | `57.7%` | <a id="result-06e6691da13499cf7e6c4887"></a>[`m6-32g-splash-ud-iq4-xs-noane-64k`](profiles/m6-32g-splash-ud-iq4-xs-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-06e6691da13499cf7e6c4887) |
| M6 (12-core GPU) / 32GB | `5-bit` | Splash 1.9.0 · `GGUF UD-Q5_K_XL` | **103.4** `v2 (5-task avg)` | **2,569.8** (@4K) | `1.59s` | 27.4 GB | **2.27× vs Stock** | `58.2%` | <a id="result-be4f28a0f25f219322415416"></a>[`m6-32g-splash-ud-q5-k-xl-noane-32k`](profiles/m6-32g-splash-ud-q5-k-xl-noane-32k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-be4f28a0f25f219322415416) |
| M4 (10-core GPU) / 24GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **130.5** `v1 (peak)` | **541.3** (@4K) | — | 16.4 GB | **3.98× vs Stock** · `+9% Pure Opt` | `55.4%` | <a id="result-8a8f597b8e7e60275752cca8"></a>⭐ [`m4-24g-splash-ud-q2-k-xl-bf16state`](profiles/m4-24g-splash-ud-q2-k-xl-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-8a8f597b8e7e60275752cca8) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **114.3** `v1 (peak)` | **542.5** (@4K) | — | 17.5 GB | **3.48× vs Stock** | `56.0%` | <a id="result-2a5f5dee9a7b7c55417f4b52"></a>[`m4-24g-splash-ud-iq3-xxs`](profiles/m4-24g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-2a5f5dee9a7b7c55417f4b52) |
| M4 (10-core GPU) / 24GB | `2-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-Q2_K_XL` | **40.1** `v1 (peak)` | **397.8** (@4K) | — | 14.2 GB | **1.22× vs Stock** | `31.4%` | <a id="result-7d157146dc4c7b00bcbb0bab"></a>[`m4-24g-llamacpp-ud-q2-k-xl`](profiles/m4-24g-llamacpp-ud-q2-k-xl.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-7d157146dc4c7b00bcbb0bab) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **202.2** `v1 (peak)` | **901.4** (@4K) | — | 17.6 GB | **3.46× vs Stock** | `43.6%` | <a id="result-dd30496f2e712c3d51ca8aa4"></a>⭐ [`m4-pro-24g-splash-ud-iq3-xxs`](profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-dd30496f2e712c3d51ca8aa4) |
| M4 Pro (16-core GPU) / 24GB | `2-bit` | Splash v1.7.8 · `GGUF UD-Q2_K_XL` | **203.1** `v1 (peak)` | **922.0** (@4K) | — | 16.6 GB | **3.47× vs Stock** · `+4% Pure Opt` | `37.9%` | <a id="result-c5fbb1efa09ec24ef8d411da"></a>[`m4-pro-24g-splash-ud-q2-k-xl`](profiles/m4-pro-24g-splash-ud-q2-k-xl.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-c5fbb1efa09ec24ef8d411da) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.7.8 · `MLX 3-bit` | **194.5** `v1 (peak)` | **903.0** (@4K) | — | 18.8 GB | **3.32× vs Stock** | `44.2%` | <a id="result-cc06cc7432600f73de2c87e0"></a>[`m4-pro-24g-splash-mlx-3bit`](profiles/m4-pro-24g-splash-mlx-3bit.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-cc06cc7432600f73de2c87e0) |
| M4 Pro (16-core GPU) / 24GB | `2-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-Q2_K_XL` | **61.0** `v1 (peak)` | **637.0** (@4K) | — | 14.3 GB | **1.04× vs Stock** | `21.0%` | <a id="result-32b1c7db31ebafee63f03240"></a>[`m4-pro-24g-llamacpp-ud-q2-k-xl`](profiles/m4-pro-24g-llamacpp-ud-q2-k-xl.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-32b1c7db31ebafee63f03240) |
| M6 (12-core GPU) / 24GB | `4-bit` | Splash 1.9.1 · `MLX 4-bit` | **122.5** `v2 (5-task avg)` | **2,499.6** (@4K) | `1.64s` | 19.4 GB | **2.04× vs Stock** · `+12% Pure Opt` | `63.7%` | <a id="result-58dab10ff77930b73729ebea"></a>⭐ [`m6-24g-splash-mlx-4bit-noane-32k`](profiles/m6-24g-splash-mlx-4bit-noane-32k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-58dab10ff77930b73729ebea) |
| M6 (12-core GPU) / 24GB | `2-bit` | Splash 1.9.1 · `GGUF UD-Q2_K_XL` | **191.5** `v2 (5-task avg)` | **2,652.3** (@4K) | `1.54s` | 18.6 GB | **3.18× vs Stock** · `+14% Pure Opt` | `53.4%` | <a id="result-d0d89f1aceda75078be46322"></a>[`m6-24g-splash-ud-q2-k-xl-noane-64k`](profiles/m6-24g-splash-ud-q2-k-xl-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d0d89f1aceda75078be46322) |
| M6 (12-core GPU) / 24GB | `3-bit` | Splash 1.9.1 · `GGUF UD-IQ3_XXS` | **168.6** `v2 (5-task avg)` | **2,462.0** (@4K) | `1.67s` | 19.0 GB | **2.80× vs Stock** · `+29% Pure Opt` | `53.1%` | <a id="result-4eeca2072b88869cfcb5721a"></a>[`m6-24g-splash-ud-iq3-xxs-noane-64k`](profiles/m6-24g-splash-ud-iq3-xxs-noane-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-4eeca2072b88869cfcb5721a) |
| M1 Pro (16-core GPU) / 16GB | `2-bit` | llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **39.6** `v2 (5-task avg)` | **399.1** (@4K) | `10.30s` | 12.8 GB | — | `18.6%` | <a id="result-1408e20a78063d49f253d957"></a>[`m1-pro-16g-llamacpp-ud-iq2-xxs`](profiles/m1-pro-16g-llamacpp-ud-iq2-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-1408e20a78063d49f253d957) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **87.2** `v1.1 (avg)` | **539.4** (@4K) | `8.87s` | 11.9 GB | **2.11× vs Stock** · `+13% Pure Opt` | `34.8%` | <a id="result-4c5eb0ce0f9b001543040f34"></a>⭐ [`m4-16g-splash-ud-iq2-xxs-bf16state`](profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-4c5eb0ce0f9b001543040f34) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_M` | **87.5** `v1.1 (avg)` | **548.4** (@4K) | `8.73s` | 11.9 GB | **2.11× vs Stock** · `+5% Pure Opt` | `40.3%` | <a id="result-950bc549565dd47b52d60197"></a>[`m4-16g-splash-ud-iq2-m-bf16state`](profiles/m4-16g-splash-ud-iq2-m-bf16state.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-950bc549565dd47b52d60197) |
| M4 (10-core GPU) / 16GB | `2-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-IQ2_XXS` | **41.1** `v1.1 (avg)` | **378.9** (@4K) | `12.63s` | 12.4 GB | **1.00× vs Stock** · `+3% Pure Opt` | `32.2%` | <a id="result-37e0785696b7be65a90aecd9"></a>[`m4-16g-llamacpp-ud-iq2-xxs`](profiles/m4-16g-llamacpp-ud-iq2-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-37e0785696b7be65a90aecd9) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **131.4** `v1.1 (avg)` | **1,894.0** (@4K) | — | 12.3 GB | **2.12× vs Stock** · `+6% Pure Opt` | `31.8%` | <a id="result-6c738f2646807d0708974d60"></a>⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-noane`](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-6c738f2646807d0708974d60) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **107.2** `v1.1 (avg)` | **1,793.5** (@4K) | — | 12.3 GB | **1.73× vs Stock** · `+7% Pure Opt` | `35.7%` | <a id="result-cb3ff72954325137394cb8e1"></a>[`m6-16g-splash-ud-q2-k-xl-ctx16k-noane`](profiles/m6-16g-splash-ud-q2-k-xl-ctx16k-noane.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-cb3ff72954325137394cb8e1) |
| M6 (12-core GPU) / 16GB | `2-bit` | llama.cpp b13170 (Metal FA) · `GGUF UD-IQ2_XXS` | **62.3** `v1.1 (avg)` | **1,152.4** (@4K) | — | 13.1 GB | **1.00× vs Stock** · `+28% Pure Opt` | `38.3%` | <a id="result-f7847fa40e71c6e65fdcd2da"></a>[`m6-16g-llamacpp-ud-iq2-xxs`](profiles/m6-16g-llamacpp-ud-iq2-xxs.yaml) · [Result](https://model2metal.dev/models/qwen3.6-35b-a3b/?utm_source=github&utm_medium=model_readme#result-f7847fa40e71c6e65fdcd2da) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).

| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | **100.0%** (±7.0%) | C 100.0% · T 100.0% · R 100.0% · I 100.0% | `0.0000` | `100.0%` | `0.0%` | 🟢 Near-Lossless |
| `q8-0` | `8-bit` | `GGUF Q8_0` | **98.5%** (±7.0%) | C 96.4% · T 98.4% · R 100.0% · I 99.1% | `0.0280` | `96.1%` | `0.0%` | 🟢 Near-Lossless |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | **98.7%** (±7.0%) | C 100.0% · T 99.2% · R 95.5% · I 100.0% | `0.1504` | `87.9%` | `0.0%` | 🟡 Moderate Loss |
| `ud-mlx-3bit` | `3-bit` | `MLX 3-bit` | **99.2%** (±7.0%) | C 100.0% · T 100.0% · R 96.6% · I 100.0% | `0.1219` | `88.8%` | `0.0%` | 🟡 Moderate Loss |
| `ud-q6-k` | `6-bit` | `GGUF UD-Q6_K` | **99.2%** (±7.0%) | C 100.0% · T 99.2% · R 97.8% · I 100.0% | `0.0145` | `97.1%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q5-k-xl` | `5-bit` | `GGUF UD-Q5_K_XL` | **98.0%** (±7.1%) | C 100.0% · T 97.7% · R 94.4% · I 100.0% | `0.0184` | `96.4%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q4-k-xl` | `4-bit` | `GGUF UD-Q4_K_XL` | **96.8%** (±7.0%) | C 92.8% · T 98.4% · R 97.8% · I 98.3% | `0.0244` | `95.2%` | `0.0%` | 🟢 High Fidelity |
| `mxfp4-moe` | `4-bit` | `GGUF MXFP4_MOE` | **95.5%** (±7.0%) | C 89.3% · T 97.7% · R 95.5% · I 99.6% | `0.0435` | `93.6%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq4-xs` | `4-bit` | `GGUF UD-IQ4_XS` | **95.0%** (±6.9%) | C 85.7% · T 95.3% · R 100.0% · I 98.9% | `0.0511` | `93.2%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq3-xxs` | `3-bit` | `GGUF UD-IQ3_XXS` | **94.0%** (±7.0%) | C 85.7% · T 94.5% · R 97.8% · I 97.8% | `0.1144` | `88.3%` | `0.0%` | 🟡 Moderate Loss |
| `ud-q2-k-xl` | `2-bit` | `GGUF UD-Q2_K_XL` | **98.1%** (±7.0%) | C 100.0% · T 93.0% · R 100.0% · I 99.3% | `0.1368` | `86.0%` | `0.0%` | 🟡 Moderate Loss |
| `ud-iq2-m` | `2-bit` | `GGUF UD-IQ2_M` | **95.1%** (±6.9%) | C 85.7% · T 95.3% · R 100.0% · I 99.6% | `0.1602` | `84.9%` | `0.0%` | 🟡 Moderate Loss |
| `ud-iq2-xxs` | `2-bit` | `GGUF UD-IQ2_XXS` | **95.9%** (±7.0%) | C 92.8% · T 92.2% · R 100.0% · I 98.7% | `0.1818` | `84.0%` | `0.0%` | 🟠 Noticeable Loss |
| `ud-iq1-m` | `<2-bit` | `GGUF UD-IQ1_M` | **97.5%** (±6.9%) | C 92.8% · T 98.4% · R 100.0% · I 98.7% | `0.2122` | `82.5%` | `0.0%` | ❌ FAIL |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `splash_weights_auto` | `splash_weights_auto` | `0.0000` | — | — | `-0.9 pp` | `PASS` | Splash --weights auto vs original on ud-q4-k-xl: BFCL+IFEval delta -0.90 pp (BFCL 90.0% vs 91.4%, IFEval 85.4% vs 85.8%), logit_kld_delta=0.0, trunc=0.29%. |
| `int8_kv` | `kv_quant` | `0.0022` | `100.0%` | `100.0%` | `IFEval@16K -5.0 pp` | `PASS` | int8_kv on M5 Ultra 256GB (ud-q4-k-xl, Splash 1.9.1): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 80.0% (-5.0 pp), logit_kld_delta=0.002201. |
| `q4_0_kv` | `kv_quant` | `0.0285` | `100.0%` | `100.0%` | — | `PASS` | llama.cpp Q4_0 KV vs F16 KV on ud-q4-k-xl: KLD delta 0.028478, 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 90.0%. |
| `bf16_to_fp16` | `weight_surgery` | `0.0247` | `100.0%` | `100.0%` | `0 clamped` | `PASS` | Apple7/8 BF16->FP16 cast (1578 tensors, 0 clamped): KLD delta 0.024736, 16K/32K 3-Needle 100.0%/100.0%. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Engine**: `oMLX 0.8.6rc1` (`mlx 0.32.5`) · **Date**: `2026-12-07`

### Core Takeaway

On M5 Ultra, keep **Dual-ANE OFF** (Law 02) and **TurboQuant KV OFF** (Law 03), upgrade to **`oMLX 0.8.6rc1`** (`mlx 0.32.5` M5 NAX fused Gated DeltaNet + `#5874` GDN DFlash fix), and attach **`modal-labs/Qwen3.6-35B-A3B-DFlash`** (`0.77 GB`):

- **Recommended (`DFlash + Q4A8`)**: **`305.3 tok/s`** peak TG (`+68.6%` vs `0.8.3`, `292.6 E2E`, `267.7 sampled`), **`11,046.1 tok/s`** PP@16K, **`195.9 tok/s`** TG@64K (`+36.6%`), **`497.0 tok/s`** real-coding Batch-4 in **`32.3 GB`** Wired.
- **Drafter-Free Companion (`Q4A8` only)**: **`264.4 tok/s`** peak TG (`+46.0%` vs `0.8.3` pure engine speedup), **`410.9 tok/s`** synthetic Batch-4 in **`30.0 GB`** Wired.

### Controlled Ablation (`0.8.3` vs `0.8.6rc1` vs `0.8.6rc1 + DFlash`, M5 Ultra 256 GB)

| Profile / Variant | Engine | PP@4K | PP@16K | PP@64K | TG C=1 | TG@64K | Batch-4 | Wired | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Legacy `Q4A8(m64)` (`0.8.3`) | `oMLX 0.8.3` | 10,233.0 | 10,257.0 | 6,627.0 | 181.1 | 143.4 | 473.9 *(synth)* | 42.5 GB | 3/3 |
| Drafter-Free `Q4A8(m64)` (`M5 NAX`) | `oMLX 0.8.6rc1` | 5,037.0 | 10,614.1 | 6,801.0 | **264.4** *(+46.0%)* | 123.9 | 410.9 *(synth)* | **30.0 GB** | 3/3 |
| **`Q4A8(m64) + DFlash` (`⭐ Recommended`)** | **`oMLX 0.8.6rc1`** | **11,041.1** | **11,046.1** | **6,960.6** | **305.3** *(+68.6%)* | **195.9** *(+36.6%)* | **497.0** *(real code)* | **32.3 GB** | **3/3** |

### Roofline & Trade-off Notes

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**:
   - Drafter-free (`1.67 GB` active, `mtp_mult=1.00`): `264.4 * 1.67 = 441.5 GB/s` (`36.0%` `kernel_bottleneck`, jumped from `24.6%` on `0.8.3` thanks to `mlx 0.32.5` M5 NAX GDN fusion).
   - `DFlash` (`1.67 + 0.772 = 2.442 GB` active, `mtp_mult=1.15`): `305.3 * 2.442 / 1.15 = 648.3 GB/s` (`52.8%` `kernel_bottleneck`, `+28.2 pp` bandwidth utilization jump vs `0.8.3`).
2. **Real Coding vs High-Entropy Synthetic Batch Caveat**: On real structured prompts (coding/reasoning), DFlash accepts `2.78 tok/cycle @ 72.9%` and scales to `497.0 tok/s` at `C=4`. On high-entropy random-token synthetic batches, acceptance drops and aggregate throughput falls to `132.9 tok/s` — keep the drafter-free `m5-ultra-256g-4bit-q4a8.yaml` profile (`410.9 tok/s` synthetic Batch-4) if your workload is pure random-token batching.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **DFlash2 + Drafter Quantization Law**: Replacing `modal-labs` DFlash v1 (`305.3 tok/s`) with `incoai/Qwen3.6-35B-A3B-DFlash2` (`block=8`) + `omlx_kv_roll_fix.py` delivers **`449.7 tok/s`** `C=1` coding (**+47.3%** vs E-001, **2.75x** vs stock `163.3`), `430.2` sampled, **`597.0 tok/s`** real coding `C=4`, and **`332.1 tok/s`** `TG@64K` (**+69.5%** vs `195.9`) in `29.0-31.5 GB` Wired (`3/3` quality passed).
- **Controlled Drafter Precision Sweep (lossless rejection-sampled)**: `BF16` drafter = `448.5 tok/s`, **`Q8 (gs=64)` = `449.7 tok/s` (optimal)**, `Q4 (gs=64)` = `425.0 tok/s`.

### E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Unlock (`min_ram_gb: 24`)**: Under zero-sudo stock `17.76 GiB` Metal cap (where `oMLX` 3-bit hits 16K OOM and Ollama/llama.cpp plateau at `57–61 tok/s`), `Splash v1.7.8` Metal 4 MPP + `DFlash2` unlocks `UD-Q2_K_XL` at **`203.1 tok/s` `TG@4K`** (`160.6 C=1`, **`228.1 C=4`**, `PP@4K 922.0`, **`3.47x`** vs Ollama, `+10.8%` above Splash's official 24 GB M6 record) in just **`16.60 GB` Wired / `swapouts=0`** (`3/3` passed).
- **High-Precision 3-bit Companion (`Unsloth UD-MLX-3bit`)**: Reaches `194.5 tok/s` `TG@4K` and the fastest 16K decode (`172.5 tok/s`, `44.2%` DRAM Roofline) in `18.83 GB` Wired (`swapouts=0`, `3/3` passed).

### E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Base M4 Champion (`m4-24g-splash-ud-q2-k-xl-bf16state.yaml`)**: `Splash v1.8.0` + **`--state-format bf16`** pushes `UD-Q2_K_XL` + DFlash2 to **`130.45 tok/s` `TG@4K`** (**`3.98x`** Ollama `32.75`, **`+8.7%`** vs `Splash 1.7.8` `120.05`, **`+6.2%`** vs `fp32` state `122.88`), `TG@1K 111.41`, `TG@16K 103.94`, **`C=4 140.22`**, `PP@4K 541.3` in only **`16.36 GB` Wired / `swapouts=0`** (`66.5 GB/s`, **`55.4%` DRAM Roofline** vs `37.9%` on M4 Pro — `1.56x` ratio vs `2.275x` theoretical bandwidth).
- **3-bit Precision Companion (`m4-24g-splash-ud-iq3-xxs.yaml`)**: Beats `UD-MLX-3bit` while saving `1.32 GB` Wired (`17.52 GB`): `TG@1K 114.34`, `TG@4K 114.05`, `TG@16K 100.77`, `C=4 137.51` (`3/3` pass).
- **Negative Ablation**: Clamping `--max-context 16384` broke `16K` prompt headroom without net gain; `mlx-lm`/`vllm-mlx`/`oMLX` 3-bit stalled at 4K or OOMed at 16K (`18.8 GB`).

### E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **3-bit Precision Upgrade (`m4-pro-24g-splash-ud-iq3-xxs.yaml`, `Splash v1.8.0`)**: On M4 Pro 24 GB (`273 GB/s`, `macOS 26.3.1`), `UD-IQ3_XXS` with default `fp32` state delivers **`202.15 tok/s` `TG@4K`**, **`180.70 tok/s` `TG@16K` (`+4.8%` vs `UD-MLX-3bit` `172.5`)**, and **`219.95 tok/s` `C=4`** (`118.9 GB/s`, `43.6%` DRAM Roofline) while cutting Wired RAM by **`1.18 GB`** (`18.83 -> 17.65 GB`, `swapouts=0`, `3/3` pass).
- **Controlled State-Format Ablation**: Because `UD-IQ3_XXS` already has memory headroom on 24 GB, switching to `--state-format bf16` slightly regresses `TG@16K` (`180.70 -> 158.00`, `-12.6%`) — keep default `fp32` state here. `UD-Q2_K_XL` (`bf16` state hits `C=4 229.90`, `TG@4K 199.43` within `<5%` of `E-003` `203.1`) retains its original profile.

#### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 35B MoE from `32 GB -> 16 GB` above **100+ tok/s** with **zero swap** (`3/3` pass):

| Profile / Baseline | Engine & Flags | PP@4K | TG@4K / 16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-IQ2_XXS` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails; llama.cpp `41.1`) | `388.6` *(1K)* | `41.1` *(1K)* / `—` | — | `12.22 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) ★ | Splash 1.8.0 + `--weights auto --state-format bf16 --max-memory 11000M` | `539.4` | **`104.2`** / `92.8` | `95.2` *(ctx16K `124.4`)* | `11.92 GB` | `49.9 GB/s` (`41.6%`) |
| [`m4-16g-splash-ud-iq2-m-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-m-bf16state.yaml) | Splash 1.8.0 `UD-IQ2_M` (`2.7 bpw`) + `--state-format bf16` | `548.4` | `92.5` / **`96.3`** | `72.9` *(ctx16K `118.9`)* | `11.94 GB` | `53.3 GB/s` (`44.4%`) |
| [`m4-16g-splash-ud-iq1-m-bf16state.yaml`](profiles/m4-16g-splash-ud-iq1-m-bf16state.yaml) | Splash 1.8.0 `UD-IQ1_M` (`1.75 bpw`) + `--state-format bf16` | `536.3` | **`112.9`** / **`109.7`** | `103.7` *(ctx16K `132.5`)* | `12.04 GB` | `46.1 GB/s` (`38.4%`) |

- **Serving Tip**: Keeping default context preserves long-context headroom (`TG@16K 92.8–109.7`); for 4-stream batch serving add `--max-context 16384` to lift `C=4` to `124.4` (`UD-IQ2_XXS`, `3.01×` Ollama) or `132.5` (`UD-IQ1_M`, `3.20×`).

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 153.0 GB/s, macOS 27.2.1)`, zero-`sudo` (`11000M`).
- **Results & Multi-Quant Sweep**: All 4 Splash 1.8.0 quantizations (`UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_M`, `UD-Q2_K_XL`) pass `3/3` with zero swap in `12.1-12.4 GB` Wired:
  - Daily Champion `UD-IQ2_XXS ctx32K --disable-ane`: **`167.7 tok/s` TG@16K**, `165.9` TG@4K (`2.70x` Ollama `62.0`), `1,894.0` PP@4K; switching to `ctx16K` with ANE ON lifts `C=4` to **`253.6 tok/s`** (beating 24GB M4 Pro `228.1`!).
  - Extreme Speed `UD-IQ1_M ctx16K --disable-ane`: **`188.4 tok/s` TG@4K** (`3.04x` Ollama, `273.7 C=4` with ANE ON).
  - High-Precision `UD-Q2_K_XL ctx16K --disable-ane`: **`107.7 C=1 / 99.1 TG@4K / 183.6 C=4`** (`UD-IQ2_M` hits `133.7 TG@4K / 145.4 C=4`; `llama.cpp` `UD-IQ2_M / Q2_K_XL` swap `10.6K-26.1K` pages).

### Cross-macOS & M1/M2 Compatibility Companion Profiles (`macOS 14+` / `M1+`)

For Macs on macOS 14/15 or M1/M2 where Splash (`macOS 26.4+ · M3+`) is unavailable, four bare-metal verified zero-swap `llama.cpp` `compat` companion profiles (`min_macos: "14.0"`, `min_chip: "m1"`, `3/3` quality, all `Smooth`) are included:
- `24GB M4 Pro`: [`m4-pro-24g-llamacpp-ud-q2-k-xl.yaml`](profiles/m4-pro-24g-llamacpp-ud-q2-k-xl.yaml) — `61.0 tok/s` TG / `637.0` PP@4K (`14.3 GB` Wired)
- `24GB M4`: [`m4-24g-llamacpp-ud-q2-k-xl.yaml`](profiles/m4-24g-llamacpp-ud-q2-k-xl.yaml) — `40.1 tok/s` TG / `397.8` PP@4K (`14.2 GB` Wired)
- `16GB M4`: [`m4-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m4-16g-llamacpp-ud-iq2-xxs.yaml) — `41.1 tok/s` TG / `378.9` PP@4K (`12.36 GB` Wired)
- `16GB M6`: [`m6-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m6-16g-llamacpp-ud-iq2-xxs.yaml) — `62.3 tok/s` TG / `1,152.4` PP@4K (`13.09 GB` Wired)

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Zero-Sudo Full 4-bit & Concurrency Champions (`Splash v1.8.0 + DFlash2`)**:
  - **`UD-Q4_K_XL (64K)`**: **`226.2 TG@1K`** (`2.90x` Ollama `78.0`), **`212.4 TG@4K`** (ANE), `1,919.8 PP@4K`, `152.6 TG@32K`, **`348.2–357.1 C=4`** in `28.49 GB` Wired zero-swap.
  - **`MXFP4_MOE (ANE)`**: Batch-4 concurrency record **`367.8 tok/s`**, `213.7 C=1`, `1,919.1 PP@4K` (`27.54 GB` Wired).
  - **`UD-IQ3_XXS`**: Compact `18.84 GB` Wired multitasker hitting **`227.0 C=1 / 186.7 TG@16K / 339.8 C=4`**.
- **Optional `sudo 32 GiB` (`31800M`) Residency Cliff Unlocks**:
  - **`UD-Q6_K` (100% resident 6-bit!)**: Flips `72% -> 100%` expert residency, jumping **`TG@1K` `+52.9%` (`167.3 -> 255.8 tok/s`, `61.2%` Roofline)** and `TG@4K` `+33.1%` (`197.3`) zero-swap.
  - **`UD-Q5_K_XL` (4-lane)**: Jumps **`C=4` `+26.2%` (`273.0 -> 344.4`)** and `TG@4K` `+21.6%` (`204.5`, `TG@1K 219.6`) zero-swap.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **4-Bit FP16 Speed Champion (`m1-max-64g-4bit-fp16-dflash2.yaml`)**: Casting BF16 scales/norms to native Apple7 FP16 lifts `oMLX 0.8.6rc2 + incoai DFlash2` **`PP@4K 602.3 -> 874.0 (+45.1%)`**, **`TG@4K 76.9 -> 111.5 (+45.0%)`**, **`C1 98.6 -> 119.0 (+20.7%, 2.33x Ollama)`**, and **`TG@32K 43.4 -> 60.3 (+38.9%)`** in `29.26 GB` Wired (`sw=0`, `Q=3/3`).
- **64GB 8-Bit FP16 Beats 4-Bit on Long Context & Concurrency (`m1-max-64g-8bit-fp16-dflash2.yaml`)**: Byte-aligned `8-bit FP16 + DFlash2` reaches **`TG@16K = 89.3 (+51.9% vs BF16)`**, **`TG@32K = 73.5 (+49.7%, beating 4-bit 60.3!)`**, and **`C4 = 104.9 (+22.3%, beating 4-bit 94.8!)`** in `46.62 GB` Wired (`sw=0`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **Zero-Copy FP16 + DFlash2 Q8 Champion (`m2-max-32g-4bit-fp16-dflash2-q8.yaml`)**: `activation_fp16_enabled` boosts `PP@4K +44.7%` (`749.8 -> 1,084.2`) while Q8 DFlash2 hits **`147.9` peak / `160.5 TG@1K` / `111.9 TG@32K` / `77.1 TG@64K`** (`2.52x` Ollama `58.6`, `64.2%` Near-Roofline, `27.74 GB` zero-swap; non-thinking `Q=3/3` at `118.1 C1` cleanly avoids temp=0 greedy thinking loop on `python_fib`).
- **Concurrency King & Sudo 28G 5-Bit**: Drafter-free 4-bit FP16 hits **`C4=168.0 tok/s`** (`2.86x` Ollama C1, `+45.4%` vs `llama.cpp C4=115.6`, `27.00 GB`). Under `sudo 28G`, `llama.cpp UD-Q5_K_XL` unlocks strictly zero-swap 5-bit (`65.5 C1 / 923.6 PP@4K / 49.0 TG@32K`, `29.87 GB`, `Q=3/3`), whereas MLX 5-bit swaps `118K–195K`.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, 170 GB/s, Zero-Sudo)

- **Cross-Format Breakthrough (`m6-32g-splash-mlx-4bit-noane-64k.yaml`)**: `Splash 1.9.0` natively serving `MLX 4-bit` (`--disable-ane`, `--state-format bf16`) crushes `oMLX 0.8.7` (`110.19`, `+52.2%`) and Splash GGUF Q4 (`143.16`, `+17.1%`), reaching **`167.70 avg / 192.29 peak / 3,967.97 PP@4K (2.07x 32C M4 Max 36GB!) / 151.17 TG@32K / 125.26 TG@64K / 300.13 C=4`** (`26.15 GB` Wired, `0` swap, `3.69x` Stock `llama.cpp 45.46`).
- **3-Bit Concurrency Record & Zero-Sudo 5-Bit**: `UD-IQ3_XXS` hits **`178.26 avg / 206.18 peak / 368.71 C=4`** (beating M4 Max 36GB's `348.2` C=4!) in only `19.78 GB` Wired; `UD-Q5_K_XL` unlocks zero-sudo 5-bit Smooth at **`103.37 avg / 2,569.8 PP@4K / 97.90 TG@32K`** (`27.39 GB`, `0` swap).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **426 tok/s MoE Speed Monster (`m4-max-128g-splash-mlx-4bit-ane-64k`)**: `Splash 1.9.1` serving native `MLX 4-bit` + lossless `BF16` state hits **`349.32` avg (`3.64x` Stock!) / `425.98` peak / `2,453.2` PP@4K / `252.66` TG@32K / `187.95` TG@64K / `550.53` C=4** (`28.96 GB` Wired, `0` swap, `+37.5%` vs `oMLX 0.8.8` `254.1` and `+17.5%` vs GGUF `UD-Q4_K_XL` `297.2`).
- **GGUF & Near-Lossless 8-Bit Companions**: GGUF `UD-Q4_K_XL` achieves `297.18` avg / `198.06` TG@64K / `506.70` C=4 (`31.71 GB`); `MLX 8-bit` achieves **`239.00` avg / `280.48` peak / `414.91` C=4** (`46.28 GB`, `0` swap).
### Apple M6 24GB Bare-Metal Verification (E-014 · 12C NAX / Full 170 GB/s / Zero-Sudo)

- **24GB 4-Bit Lossless-KV Unlock (`m6-24g-splash-mlx-4bit-noane-32k`)**: Serving native `MLX 4-bit` in `Splash 1.9.1` (`--weights auto --disable-ane --state-format bf16 --kv-format bf16`) beats GGUF `UD-IQ4_XS` by **`+12.4%`** (`122.54 vs 108.99 tok/s`) with 100% lossless BF16 KV/State across 1K–32K (`2,499.6 PP@4K / 114.17 TG@32K / 142.52 C=4`, `19.42 GB` Wired zero-swap; `oMLX` swaps `178,500` pages).
- **All-Time 24GB Speed & Concurrency Record**: `UD-IQ3_XXS` 64K hits **`168.59 avg / 196.19 peak / 127.43 TG@64K / 343.35 C=4`** (`+29.3%` over `UD-MLX-3bit`), and `UD-Q2_K_XL` 64K sets a new 24GB record at **`191.53 avg / 231.82 peak / 2,652.3 PP@4K / 347.54 C=4`** (`3.18x` Stock) in `18.56 GB` Wired zero-swap.

### M2M-QSuite v2.1 Quantization Fidelity & Layer 2 Audit (Batch 2B)

- **Dynamic vs Uniform 4-Bit Finding on Hybrid GDN MoE**: Measured against `mlx-community/Qwen3.6-35B-A3B-8bit` (`100%` baseline: LCB `46.67%`, BFCL `91.43%`, Reason `89.0%`, IFEval `84.84%`, `nothink=all`, `N=841` + 16K 4-domain KLD), Unsloth dynamic GGUF **`UD-Q4_K_XL`** (`KLD 0.0244`, Top-1 `95.25%`, Grade 2) achieves **`6.2×` lower logit divergence** than uniform **`MLX 4-bit`** (`KLD 0.1504`, tool KLD `0.3347`, Top-1 `87.86%`, Grade 3). Dynamic **`UD-MLX-3bit`** (`KLD 0.1219`, Grade 3) even beats uniform `MLX 4-bit` on 4-domain KLD because it preserves sensitive Hybrid Gated DeltaNet / router layers at higher precision.
- **Genuine Gate 2 Failure (`UD-IQ1_M` Superseded)**: Real on-disk `UD-IQ1_M` (`1.75-bit`, `9.36 GiB`) recorded **`2.50%` truncation** (`21/841 > 2.0%` non-thinking ceiling, including an 8192-token `cccc...` repetition loop on `ifeval_1880` and poem collapse on `ifeval_331`) with `KLD 0.2122`. Both 16GB `UD-IQ1_M` profiles (`m4-16g-splash-ud-iq1-m-bf16state`, `m6-16g-splash-ud-iq1-m-ctx16k-noane`) are superseded in favor of passing 16GB `UD-IQ2_XXS` (Grade 4), `UD-IQ2_M` (Grade 3), and `UD-Q2_K_XL` (Grade 3), keeping `min_ram_gb: 16` fully valid.
- **Layer 2 Runtime Modifiers (4/4 PASS)**: `splash_weights_auto` (`KLD Δ 0.0000`, BFCL+IFEval `-0.90 pp`, trunc `0.29%` — clean pass unlike Qwen4's PLE/Indexer BF16 downcast), `int8_kv` (`KLD Δ 0.0022`, 16K/32K 3-Needle `100%/100%`), `q4_0_kv` (`KLD Δ 0.0285`, `100%/100%`), and `bf16_to_fp16` (`1,578` tensors, `0` clamped, `KLD Δ 0.0247`, `100%/100%`).

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 676.9 avg Speed King)

- **96GB Speed Champion (`m5-ultra-96g-splash-mlx-4bit-noane-256k`)**: `Splash 1.9.1` `MLX 4-bit` (No-ANE) + lossless BF16 KV hits **`676.90` avg (`1.82x` Stock, `+38.5%` vs oMLX) / `807.06` peak / `20,034.1` PP@4K / `280.02` TG@256K / `1,389.22` C=4** (`58.9 ms` warm TTFT, `42.67 GB` peak Wired, `0` swap).
- **High-Fidelity GGUF & 8-Bit 256K Companions**: Grade 2 `UD-Q4_K_XL` (+ ANE) hits **`571.19` avg / `15,932.9` PP@4K / `278.89` TG@256K / `1,208.10` C=4** (`44.04 GB`); near-lossless `MLX 8-bit` (+ ANE) delivers **`454.20` avg / `16,020.2` PP@4K / `252.64` TG@256K / `912.43` C=4** (`60.25 GB`), all strictly zero-swap.
