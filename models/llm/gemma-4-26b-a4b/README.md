# Gemma-4-26B-A4B — Apple Silicon Battle-Report Datasheet

> **Slug**: `gemma-4-26b-a4b` · **Modality**: LLM / VLM · **Architecture**: `26B MoE (4B active, GQA)` · **Upstream**: `mlx-community/gemma-4-26b-a4b-it-4bit` · **License**: `Gemma License` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `20` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**56.9 tok/s**](profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) → M5 Ultra / 256GB [**339.7 tok/s**](profiles/m5-ultra-256g-4bit-dflash-tq4.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy gemma-4-26b-a4b --dry-run
m2m deploy gemma-4-26b-a4b
m2m run gemma-4-26b-a4b
m2m verify gemma-4-26b-a4b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **Verified Bare-Metal Targets**: `M4 Pro 24 GB` **`88.1 tok/s`** (`1.64×` vs Ollama, zero `sudo`) · `M4 24 GB` **`45.6 tok/s`** (`81.6%` Roofline) · `M5 Ultra 256 GB` **`339.7 tok/s`** (`151.0 @ 64K`) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/gemma-4-26b-a4b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/gemma-4-26b-a4b/attribution-waterfall-light.svg" />
    <img alt="Gemma-4-26B-A4B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/gemma-4-26b-a4b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/gemma-4-26b-a4b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/gemma-4-26b-a4b/pareto-and-context-light.svg" />
    <img alt="Gemma-4-26B-A4B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/gemma-4-26b-a4b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`31` active verified profiles** across **`12` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **339.7** `v1 (peak)` | **7,244.9** (@4K) | — | 29.8 GB | **2.31× vs Stock** · `+50% Pure Opt` | `32.6%` | <a id="result-403ccdebb21360866c92a0d5"></a>⭐ [`m5-ultra-256g-4bit-dflash-tq4`](profiles/m5-ultra-256g-4bit-dflash-tq4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-403ccdebb21360866c92a0d5) |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.3 · `MLX 4-bit` | **147.0** `v1 (peak)` | **7,072.0** (@4K) | — | 39.1 GB | **1.00× vs Stock** | `25.7%` | <a id="result-aa76f85a4e98fa43101df422"></a>[`m5-ultra-256g-4bit-tq4`](profiles/m5-ultra-256g-4bit-tq4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-aa76f85a4e98fa43101df422) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | oMLX 0.8.8 · `MLX 4-bit` | **163.6** `v2 (5-task avg)` | **1,465.2** (@4K) | `2.80s` | 23.9 GB | **1.80× vs Stock** · `+43% Pure Opt` | `54.1%` | <a id="result-e4e7062c3d2e0c05849dca61"></a>⭐ [`m4-max-128g-omlx-4bit-dflash-q8-bf16-64k`](profiles/m4-max-128g-omlx-4bit-dflash-q8-bf16-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e4e7062c3d2e0c05849dca61) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | oMLX 0.8.8 · `MLX 8-bit` | **124.7** `v2 (5-task avg)` | **1,440.9** (@4K) | `2.84s` | 36.1 GB | **1.37× vs Stock** · `+9% Pure Opt` | `63.0%` | <a id="result-6209c6540e820a3b2aa40564"></a>[`m4-max-128g-omlx-8bit-dflash-q8-bf16-64k`](profiles/m4-max-128g-omlx-8bit-dflash-q8-bf16-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-6209c6540e820a3b2aa40564) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | oMLX 0.8.8 · `BF16` | **71.3** `v2 (5-task avg)` | **1,360.9** (@4K) | `3.02s` | 59.6 GB | **0.78× vs Stock** | `70.7%` | <a id="result-8ef3a5c51f79143ef772d8a7"></a>[`m4-max-128g-omlx-bf16-dflash-q4-64k`](profiles/m4-max-128g-omlx-bf16-dflash-q4-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-8ef3a5c51f79143ef772d8a7) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **61.1** `v1.1 (avg)` | **516.7** (@4K) | `8.55s` | 22.6 GB | **1.23× vs Stock** · `+33% Pure Opt` | `44.9%` | <a id="result-b49c9b05761e6c8679b12218"></a>⭐ [`m1-max-64g-4bit-tq4-64k-m1fix`](profiles/m1-max-64g-4bit-tq4-64k-m1fix.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-b49c9b05761e6c8679b12218) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 (kv_roll fix) · `MLX 4-bit` | **62.9** `v1.1 (avg)` | **513.4** (@4K) | `8.13s` | 22.7 GB | **1.27× vs Stock** · `+37% Pure Opt` | `46.2%` | <a id="result-4b3309383e3dfa8339206f50"></a>[`m1-max-64g-4bit-bf16kv-c4`](profiles/m1-max-64g-4bit-bf16kv-c4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-4b3309383e3dfa8339206f50) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `MLX 8-bit` | **48.9** `v1.1 (avg)` | **529.9** (@4K) | `7.94s` | 37.0 GB | **0.99× vs Stock** · `+7% Pure Opt` | `65.8%` | <a id="result-03b1268d14bbf995a120d906"></a>[`m1-max-64g-8bit-tq4-64k-m1fix`](profiles/m1-max-64g-8bit-tq4-64k-m1fix.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-03b1268d14bbf995a120d906) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | llama.cpp b13171 · `GGUF UD-Q4_K_XL` | **47.6** `v1.1 (avg)` | **523.5** (@4K) | `8.23s` | 22.0 GB | **1.26× vs Stock** | `37.1%` | <a id="result-2b0ac9bac1a2f699ccbca158"></a>[`m1-max-64g-llamacpp-ud-q4-k-xl-c4`](profiles/m1-max-64g-llamacpp-ud-q4-k-xl-c4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-2b0ac9bac1a2f699ccbca158) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **127.1** `v1.1 (avg)` | **1,242.7** (@4K) | `3.28s` | 27.2 GB | **1.66× vs Stock** · `+48% Pure Opt` | `56.8%` | <a id="result-6fd957c861bd2753722286d1"></a>⭐ [`m4-max-36g-4bit-dflash-q4-b5-bf16kv`](profiles/m4-max-36g-4bit-dflash-q4-b5-bf16kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-6fd957c861bd2753722286d1) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **122.0** `v1.1 (avg)` | **1,241.5** (@4K) | `3.29s` | 25.5 GB | **1.59× vs Stock** · `+43% Pure Opt` | `61.0%` | <a id="result-ac37bab7fad165e1648a8654"></a>[`m4-max-36g-4bit-dflash-q4-b6-tq4-64k`](profiles/m4-max-36g-4bit-dflash-q4-b6-tq4-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-ac37bab7fad165e1648a8654) |
| M4 Max (32-core GPU) / 36GB | `6-bit` | oMLX 0.8.6rc1 · `MLX 6-bit` | **100.2** `v1.1 (avg)` | **1,202.3** (@4K) | `3.38s` | 31.6 GB | **1.31× vs Stock** · `+17% Pure Opt` | `71.5%` | <a id="result-9abb58c265514fdf8d32a347"></a>[`m4-max-36g-6bit-dflash-q4-b5-bf16kv`](profiles/m4-max-36g-6bit-dflash-q4-b5-bf16kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-9abb58c265514fdf8d32a347) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `MLX 4-bit` | **87.9** `v1.1 (avg)` | **919.1** (@4K) | `4.48s` | 23.7 GB | **1.45× vs Stock** · `+27% Pure Opt` | `47.2%` | <a id="result-54e0ed86aeae13a1c4f0a4f8"></a>⭐ [`m2-max-32g-4bit-fp16-tq4-64k`](profiles/m2-max-32g-4bit-fp16-tq4-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-54e0ed86aeae13a1c4f0a4f8) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | llama.cpp b13304 · `GGUF UD-Q4_K_XL` | **64.2** `v1.1 (avg)` | **664.1** (@4K) | `9.51s` | 21.9 GB | **1.06× vs Stock** · `+29% Pure Opt` | `37.7%` | <a id="result-e3917a5f9d13dda3472b5564"></a>[`m2-max-32g-llamacpp-ud-q4-k-xl-c4`](profiles/m2-max-32g-llamacpp-ud-q4-k-xl-c4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e3917a5f9d13dda3472b5564) |
| M2 Max (30-core GPU) / 32GB `sudo` | `6-bit` | llama.cpp b13304 · `GGUF UD-Q6_K_XL` | **57.2** `v1.1 (avg)` | **748.2** (@4K) | `5.57s` | 27.5 GB | **1.00× vs Stock** | `46.5%` | <a id="result-1c5b622e56f68e5051264d29"></a>[`m2-max-32g-llamacpp-ud-q6-k-xl-sudo`](profiles/m2-max-32g-llamacpp-ud-q6-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-1c5b622e56f68e5051264d29) |
| M6 (12-core GPU) / 32GB | `4-bit` | oMLX 0.8.7 · `MLX 4-bit` | **65.5** `v2 (5-task avg)` | **1,382.8** (@4K) | `2.96s` | 23.8 GB | **1.72× vs Stock** · `+31% Pure Opt` | `66.4%` | <a id="result-308585ffe47a7703bfd0772e"></a>⭐ [`m6-32g-omlx-4bit-dflash-q4-tq4-64k`](profiles/m6-32g-omlx-4bit-dflash-q4-tq4-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-308585ffe47a7703bfd0772e) |
| M6 (12-core GPU) / 32GB | `4-bit` | oMLX 0.8.7 · `MLX 4-bit` | **62.4** `v2 (5-task avg)` | **1,360.8** (@4K) | `3.02s` | 22.5 GB | **1.64× vs Stock** · `+25% Pure Opt` | `64.6%` | <a id="result-3b1526cf2d293f21735e1d65"></a>[`m6-32g-omlx-4bit-dflash-q4-bf16kv`](profiles/m6-32g-omlx-4bit-dflash-q4-bf16kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-3b1526cf2d293f21735e1d65) |
| M6 (12-core GPU) / 32GB | `4-bit` | llama.cpp b13559 · `GGUF UD-Q4_K_XL` | **50.0** `v2 (5-task avg)` | **1,009.4** (@4K) | `4.07s` | 21.2 GB | **1.32× vs Stock** | `69.6%` | <a id="result-2508d187bb03484ab396e75f"></a>[`m6-32g-llamacpp-ud-q4-k-xl-mtp`](profiles/m6-32g-llamacpp-ud-q4-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-2508d187bb03484ab396e75f) |
| M6 (12-core GPU) / 32GB | `5-bit` | llama.cpp b13559 · `GGUF UD-Q5_K_XL` | **44.3** `v2 (5-task avg)` | **928.1** (@4K) | `4.42s` | 25.1 GB | **1.17× vs Stock** | `74.2%` | <a id="result-16fc22e8dc71bfcb9ab8ac8d"></a>[`m6-32g-llamacpp-ud-q5-k-xl-mtp`](profiles/m6-32g-llamacpp-ud-q5-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-16fc22e8dc71bfcb9ab8ac8d) |
| M4 (10-core GPU) / 24GB | `4-bit` | oMLX 0.8.6rc1 + M2M kv_roll O · `MLX 4-bit` | **45.6** `v1 (peak)` | **361.9** (@4K) | — | 19.9 GB | **1.71× vs Stock** · `+19% Pure Opt` | `81.5%` | <a id="result-d7120ffaff2bef1cfb7d57cb"></a>⭐ [`m4-24g-4bit-dflash-q4-tq8`](profiles/m4-24g-4bit-dflash-q4-tq8.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-d7120ffaff2bef1cfb7d57cb) |
| M4 (10-core GPU) / 24GB | `4-bit` | oMLX 0.8.6rc1 + M2M kv_roll O · `MLX 4-bit` | **44.4** `v1 (peak)` | **361.8** (@4K) | — | 19.9 GB | **1.66× vs Stock** | `79.3%` | <a id="result-d7bc3ca14e63781c0a13b363"></a>[`m4-24g-4bit-dflash-q4-tq4-32k`](profiles/m4-24g-4bit-dflash-q4-tq4-32k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-d7bc3ca14e63781c0a13b363) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | oMLX 0.8.6rc1 · `MLX 4-bit` | **88.1** `v1 (peak)` | **595.0** (@4K) | — | 20.3 GB | **1.63× vs Stock** · `+43% Pure Opt` | `69.2%` | <a id="result-8997a05f875e291092c108df"></a>⭐ [`m4-pro-24g-4bit-dflash-q4-tq4`](profiles/m4-pro-24g-4bit-dflash-q4-tq4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-8997a05f875e291092c108df) |
| M6 (12-core GPU) / 24GB | `4-bit` | oMLX 0.8.8 · `MLX 4-bit` | **68.3** `v2 (5-task avg)` | **1,218.0** (@4K) | `3.37s` | 20.5 GB | **1.78× vs Stock** · `+22% Pure Opt` | `69.3%` | <a id="result-d12001f1b6045cdd4abb65a7"></a>⭐ [`m6-24g-omlx-4bit-dflash-q4-bf16kv-32k`](profiles/m6-24g-omlx-4bit-dflash-q4-bf16kv-32k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-d12001f1b6045cdd4abb65a7) |
| M6 (12-core GPU) / 24GB | `4-bit` | oMLX 0.8.8 · `MLX 4-bit` | **69.4** `v2 (5-task avg)` | **1,184.3** (@4K) | `3.47s` | 20.4 GB | **1.81× vs Stock** · `+24% Pure Opt` | `69.4%` | <a id="result-3011d6c1211856810795921c"></a>[`m6-24g-omlx-4bit-dflash-q4-tq8-16k`](profiles/m6-24g-omlx-4bit-dflash-q4-tq8-16k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-3011d6c1211856810795921c) |
| M6 (12-core GPU) / 24GB | `4-bit` | llama.cpp b13597 · `GGUF UD-IQ4_NL` | **55.8** `v2 (5-task avg)` | **992.3** (@4K) | `4.13s` | 17.1 GB | **1.45× vs Stock** | `69.1%` | <a id="result-9a69bfcdeb22946be6b42a11"></a>[`m6-24g-llamacpp-ud-iq4-nl-mtp-16k`](profiles/m6-24g-llamacpp-ud-iq4-nl-mtp-16k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-9a69bfcdeb22946be6b42a11) |
| M1 Pro (16-core GPU) / 16GB | `2-bit` | llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **29.0** `v2 (5-task avg)` | **312.9** (@4K) | `13.11s` | 12.2 GB | **1.13× vs Stock** · `+13% Pure Opt` | `18.1%` | <a id="result-c73f11774748a2341752eaaa"></a>⭐ [`m1-pro-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m1-pro-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-c73f11774748a2341752eaaa) |
| M4 (10-core GPU) / 16GB | `2-bit` | llama.cpp b13067 · `GGUF UD-IQ2_XXS` | **35.2** `v1.1 (avg)` | **331.0** (@4K) | `14.90s` | 12.0 GB | **1.07× vs Stock** · `+4% Pure Opt` | `56.3%` | <a id="result-abd71facb7fcc64a0b483152"></a>⭐ [`m4-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-abd71facb7fcc64a0b483152) |
| M4 (10-core GPU) / 16GB | `3-bit` | llama.cpp b13067 · `GGUF UD-IQ3_S` | **30.2** `v1.1 (avg)` | **332.3** (@4K) | `14.53s` | 13.6 GB | **1.02× vs Stock** | `66.7%` | <a id="result-b41e88b89d0e95f65f8ff947"></a>[`m4-16g-llamacpp-ud-iq3-s-q4kv`](profiles/m4-16g-llamacpp-ud-iq3-s-q4kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-b41e88b89d0e95f65f8ff947) |
| M6 (12-core GPU) / 16GB | `2-bit` | llama.cpp b13170 · `GGUF UD-IQ2_XXS` | **56.9** `v1.1 (avg)` | **1,011.5** (@4K) | — | 12.7 GB | **1.12× vs Stock** · `+8% Pure Opt` | `64.0%` | <a id="result-03d8364fd7cc567a1cc42e09"></a>⭐ [`m6-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-03d8364fd7cc567a1cc42e09) |
| M6 (12-core GPU) / 16GB | `2-bit` | llama.cpp b13170 · `GGUF UD-Q2_K_XL` | **53.7** `v1.1 (avg)` | **1,032.2** (@4K) | — | 13.9 GB | **1.06× vs Stock** · `+8% Pure Opt` | `69.0%` | <a id="result-d4ef30be9c1ea8098e1f4625"></a>[`m6-16g-llamacpp-ud-q2-k-xl-mtp`](profiles/m6-16g-llamacpp-ud-q2-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-d4ef30be9c1ea8098e1f4625) |
| M6 (12-core GPU) / 16GB | `3-bit` | llama.cpp b13170 · `GGUF UD-IQ3_S` | **45.8** `v1.1 (avg)` | **960.9** (@4K) | — | 14.2 GB | **1.00× vs Stock** | `79.3%` | <a id="result-e73cb74c0f3252fca41ec22a"></a>[`m6-16g-llamacpp-ud-iq3-s-q4kv`](profiles/m6-16g-llamacpp-ud-iq3-s-q4kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e73cb74c0f3252fca41ec22a) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | — | `8.251` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `ud-iq4-nl` | `4-bit` | `UD-Q4` | — | `4.890` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `ud-iq3-s` | `3-bit` | `UD-IQ3_S` | — | `5.445` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `ud-q2-k-xl` | `2-bit` | `UD-Q2_K_XL` | — | `5.165` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `ud-iq2-xxs` | `2-bit` | `UD-IQ2_XXS` | — | `4.940` | `93.8%` | `100.0%` | `0.0%` | `PASS` |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `tq4_kv` | `kv_quant` | `0.0988` | `100.0%` | `100.0%` | `PASS` | oMLX TurboQuant 4-bit Hadamard-rotated global KV + patch_omlx_m1_turboquant 2-pass decode kernel verified on M5 Ultra 256GB (KLD delta 0.0988 + 100%/100% 16K/32K 3-Needle). |
| `tq8_kv` | `kv_quant` | `0.0925` | `100.0%` | `100.0%` | `PASS` | oMLX TurboQuant 8-bit global KV verified on M5 Ultra 256GB (KLD delta 0.0925 + 100%/100% 16K/32K 3-Needle). |
| `q8_0_kv` | `kv_quant` | `0.0370` | `100.0%` | `100.0%` | `PASS` | llama.cpp 8-bit KV cache (-ctk q8_0 -ctv q8_0) vs FP16 KV on M5 Ultra 256GB (n_seq=1 chat-formatted mean KLD delta 0.0370; 100%/100% 16K/32K 3-Needle). |
| `q4_0_kv` | `kv_quant` | — | `100.0%` | `100.0%` | `PASS` | llama.cpp 4-bit KV cache (-ctk q4_0 -ctv q4_0) verified on M5 Ultra 256GB with 100%/100% 16K/32K 3-Needle retrieval (used only on C=4 concurrency profiles; unrotated q4_0 softcapped code KLD 0.317 vs Hadamard tq4 0.099 & q8_0 0.037). |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Recommended Engine**: **`oMLX 0.8.5`** *(pin `0.8.5` — avoid `0.8.6rc1` 64K regression)* · **Date**: `2026-12-07`

### Core Takeaway

Classic GQA showcase for Law 03 + DFlash speculative decoding: combining **`z-lab/gemma-4-26B-A4B-it-DFlash`** (`adaptive b=9`, `0.86 GB`) with **`TurboQuant 4-bit KV`** on **`oMLX 0.8.5`** achieves **`328.9 tok/s`** peak TG (`+19.6%` over `0.8.3`, `314.8 E2E`, `4.19 tok/cycle @ 85.6%` accept), **`6,482.8 tok/s`** PP@16K, and **`122.3 tok/s`** TG@64K (`+56.3%` over BF16 KV).

### Controlled Version Ablation (`0.8.3` vs `0.8.5` vs `0.8.6rc1`, M5 Ultra 256 GB)

| Engine | PP@16K | PP@32K | PP@64K | TG Peak (Real) | TG E2E | TG Sampled | TG@64K | Batch-4 | Wired | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `oMLX 0.8.3` (`DFlash+TQ4`) | 6,726.2 | 5,907.5 | 4,663.8 | 275.0 | 261.9 | — | 122.3 | 299.4 | 23.0 GB | Previous baseline |
| **`oMLX 0.8.5` (`DFlash+TQ4`)** | **6,482.8** | **5,966.0** | **4,724.1** | **328.9** *(+19.6%)* | **314.8** | **265.4** | **122.3** | 280.2 | 32.6 GB | **Recommended (`⭐`)** |
| `oMLX 0.8.6rc1` (`DFlash+TQ4`) | — | — | — | — | — | — | **88.0** *(-28.0%!)* | — | — | **Rejected**: severe 64K regression |

### Roofline & Version-Pinning Warning

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**: `active_gb = 3.01 GB` (`1.35` dense + `0.80` routed `8/128` + `0.86` DFlash), `mtp_mult = 2.12` (`328.9 / 154.9`): `eff_bw = (328.9 * 3.01) / 2.12 = 467.0 GB/s` (`eta_BW = 38.0%`, `kernel_bottleneck` due to compact 30-layer `72 MB/layer` dispatch).
2. **Do NOT upgrade Gemma-4 to `oMLX 0.8.6rc1`**: Controlled cold-cache testing in `E-001` uncovered a **`-28.0%` TG@64K regression** (`122.3 → 88.0 tok/s`) on `0.8.6rc1`. Pin **`oMLX 0.8.5`** until upstream resolves the 64K GQA+DFlash regression.
3. **Keep `a8_prefill_enabled=false`**: Gemma-4's quantization/group layout does not benefit from M5 `QxA8`.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **Root Cause & 2-Line O(1) Fix (`model2metal/patches/omlx_kv_roll_fix.py`)**: Audited `oMLX 0.8.6rc1` (`omlx/patches/kv_roll.py:reserve_append_room` called every speculative verify cycle by `fused_batch.py:268`). Stock `0.8.6rc1` lacked a capacity check and unconditionally ran full-KV `mx.concatenate`, causing `-28.0%` `TG@64K` regression (`122.3 -> 88.0 tok/s`). Our O(1) guard (`keys.shape[2] >= offset + step`) lifts `TG@64K` to **`151.0 tok/s`** (**+71.6%** vs stock `0.8.6rc1`, **+23.5%** vs `0.8.5`).
- **Drafter Quantization & Block Ablation**: `DFlash Q8 (gs=64) + block=9 + TQ4` hits **`339.7 tok/s`** (peak `345.3`, `Batch-4 290.8`, `Wired 27.8-29.8 GB`). Negative trials: `Q8 + block=12` regressed to `310.0`; `Q4` drafter regressed to `319.0`; `a8_prefill_enabled=true` is rejected (HTTP 400 on Gemma-4).

### E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **Zero-Sudo 24 GB Champion (`m4-pro-24g-4bit-dflash-q4-tq4.yaml`)**: Under macOS 26.3.1 stock `17.76 GiB` Metal working-set limit (`273 GB/s` M4 Pro 16c GPU), `oMLX 0.8.6rc1` + `omlx_kv_roll_fix.py` + `Q4 (gs=64) DFlash (b=8)` + `TQ4 KV` (limiting hot/SSD cache to `256 MB`) reaches **`88.1 tok/s` `C=1`** (`1.64x` vs Ollama `UD-Q4_K_XL` `53.9`, `+55%` `C=4` vs `vllm-mlx`), **`111.1 tok/s` `C=4`**, `PP@4K 595.0`, `TG@16K 47.2` at **`20.27 GB` Wired / `swapouts=0`** (`188.9 GB/s`, **`69.2%` DRAM Roofline**, `3/3` quality passed).
- **Negative Ablations**: `DFlash Q8 + TQ4` (`87.7 C=1`) and `Q8 + BF16 KV` (`92.4 C=1`, `95.0 C=4`) triggered `4,716–6,148` swapouts on 24 GB; re-quantizing 4-bit weights to `3-bit` failed quality (`0/3–2/3` repetition collapse) and is rejected.

### E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Roofline-Optimal 24 GB Base M4 (`81.6%` DRAM Ceiling, `m4-24g-4bit-dflash-q4-tq8.yaml`)**: Under zero-sudo macOS 27.2.1 (`17.76 GiB` stock Metal working set, `120 GB/s` 10c M4), `oMLX 0.8.6rc1 + omlx_kv_roll_fix.py + Q4 (gs=64, b=8) DFlash + TQ8 KV` reaches **`45.64 tok/s` `C=1`** (`1.71x` vs Ollama `UD-Q4_K_XL` `26.66`, **`97.9 GB/s` = `81.6%` Roofline**, `+12.4 pct` higher efficiency than M4 Pro `69.2%`), **`54.10` `C=4`**, `PP@4K 361.9` at `19.92 GB` Wired / `swapouts=0` (`3/3` pass).
- **Zero-Sudo `32K` Long-Context Unlock (`m4-24g-4bit-dflash-q4-tq4-32k.yaml`)**: Switching to `TQ4 KV` unlocks full **`32K` zero-swap** on macOS 27.2.1 (`PP@32K=277.7`, **`TG@32K=20.48`**, `C=1 44.42`, `79.4%` Roofline, `19.88 GB` Wired).
- **Negative Ablations**: `DFlash BF16` (`44,944` swapouts) and `DFlash Q8` (`4,268` swapouts) exceed 24 GB zero-swap; `4-bit -> 3-bit` re-quantization again collapses quality (`1/3–2/3` repetition) and is rejected.

#### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 26B MoE from `24 GB -> 16 GB` with **zero swap** (`3/3` pass) on `llama.cpp b13067` (Splash v1.8.0 does not yet support Gemma-4 GGUF):

| Profile / Baseline | Engine & Flags | PP@4K | TG@1K / 4K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-Q2_K_XL` / `UD-IQ3_S` *(baseline)* | Stock Ollama 0.40.21 (`IQ3_S` swaps `19,220` pages) | `354.7` | `31.1 / 30.9` | — | `12.58 GB` | — |
| [`m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml`](profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) ★ | `llama-server` `UD-IQ2_XXS` + Q8 KV + `--spec-type ngram-mod` | `331.0` | **`36.3` / `35.3`** *(cold)* | — *(Q4KV `60.6`)* | `12.02 GB` | `69.7 GB/s` (`58.1%`) |
| [`m4-16g-llamacpp-ud-iq3-s-q4kv.yaml`](profiles/m4-16g-llamacpp-ud-iq3-s-q4kv.yaml) | `llama-server` `UD-IQ3_S` (`3.2 bpw`) + Q4 KV `-np 4` | `332.3` | `29.4 / 27.8` | **`59.2`** | `13.64 GB` | `80.0 GB/s` (`66.7%` Near-Peak) |

- **Negative Ablations & Quality Gate**: Tier-4 MLX `4->2bit` routed-expert surgery (`gemma4-mixed-e2a4`) hit higher raw tok/s in oMLX but failed deterministic quality (`1/3–2/3`) and was rejected. On `llama.cpp`, `--spec-type draft-mtp` hit `38.65` TG@1K but slowed C=1 coding (`23.5`) and C=4 (`43.6`); zero-VRAM `--spec-type ngram-mod` gave clean cold gains (`+9.7%` TG@1K, `+12.8%` TG@4K; warm run #2 prompt-cache artifact strictly excluded).

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 153.0 GB/s, macOS 27.2.1)` running `llama.cpp b13170` (`Splash v1.8.0` remains unsupported on Gemma-4; stock `Ollama 0.40.21 UD-Q2_K_XL` triggers `31,560` swapouts).
- **Speculative Decoding Divergence Law**:
  - On `UD-IQ2_XXS`, zero-VRAM `--spec-type ngram-mod` delivers **`58.0 TG@1K (+16.0%)` / `59.5 TG@4K (+26.6%)`** cold zero-swap (`Q4 KV C=4 = 106.1 tok/s`; run-2 n-gram cache artifact `111.4` strictly excluded), whereas `--spec-type draft-mtp` regresses `C=1` by `-27%` (`53.2 -> 37.1-38.9`) due to 2.1-bit vs MTP distribution drift.
  - Conversely, on higher-precision **`UD-Q2_K_XL`**, `draft-mtp` produces a genuine cold boost: **`C=1 54.8 (+9.8%)` / `TG@1K 57.4 (+22.1%)`** (`73.8%` DRAM Roofline, zero swap).
  - **`UD-IQ3_S` Q4 KV** reaches **`79.5%` DRAM Roofline (`121.6 GB/s`)** at `45.9 C=1` and **`103.8 tok/s` C=4** zero-swap.
- **Honest `sudo` Negative Contrast**: Raising `iogpu.wired_limit_mb=13824` did not eliminate `UD-Q2_K_XL + MTP C=4` swapouts (`14,672`) or unlock `16K` on `UD-IQ3_S`, proving `llama.cpp` gains nothing from `wired_limit_mb=13824` on 16GB.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Pre-NAX Small-Block MoE Law (`m4-max-36g-4bit-dflash-q4-b5-bf16kv.yaml`)**: On 32-core `applegpu_g16s` (no NAX), large DFlash blocks (`b=8/9`) over-activate routed MoE experts during verification (`19.9 ms` vs `9.05 ms` single-step). Tuning to `oMLX 0.8.6rc1 + kv_roll_fix + enable_thinking=True + Q4 (gs=64) DFlash (b=5 adaptive) + lossless BF16 KV` lifts cold decode to **`144.3 tok/s C=1`** (`1.88x` Ollama `76.7`, `264.2 GB/s = 64.4%` of `410 GB/s`), **`201.4 tok/s C=4`**, `PP@4K 1,242.7`, and `TG@32K 71.2` in `27.16 GB` Wired zero-swap (`b=4` reaches `127.8 TG@1K / 95.7 TG@4K`; `b=6` reaches `73.9 TG@32K`).
- **64K & 6-bit Companions**: `TQ4 KV (b=6)` sustains **`859.9 PP@64K / 51.1 TG@64K`** (`25.46 GB` Wired, zero-swap); `MLX 6-bit` runs zero-sudo at **`101.3 C=1 / 160.0 C=4`** (`72.2%` DRAM Roofline; `TQ4` unlocks 64K at `52.2 TG@64K`).
- **Negative Ablations**: `oMLX` default `enable_thinking=False` drops deterministic quality to `2/3` (`math_exact`); `Splash v1.8.0` cleanly refuses `gemma4` GGUF architecture; `llama.cpp b13171 MXFP4+MTP` peaks at `105.2 C=1`.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Level-4 Upstream Bug Fix (`model2metal/patches/omlx_m1_tq_fix.py`)**: Stock `oMLX 0.8.6rc2` / `mlx_vlm/turboquant.py` launches `threadgroup=(1024,1,1)` for `<=2K` tokens, crashing 100% on Apple7 (`g13` caps `head_dim=256` at `640` threads). Our 5-line runtime hook routes `dim>=256` on `g13` to the 2-pass kernel (`Q=3/3`, `sw=0`), boosting 4-bit **`TG@32K 36.6 -> 49.4 (+35.0%)`** and **`TG@64K 28.4 -> 40.2 (+41.5%)`** in `22.63 GB` Wired (`C1=61.1`, `PP@4K=516.7`).
- **Apple7 Multi-User & 8-Bit Laws**: Lossless BF16 KV hits `C1=62.9 / C4=85.9` (`22.69 GB`); `llama.cpp b13171` **FP16 KV** beats Q8 KV by `+28.6%` to `+66%` (`C4=92.2 vs 71.7`, `TG@32K=35.6 vs 21.4`). Byte-aligned **8-bit + TQ4 Fix** (`C1=48.9, TG@64K=35.4, 36.99 GB`) outperforms 6-bit (`45.9`). Negative ablation: DFlash (`b=4..8`) regressed C1 to `55-58 tok/s` on 128-expert Apple7.

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **Apple8 Upstream TurboQuant Fix + Zero-Copy FP16 (`m2-max-32g-4bit-fp16-tq4-64k.yaml`)**: Confirmed Apple8 (`applegpu_g14s`) hits the exact same `oMLX 0.8.6rc2` `1024 > 640` threadgroup crash on `head_dim=256`. Extending `model2metal/patches/omlx_m1_tq_fix.py` to `("g13", "g14")` plus `oMLX` built-in `activation_fp16_enabled: true` (zero extra disk copy!) lifts `PP@4K +39.9%` (`656.9 -> 919.1`) and hits **`C1=88.3 / TG@4K=80.5 / TG@32K=68.9 / TG@64K=60.3 tok/s`** (`23.73 GB` Wired, `sw=0`, `Q=3/3`, `1.46x` Ollama `60.6`).
- **Concurrency & Sudo 28G 6-Bit**: `llama.cpp b13304` **FP16 KV** beats Q8 KV by `+28%–49%` and hits **`C4=123.2 tok/s`** (`21.91 GB`, `sw=0`). Raising `sudo sysctl iogpu.wired_limit_mb=28672` clears zero-sudo `UD-Q6_K_XL`'s `10,812` swaps to `0` (`57.3 C1 / 748.2 PP@4K / 42.0 TG@32K`, `27.53 GB`). Negative ablations: DFlash (`b=4..6`) regressed to `77–81 tok/s`; MLX 8-bit swapped `348K+` even under `sudo 28G`.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, 170 GB/s, Zero-Sudo)

- **64K Smooth Daily Champion (`m6-32g-omlx-4bit-dflash-q4-tq4-64k.yaml`)**: `oMLX 0.8.7` (`--memory-guard aggressive`) + native Q4 DFlash (`b=6` adaptive) + `TQ4 KV` reaches **`65.48 avg / 78.11 peak / 1,382.80 PP@4K / 43.72 TG@32K / 38.21 TG@64K (Smooth at 64K!) / 88.30 C=4`** (`23.76 GB` Wired, `0` swap, `1.72x` Stock `llama.cpp 37.99`).
- **Lossless KV & Zero-Sudo 5-Bit MTP**: Lossless `BF16 KV` (`32K`) peaks concurrency at **`95.86 C=4`** (`62.35 avg`, `22.49 GB`); `llama.cpp b13559 --spec-type draft-mtp` unlocks macOS 14+ GGUF (`50.05 avg` 4-bit) and **zero-sudo 5-bit `UD-Q5_K_XL` at `44.33 avg / 54.42 peak`** (`+16.7%` vs Stock Q4, `25.08 GB`, `0` swap). Negative ablation: MLX 6-bit crosses the `24.96 GiB` zero-sudo cap (`26.5K–204K` swaps) and is excluded.

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **64K Lossless BF16 KV Champion (`m4-max-128g-omlx-4bit-dflash-q8-bf16-64k`)**: `oMLX 0.8.8` native online `Q8 DFlash` (`b=6` adaptive) + lossless `BF16` KV achieves **`163.61` avg / `199.88` peak / `1,465.2` PP@4K / `73.04` TG@64K / `236.13` C=4** (`23.91 GB`, `0` swap, `+42.6%` over AR `114.8`).
- **8-Bit & 128GB-Exclusive 100% Lossless BF16 Smooth Profiles**: `MLX 8-bit` hits **`124.66` avg / `166.45` C=4** (`36.14 GB`); **100% Lossless `BF16` weights + `BF16` KV** sustains Smooth **`71.26` avg / `84.73` peak / `45.44` TG@64K / `111.64` C=4** (`59.64 GB`, `0` swap, `3/3` pass with `thinking_budget_tokens=512`).
### Apple M6 24GB Bare-Metal Verification (E-014 · 12C NAX / Full 170 GB/s / Zero-Sudo)

- **24GB Lossless-KV Inversion Breakthrough (`m6-24g-omlx-4bit-dflash-q4-bf16kv-32k`)**: With `oMLX 0.8.8` + `skip_vision_encoder: true`, **100% lossless BF16 KV** avoids TurboQuant prefill staging spikes and unlocks full **32K zero-swap** (where TQ4/TQ8 hit memory-guard at 32K), delivering **`68.32 avg / 96.21 peak / 1,218.0 PP@4K / 36.50 TG@32K / 85.61 C=4`** (`1.78x` Stock, beating M6 32GB's `65.48 avg`!).
- **16K Speed-Max & Low-RAM Companions**: `TQ8 KV` (`16K`) hits **`69.43 avg / 50.76 TG@16K`** zero-swap; single-binary `llama.cpp b13597` `UD-IQ4_NL + MTP` (`-np 1`) hits **`55.79 avg (+45.1% vs Stock)`** in only **`17.11 GB` Wired** (`-3.4 GB` vs oMLX; 32K swaps `1,964` pages).
