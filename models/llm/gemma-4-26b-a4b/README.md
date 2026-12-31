# Gemma-4-26B-A4B — Apple Silicon Battle-Report Datasheet

> **Slug**: `gemma-4-26b-a4b` · **Modality**: LLM / VLM · **Architecture**: `26B MoE (4B active, GQA)` · **Upstream**: `mlx-community/gemma-4-26b-a4b-it-8bit` · **License**: `Gemma License` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `16` active v2.1-passing profiles across `9` Mac tiers (`M1 Pro / 16GB`, `M4 / 16GB`, `M6 / 16GB`, `M6 / 24GB`, `M2 Max / 32GB`, `M6 / 32GB`, `M4 Max / 36GB`, `M1 Max / 64GB`, `M4 Max / 128GB`; uniform `MLX 4-bit` profiles superseded per v2.1 Gate 2)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M1 Pro / 16GB [**29.0 tok/s**](profiles/m1-pro-16g-llamacpp-ud-iq2-xxs-ngram.yaml) → M4 Max / 128GB [**124.7 tok/s**](profiles/m4-max-128g-omlx-8bit-dflash-q8-bf16-64k.yaml) (`MLX 8-bit`, Grade 1)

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

- **Verified Bare-Metal Targets**: `M4 Max 128 GB` **`124.7 tok/s`** (`MLX 8-bit` Grade 1, `63.7 @ 64K`, `166.5 C=4`) · `M4 Max 36 GB` **`100.2 tok/s`** (`MLX 6-bit` Grade 1) · `M2 Max 32 GB` **`64.2 tok/s`** (`UD-Q4_K_XL` Grade 1, `123.2 C=4`) · `M6 24 GB` **`55.8 tok/s`** (`UD-IQ4_NL` Grade 2) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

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

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`20` active verified profiles** across **`10` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M4 Max (40-core GPU) / 128GB | `8-bit` | oMLX 0.8.8 · `MLX 8-bit` | **124.7** `v2 (5-task avg)` | **1,440.9** (@4K) | `2.84s` | 36.1 GB | **1.37× vs Stock** · `+9% Pure Opt` | `63.0%` | <a id="result-6209c6540e820a3b2aa40564"></a>⭐ [`m4-max-128g-omlx-8bit-dflash-q8-bf16-64k`](profiles/m4-max-128g-omlx-8bit-dflash-q8-bf16-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-6209c6540e820a3b2aa40564) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | oMLX 0.8.8 · `BF16` | **71.3** `v2 (5-task avg)` | **1,360.9** (@4K) | `3.02s` | 59.6 GB | **0.78× vs Stock** | `70.7%` | <a id="result-8ef3a5c51f79143ef772d8a7"></a>[`m4-max-128g-omlx-bf16-dflash-q4-64k`](profiles/m4-max-128g-omlx-bf16-dflash-q4-64k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-8ef3a5c51f79143ef772d8a7) |
| M5 Ultra / 96GB | `6-bit` | oMLX 0.8.8 · `MLX 6-bit` | **242.8** `v2 (5-task avg)` | **8,311.0** (@4K) | `0.49s` | 45.5 GB | **1.80× vs Stock** · `+11% Pure Opt` | `37.9%` | <a id="result-0560a89a59e74490ca39694d"></a>⭐ [`m5-ultra-96g-omlx-mlx6-dflash-q4-256k`](profiles/m5-ultra-96g-omlx-mlx6-dflash-q4-256k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-0560a89a59e74490ca39694d) |
| M5 Ultra / 96GB | `8-bit` | oMLX 0.8.8 · `MLX 8-bit` | **219.2** `v2 (5-task avg)` | **7,993.5** (@4K) | `0.51s` | 51.1 GB | **1.62× vs Stock** | `42.9%` | <a id="result-e4b2bfdffd0a09ce93245b36"></a>[`m5-ultra-96g-omlx-mlx8-dflash-q4-256k`](profiles/m5-ultra-96g-omlx-mlx8-dflash-q4-256k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e4b2bfdffd0a09ce93245b36) |
| M5 Ultra / 96GB | `BF16/FP16` | oMLX 0.8.8 · `BF16` | **142.9** `v2 (5-task avg)` | **6,927.1** (@4K) | `0.59s` | 74.6 GB | **1.06× vs Stock** | `59.2%` | <a id="result-fd5f0de11fa094c29321e9dd"></a>[`m5-ultra-96g-omlx-bf16-dflash-q4-256k`](profiles/m5-ultra-96g-omlx-bf16-dflash-q4-256k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-fd5f0de11fa094c29321e9dd) |
| M5 Ultra / 96GB | `4-bit` | llama.cpp b13597 · `GGUF UD-Q4_K_XL` | **135.1** `v2 (5-task avg)` | **4,209.2** (@4K) | `0.97s` | 36.6 GB | **0.56× vs Stock** | `31.4%` | <a id="result-896d691f7b0617a829265cbc"></a>[`m5-ultra-96g-llamacpp-ud-q4-k-xl-256k`](profiles/m5-ultra-96g-llamacpp-ud-q4-k-xl-256k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-896d691f7b0617a829265cbc) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `MLX 8-bit` | **48.9** `v1.1 (avg)` | **529.9** (@4K) | `7.94s` | 37.0 GB | **0.99× vs Stock** · `+7% Pure Opt` | `65.8%` | <a id="result-03b1268d14bbf995a120d906"></a>⭐ [`m1-max-64g-8bit-tq4-64k-m1fix`](profiles/m1-max-64g-8bit-tq4-64k-m1fix.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-03b1268d14bbf995a120d906) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | llama.cpp b13171 · `GGUF UD-Q4_K_XL` | **47.6** `v1.1 (avg)` | **523.5** (@4K) | `8.23s` | 22.0 GB | **1.26× vs Stock** | `37.1%` | <a id="result-2b0ac9bac1a2f699ccbca158"></a>[`m1-max-64g-llamacpp-ud-q4-k-xl-c4`](profiles/m1-max-64g-llamacpp-ud-q4-k-xl-c4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-2b0ac9bac1a2f699ccbca158) |
| M4 Max (32-core GPU) / 36GB | `6-bit` | oMLX 0.8.6rc1 · `MLX 6-bit` | **100.2** `v1.1 (avg)` | **1,202.3** (@4K) | `3.38s` | 31.6 GB | **1.31× vs Stock** · `+17% Pure Opt` | `71.5%` | <a id="result-9abb58c265514fdf8d32a347"></a>⭐ [`m4-max-36g-6bit-dflash-q4-b5-bf16kv`](profiles/m4-max-36g-6bit-dflash-q4-b5-bf16kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-9abb58c265514fdf8d32a347) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | llama.cpp b13304 · `GGUF UD-Q4_K_XL` | **64.2** `v1.1 (avg)` | **664.1** (@4K) | `9.51s` | 21.9 GB | **1.06× vs Stock** · `+29% Pure Opt` | `37.7%` | <a id="result-e3917a5f9d13dda3472b5564"></a>⭐ [`m2-max-32g-llamacpp-ud-q4-k-xl-c4`](profiles/m2-max-32g-llamacpp-ud-q4-k-xl-c4.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e3917a5f9d13dda3472b5564) |
| M2 Max (30-core GPU) / 32GB `sudo` | `6-bit` | llama.cpp b13304 · `GGUF UD-Q6_K_XL` | **57.2** `v1.1 (avg)` | **748.2** (@4K) | `5.57s` | 27.5 GB | **1.00× vs Stock** | `46.5%` | <a id="result-1c5b622e56f68e5051264d29"></a>[`m2-max-32g-llamacpp-ud-q6-k-xl-sudo`](profiles/m2-max-32g-llamacpp-ud-q6-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-1c5b622e56f68e5051264d29) |
| M6 (12-core GPU) / 32GB | `4-bit` | llama.cpp b13559 · `GGUF UD-Q4_K_XL` | **50.0** `v2 (5-task avg)` | **1,009.4** (@4K) | `4.07s` | 21.2 GB | **1.32× vs Stock** | `69.6%` | <a id="result-2508d187bb03484ab396e75f"></a>⭐ [`m6-32g-llamacpp-ud-q4-k-xl-mtp`](profiles/m6-32g-llamacpp-ud-q4-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-2508d187bb03484ab396e75f) |
| M6 (12-core GPU) / 32GB | `5-bit` | llama.cpp b13559 · `GGUF UD-Q5_K_XL` | **44.3** `v2 (5-task avg)` | **928.1** (@4K) | `4.42s` | 25.1 GB | **1.17× vs Stock** | `74.2%` | <a id="result-16fc22e8dc71bfcb9ab8ac8d"></a>[`m6-32g-llamacpp-ud-q5-k-xl-mtp`](profiles/m6-32g-llamacpp-ud-q5-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-16fc22e8dc71bfcb9ab8ac8d) |
| M6 (12-core GPU) / 24GB | `4-bit` | llama.cpp b13597 · `GGUF UD-IQ4_NL` | **55.8** `v2 (5-task avg)` | **992.3** (@4K) | `4.13s` | 17.1 GB | **1.45× vs Stock** | `69.1%` | <a id="result-9a69bfcdeb22946be6b42a11"></a>⭐ [`m6-24g-llamacpp-ud-iq4-nl-mtp-16k`](profiles/m6-24g-llamacpp-ud-iq4-nl-mtp-16k.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-9a69bfcdeb22946be6b42a11) |
| M1 Pro (16-core GPU) / 16GB | `2-bit` | llama.cpp b13277 · `GGUF UD-IQ2_XXS` | **29.0** `v2 (5-task avg)` | **312.9** (@4K) | `13.11s` | 12.2 GB | **1.13× vs Stock** · `+13% Pure Opt` | `18.1%` | <a id="result-c73f11774748a2341752eaaa"></a>⭐ [`m1-pro-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m1-pro-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-c73f11774748a2341752eaaa) |
| M4 (10-core GPU) / 16GB | `2-bit` | llama.cpp b13067 · `GGUF UD-IQ2_XXS` | **35.2** `v1.1 (avg)` | **331.0** (@4K) | `14.90s` | 12.0 GB | **1.07× vs Stock** · `+4% Pure Opt` | `56.3%` | <a id="result-abd71facb7fcc64a0b483152"></a>⭐ [`m4-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-abd71facb7fcc64a0b483152) |
| M4 (10-core GPU) / 16GB | `3-bit` | llama.cpp b13067 · `GGUF UD-IQ3_S` | **30.2** `v1.1 (avg)` | **332.3** (@4K) | `14.53s` | 13.6 GB | **1.02× vs Stock** | `66.7%` | <a id="result-b41e88b89d0e95f65f8ff947"></a>[`m4-16g-llamacpp-ud-iq3-s-q4kv`](profiles/m4-16g-llamacpp-ud-iq3-s-q4kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-b41e88b89d0e95f65f8ff947) |
| M6 (12-core GPU) / 16GB | `2-bit` | llama.cpp b13170 · `GGUF UD-IQ2_XXS` | **56.9** `v1.1 (avg)` | **1,011.5** (@4K) | — | 12.7 GB | **1.12× vs Stock** · `+8% Pure Opt` | `64.0%` | <a id="result-03d8364fd7cc567a1cc42e09"></a>⭐ [`m6-16g-llamacpp-ud-iq2-xxs-ngram`](profiles/m6-16g-llamacpp-ud-iq2-xxs-ngram.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-03d8364fd7cc567a1cc42e09) |
| M6 (12-core GPU) / 16GB | `2-bit` | llama.cpp b13170 · `GGUF UD-Q2_K_XL` | **53.7** `v1.1 (avg)` | **1,032.2** (@4K) | — | 13.9 GB | **1.06× vs Stock** · `+8% Pure Opt` | `69.0%` | <a id="result-d4ef30be9c1ea8098e1f4625"></a>[`m6-16g-llamacpp-ud-q2-k-xl-mtp`](profiles/m6-16g-llamacpp-ud-q2-k-xl-mtp.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-d4ef30be9c1ea8098e1f4625) |
| M6 (12-core GPU) / 16GB | `3-bit` | llama.cpp b13170 · `GGUF UD-IQ3_S` | **45.8** `v1.1 (avg)` | **960.9** (@4K) | — | 14.2 GB | **1.00× vs Stock** | `79.3%` | <a id="result-e73cb74c0f3252fca41ec22a"></a>[`m6-16g-llamacpp-ud-iq3-s-q4kv`](profiles/m6-16g-llamacpp-ud-iq3-s-q4kv.yaml) · [Result](https://model2metal.dev/models/gemma-4-26b-a4b/?utm_source=github&utm_medium=model_readme#result-e73cb74c0f3252fca41ec22a) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).

| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `bf16` | `BF16/FP16` | `BF16` | **100.0%** (±4.2%) | C 100.0% · T 100.0% · R 100.0% · I 100.0% | `0.0000` | `100.0%` | `0.0%` | 🟢 Near-Lossless |
| `q8-0` | `8-bit` | `GGUF Q8_0` | **98.0%** (±4.4%) | C 95.6% · T 100.0% · R 96.7% · I 99.6% | `0.0053` | `97.5%` | `0.0%` | 🟢 High Fidelity |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | **99.4%** (±4.3%) | C 100.0% · T 100.0% · R 97.8% · I 100.0% | `0.0078` | `97.7%` | `0.0%` | 🟢 Near-Lossless |
| `mlx-6bit` | `6-bit` | `MLX 6-bit` | **98.6%** (±4.3%) | C 100.0% · T 100.0% · R 94.4% · I 100.0% | `0.0203` | `95.9%` | `0.0%` | 🟢 Near-Lossless |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | **91.6%** (±4.8%) | C 75.6% · T 99.2% · R 94.4% · I 97.1% | `0.1998` | `87.0%` | `0.0%` | ❌ FAIL |
| `ud-q6-k-xl` | `6-bit` | `GGUF UD-Q6_K_XL` | **97.8%** (±4.4%) | C 91.1% · T 100.0% · R 100.0% · I 100.0% | `0.0031` | `98.7%` | `0.0%` | 🟢 High Fidelity |
| `ud-q5-k-xl` | `5-bit` | `GGUF UD-Q5_K_XL` | **98.9%** (±4.3%) | C 100.0% · T 100.0% · R 95.6% · I 100.0% | `0.0067` | `97.6%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q4-k-xl` | `4-bit` | `GGUF UD-Q4_K_XL` | **98.6%** (±4.4%) | C 95.6% · T 100.0% · R 98.9% · I 100.0% | `0.0118` | `96.8%` | `0.0%` | 🟢 Near-Lossless |
| `ud-iq4-nl` | `4-bit` | `GGUF UD-IQ4_NL` | **97.6%** (±4.5%) | C 93.3% · T 100.0% · R 97.8% · I 99.4% | `0.0412` | `94.5%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq3-s` | `3-bit` | `GGUF UD-IQ3_S` | **98.6%** (±4.3%) | C 97.8% · T 100.0% · R 97.8% · I 99.0% | `0.0921` | `90.5%` | `0.0%` | 🟡 Moderate Loss |
| `ud-q2-k-xl` | `2-bit` | `GGUF UD-Q2_K_XL` | **97.6%** (±4.4%) | C 95.6% · T 100.0% · R 95.6% · I 99.4% | `0.1301` | `89.2%` | `0.0%` | 🟡 Moderate Loss |
| `ud-iq2-xxs` | `2-bit` | `GGUF UD-IQ2_XXS` | **94.6%** (±4.6%) | C 84.4% · T 100.0% · R 95.6% · I 98.6% | `0.1765` | `87.1%` | `0.0%` | 🟡 Moderate Loss |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `tq4_kv` | `kv_quant` | `0.0198` | `100.0%` | `100.0%` | `IFEval@16K +5.0 pp` | `PASS` | tq4_kv on M5 Ultra 256GB (mlx-4bit, oMLX 0.8.9): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 95.0% (5.0 pp), logit_kld_delta=0.019766. |
| `tq8_kv` | `kv_quant` | `0.0140` | `100.0%` | `100.0%` | `IFEval@16K +0.0 pp` | `PASS` | tq8_kv on M5 Ultra 256GB (mlx-4bit, oMLX 0.8.9): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 90.0% (0.0 pp), logit_kld_delta=0.014045. |
| `q8_0_kv` | `kv_quant` | `0.0018` | `100.0%` | `100.0%` | — | `PASS` | llama.cpp Q8_0 KV vs F16 KV on ud-q4-k-xl: KLD delta 0.001846, 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 90.0%. |
| `q4_0_kv` | `kv_quant` | `0.0288` | `100.0%` | `100.0%` | — | `PASS` | llama.cpp Q4_0 KV vs F16 KV on ud-q4-k-xl: KLD delta 0.028776, 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 90.0%. |
| `bf16_to_fp16` | `weight_surgery` | `0.0060` | `100.0%` | `100.0%` | `0 clamped` | `PASS` | Apple7/8 BF16->FP16 cast (1370 tensors, 0 clamped): KLD delta 0.006005, 16K/32K 3-Needle 100.0%/100.0%. |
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

### M2M-QSuite v2.1 Quantization Fidelity & Architectural Root-Cause Analysis (Batch 2B)

- **Lossless BF16 Baseline & High-Precision Winners (11/12 PASS)**: Evaluated against true lossless `google/gemma-4-26B-A4B-it` BF16 (`100%` baseline: LCB `75.0%`, BFCL `90.0%`, Reason `90.0%`, IFEval `89.83%`, trunc `0.48%`, `N=841`) with chat-prefixed `n_seq=1` 16K 4-domain KLD (required by Gemma-4's instruct-only sliding-window attention):
  - **`MLX 8-bit`** (Grade 1: `99.44%` rec, `KLD 0.0078`, Top-1 `97.72%`), **`MLX 6-bit`** (Grade 1: `98.61%` rec, `KLD 0.0203`), **`GGUF UD-Q5_K_XL`** (Grade 1: `98.89%`, `KLD 0.0067`), and **`GGUF UD-Q4_K_XL`** (Grade 1: `98.61%`, `KLD 0.0118`, Top-1 `96.75%`) all achieve near-lossless fidelity; cross-format `Q8_0` aligns with `BF16` at `KLD 0.005335` (`Top-1 97.49%`).
  - Even compact 2-bit **`UD-IQ2_XXS`** (`KLD 0.1765`, trunc `1.90%`, `94.64%` rec, Grade 3) passes Gate 2 cleanly, keeping all 16GB Macs (`M1 Pro`, `M4`, `M6`) active.
- **Root Cause of Uniform `MLX 4-bit` Gate 2 Collapse (`15` Profiles Superseded)**: Real on-disk `mlx-community/gemma-4-26b-a4b-it-4bit` **failed Gate 2** with **`2.85%` truncation** (`24/841 > 2.0%` ceiling), **LiveCodeBench collapsing `-18.33 pp`** (`75.0% -> 56.67%`, `75.56%` recovery), and **`KLD = 0.199847`** — **`17×` worse than GGUF `UD-Q4_K_XL` (`0.011753`) and worse than 2-bit `UD-IQ2_XXS` (`0.176478`)**. Architectural root cause: standard `mlx-vlm` uniform 4-bit (`gs=64`) quantizes Gemma-4's tied 262K-vocab `embed_tokens`/`lm_head`, 30 shared dense MLPs, and 30 attention projections down to 4-bit, whereas Unsloth Dynamic GGUF (`UD-Q4_K_XL`, `UD-IQ4_NL`, `UD-IQ3_S`, `UD-Q2_K_XL`, `UD-IQ2_XXS`) preserves those sensitive shared/embedding tensors at higher precision. All 15 active `mlx-4bit` profiles have been superseded; 6 machines with passing alternatives were re-promoted (`m4-max-128g-omlx-8bit-dflash-q8-bf16-64k` promoted to global `recommended: true`), while `m4-24g`, `m4-pro-24g`, and `m5-ultra-256g` await follow-up bare-metal admission of passing GGUF `UD-IQ4_NL`/`UD-Q4_K_XL` or `MLX 8-bit`/`BF16` profiles.
- **Layer 2 Runtime Modifiers (5/5 PASS)**: Hadamard-rotated TurboQuant KV passes cleanly (`tq4_kv` `KLD Δ 0.0198`, 16K IFEval `95.0%`; `tq8_kv` `KLD Δ 0.0140`, 16K IFEval `90.0%`), alongside `llama.cpp` `q8_0_kv` (`KLD Δ 0.0018`), `q4_0_kv` (`KLD Δ 0.0288`), and `bf16_to_fp16` (`1,370` tensors, `0` clamped, `KLD Δ 0.0060`) — all scoring `100%/100%` on 16K/32K 3-Needle retrieval.

### Apple M5 Ultra 96GB Verification (E-016 · Strict Gate 2 Grade 1 + Lossless BF16 256K Zero-Sudo)

- **Grade 1 6-Bit 256K Champion (`m5-ultra-96g-omlx-mlx6-dflash-q4-256k`)**: Upholding M2M-QSuite v2.1 (excluding failed `MLX 4-bit`), `oMLX 0.8.8` `MLX 6-bit` (Grade 1, `KLD 0.0203`) + DFlash Q4 + lossless BF16 KV achieves **`242.77` avg (`1.80x` Stock) / `308.89` peak / `8,311.0` PP@4K / `34.79` TG@256K / `338.84` C=4** (`45.52 GB` Wired, `0` swap).
- **8-Bit, 100% Lossless BF16 & C=4 Concurrency Companions**: `MLX 8-bit` hits **`219.16` avg / `310.35` C=4** (`51.15 GB`); **100% Lossless BF16** fits native 256K zero-sudo at **`142.87` avg / `38.14` TG@256K** (`74.56 GB`, beating 4-bit Stock `llama.cpp`!); `llama.cpp -kvu` `UD-Q4_K_XL` takes the **C=4 concurrency crown (`348.28` tok/s)** in only `36.60 GB` Wired (`390.1 ms` warm TTFT).
