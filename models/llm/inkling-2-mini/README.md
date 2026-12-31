# Inkling-2-Mini — Apple Silicon Battle-Report Datasheet

> **Slug**: `inkling-2-mini` · **Modality**: LLM / VLM · **Architecture**: `Loop Transformer + MTP` · **Upstream**: `mlx-community/Inkling-2-Mini-oQ4e-mtp` · **License**: `Open Weights` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `22` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 26.4+)` · Apple `M1/M3+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**86.7 tok/s**](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) → M5 Ultra / 256GB [**171.8 tok/s**](profiles/m5-ultra-256g-oq4e-mtp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy inkling-2-mini --dry-run
m2m deploy inkling-2-mini
m2m run inkling-2-mini
m2m verify inkling-2-mini
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `92.3 tok/s` · `M4` `56.1 tok/s`, zero `sudo`, `4.71×` vs Ollama)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Inkling-2-Mini-GGUF:UD-Q3_K_XL \
    --disable-ane --max-memory 18G --host 127.0.0.1 --port 8000
  m2m verify inkling-2-mini
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/inkling-2-mini/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/inkling-2-mini/attribution-waterfall-light.svg" />
    <img alt="Inkling-2-Mini Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/inkling-2-mini/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/inkling-2-mini/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/inkling-2-mini/pareto-and-context-light.svg" />
    <img alt="Inkling-2-Mini Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/inkling-2-mini/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`32` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `oQ4e-MTP` | **171.8** `v1 (peak)` | **6,189.4** (@4K) | — | 30.8 GB | **3.69× vs Stock** · `+67% Pure Opt` | `23.6%` | <a id="result-21473bd7922e0609ab17dd50"></a>⭐ [`m5-ultra-256g-oq4e-mtp`](profiles/m5-ultra-256g-oq4e-mtp.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-21473bd7922e0609ab17dd50) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | oMLX 0.8.8 · `oQ4e-MTP` | **119.6** `v2 (5-task avg)` | **1,083.7** (@4K) | `3.80s` | 30.0 GB | **6.27× vs Stock** · `+58% Pure Opt` | `44.0%` | <a id="result-cb6884cd4b39a8bf301545ee"></a>⭐ [`m4-max-128g-omlx-oq4e-dflash2-bf16-64k`](profiles/m4-max-128g-omlx-oq4e-dflash2-bf16-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-cb6884cd4b39a8bf301545ee) |
| M4 Max (40-core GPU) / 128GB | `3-bit` | Splash 1.9.1 · `GGUF UD-Q3_K_XL` | **138.4** `v2 (5-task avg)` | **1,326.7** (@4K) | `3.11s` | 29.3 GB | **7.25× vs Stock** · `+83% Pure Opt` | `37.1%` | <a id="result-b8fb55564c4a432e21ded68e"></a>[`m4-max-128g-splash-ud-q3-k-xl-ane-64k`](profiles/m4-max-128g-splash-ud-q3-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-b8fb55564c4a432e21ded68e) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **233.4** `v2 (5-task avg)` | **8,578.6** (@4K) | `0.48s` | 69.2 GB | **1.28× vs Stock** | `40.1%` | <a id="result-7a69975af61cfca7481d5725"></a>⭐ [`m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k`](profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-7a69975af61cfca7481d5725) |
| M5 Ultra / 96GB | `8-bit` | Splash 1.9.1 · `MLX 8-bit` | **188.5** `v2 (5-task avg)` | **8,029.4** (@4K) | `0.51s` | 78.8 GB | **1.03× vs Stock** | `56.4%` | <a id="result-d11140ccc261dfa2429f3a9b"></a>[`m5-ultra-96g-splash-mlx-8bit-bf16-512k`](profiles/m5-ultra-96g-splash-mlx-8bit-bf16-512k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-d11140ccc261dfa2429f3a9b) |
| M5 Ultra / 96GB | `4-bit` | oMLX 0.8.8 · `oQ4e-MTP` | **182.3** `v2 (5-task avg)` | **5,541.1** (@4K) | `0.74s` | 65.6 GB | **0.78× vs Stock** | `32.4%` | <a id="result-71ca703f39cb004824fb99ad"></a>[`m5-ultra-96g-omlx-oq4e-dflash2-1m`](profiles/m5-ultra-96g-omlx-oq4e-dflash2-1m.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-71ca703f39cb004824fb99ad) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4e-mtp` | **45.6** `v1.1 (avg)` | **447.9** (@4K) | `9.35s` | 26.9 GB | **4.26× vs Stock** · `+13% Pure Opt` | `26.5%` | <a id="result-c99f80d3754ecc9be94b43e2"></a>⭐ [`m1-max-64g-oq4e-fp16-dflash2`](profiles/m1-max-64g-oq4e-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-c99f80d3754ecc9be94b43e2) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `MLX 8-bit` | **46.5** `v1.1 (avg)` | **391.9** (@4K) | `11.26s` | 30.0 GB | **4.35× vs Stock** · `+15% Pure Opt` | `43.1%` | <a id="result-88f7f7ce483806632e5913f3"></a>[`m1-max-64g-8bit-dflash2`](profiles/m1-max-64g-8bit-dflash2.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-88f7f7ce483806632e5913f3) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4e-mtp` | **42.0** `v1.1 (avg)` | **436.3** (@4K) | `9.61s` | 25.9 GB | **3.93× vs Stock** · `+4% Pure Opt` | `31.0%` | <a id="result-5fbd88f890154dcacf8da6a1"></a>[`m1-max-64g-oq4e-fp16-singlestep-c4`](profiles/m1-max-64g-oq4e-fp16-singlestep-c4.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-5fbd88f890154dcacf8da6a1) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_XL` | **88.8** `v1.1 (avg)` | **995.4** (@4K) | `4.57s` | 25.2 GB | **2.60× vs Stock** · `+20% Pure Opt` | `49.0%` | <a id="result-f208500b4b42ae7fa5b25a67"></a>⭐ [`m4-max-36g-splash-ud-q4-k-xl-ctx64k`](profiles/m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-f208500b4b42ae7fa5b25a67) |
| M4 Max (32-core GPU) / 36GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **100.8** `v1.1 (avg)` | **995.6** (@4K) | `4.53s` | 20.6 GB | **2.96× vs Stock** · `+36% Pure Opt` | `37.6%` | <a id="result-85c5a12d55d372f0850c66ce"></a>[`m4-max-36g-splash-ud-q3-k-xl`](profiles/m4-max-36g-splash-ud-q3-k-xl.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-85c5a12d55d372f0850c66ce) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Splash v1.8.0 · `GGUF UD-Q8_K_XL` | **78.2** `v1.1 (avg)` | **991.0** (@4K) | `4.56s` | 26.0 GB | **2.29× vs Stock** · `+6% Pure Opt` | `69.2%` | <a id="result-89180a6df46499529673888c"></a>[`m4-max-36g-splash-ud-q8-k-xl`](profiles/m4-max-36g-splash-ud-q8-k-xl.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-89180a6df46499529673888c) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4e-mtp` | **74.3** `v1.1 (avg)` | **562.5** (@4K) | `7.30s` | 26.8 GB | **5.94× vs Stock** · `+39% Pure Opt` | `83.1%` | <a id="result-2669622dd6901c65fd66c9e0"></a>⭐ [`m2-max-32g-oq4e-fp16-dflash2-q8`](profiles/m2-max-32g-oq4e-fp16-dflash2-q8.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-2669622dd6901c65fd66c9e0) |
| M2 Max (30-core GPU) / 32GB | `3-bit` | oMLX 0.8.6rc2 · `oQ3e-mtp` | **56.1** `v1.1 (avg)` | **598.8** (@4K) | `6.85s` | 24.3 GB | **4.28× vs Stock** · `+5% Pure Opt` | `53.0%` | <a id="result-b797fdafc08807fbf1ed4a2b"></a>[`m2-max-32g-oq3e-fp16-dflash2`](profiles/m2-max-32g-oq3e-fp16-dflash2.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-b797fdafc08807fbf1ed4a2b) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4e-mtp` | **55.5** `v1.1 (avg)` | **545.7** (@4K) | `7.52s` | 26.5 GB | **4.24× vs Stock** · `+4% Pure Opt` | `86.3%` | <a id="result-b31e561a79c352068352b72c"></a>[`m2-max-32g-oq4e-fp16-singlestep-c4`](profiles/m2-max-32g-oq4e-fp16-singlestep-c4.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-b31e561a79c352068352b72c) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `GGUF UD-Q4_K_XL` | **63.9** `v2 (5-task avg)` | **1,388.7** (@4K) | `2.96s` | 27.3 GB | **4.79× vs Stock** · `+32% Pure Opt` | `65.9%` | <a id="result-d6af6d4fce7d6b6925b271f4"></a>⭐ [`m6-32g-splash-ud-q4-k-xl-ane-64k`](profiles/m6-32g-splash-ud-q4-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-d6af6d4fce7d6b6925b271f4) |
| M6 (12-core GPU) / 32GB | `3-bit` | Splash 1.9.0 · `GGUF UD-Q3_K_XL` | **73.3** `v2 (5-task avg)` | **1,278.1** (@4K) | `3.22s` | 23.4 GB | **5.50× vs Stock** · `+15% Pure Opt` | `61.5%` | <a id="result-94f18d34b3692280033b2cac"></a>[`m6-32g-splash-ud-q3-k-xl-ane-64k`](profiles/m6-32g-splash-ud-q3-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-94f18d34b3692280033b2cac) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **56.1** `v1 (peak)` | **292.5** (@4K) | — | 18.8 GB | **3.62× vs Stock** · `+13% Pure Opt` | `68.5%` | <a id="result-6541febb95c1f8227212b429"></a>⭐ [`m4-24g-splash-ud-q3-k-xl`](profiles/m4-24g-splash-ud-q3-k-xl.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-6541febb95c1f8227212b429) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **49.6** `v1 (peak)` | **292.0** (@4K) | — | 16.6 GB | **3.20× vs Stock** | `57.2%` | <a id="result-54c4c3f2d3d94f3bc6d68497"></a>[`m4-24g-splash-ud-iq3-xxs`](profiles/m4-24g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-54c4c3f2d3d94f3bc6d68497) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-Q3_K_XL` | **92.3** `v1 (peak)` | **498.3** (@4K) | — | 18.9 GB | **4.71× vs Stock** · `+56% Pure Opt` | `49.5%` | <a id="result-643653499a91f03fe5176b56"></a>⭐ [`m4-pro-24g-splash-ud-q3-k-xl`](profiles/m4-pro-24g-splash-ud-q3-k-xl.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-643653499a91f03fe5176b56) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **89.2** `v1 (peak)` | **502.5** (@4K) | — | 16.5 GB | **4.55× vs Stock** | `45.2%` | <a id="result-b32579f7d29357ea570f8c49"></a>[`m4-pro-24g-splash-ud-iq3-xxs`](profiles/m4-pro-24g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-b32579f7d29357ea570f8c49) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-IQ3_XXS` | **16.5** `v1 (peak)` | **91.6** (@4K) | — | 14.2 GB | **1.00× vs Stock** | `47.6%` | <a id="result-3681044c2120072c98947803"></a>[`m4-pro-24g-llamacpp-ud-iq3-xxs`](profiles/m4-pro-24g-llamacpp-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-3681044c2120072c98947803) |
| M6 (12-core GPU) / 24GB | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **60.1** `v2 (5-task avg)` | **1,145.8** (@4K) | `3.60s` | 19.0 GB | **4.25× vs Stock** · `+14% Pure Opt` | `63.6%` | <a id="result-3bdc9cacacec8cfa19d38557"></a>⭐ [`m6-24g-splash-ud-iq4-xs-ane-64k`](profiles/m6-24g-splash-ud-iq4-xs-ane-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-3bdc9cacacec8cfa19d38557) |
| M6 (12-core GPU) / 24GB | `3-bit` | Splash 1.9.1 · `GGUF UD-Q3_K_XL` | **71.5** `v2 (5-task avg)` | **1,210.5** (@4K) | `3.40s` | 19.0 GB | **4.87× vs Stock** · `+13% Pure Opt` | `61.6%` | <a id="result-f5d0e8d660b12e520977220e"></a>[`m6-24g-splash-ud-q3-k-xl-ane-64k`](profiles/m6-24g-splash-ud-q3-k-xl-ane-64k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-f5d0e8d660b12e520977220e) |
| M1 Pro (16-core GPU) / 16GB | `2-bit` | llama.cpp b13277 · `GGUF UD-Q2_K_XL` | **8.2** `v2 (5-task avg)` | **61.1** (@4K) | `67.55s` | 11.6 GB | **1.13× vs Stock** · `+13% Pure Opt` | `17.9%` | <a id="result-ba995fc9f482f94d6fe94fea"></a>🟠 [`m1-pro-16g-llamacpp-ud-q2-k-xl`](profiles/m1-pro-16g-llamacpp-ud-q2-k-xl.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-ba995fc9f482f94d6fe94fea) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **47.5** `v1.1 (avg)` | **306.6** (@4K) | `16.83s` | 12.2 GB | **2.81× vs Stock** · `+22% Pure Opt` | `42.9%` | <a id="result-8876c48487361717894a41cd"></a>⭐ [`m4-16g-splash-ud-iq2-xxs-ctx32k`](profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-8876c48487361717894a41cd) |
| M4 (10-core GPU) / 16GB | `<2-bit` | Splash v1.8.0 · `GGUF UD-IQ1_M` | **51.4** `v1.1 (avg)` | **299.9** (@4K) | `17.21s` | 11.9 GB | **3.04× vs Stock** · `+212% Pure Opt` | `40.5%` | <a id="result-86d5c654c74a6ed7d3e9d3b4"></a>[`m4-16g-splash-ud-iq1-m`](profiles/m4-16g-splash-ud-iq1-m.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-86d5c654c74a6ed7d3e9d3b4) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **39.1** `v1.1 (avg)` | **311.6** (@4K) | `16.63s` | 12.1 GB | **2.31× vs Stock** · `+16% Pure Opt` | `40.1%` | <a id="result-0614843475a957e167bbdbaf"></a>[`m4-16g-splash-ud-q2-k-xl-ctx16k`](profiles/m4-16g-splash-ud-q2-k-xl-ctx16k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-0614843475a957e167bbdbaf) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **86.7** `v1.1 (avg)` | **1,157.6** (@4K) | — | 12.7 GB | **3.10× vs Stock** · `+74% Pure Opt` | `47.1%` | <a id="result-8ed535f331efe895192a4af0"></a>⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-noane`](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-noane.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-8ed535f331efe895192a4af0) |
| M6 (12-core GPU) / 16GB | `<2-bit` | Splash v1.8.0 · `GGUF UD-IQ1_M` | **88.4** `v1.1 (avg)` | **1,173.7** (@4K) | — | 12.1 GB | **3.16× vs Stock** · `+77% Pure Opt` | `39.7%` | <a id="result-b2aa48c058e6e7e5538228dd"></a>[`m6-16g-splash-ud-iq1-m`](profiles/m6-16g-splash-ud-iq1-m.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-b2aa48c058e6e7e5538228dd) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **84.0** `v1.1 (avg)` | **1,134.8** (@4K) | — | 13.3 GB | **3.00× vs Stock** · `+76% Pure Opt` | `52.8%` | <a id="result-2db3283928445efcc1bb0ed9"></a>[`m6-16g-splash-ud-q2-k-xl-sudo`](profiles/m6-16g-splash-ud-q2-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-2db3283928445efcc1bb0ed9) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **55.7** `v1.1 (avg)` | **956.5** (@4K) | — | 12.7 GB | **1.99× vs Stock** · `+12% Pure Opt` | `44.8%` | <a id="result-bae6891827a45a1bc17ec125"></a>[`m6-16g-splash-ud-q2-k-xl-ctx32k`](profiles/m6-16g-splash-ud-q2-k-xl-ctx32k.yaml) · [Result](https://model2metal.dev/models/inkling-2-mini/?utm_source=github&utm_medium=model_readme#result-bae6891827a45a1bc17ec125) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).

| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | **100.0%** (±5.3%) | C 100.0% · T 100.0% · R 100.0% · I 100.0% | `0.0000` | `100.0%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q8-k-xl` | `8-bit` | `GGUF UD-Q8_K_XL` | **97.7%** (±5.3%) | C 97.3% · T 96.1% · R 100.0% · I 97.5% | `0.0037` | `97.9%` | `0.0%` | 🟢 High Fidelity |
| `oq4e-mtp` | `4-bit` | `oQ4e-MTP` | **98.8%** (±5.2%) | C 100.0% · T 98.4% · R 100.0% · I 96.5% | `0.0047` | `97.7%` | `0.0%` | 🟢 Near-Lossless |
| `oq3e-mtp` | `3-bit` | `oQ3e-mtp` | **98.2%** (±5.3%) | C 100.0% · T 95.3% · R 100.0% · I 97.3% | `0.0335` | `93.4%` | `0.0%` | 🟢 High Fidelity |
| `ud-q4-k-xl` | `4-bit` | `GGUF UD-Q4_K_XL` | **97.6%** (±5.4%) | C 97.3% · T 94.5% · R 98.9% · I 99.6% | `0.0032` | `98.2%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq4-xs` | `4-bit` | `GGUF UD-IQ4_XS` | **99.0%** (±5.2%) | C 100.0% · T 96.1% · R 100.0% · I 100.0% | `0.0037` | `98.1%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q3-k-xl` | `3-bit` | `GGUF UD-Q3_K_XL` | **97.1%** (±5.4%) | C 91.9% · T 96.9% · R 100.0% · I 99.6% | `0.0100` | `96.6%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq3-xxs` | `3-bit` | `GGUF UD-IQ3_XXS` | **94.0%** (±5.4%) | C 81.1% · T 96.1% · R 100.0% · I 98.8% | `0.0188` | `95.1%` | `0.0%` | 🟢 High Fidelity |
| `ud-q2-k-xl` | `2-bit` | `GGUF UD-Q2_K_XL` | **98.3%** (±5.3%) | C 100.0% · T 96.1% · R 100.0% · I 97.2% | `0.0481` | `92.4%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq2-xxs` | `2-bit` | `GGUF UD-IQ2_XXS` | **94.7%** (±5.5%) | C 91.9% · T 90.6% · R 97.8% · I 98.4% | `0.0637` | `91.3%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq1-m` | `<2-bit` | `GGUF UD-IQ1_M` | **94.1%** (±5.4%) | C 83.8% · T 94.5% · R 100.0% · I 98.2% | `0.0698` | `91.4%` | `0.0%` | 🟢 High Fidelity |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `splash_weights_auto` | `splash_weights_auto` | `0.0000` | — | — | `-0.7 pp` | `PASS` | Splash --weights auto vs original on ud-q4-k-xl: BFCL+IFEval delta -0.69 pp (BFCL 86.4% vs 89.3%, IFEval 91.5% vs 90.0%), logit_kld_delta=0.0, trunc=1.76%. |
| `int8_kv` | `kv_quant` | `0.0022` | `100.0%` | `100.0%` | `IFEval@16K +5.0 pp` | `PASS` | int8_kv on M5 Ultra 256GB (ud-q4-k-xl, Splash 1.9.1): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 85.0% (5.0 pp), logit_kld_delta=0.002197. |
| `q4_0_kv` | `kv_quant` | `0.0100` | `100.0%` | `100.0%` | — | `PASS` | llama.cpp Q4_0 KV vs F16 KV on ud-q4-k-xl: KLD delta 0.009995, 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 80.0%. |
| `bf16_to_fp16` | `weight_surgery` | `0.0032` | `100.0%` | `100.0%` | `0 clamped` | `PASS` | Apple7/8 BF16->FP16 cast (834 tensors, 0 clamped): KLD delta 0.003154, 16K/32K 3-Needle 100.0%/100.0%. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

`MTP5` + lossless BF16 KV pushes PP@4K to **`3,714 tok/s`** (+121%) and decode to **`102.8 tok/s`** (+85%).

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **MTP7 + `0.8.6rc1` + `kv_roll` Fix**: Expanding built-in DSpark speculative depth from `MTP5` (`158.4 tok/s`, `MTP_fixed5 160.9`) to **`MTP7`** with lossless `BF16 KV` lifts `C=1` coding to **`171.8 tok/s`** (**+67.1%** vs `0.8.3` `102.8`, **3.69x** vs stock `46.5`), `PP@64K` to **`5,370.3`** (+92.6%), `C=4` real coding to `216.8` (synth `168.8`), and cuts Wired RAM `46.5 -> 30.8 GB` (`3/3` quality passed).
- **Negative Ablation**: Forcing `dflash_enabled=true, mtp_enabled=false` regressed to `105.6 tok/s`—keep `mtp_enabled=true`.

### E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **Multi-Engine Race Winner (`Splash v1.7.8` + `splash_macos26_3_build.patch`)**: Under zero-sudo `17.76 GiB` Metal cap (`oMLX` / `mlx-lm` `oQ4e-mtp` rejected by stock working-set guard; `Ollama` `19.6 tok/s`, `llama.cpp` `13.4–16.5 tok/s`), `Splash v1.7.8` Metal 4 MPP + `DFlash2` + `INT8 KV` + `ANE On` hits **`91.9 tok/s` `TG@1K`** (`75.2 C=1`, `80.0 TG@16K`, **`114.6 C=4`**, `PP@16K 472.4`, **`4.70x`** vs Ollama, `49.3%` DRAM Roofline) in **`18.98 GB` Wired / `swapouts=0`** (`UD-Q3_K_XL`), with compact companion `UD-IQ3_XXS` reaching **`119.1 tok/s` `C=4`** in **`16.78 GB` Wired** (`3/3` passed).
- **Controlled Negative Ablation (`--kv-format bf16`)**: Switching KV from default `INT8` to `BF16` evicted resident Loop-MoE weights on 24 GB and regressed `C=1` `-21.2%` (`75.2 -> 59.3`), `TG@16K` `-27.9%` (`80.0 -> 57.7`), and `C=4` `-23.4%` (`114.6 -> 87.7`). Keep `INT8 KV` on 24 GB Macs.

### E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Splash v1.8.0 Upgrade (`+12.8%` vs `1.7.8`, `m4-24g-splash-ud-q3-k-xl.yaml`)**: On 10-core base M4 (`120 GB/s`, macOS 27.2.1 zero-sudo), native `Splash v1.8.0` (`UD-Q3_K_XL` + DFlash2 + INT8 KV) reaches **`56.07 tok/s` `TG@4K`** (**`3.63x`** vs Ollama `15.46`, **`+12.8%`** vs same-machine `Splash v1.7.8` `49.70`, `82.1 GB/s` = **`68.4%` DRAM Roofline**), `C=1 43.76`, `TG@16K 47.20`, `C=4 71.90`, `PP@4K 292.5` (`18.81 GB` Wired / `swapouts=0`, `3/3` pass). Adding `--disable-ane` lifts `C=1` to `48.59` and `C=4` to `74.23`.
- **Compact Companion (`m4-24g-splash-ud-iq3-xxs.yaml`)**: Saves `2.21 GB` Wired (`16.60 GB`) while sustaining `TG@16K 49.65` and `C=4 73.30` (`swapouts=0`).
- **Negative Ablations**: `--kv-format bf16` evicts active Loop weights (`TG@4K -38%` to `34.85`, `C=4 -23%` to `55.33`); `oMLX`/`mlx-lm`/`vllm-mlx` `oQ4e-mtp` hit the `18.3 GB` zero-sudo Metal cap (HTTP 507).

### E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **Splash v1.8.0 Upgrade on M4 Pro 24 GB (`273 GB/s`, `macOS 26.3.1` via 2-line build patch)**:
  - **`UD-Q3_K_XL` (`m4-pro-24g-splash-ud-q3-k-xl.yaml`, `--disable-ane`)**: Surpasses `1.7.8` across every headline metric with zero regression — **`TG@4K 92.34`**, `C=1 76.00`, **`C=4 118.26` (`+3.2%`)**, `PP@4K 498.27`, `PP@16K 475.29`, `TG@16K 80.70` (`135.2 GB/s`, `49.5%` DRAM Roofline, `18.86 GB` Wired / `swapouts=0`, `3/3` pass). Enabling ANE raises `PP@4K` to **`512.66` (`+7.3%`)** and `TG@16K` to **`85.94` (`+7.4%`)** at `18.74 GB` Wired.
  - **`UD-IQ3_XXS` (`m4-pro-24g-splash-ud-iq3-xxs.yaml`)**: Jumps `TG@1K` **`+12.5%`** (`79.3 -> 89.24 tok/s`) and sets a new 24 GB concurrency peak of **`124.20 tok/s` `C=4` (`+4.3%`)** (`123.5 GB/s`, `45.2%` Roofline) in only **`16.53 GB` Wired** (`swapouts=0`, `3/3` pass).

#### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked from `24 GB -> 16 GB` with **zero swap** (`swapouts_delta = 0`, `3/3` quality pass) under `macOS 27.2.1` default zero-sudo limits (`Splash v1.8.0` max `--max-memory 11000M`):

| Profile / Baseline | Engine & Flags | TG@4K | TG@16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-Q2_K_XL` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails) | `16.9` *(C=1)* | — | — | `11.76 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-ctx32k.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) ★ | Splash 1.8.0 + `--weights auto --max-context 32768 --max-memory 11000M` | **`62.1`** (`3.67×`) | `52.7` | `59.6` *(ctx16K `74.4`)* | `12.18 GB` | `67.4 GB/s` (`56.2%`) |
| [`m4-16g-splash-ud-q2-k-xl-ctx16k.yaml`](profiles/m4-16g-splash-ud-q2-k-xl-ctx16k.yaml) | Splash 1.8.0 + `--weights auto --max-context 16384 --disable-ane` | `50.5` (`2.99×`) | — | `64.9` (`+46.5%`) | `12.05 GB` | `62.1 GB/s` (`51.7%`) |
| [`m4-16g-splash-ud-iq1-m.yaml`](profiles/m4-16g-splash-ud-iq1-m.yaml) | Splash 1.8.0 `UD-IQ1_M` extreme speed | **`63.0`** (`3.77×`) | **`63.7`** | `70.9` | `11.90 GB` | `60.3 GB/s` (`50.2%`) |

- **Key Mechanism & Negative Ablation**: Combining `--weights auto` (Q8_0 non-expert projections) with `--max-memory 11000M` flips Splash out of partial SSD streaming into resident Metal execution (`+29.0%` TG@4K / `+46.5%` C=4 on `UD-Q2_K_XL`), letting 16GB M4 `UD-IQ2_XXS` (`62.1`) even outrun 24GB M4 `UD-Q3_K_XL` (`56.1`). Never set `--kv-format bf16` on 16GB: it crashes `C=4` by `-65.2%` (`53.99 -> 18.81 tok/s`).

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 18.85 TFLOPS BF16, 153.0 GB/s LPDDR5X-9600, macOS 27.2.1)` — dual-mode tested under stock zero-`sudo` (`11.84 GiB` / `11000M`) and optional elevated wired limit (`13.50 GiB` / `12800M`).
- **M6 NAX GPU vs ANE Law**: Unlike M4, M6's 12-core NAX GPU outpaces ANE on Inkling MoE — disabling ANE on `UD-IQ2_XXS ctx32K` lifts `PP@4K` `+5.0%` (`1,102.6 -> 1,157.6`) and `TG@16K` `+5.6%` (`98.8 -> 104.3`), reaching **`115.2 tok/s` TG@4K** (`4.09x` Ollama `28.1`, `1.85x` M4 16GB, beating 24GB M4 Pro `92.3`!; `UD-IQ1_M` hits **`123.8 tok/s`**) with `3/3` quality and zero swap.
- **Residency Cliff Flip (`sudo` Contrast)**: Under zero-`sudo` `11000M`, `UD-Q2_K_XL`'s `7,746 MiB` routed experts stream in `12/13` chunks (`61.8 tok/s` TG@4K, TTFT `1.0s`). Raising `iogpu.wired_limit_mb=13824` (`12800M`) crosses the **100% resident cliff** (`Routed experts load with their layers`), rocketing `TG@4K` **`+74.8%` (`61.8 -> 108.0 tok/s`)**, `TG@1K` **`+94.8%` (`110.7 tok/s`)**, and cutting TTFT `5x` (`0.2s`) at zero swap. `--kv-format nvfp4` is rejected by Inkling (`takes int8 or bf16`).

### Cross-macOS & M1/M2 Compatibility Companion Profile (`macOS 14+` / `M1+`)

- `24GB M4 Pro`: [`m4-pro-24g-llamacpp-ud-iq3-xxs.yaml`](profiles/m4-pro-24g-llamacpp-ud-iq3-xxs.yaml) (`min_macos: "14.0"`, `min_chip: "m1"`, `role_tag: compat`) — bare-metal verified zero-swap `llama.cpp` companion at `16.5 tok/s` TG / `91.6` PP@4K (`14.2 GB` Wired, `Usable`, `3/3` quality) for Macs that cannot run Splash (`macOS 26.4+ · M3+`).

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Full 4-bit & Near-Lossless 8-bit 100% Residency Zero-Sudo**: `Splash v1.8.0 + DFlash2` keeps 100% of routed experts resident even at 8-bit (`15,553 MiB`) inside the stock `28.08 GiB` Metal cap:
  - **4-bit 64K Daily (`m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml`)**: **`91.0 C=1`** (`32K` hits **`98.4 TG@1K`**, `2.66x` Ollama `34.2`), **`84.4 TG@32K`**, **`166.1–169.0 C=4`**, `PP@4K 995.4–1,001.2` in `25.23 GB` Wired zero-swap.
  - **3-bit Speed (`m4-max-36g-splash-ud-q3-k-xl.yaml`)**: **`108.8 C=1`** (`3.18x` Ollama), `88.6 TG@16K`, `161.2–168.1 C=4` in `20.64 GB` Wired.
  - **8-bit Near-Lossless (`m4-max-36g-splash-ud-q8-k-xl.yaml`)**: **`84.7 TG@1K / 80.7 C=1`** (`3.14x` llama.cpp Q8 `27.0`; `307.5 GB/s = 75.0%` Roofline) and **`159.1 C=4`** in `25.99 GB` Wired zero-swap.
- **Negative Ablations**: `oMLX` `oQ4e-mtp` peaks at `81.2 C=1 / 97.1 C=4` (`mtp_fixed_depth=7` regresses to `53.3`; `loopcd_enabled=True` drops to `68.8`); `llama.cpp + DSpark` caps at `24.5–27.0`.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Daily Best (`m1-max-64g-oq4e-fp16-dflash2.yaml`)**: `Splash v1.8.1` refuses Apple7 (`EXIT_CODE=70`). On `oMLX 0.8.6rc2`, casting `oQ4e-mtp` scales/norms to native Apple7 FP16 (`scripts/convert_mlx_bf16_to_fp16.py`) + `incoai/Inkling-2-Mini-DFlash2` hits **`51.6 tok/s` C=1 (`4.82x` Ollama `10.7`)**, **`44.4 tok/s` TG@4K (`5.29x` Ollama `8.4`)**, and **`447.9 tok/s` PP@4K (`+11.0%` vs BF16)** in `26.90 GB` Wired (`sw=0`, `Q=3/3`).
- **64GB 8-Bit & Concurrency Companions**: Byte-aligned `MLX 8-bit + incoai DFlash2` peaks at **`53.3 tok/s` (`4.98x` Ollama)** and holds `29.5 tok/s` at 64K (`30.00 GB`), beating 6-bit (`43.3`). Single-step `oQ4e-FP16` maximizes multi-user throughput at **`C4 = 59.1 tok/s`** (`25.95 GB`, `sw=0`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Roofline Optimal M2 Max Champion (`m2-max-32g-oq4e-fp16-dflash2-q8.yaml`)**: Zero-disk-copy `activation_fp16_enabled` + `incoai` DFlash2 **Q8 (`b=8`)** reaches **`77.3 tok/s` peak (`5.90x` `llama.cpp` `13.1`; `345.9 GB/s = 86.5%` DRAM Roofline!)**, `PP@4K=562.5`, `TG@4K=58.5`, `TG@32K=48.6`, `C4=72.6` in `26.83 GB` Wired zero-swap (`Ollama 0.40.10` unsupported `Q=0/3`; DFlash2 Q4 also verified to 64K at `43.4 tok/s`).
- **Concurrency & Low-RAM Companions**: Drafter-free `oQ4e` FP16 single-step hits **`C4=81.5 tok/s` (`86.3%` DRAM Roofline)** in `26.51 GB`; `oQ3e` FP16 + DFlash2 saves `2.5 GB` (`24.30 GB`) with fastest prefill (`598.8 PP@4K`). Negative ablation: `MLX-Affine ~8-bit` swapped `100K–159K` even under `sudo 28G`.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, 170 GB/s, Zero-Sudo)

- **4.79x / 10.8x PP 64K Champion (`m6-32g-splash-ud-q4-k-xl-ane-64k.yaml`)**: `Splash 1.9.0` + `incoai/Inkling-2-Mini-DFlash2` + `INT8 KV` + ANE-ON reaches **`63.91 avg / 76.20 peak / 1,388.66 PP@4K (10.8x Stock 128.4!) / 82.35 TG@64K / 126.21 C=4`** (`27.29 GB` Wired, `0` swap, `+31.6%` vs `oMLX 0.8.7` `48.56`).
- **3-Bit 64K Speed-Max (`m6-32g-splash-ud-q3-k-xl-ane-64k.yaml`)**: **`73.33 avg (5.50x Stock) / 90.11 peak / 74.98 TG@64K / 150.64 C=4`** while saving `-3.9 GB` Wired (`23.35 GB`, `0` swap).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **4-Bit 0%-Loop Daily Champion (`m4-max-128g-omlx-oq4e-dflash2-bf16-64k`)**: `oMLX 0.8.8` `oQ4e-MTP + incoai DFlash2 Q8` + lossless BF16 KV hits **`119.64` avg (`6.27x` Stock!) / `132.83` peak / `1,083.7` PP@4K / `87.26` TG@64K / `161.57` C=4** (`30.02 GB`, `0` swap, `0.0%` loop; `Splash` GGUF `UD-Q4_K_XL` looped on 1/10 task and was excluded).
- **3-Bit Speed-Max Companion (`m4-max-128g-splash-ud-q3-k-xl-ane-64k`)**: `Splash 1.9.1` `UD-Q3_K_XL + ANE` reaches **`138.41` avg (`7.25x` Stock!) / `175.62` TG@64K / `255.12` C=4** (`29.32 GB`, `0` swap, `0.0%` loop).
### Apple M6 24GB Bare-Metal Verification (E-014 · 12C NAX / Full 170 GB/s / Zero-Sudo)

- **24GB 4-Bit 64K Unlock (`m6-24g-splash-ud-iq4-xs-ane-64k`)**: Unlocks 4-bit `UD-IQ4_XS` 64K zero-swap on 24GB (where `oMLX oQ4e-MTP` swaps `21,208` pages), hitting **`60.12 avg (4.25x Stock) / 72.83 peak / 1,145.8 PP@4K (9.94x Stock) / 63.49 TG@64K / 84.35 C=4`** in `19.02 GB` Wired (`0.0%` loop).
- **3-Bit 64K Speed-Max & Quality Gate**: `UD-Q3_K_XL` (`64K`) reaches **`71.55 avg (4.87x Stock) / 90.65 peak / 1,210.5 PP@4K (10.36x Stock) / 76.84 TG@64K / 129.83 C=4`** (`0.0%` loop, beating M4 Pro 24GB `118.3 C=4` & `2.43x` PP@4K). Note: `UD-IQ3_XXS` looped `10–20%` across full 10-task evaluation and was strictly rejected.

### M2M-QSuite v2.1 Quantization Fidelity & Layer 2 Audit (Batch 2B)

- **NVFP4 QAT + Loop Transformer Resilience (11/11 PASS, Zero Failures)**: Measured against `nativ-community/Inkling-2-Mini-8bit` (`100%` baseline: LCB `61.67%`, BFCL `91.43%`, Reason `91.0%`, IFEval `90.76%`, mandatory `think=all` policy, `N=841` + 16K 4-domain KLD), Inkling-2-Mini exhibits extraordinary low-bit quantization robustness. Cross-format `UD-Q8_K_XL` aligns with `MLX 8-bit` at **`KLD 0.003709 < 0.005`** (`Top-1 97.91%`); 4-bit **`oQ4e-MTP`** (`KLD 0.0047`, `98.75%` rec, Grade 1) and **`UD-IQ4_XS`** (`KLD 0.0037`, `99.03%` rec, Grade 1) are virtually lossless; and even sub-2-bit **`UD-IQ1_M`** retains **`94.12%` recovery / `KLD 0.0698` / `0.0%` loop (Grade 2 PASS)**.
- **Execution Engine & Canonical 8-Bit Repo Note**: All 8 GGUF Track A suites ran on `Splash 1.9.1 (--weights original --kv-format bf16 + DFlash2)` while Track B 16K 4-domain KLD ran via `llama-perplexity`. For MLX 8-bit, `m1-max-64g-8bit-dflash2.yaml` now points to the canonical live checkpoint `nativ-community/Inkling-2-Mini-8bit` (note: on `oMLX 0.8.9`, uniform 8-bit `mlx-vlm` layouts require explicit per-layer `quantization` entries in local `config.json`).
- **Layer 2 Runtime Modifiers (4/4 PASS)**: `splash_weights_auto` (`KLD Δ 0.0000`, BFCL+IFEval `-0.69 pp`, trunc `1.76%`), `int8_kv` (`KLD Δ 0.0022`, 16K/32K 3-Needle `100%/100%`, 16K IFEval `85.0%`), `q4_0_kv` (`KLD Δ 0.0100`, `100%/100%`), and `bf16_to_fp16` (`834` tensors, `0` clamped, `KLD Δ 0.0032`, `100%/100%`).

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 512K–1M Zero-Sudo)

- **512K Speed & Concurrency Champion (`m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k`)**: `Splash 1.9.1` `UD-Q4_K_XL` + lossless BF16 KV (`--default-reasoning-effort none`) delivers **`233.36` avg (`1.28x` Stock) / `290.86` peak / `8,578.6` PP@4K / `174.09` TG@512K / `594.50` C=4** (`115.2 ms` warm TTFT, `69.20 GB` Wired, `0` swap).
- **Full-1M Context & 8-Bit Companions**: Open-source `oMLX 0.8.8` `oQ4e-MTP + DFlash2` unlocks native **1M zero-swap** at **`182.29` avg / `62.11` TG@1M / `304.55` C=4** (`65.58 GB`); `Splash 1.9.1` `MLX 8-bit` hits **`188.46` avg / `155.07` TG@512K / `400.63` C=4** (`78.79 GB`, resolving `oMLX 0.8.8` HTTP 409 conflict on uniform 8-bit checkpoints).
