# Qwen4-35B-A3B — Apple Silicon Battle-Report Datasheet

> **Slug**: `qwen4-35b-a3b` · **Modality**: LLM / VLM · **Architecture**: `35B MoE (3B active, Sparse QSA + GQA + PLE)` · **Upstream**: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `39` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 26.4+)` · Apple `M1/M3+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**89.4 tok/s**](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) → M5 Ultra / 256GB [**345.4 tok/s**](profiles/m5-ultra-256g-oq4e-dflash2.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy qwen4-35b-a3b --dry-run
m2m deploy qwen4-35b-a3b
m2m run qwen4-35b-a3b
m2m verify qwen4-35b-a3b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `110.8–119.5 tok/s` · `M4` `68.6 tok/s`, zero `sudo`, 32K ctx)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS \
    --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
    --language-only --max-context 32768 --kv-format nvfp4 --max-memory 18G --host 127.0.0.1 --port 8000
  # Connect Cherry Studio / Chatbox to http://127.0.0.1:8000/v1, then verify live speed:
  m2m verify qwen4-35b-a3b
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen4-35b-a3b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen4-35b-a3b/attribution-waterfall-light.svg" />
    <img alt="Qwen4-35B-A3B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/qwen4-35b-a3b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen4-35b-a3b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen4-35b-a3b/pareto-and-context-light.svg" />
    <img alt="Qwen4-35B-A3B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/qwen4-35b-a3b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`54` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `oQ4e-MTP` | **345.4** `v1 (peak)` | **10,744.1** (@4K) | — | 42.8 GB | **1.74× vs Stock** · `+27% Pure Opt` | `61.7%` | <a id="result-45bc4b92a32b446c1d523698"></a>⭐ [`m5-ultra-256g-oq4e-dflash2`](profiles/m5-ultra-256g-oq4e-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-45bc4b92a32b446c1d523698) |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 · `oQ4e-MTP` | **360.6** `v1 (peak)` | **10,744.1** (@4K) | — | 42.9 GB | **1.81× vs Stock** | `63.6%` | <a id="result-bf4b65825ed9bc8a1d7d9a5c"></a>[`m5-ultra-256g-oq4e-dflash2-b8`](profiles/m5-ultra-256g-oq4e-dflash2-b8.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-bf4b65825ed9bc8a1d7d9a5c) |
| M5 Ultra / 256GB | `8-bit` | oMLX 0.8.6rc1 · `oQ8h` | **239.1** `v1 (peak)` | **9,913.2** (@4K) | — | 68.2 GB | **1.97× vs Stock** | `42.4%` | <a id="result-dae298246c5cd9ccd9a52533"></a>[`m5-ultra-256g-oq8h-dflash2`](profiles/m5-ultra-256g-oq8h-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-dae298246c5cd9ccd9a52533) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **214.3** `v2 (5-task avg)` | **2,034.4** (@4K) | `2.02s` | 30.3 GB | **2.77× vs Stock** · `+33% Pure Opt` | `54.6%` | <a id="result-11ab328a004037c2321fe480"></a>⭐ [`m4-max-128g-splash-ud-iq4-xs-bf16-64k`](profiles/m4-max-128g-splash-ud-iq4-xs-bf16-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-11ab328a004037c2321fe480) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **198.6** `v2 (5-task avg)` | **2,059.3** (@4K) | `2.00s` | 34.4 GB | **2.57× vs Stock** · `+23% Pure Opt` | `56.7%` | <a id="result-ba14cf882b5dcc7db70b8e9c"></a>[`m4-max-128g-splash-ud-q4-k-xl-bf16-64k`](profiles/m4-max-128g-splash-ud-q4-k-xl-bf16-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-ba14cf882b5dcc7db70b8e9c) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Splash 1.9.1 · `GGUF UD-Q8_K_XL` | **167.6** `v2 (5-task avg)` | **2,045.8** (@4K) | `2.01s` | 49.5 GB | **2.17× vs Stock** · `+4% Pure Opt` | `66.4%` | <a id="result-d0cefcbd8458419646a11b0d"></a>[`m4-max-128g-splash-ud-q8-k-xl-bf16-64k`](profiles/m4-max-128g-splash-ud-q8-k-xl-bf16-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d0cefcbd8458419646a11b0d) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | oMLX 0.8.8 · `oQ4h-MTP` | **161.2** `v2 (5-task avg)` | **1,739.3** (@4K) | `2.37s` | 43.9 GB | **2.08× vs Stock** · `+57% Pure Opt` | `58.9%` | <a id="result-3472accb7aafb58bb5bfee19"></a>[`m4-max-128g-omlx-oq4h-dflash2-64k`](profiles/m4-max-128g-omlx-oq4h-dflash2-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-3472accb7aafb58bb5bfee19) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **393.1** `v2 (5-task avg)` | **11,288.5** (@4K) | `0.36s` | 79.9 GB | **1.81× vs Stock** · `+28% Pure Opt` | `58.2%` | <a id="result-1e0848cc2cd14cdfa72104bd"></a>⭐ [`m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m`](profiles/m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-1e0848cc2cd14cdfa72104bd) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **388.5** `v2 (5-task avg)` | **11,142.3** (@4K) | `0.37s` | 49.3 GB | **1.79× vs Stock** · `-1% Pure Opt` | `58.2%` | <a id="result-a12696d2488055ed6f343159"></a>[`m5-ultra-96g-splash-ud-q4-k-xl-nvfp4-1m`](profiles/m5-ultra-96g-splash-ud-q4-k-xl-nvfp4-1m.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-a12696d2488055ed6f343159) |
| M5 Ultra / 96GB | `4-bit` | oMLX 0.8.8 · `oQ4e-MTP` | **306.8** `v2 (5-task avg)` | **11,667.9** (@4K) | `0.35s` | 70.1 GB | **1.41× vs Stock** · `+21% Pure Opt` | `54.8%` | <a id="result-41d4b92824752508b15bdd1b"></a>[`m5-ultra-96g-omlx-oq4e-dflash2-512k`](profiles/m5-ultra-96g-omlx-oq4e-dflash2-512k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-41d4b92824752508b15bdd1b) |
| M5 Ultra / 96GB | `8-bit` | Splash 1.9.1 · `GGUF UD-Q8_K_XL` | **254.5** `v2 (5-task avg)` | **10,347.9** (@4K) | `0.40s` | 73.3 GB | **1.17× vs Stock** | `58.0%` | <a id="result-28a4f8486f22b9731b8a1d38"></a>[`m5-ultra-96g-splash-ud-q8-k-xl-bf16-512k`](profiles/m5-ultra-96g-splash-ud-q8-k-xl-bf16-512k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-28a4f8486f22b9731b8a1d38) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4h-mtp` | **66.1** `v1.1 (avg)` | **694.0** (@4K) | `6.11s` | 29.8 GB | **1.75× vs Stock** · `+19% Pure Opt` | `38.8%` | <a id="result-9bb38d3474983b00b83d66b9"></a>⭐ [`m1-max-64g-oq4h-fp16-ple-dflash2`](profiles/m1-max-64g-oq4h-fp16-ple-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-9bb38d3474983b00b83d66b9) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4h-mtp` | **55.6** `v1.1 (avg)` | **674.3** (@4K) | `6.21s` | 27.8 GB | **1.47× vs Stock** · `+3% Pure Opt` | `37.8%` | <a id="result-9990c4317ca5943defe5819c"></a>[`m1-max-64g-oq4h-fp16-ple-singlestep-c4`](profiles/m1-max-64g-oq4h-fp16-ple-singlestep-c4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-9990c4317ca5943defe5819c) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | oMLX 0.8.6rc2 · `oQ8h-mtp` | **53.9** `v1.1 (avg)` | **515.7** (@4K) | `8.17s` | 44.1 GB | **1.43× vs Stock** | `50.8%` | <a id="result-410d2470b4309dc6072c71e1"></a>[`m1-max-64g-oq8h-ple-dflash2`](profiles/m1-max-64g-oq8h-ple-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-410d2470b4309dc6072c71e1) |
| M4 Max (32-core GPU) / 36GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_XL` | **135.9** `v1.1 (avg)` | **1,533.2** (@4K) | `2.68s` | 30.9 GB | **2.19× vs Stock** · `+35% Pure Opt` | `46.6%` | <a id="result-235c9eae50d85d74ad8c3008"></a>⭐ [`m4-max-36g-splash-ud-q4-k-xl-27800m`](profiles/m4-max-36g-splash-ud-q4-k-xl-27800m.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-235c9eae50d85d74ad8c3008) |
| M4 Max (32-core GPU) / 36GB `sudo` | `5-bit` | Splash v1.8.0 · `GGUF UD-Q5_K_XL` | **128.3** `v1.1 (avg)` | **1,491.2** (@4K) | `2.79s` | 33.3 GB | **2.07× vs Stock** · `+27% Pure Opt` | `50.8%` | <a id="result-95876631f084e19dc88164df"></a>[`m4-max-36g-splash-ud-q5-k-xl-sudo`](profiles/m4-max-36g-splash-ud-q5-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-95876631f084e19dc88164df) |
| M4 Max (32-core GPU) / 36GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **124.1** `v1.1 (avg)` | **1,502.7** (@4K) | `2.74s` | 24.4 GB | **1.89× vs Stock** · `+23% Pure Opt` | `33.9%` | <a id="result-9487f94fd0d0f1c4e05d315d"></a>[`m4-max-36g-splash-ud-iq3-xxs`](profiles/m4-max-36g-splash-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-9487f94fd0d0f1c4e05d315d) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | oMLX 0.8.6rc2 · `oQ4h-mtp` | **63.2** `v1.1 (avg)` | **532.3** (@4K) | `7.74s` | 28.3 GB | **1.23× vs Stock** · `+5% Pure Opt` | `45.8%` | <a id="result-023ec1aed04398f8a99d35f1"></a>⭐ [`m2-max-32g-oq4h-bf16-ple-ss`](profiles/m2-max-32g-oq4h-bf16-ple-ss.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-023ec1aed04398f8a99d35f1) |
| M2 Max (30-core GPU) / 32GB `sudo` | `4-bit` | oMLX 0.8.6rc2 · `oQ4h-mtp` | **82.1** `v1.1 (avg)` | **771.2** (@4K) | `5.34s` | 31.4 GB | **1.59× vs Stock** · `+30% Pure Opt` | `53.0%` | <a id="result-6bbf504ef93079bcb41e388f"></a>[`m2-max-32g-oq4h-fp16-ple-mtp5-sudo`](profiles/m2-max-32g-oq4h-fp16-ple-mtp5-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-6bbf504ef93079bcb41e388f) |
| M2 Max (30-core GPU) / 32GB `sudo` | `4-bit` | oMLX 0.8.6rc2 · `oQ4h-mtp` | **68.9** `v1.1 (avg)` | **795.4** (@4K) | `5.18s` | 29.8 GB | **1.34× vs Stock** · `+9% Pure Opt` | `50.0%` | <a id="result-dbfbebdf6928ef997f5d56c9"></a>[`m2-max-32g-oq4h-fp16-ple-ss-sudo`](profiles/m2-max-32g-oq4h-fp16-ple-ss-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-dbfbebdf6928ef997f5d56c9) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `GGUF UD-IQ4_XS` | **118.6** `v2 (5-task avg)` | **1,922.8** (@4K) | `2.14s` | 27.1 GB | **2.73× vs Stock** · `+17% Pure Opt` | `72.8%` | <a id="result-510ee290e99fe2993893871d"></a>⭐ [`m6-32g-splash-ud-iq4-xs-int8-64k`](profiles/m6-32g-splash-ud-iq4-xs-int8-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-510ee290e99fe2993893871d) |
| M6 (12-core GPU) / 32GB | `3-bit` | Splash 1.9.0 · `GGUF UD-IQ3_XXS` | **119.0** `v2 (5-task avg)` | **1,887.4** (@4K) | `2.18s` | 24.2 GB | **2.74× vs Stock** · `+17% Pure Opt` | `62.6%` | <a id="result-045c8acf42c63a9a291811a0"></a>[`m6-32g-splash-ud-iq3-xxs-nvfp4-64k`](profiles/m6-32g-splash-ud-iq3-xxs-nvfp4-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-045c8acf42c63a9a291811a0) |
| M6 (12-core GPU) / 32GB | `4-bit` | Splash 1.9.0 · `GGUF UD-Q4_K_XL` | **101.4** `v2 (5-task avg)` | **1,674.0** (@4K) | `2.46s` | 27.2 GB | **2.33× vs Stock** · `+24% Pure Opt` | `78.3%` | <a id="result-b0ae0b0716ba67bad1a4baa0"></a>[`m6-32g-splash-ud-q4-k-xl-nvfp4-32k`](profiles/m6-32g-splash-ud-q4-k-xl-nvfp4-32k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-b0ae0b0716ba67bad1a4baa0) |
| M6 (12-core GPU) / 32GB | `5-bit` | Splash 1.9.0 · `GGUF UD-Q5_K_XL` | **82.1** `v2 (5-task avg)` | **1,631.0** (@4K) | `2.52s` | 27.1 GB | **1.89× vs Stock** | `75.0%` | <a id="result-18f48232ec399dae16320eaa"></a>[`m6-32g-splash-ud-q5-k-xl-nvfp4-32k`](profiles/m6-32g-splash-ud-q5-k-xl-nvfp4-32k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-18f48232ec399dae16320eaa) |
| M4 (10-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **68.6** `v1 (peak)` | **448.6** (@4K) | — | 18.6 GB | **2.46× vs Stock** · `+14% Pure Opt` | `56.9%` | <a id="result-cab0ded98cfff5705379073b"></a>⭐ [`m4-24g-splash-ud-iq3-xxs-ctx16k`](profiles/m4-24g-splash-ud-iq3-xxs-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-cab0ded98cfff5705379073b) |
| M4 (10-core GPU) / 24GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **68.8** `v1 (peak)` | **447.9** (@4K) | — | 18.6 GB | **2.36× vs Stock** | `56.8%` | <a id="result-dbd7cfa01b916d206a1c927f"></a>[`m4-24g-splash-ud-q2-k-xl-ctx16k`](profiles/m4-24g-splash-ud-q2-k-xl-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-dbd7cfa01b916d206a1c927f) |
| M4 (10-core GPU) / 24GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_M` | **43.5** `v1 (peak)` | **465.2** (@4K) | — | 18.6 GB | **1.56× vs Stock** | `68.1%` | <a id="result-6f8e3e62fb3d70451302365b"></a>[`m4-24g-splash-ud-q4-k-m-ctx16k`](profiles/m4-24g-splash-ud-q4-k-m-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-6f8e3e62fb3d70451302365b) |
| M4 (10-core GPU) / 24GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_M` | **39.1** `v1 (peak)` | **470.6** (@4K) | — | 18.0 GB | **1.40× vs Stock** | `61.3%` | <a id="result-947f4d91fcd1fbee5f2053aa"></a>[`m4-24g-splash-ud-q4-k-m-nvfp4`](profiles/m4-24g-splash-ud-q4-k-m-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-947f4d91fcd1fbee5f2053aa) |
| M4 (10-core GPU) / 24GB | `2-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-Q2_K_XL` | **29.1** `v1 (peak)` | **278.3** (@4K) | — | 17.8 GB | **1.04× vs Stock** | `22.8%` | <a id="result-ee87895228b55536941cebba"></a>[`m4-24g-llamacpp-ud-q2-k-xl`](profiles/m4-24g-llamacpp-ud-q2-k-xl.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-ee87895228b55536941cebba) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.8.0 · `GGUF UD-IQ3_XXS` | **110.8** `v1 (peak)` | **784.8** (@4K) | — | 18.7 GB | **2.45× vs Stock** · `+15% Pure Opt` | `40.4%` | <a id="result-10cd32b4bdbd56ce7afed771"></a>⭐ [`m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4`](profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-10cd32b4bdbd56ce7afed771) |
| M4 Pro (16-core GPU) / 24GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **119.5** `v1 (peak)` | **785.0** (@4K) | — | 18.8 GB | **2.67× vs Stock** | `43.4%` | <a id="result-a5de4939c93d8775c12463fe"></a>[`m4-pro-24g-splash-ud-q2-k-xl-ctx32k-nvfp4`](profiles/m4-pro-24g-splash-ud-q2-k-xl-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-a5de4939c93d8775c12463fe) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | Splash v1.7.8 · `GGUF UD-IQ3_XXS` | **111.3** `v1 (peak)` | **753.7** (@4K) | — | 18.6 GB | **2.46× vs Stock** | `40.6%` | <a id="result-c85619421c53232dadbbf184"></a>[`m4-pro-24g-splash-ud-iq3-xxs-ctx16k`](profiles/m4-pro-24g-splash-ud-iq3-xxs-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-c85619421c53232dadbbf184) |
| M4 Pro (16-core GPU) / 24GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **100.6** `v1 (peak)` | **784.3** (@4K) | — | 18.9 GB | **2.25× vs Stock** | `36.5%` | <a id="result-8f6d758f01db5bcbd156f013"></a>[`m4-pro-24g-splash-ud-q2-k-xl-ctx16k`](profiles/m4-pro-24g-splash-ud-q2-k-xl-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-8f6d758f01db5bcbd156f013) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | Splash v1.7.8 · `GGUF UD-Q4_K_M` | **65.8** `v1 (peak)` | **765.1** (@4K) | — | 18.6 GB | **1.46× vs Stock** | `45.3%` | <a id="result-b140c026022036bb9aaef640"></a>[`m4-pro-24g-splash-ud-q4-k-m-ctx16k`](profiles/m4-pro-24g-splash-ud-q4-k-m-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-b140c026022036bb9aaef640) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | Splash v1.8.0 · `GGUF UD-Q4_K_M` | **55.4** `v1 (peak)` | **780.8** (@4K) | — | 18.2 GB | **1.19× vs Stock** | `38.1%` | <a id="result-f1612e86b0237cc236913eab"></a>[`m4-pro-24g-splash-ud-q4-k-m-nvfp4`](profiles/m4-pro-24g-splash-ud-q4-k-m-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-f1612e86b0237cc236913eab) |
| M4 Pro (16-core GPU) / 24GB | `3-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-IQ3_XXS` | **45.2** `v1 (peak)` | **485.6** (@4K) | — | 18.9 GB | **1.00× vs Stock** | `28.0%` | <a id="result-d33cbd3ed17f0cb31e52cd6b"></a>[`m4-pro-24g-llamacpp-ud-iq3-xxs`](profiles/m4-pro-24g-llamacpp-ud-iq3-xxs.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d33cbd3ed17f0cb31e52cd6b) |
| M6 (12-core GPU) / 24GB | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **95.8** `v2 (5-task avg)` | **1,576.3** (@4K) | `2.61s` | 19.1 GB | **2.18× vs Stock** · `+5% Pure Opt` | `73.6%` | <a id="result-adcf6c0ad7e432b2a2288426"></a>⭐ [`m6-24g-splash-ud-iq4-xs-nvfp4-64k`](profiles/m6-24g-splash-ud-iq4-xs-nvfp4-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-adcf6c0ad7e432b2a2288426) |
| M6 (12-core GPU) / 24GB | `2-bit` | Splash 1.9.1 · `GGUF UD-Q2_K_XL` | **119.5** `v2 (5-task avg)` | **1,656.5** (@4K) | `2.48s` | 19.1 GB | **2.73× vs Stock** · `+15% Pure Opt` | `59.3%` | <a id="result-18c18046f3efc85514df3ad3"></a>[`m6-24g-splash-ud-q2-k-xl-nvfp4-64k`](profiles/m6-24g-splash-ud-q2-k-xl-nvfp4-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-18c18046f3efc85514df3ad3) |
| M6 (12-core GPU) / 24GB | `3-bit` | Splash 1.9.1 · `GGUF UD-IQ3_XXS` | **108.2** `v2 (5-task avg)` | **1,621.1** (@4K) | `2.54s` | 19.1 GB | **2.47× vs Stock** · `+7% Pure Opt` | `63.2%` | <a id="result-bc1991bda729028c9eb26c9a"></a>[`m6-24g-splash-ud-iq3-xxs-nvfp4-64k`](profiles/m6-24g-splash-ud-iq3-xxs-nvfp4-64k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-bc1991bda729028c9eb26c9a) |
| M1 Pro (16-core GPU) / 16GB | `2-bit` | llama.cpp b13277 + … · `GGUF Q2_ENCODE` | **38.2** `v2 (5-task avg)` | **256.8** (@4K) | `16.04s` | 12.7 GB | **1.41× vs Stock** · `+38% Pure Opt` | `10.2%` | <a id="result-8a6f3a91fc588b91147d32f8"></a>⭐ [`m1-pro-16g-llamacpp-encode-dflash2`](profiles/m1-pro-16g-llamacpp-encode-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-8a6f3a91fc588b91147d32f8) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **55.7** `v1.1 (avg)` | **465.4** (@4K) | `10.31s` | 11.7 GB | **1.74× vs Stock** · `+54% Pure Opt` | `44.2%` | <a id="result-8382462133851edfb797e702"></a>⭐ [`m4-16g-splash-ud-iq2-xxs-ple256-ctx16k`](profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-8382462133851edfb797e702) |
| M4 (10-core GPU) / 16GB | `<2-bit` | Splash v1.8.0 · `GGUF UD-IQ1_M` | **67.7** `v1.1 (avg)` | **460.4** (@4K) | `10.42s` | 11.8 GB | **1.98× vs Stock** · `+57% Pure Opt` | `47.4%` | <a id="result-e819220d45ab8a8f09152d3c"></a>[`m4-16g-splash-ud-iq1-m-ple256-ctx16k`](profiles/m4-16g-splash-ud-iq1-m-ple256-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-e819220d45ab8a8f09152d3c) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **56.2** `v1.1 (avg)` | **465.2** (@4K) | `10.31s` | 11.8 GB | **1.76× vs Stock** · `+56% Pure Opt` | `44.7%` | <a id="result-6e5c673f0f762202fe7476bc"></a>[`m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4`](profiles/m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-6e5c673f0f762202fe7476bc) |
| M4 (10-core GPU) / 16GB | `<2-bit` | llama.cpp b13067 (Metal FA) · `GGUF UD-IQ1_M` | **34.2** `v1.1 (avg)` | **284.1** (@4K) | `16.84s` | 12.0 GB | **1.00× vs Stock** · `+7% Pure Opt` | `48.2%` | <a id="result-30c37d1cb102e8c19e256e9e"></a>[`m4-16g-llamacpp-ud-iq1-m`](profiles/m4-16g-llamacpp-ud-iq1-m.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-30c37d1cb102e8c19e256e9e) |
| M4 (10-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_M` | **33.6** `v1.1 (avg)` | **472.9** (@4K) | `10.14s` | 11.9 GB | **1.05× vs Stock** · `+59% Pure Opt` | `34.1%` | <a id="result-43eda4448ea590d4cef41158"></a>[`m4-16g-splash-ud-iq2-m-ctx16k`](profiles/m4-16g-splash-ud-iq2-m-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-43eda4448ea590d4cef41158) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **89.4** `v1.1 (avg)` | **1,681.8** (@4K) | — | 12.2 GB | **1.87× vs Stock** · `+55% Pure Opt` | `49.9%` | <a id="result-d660cfa4dffee124e83fbea4"></a>⭐ [`m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4`](profiles/m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-d660cfa4dffee124e83fbea4) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **109.4** `v1.1 (avg)` | **1,689.6** (@4K) | — | 13.7 GB | **2.28× vs Stock** · `+90% Pure Opt` | `61.0%` | <a id="result-589a1fd758e5e300e834d728"></a>[`m6-16g-splash-ud-iq2-xxs-sudo`](profiles/m6-16g-splash-ud-iq2-xxs-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-589a1fd758e5e300e834d728) |
| M6 (12-core GPU) / 16GB | `<2-bit` | Splash v1.8.0 · `GGUF UD-IQ1_M` | **109.1** `v1.1 (avg)` | **1,544.6** (@4K) | — | 12.2 GB | **2.08× vs Stock** · `+52% Pure Opt` | `55.0%` | <a id="result-3978d645fd2ba9d077cbc5d3"></a>[`m6-16g-splash-ud-iq1-m-ple256-ctx16k`](profiles/m6-16g-splash-ud-iq1-m-ple256-ctx16k.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-3978d645fd2ba9d077cbc5d3) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_XXS` | **87.3** `v1.1 (avg)` | **1,672.8** (@4K) | — | 12.5 GB | **1.82× vs Stock** · `+52% Pure Opt` | `48.8%` | <a id="result-f181effe3b33699bc0a60ba0"></a>[`m6-16g-splash-ud-iq2-xxs-ctx16k-int8`](profiles/m6-16g-splash-ud-iq2-xxs-ctx16k-int8.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-f181effe3b33699bc0a60ba0) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_M` | **73.9** `v1.1 (avg)` | **1,623.5** (@4K) | — | 13.7 GB | **1.54× vs Stock** · `+121% Pure Opt` | `58.8%` | <a id="result-659bea290f6024319b40ab4d"></a>[`m6-16g-splash-ud-iq2-m-sudo`](profiles/m6-16g-splash-ud-iq2-m-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-659bea290f6024319b40ab4d) |
| M6 (12-core GPU) / 16GB `sudo` | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **63.0** `v1.1 (avg)` | **1,612.7** (@4K) | — | 13.9 GB | **2.57× vs Stock** | `40.8%` | <a id="result-ad754d08959acb2732236788"></a>[`m6-16g-splash-ud-q2-k-xl-sudo`](profiles/m6-16g-splash-ud-q2-k-xl-sudo.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-ad754d08959acb2732236788) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-IQ2_M` | **53.7** `v1.1 (avg)` | **1,581.7** (@4K) | — | 12.5 GB | **1.12× vs Stock** · `+60% Pure Opt` | `42.7%` | <a id="result-0155837d0d87f5e5072a4bea"></a>[`m6-16g-splash-ud-iq2-m-ctx32k-nvfp4`](profiles/m6-16g-splash-ud-iq2-m-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-0155837d0d87f5e5072a4bea) |
| M6 (12-core GPU) / 16GB | `<2-bit` | llama.cpp b13170 (Metal FA) · `GGUF UD-IQ1_M` | **52.4** `v1.1 (avg)` | **717.5** (@4K) | — | 12.8 GB | **1.00× vs Stock** · `+9% Pure Opt` | `57.9%` | <a id="result-631f6dc5d110cfceb7c0685b"></a>[`m6-16g-llamacpp-ud-iq1-m`](profiles/m6-16g-llamacpp-ud-iq1-m.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-631f6dc5d110cfceb7c0685b) |
| M6 (12-core GPU) / 16GB | `2-bit` | Splash v1.8.0 · `GGUF UD-Q2_K_XL` | **44.8** `v1.1 (avg)` | **1,491.8** (@4K) | — | 12.3 GB | **1.83× vs Stock** | `29.0%` | <a id="result-e99e57117a757e30faee070e"></a>[`m6-16g-splash-ud-q2-k-xl-ctx32k-nvfp4`](profiles/m6-16g-splash-ud-q2-k-xl-ctx32k-nvfp4.yaml) · [Result](https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=model_readme#result-e99e57117a757e30faee070e) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).

| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| `oq8h` | `8-bit` | `oQ8h` | **100.0%** (±5.8%) | C 100.0% · T 100.0% · R 100.0% · I 100.0% | `0.0000` | `100.0%` | `0.0%` | 🟢 Near-Lossless |
| `q8-0` | `8-bit` | `GGUF Q8_0` | **94.9%** (±5.9%) | C 85.7% · T 99.1% · R 94.7% · I 100.0% | `0.0242` | `94.2%` | `0.0%` | 🟢 High Fidelity |
| `ud-q8-k-xl` | `8-bit` | `GGUF UD-Q8_K_XL` | **97.2%** (±5.9%) | C 94.3% · T 100.0% · R 94.7% · I 100.0% | `0.0168` | `95.2%` | `0.0%` | 🟢 High Fidelity |
| `oq4h-mtp` | `4-bit` | `oQ4h-mtp` | **99.5%** (±5.8%) | C 100.0% · T 100.0% · R 97.9% · I 100.0% | `0.0403` | `92.3%` | `0.0%` | 🟢 High Fidelity |
| `oq4e-mtp` | `4-bit` | `oQ4e-mtp` | **98.5%** (±5.8%) | C 97.2% · T 100.0% · R 96.8% · I 100.0% | `0.0437` | `92.2%` | `0.0%` | 🟢 High Fidelity |
| `mlx-3bit` | `3-bit` | `MLX 3-bit` | **43.0%** (±4.4%) | C 5.7% · T 62.9% · R 39.4% · I 64.0% | `1.1308` | `65.6%` | `0.0%` | ❌ FAIL |
| `ud-q5-k-xl` | `5-bit` | `GGUF UD-Q5_K_XL` | **98.9%** (±5.8%) | C 100.0% · T 100.0% · R 95.7% · I 100.0% | `0.0211` | `94.8%` | `0.0%` | 🟢 Near-Lossless |
| `ud-q4-k-xl` | `4-bit` | `GGUF UD-Q4_K_XL` | **99.3%** (±5.8%) | C 97.2% · T 100.0% · R 100.0% · I 100.0% | `0.0301` | `93.8%` | `0.0%` | 🟢 High Fidelity |
| `ud-q4-k-m` | `4-bit` | `GGUF UD-Q4_K_M` | **99.7%** (±5.7%) | C 100.0% · T 100.0% · R 98.9% · I 100.0% | `0.0294` | `93.9%` | `0.0%` | 🟢 Near-Lossless |
| `ud-iq4-xs` | `4-bit` | `GGUF UD-IQ4_XS` | **96.2%** (±5.8%) | C 85.7% · T 100.0% · R 98.9% · I 100.0% | `0.0400` | `92.8%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq3-xxs` | `3-bit` | `GGUF UD-IQ3_XXS` | **98.3%** (±5.8%) | C 94.3% · T 100.0% · R 98.9% · I 100.0% | `0.0644` | `91.0%` | `0.0%` | 🟢 High Fidelity |
| `ud-q2-k-xl` | `2-bit` | `GGUF UD-Q2_K_XL` | **97.9%** (±5.7%) | C 91.4% · T 100.0% · R 100.0% · I 100.0% | `0.0747` | `89.6%` | `0.0%` | 🟢 High Fidelity |
| `ud-iq2-m` | `2-bit` | `GGUF UD-IQ2_M` | **92.2%** (±5.8%) | C 74.3% · T 100.0% · R 94.7% · I 100.0% | `0.0877` | `89.0%` | `0.0%` | 🟡 Moderate Loss |
| `ud-iq2-xxs` | `2-bit` | `GGUF UD-IQ2_XXS` | **91.7%** (±5.9%) | C 74.3% · T 100.0% · R 92.5% · I 100.0% | `0.1763` | `84.5%` | `0.0%` | 🟡 Moderate Loss |
| `q2-encode` | `2-bit` | `GGUF Q2_ENCODE` | **93.4%** (±6.0%) | C 85.7% · T 100.0% · R 92.5% · I 95.3% | `0.3586` *(cross-base)* | `79.4%` | `0.0%` | 🟡 Moderate Loss *(derivative)* |
| `ud-iq1-m` | `<2-bit` | `GGUF UD-IQ1_M` | **91.3%** (±5.8%) | C 71.4% · T 100.0% · R 93.6% · I 100.0% | `0.2094` | `83.6%` | `0.0%` | 🟠 Noticeable Loss |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `splash_weights_auto` | `splash_weights_auto` | `0.3586` | — | — | `+2.8 pp` | ❌ FAIL | Gate 2 FAIL on ud-q4-k-xl (Splash --weights auto vs original): downcasts 25 retained BF16 Layer-1 PLE/Indexer tensors (~32.5 MiB RAM saved, <0.1%) while triggering logit_kld_delta=0.358582 (>0.05 floor; BFCL+IFEval +2.75 pp, BFCL 87.9% vs 81.4%, IFEval 81.3% vs 82.3%, trunc=0.00%). --weights auto removed from all active Qwen4 Splash profiles. |
| `nvfp4_kv` | `kv_quant` | `0.0345` | `100.0%` | `100.0%` | `IFEval@16K -10.0 pp` | `PASS` | nvfp4_kv on M5 Ultra 256GB (ud-q4-k-xl): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 75.0% (-10.0 pp), logit_kld_delta=0.034487. |
| `int8_kv` | `kv_quant` | `0.0193` | `100.0%` | `100.0%` | `IFEval@16K -5.0 pp` | `PASS` | int8_kv on M5 Ultra 256GB (ud-q4-k-xl): 16K/32K 3-Needle 100.0%/100.0%, 16K IFEval 80.0% (-5.0 pp), logit_kld_delta=0.019257. |
| `q4_0_kv` | `kv_quant` | `0.0227` | `100.0%` | `100.0%` | — | `PASS` | llama.cpp Q4_0 KV vs F16 KV on ud-q4-k-xl: KLD delta 0.02273, 16K/32K 3-Needle 100.0%/100.0%. |
| `bf16_to_fp16` | `weight_surgery` | `0.0204` | `100.0%` | `100.0%` | `0 clamped` | `PASS` | Apple7/8 BF16->FP16 cast (2381 tensors, 0 clamped): KLD delta 0.020353, 16K/32K 3-Needle 100.0%/100.0%. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB, `1,228 GB/s` DRAM) · **Engine**: `oMLX 0.8.6rc1` (`mlx 0.32.5`, `transformers 5.25.1`) · **Date**: `2026-12-07`

### Architecture & Safetensors Memory Audit

`Qwen4-35B-A3B` (`qwen4_exp`) replaces standard dense attention with **Sparse QSA + GQA + Per-Layer Embeddings (PLE)** on a 35B sparse MoE backbone (`8/256` routed experts active per token, ~3B active compute parameters). Auditing the safetensors headers directly on disk explains its memory and Roofline physics:

| Checkpoint | Total Disk | Dense & Attn | `lm_head` | Active Routed (`8/256`) | PLE Table (row-lookup) | 1-Token Active Read (`+0.79 GB` DFlash2) |
|---|---:|---:|---:|---:|---:|---:|
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `35.22 GB` | `1.916 GB` | `0.413 GB` | `0.566 GB` | `12.823 GB` | `2.896 GB` (`3.686 GB` w/ DFlash2) |
| `mlx-community/Qwen4-35B-A3B-oQ8h` | `60.16 GB` | `2.478 GB` | `0.413 GB` | `0.567 GB` | `12.823 GB` | `3.458 GB` (`4.248 GB` w/ DFlash2) |

*Note*: The `12.823 GB` PLE table is indexed per token (row lookup, not full-matrix GEMV), which is why active DRAM bandwidth per decode step is `2.896 GB` (`oQ4e`) / `3.458 GB` (`oQ8h`) rather than the total checkpoint size, while still requiring `>= 48 GB` (`oQ4e`) / `>= 96 GB` (`oQ8h`) Unified Memory to keep weights and KV cache resident.

### Controlled Ablation Matrix (`E-001`, Cold-Cache, M5 Ultra 256 GB)

All runs were executed on an isolated `oMLX` server with cold KV cache, `vm_stat` Wired RAM sampling, and `3/3` deterministic quality gates (Python `fib(n)`, arithmetic, logic):

| Variant | Engine | PP@4K | PP@16K | PP@64K | TG C=1 | TG@32K | TG@64K | C=2@16K | Batch-4 | Wired | Quality | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `oQ4e` Stock (`a8=off, spec=off`) | `0.8.6rc1` | 2,391.0 | 11,682.7 | — | 198.9 | — | — | — | — | 42.4 GB | 3/3 | Baseline |
| `oQ4e` + `Q4A8(m64)` single-step | `0.8.6rc1` | 11,326.9 | 12,697.8 | 12,232.3 | 199.6 | — | — | — | 463.6 | 42.4 GB | 3/3 | PP@4K `4.74x` |
| `oQ4e` + `Q4A8` + `ANE Prefill (#6001)` | `0.8.6rc1` | 6,456.2 | 7,960.6 | — | — | — | — | — | — | 49.8 GB | — | **Rejected** (`-37% to -43%` vs GPU `Q4A8`, Law 02) |
| `oQ4e` + `Q4A8` + `Lightning MTP5` | `0.8.5` | — | — | — | 275.7 *(samp 249.1)* | — | 173.6 | 183.3 | 432.5 | 43.2 GB | 3/3 | Good drafter-free |
| `oQ4e` + `Q4A8` + `Lightning MTP5` | `0.8.6rc1` | — | — | — | 271.3 *(samp 259.5)* | — | 181.7 | 275.9 | 441.9 | 43.4 GB | 3/3 | `+50.5%` C=2@16K vs `0.8.5` |
| **`oQ4e` + `Q4A8` + `DFlash2` + `BF16 KV`** | **`0.8.6rc1`** | **10,744.1** | **12,659.5** | **12,267.9** | **308.9** *(E2E 288.5, samp 303.5)* | **310.4** | **245.5** | **337.1** | **493.7** | **44.1 GB** | **3/3** | **Recommended (`⭐`)** |
| `oQ4e` + `Q4A8` + `DFlash2` + `TQ8 KV` | `0.8.6rc1` | — | — | — | — | 371.4 | 232.8 | 356.8 | — | 44.0 GB | 3/3 | **Trade-off**: `-5.2%` TG@64K (`245.5 → 232.8`) |
| `oQ8h` Stock (`spec=off`) | `0.8.6rc1` | 4,611.4 | 11,102.4 | — | 121.6 | — | — | — | 336.6 | 67.9 GB | 3/3 | 8-bit Baseline |
| **`oQ8h` + `DFlash2` + `BF16 KV`** | **`0.8.6rc1`** | **9,913.2** | **11,134.0** | **10,800.6** | **236.3** *(E2E 224.7, samp 217.9)* | **225.2** | **153.9** | — | **355.4** | **68.9 GB** | **3/3** | **8-bit Companion (`+94.4%` TG)** |

### Roofline Derivation & Key Engineering Findings

1. **Roofline Formula (`M5 Ultra = 1,228.0 GB/s`)**:
   - `oQ4e + DFlash2`: `eff_bw = (308.9 * 3.686) / 1.55 = 734.6 GB/s` (`eta_BW = 59.8%` single-stream, right at the `60%` Near-Roofline boundary; saturates `>85%` DRAM ceiling at `Batch-4 = 493.7 tok/s`).
   - `oQ8h + DFlash2`: `eff_bw = (236.3 * 4.248) / 1.94 = 517.4 GB/s` (`eta_BW = 42.1%`, kernel-bound at `C=1`, scales to `355.4 tok/s` at `Batch-4`).
2. **Law 02 Confirmed Again (GPU `Q4A8` crushes ANE Prefill)**: `oMLX 0.8.6rc1` introduces `ANE Prefill (#6001)`, which is mutually exclusive with `A8` (enabling both returns HTTP 400). On M5 Ultra, GPU `Q4A8(m64)` hits `11,326.9` (`PP@4K`) and `12,697.8` (`PP@16K`) vs ANE's `6,456.2` / `7,960.6` (`-37% to -43%` slower) while using `7.4 GB` less Wired RAM. Always keep `a8_prefill_enabled=true` and `qwen4_ane_prefill_enabled=false` on `oQ4e`.
3. **Upstream `oQh` Weight Constraint**: `oMLX 0.8.6rc1` rejects both `A8` and `ANE` prefill on `oQh` checkpoints (`HTTP 400: A8 and ANE prefill do not read oQh weights`). Keep both disabled on `m5-ultra-256g-oq8h-dflash2.yaml`; native BF16/oQ8h prefill still sustains `11,134 tok/s` at 16K and `10,801 tok/s` at 64K.
4. **Why BF16 KV Wins Over `TQ8` as Default**: Although `TQ8 KV` nudges `C=2@16K` from `337.1 → 356.8` and `TG@32K` to `371.4`, it introduces a `-5.2%` regression at `64K` (`245.5 → 232.8 tok/s`). Defaulting to lossless `BF16 KV` preserves full 64K throughput and zero KV quantization distortion at only `44.1 GB` (`47.7 GB` @ 64K) Wired RAM.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **Drafter Q8 Quantization + Adaptive vs Fixed Block Sweep (`3/3` passed)**:
  - `E-001` baseline (`RadixArk DFlash2 BF16`): `308.9 tok/s`, `TG@64K 245.5`, `44.1 GB` Wired.
  - `DFlash2 Q8 (gs=64) + block=8 + adaptive`: `299.9 tok/s` (negative: `DraftDepthController` over-throttles causal drafter).
  - **Recommended steady profile (`Q8 + block=4 + adaptive + kv_roll fix`)**: **`345.4 tok/s`** (`med=342.0`, +11.8%), `TG@64K 274.8` (+11.9%), `42.8 GB` Wired.
  - **Optional coding-extreme companion (`Q8 + block=8 + verify_mode='dflash'`)**: **`360.6 tok/s`** peak coding (+16.7%; prose median `303.9`).
  - `oQ8h + DFlash2 Q8 b8`: **`239.1 tok/s`** (`68.2 GB` Wired, `3/3` passed).

### E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Flagship Cross-Tier `48 GB -> 24 GB` Unlock (`min_ram_gb: 24`)**: Under zero-sudo `17.76 GiB` Metal cap (`oMLX` `oQ4e-mtp` with PLE SSD offload still requests `21.92 GB > 18.02 GB` and returns HTTP 507; `Ollama` rejects split GGUF; `llama.cpp` achieves `45.2 tok/s`), `Splash v1.7.8` + `RadixArk/Qwen4-35B-A3B-Dflash2` unlocks all three quantizations (`UD-Q4_K_M`, `UD-IQ3_XXS`, `UD-Q2_K_XL`) with `swapouts=0` and `3/3` quality pass.
- **24 GB Context-Reclaim Law (`--max-context 16384`)**: Clamping Splash's default 1M auto-context KV runway hands gigabytes back to resident MoE experts and PLE tables at zero quality loss:
  - `UD-IQ3_XXS` (24 GB Primary): `C=1` `96.7 -> 111.3 tok/s` (**`+15.0%`**, **`2.46x`** vs `llama.cpp`), `TG@4K 84.0` (`+18.9%`), `C=4 147.6`, `18.61 GB` Wired.
  - `UD-Q2_K_XL` (Max Concurrency): `C=4` **`165.4 tok/s`** (**`3.69x`** vs `llama.cpp`), `TG@4K 95.8`, `18.73 GB` Wired.
  - `UD-Q4_K_M` (Full 4-bit Companion): `C=1` `51.9 -> 65.8` (**`+26.8%`**), `C=4` `65.2 -> 91.3` (**`+40.0%`**), `18.61 GB` Wired.
  - *Boundary*: Omit `--max-context 16384` if `>16K` context is required (default `PLE auto` sustains `19.4K+` tokens zero-swap at `TG@16K 85.2 tok/s`, `17.10 GB` Wired).

### E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **3-Way Engine & Drafter Ablation (`UD-IQ3_XXS + ctx16K + int8`)**: `Splash 1.7.8 + RadixArk` (`C=1 65.13, C=4 96.68`) -> `Splash 1.8.0 + RadixArk` (`TG@1K +23.5%`, `C=4 101.45`) -> **`Splash 1.8.0 + incoai/Qwen4-35B-A3B-DFlash2`** (**`C=1 68.56` [`+5.3%`], `C=4 102.04` [`+5.5%`], `2.46x` vs `llama.cpp` `27.89`**, `56.9%` Roofline, `18.59 GB` Wired, `3/3` pass).
- **`--kv-format nvfp4` vs `--max-context 16384 (int8)` Crossover Law**:
  - **`≤16K` Context (`int8` KV wins, zero FP4 ALU tax)**: `UD-IQ3_XXS` (`C=1 68.56 / C=4 102.04`), `UD-Q2_K_XL` (`C=1 68.77 / C=4 106.76` = `3.67x` `llama.cpp`), `UD-Q4_K_M` (`C=1 43.50 [+21.1%] / C=4 68.17 [+28.9%]`, **`68.1%` Roofline**). Forcing `nvfp4` under `ctx16K` regresses `C=4` by `-12.8% to -15.1%` on 10c GPU.
  - **`32K–1M` Long Context (`--kv-format nvfp4` wins without clamping `1M`)**: Under `1M PLE auto`, `nvfp4` lifts `UD-Q4_K_M` `C=4` **`+21.0%`** (`52.89 -> 64.00`, `C=1 +8.8%` to `39.07`, `61.2%` Roofline, `17.96 GB` Wired); `UD-Q2_K_XL + ctx32K + nvfp4` sustains `C=4 104.53 / TG@16K 49.73` zero-swap.

### E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **16-Core GPU `ctx32K + nvfp4` Sweet Spot (`Splash v1.8.0 + incoai/Qwen4-35B-A3B-DFlash2`)**: Unlike 10-core base M4, M4 Pro's 16-core GPU (`1.6x` ALU + `273 GB/s`) absorbs FP4 KV dequantization at `32K`, simultaneously **doubling context (`16K -> 32K`)** and lifting speed (`swapouts=0`, `3/3` pass):
  - **`m4-pro-24g-splash-ud-q2-k-xl-ctx32k-nvfp4.yaml` (24 GB Single-Stream Record)**: **`C=1 119.51 tok/s` (`+7.4%` vs `E-003`)**, `C=4 170.11`, `TG@16K 88.21`, `PP@4K 785.0` (`118.5 GB/s`, `43.4%` Roofline, `18.84 GB` Wired).
  - **`m4-pro-24g-splash-ud-q2-k-xl-ctx16k.yaml` (24 GB Max Concurrency Record)**: **`C=4 179.19 tok/s` (`+8.3%`, `4.00x` `llama.cpp`)**, `TG@4K 100.49` (`18.85 GB` Wired).
  - **`m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4.yaml` (32K Precision Companion)**: **`C=1 110.81`**, **`C=4 159.17` (`+7.8%`)**, `TG@4K 88.18` (`+5.0%`), `TG@16K 83.50`, `PP@4K 784.8` (`18.74 GB` Wired).
  - **`m4-pro-24g-splash-ud-q4-k-m-nvfp4.yaml` (Full 4-bit 1M Long-Context Tier)**: Without clamping `1M` context, `--kv-format nvfp4` lifts `C=4` **`+30.4%`** (`67.19 -> 87.63`) and `TG@16K` **`+19.3%`** (`46.43 -> 55.39`) in `18.18 GB` Wired (`ctx32K nvfp4` reaches `C=1 67.01` / `TG@16K 63.47`).
- **Negative Ablation**: Forcing `--kv-format nvfp4` under `ctx16K` still regresses `C=4` on `UD-Q2_K_XL` (`179.19 -> 151.17`, `-15.6%`) and `UD-Q4_K_M` (`91.96 -> 73.65`, `-19.9%`); keep `int8` KV for `ctx16K` profiles.

#### Mac mini M4 16GB (E-006 · 120 GB/s · Triple Cross-Tier `48G -> 16G` Unlock)

Flagship 35B MoE + `11.51 GB` PLE unlocked on a base **16 GB Mac** with **zero swap** (`3/3` pass) via `Splash v1.8.0` + `incoai/Qwen4-35B-A3B-DFlash2` + `--weights auto --max-memory 11000M`:

| Profile / Baseline | Engine & Flags | C=1 Peak | TG@4K / 16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| `llama.cpp b13067` `UD-IQ2_XXS` *(baseline)* | Stock llama.cpp *(swap=3,300; Ollama fails split GGUF)* | `32.0` | `31.0 / —` | — | `13.05 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ple256-ctx16k.yaml) ★ | `--weights auto --ple-memory 256M --kv-format nvfp4 --max-context 16384` | **`58.3`** (`+59.6%`) | `47.7 / —` | `65.5` *(int8 `72.7`)* | `11.66 GB` | `55.6 GB/s` (`46.3%`) |
| [`m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4.yaml) | `--weights auto --kv-format nvfp4 --max-context 32768` | `56.6` | `51.2` / **`51.8`** (`+76.2%`) | `60.0` *(1M `64.7`)* | `11.75 GB` | `54.0 GB/s` (`45.0%`) |
| [`m4-16g-splash-ud-iq2-m-ctx16k.yaml`](profiles/m4-16g-splash-ud-iq2-m-ctx16k.yaml) | `UD-IQ2_M` (`2.7 bpw`) + `--weights auto --max-context 16384` | `34.0` | `30.1 / —` | `51.4` | `11.94 GB` | `41.4 GB/s` (`34.5%`) |
| [`m4-16g-splash-ud-iq1-m-ple256-ctx16k.yaml`](profiles/m4-16g-splash-ud-iq1-m-ple256-ctx16k.yaml) | `UD-IQ1_M` + `--weights auto --ple-memory 256M --kv-format nvfp4 --max-context 16384` | **`73.0`** *(beats 24G M4!)* | `57.7 / —` | **`100.1`** *(int8 `101.0`)* | `11.77 GB` | `61.4 GB/s` (`51.2%`) |

- **Why 16GB Beats 24GB on Compact Quants**: Capping PLE RAM to `256M` + `--weights auto` + `nvfp4` KV keeps hot routed experts resident inside `10.74 GiB` Metal RAM, lifting `UD-IQ2_XXS` `+59.6%` over default Splash auto (`36.5 -> 58.3`) and letting `UD-IQ1_M` reach `73.0 tok/s` C=1 / `101.0` C=4 zero-swap.

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 153.0 GB/s, macOS 27.2.1)` — full 4-quant sweep (`UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_M`, `UD-Q2_K_XL`) under both zero-`sudo` (`11000M`) and optional `sudo` (`12800M`), all `3/3` and zero swap.
- **Zero-`sudo` Breakthroughs**: `UD-IQ2_XXS ctx32K nvfp4` hits **`1,681.8 PP@4K`** (`1.52x` M4 Pro 24GB!), `92.3 C=1` (`ple256` **`98.0`**), `84.6 TG@4K`, `80.4 TG@16K` (`55%` experts resident); `ctx16K int8` surges `C=4` `+64.6%` to **`126.1 tok/s`**; `UD-IQ1_M` hits **`120.2 C=1`** (beating M4 Pro 24GB `119.5`!) and **`151.7 C=4` @ 1M**; and M6 unlocks **Smooth 2.8-bit `UD-Q2_K_XL`** (`46.8 C=1 / 44.5 TG@4K / 40.2 TG@16K`, `+86.5%` vs stock auto `25.1`).
- **Expert Residency Boost (`sudo` Contrast)**: Raising `iogpu.wired_limit_mb=13824` (`12800M`) increases resident routed experts from `55% -> 76%` (`UD-IQ2_XXS`) and `34% -> 48%` (`UD-Q2_K_XL`), lifting `UD-IQ2_XXS` to **`118.0 C=1 (+22.5%) / 102.6 TG@1K (+63.1%) / 102.3 TG@16K`**, `UD-IQ2_M` to **`77.0 C=1 (+40.0%) / 68.1 TG@4K (+54.0%)`**, and `UD-Q2_K_XL` to **`65.6 C=1 (+40.1%) / 59.0 TG@4K (+57.7%)`** at zero swap.

### Cross-macOS & M1/M2 Compatibility Companion Profiles (`macOS 14+` / `M1+`)

Because Splash requires **macOS 26.4+ & Apple M3+**, four bare-metal cold-cache verified zero-swap `llama.cpp` `compat` companion profiles (`min_macos: "14.0"`, `min_chip: "m1"`, `3/3` quality) are provided alongside Splash for Macs on macOS 14/15 or M1/M2:
- `24GB M4 Pro`: [`m4-pro-24g-llamacpp-ud-iq3-xxs.yaml`](profiles/m4-pro-24g-llamacpp-ud-iq3-xxs.yaml) — `45.2 tok/s` TG / `485.6` PP@4K (`18.93 GB` Wired, `Smooth`)
- `24GB M4`: [`m4-24g-llamacpp-ud-q2-k-xl.yaml`](profiles/m4-24g-llamacpp-ud-q2-k-xl.yaml) — `29.1 tok/s` TG / `278.3` PP@4K (`17.79 GB` Wired, `Usable`)
- `16GB M4`: [`m4-16g-llamacpp-ud-iq1-m.yaml`](profiles/m4-16g-llamacpp-ud-iq1-m.yaml) — `34.2 tok/s` TG / `284.1` PP@4K (`12.0 GB` Wired, `Smooth`)
- `16GB M6`: [`m6-16g-llamacpp-ud-iq1-m.yaml`](profiles/m6-16g-llamacpp-ud-iq1-m.yaml) — `52.4 tok/s` TG / `717.5` PP@4K (`12.76 GB` Wired, `Smooth`)

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Zero-Sudo `27800M` 100% Expert Residency Cliff (`m4-max-36g-splash-ud-q4-k-xl-27800m.yaml`)**: Tuning `Splash v1.8.0 --max-memory` from `26500M` to `27800M` (inside stock `28.08 GiB` Metal cap) flips `UD-Q4_K_XL` from `95%` to **`100%` routed-expert residency (`20,449 MiB`)** plus full `1M` context window, surging `C=1` **`+22.9%` (`113.4 -> 139.3 tok/s`, `2.24x` llama.cpp `62.3`)**, `PP@4K 1,533.2`, and `C=4 252.9–259.0` (`RadixArk` draft hits `145.7 TG@1K / 132.1 TG@16K`) zero-swap. Compact `UD-IQ3_XXS` saves `6.5 GB` Wired (`24.36 GB`) at `144.3 TG@1K / 254.3–260.1 C=4`.
- **Optional `sudo 32 GiB` (`31800M`) 5-bit Unlock (`m4-max-36g-splash-ud-q5-k-xl-sudo.yaml`)**: Flips `UD-Q5_K_XL` from `88%` streaming (`105.9 C=1 / 171.8 C=4` at zero-sudo `27800M`) to **`100%` resident**, jumping `C=1` **`+22.5%` (`129.7`)**, `C=4` **`+39.7%` (`239.9`)**, and `TG@16K` **`+33.6%` (`126.9`)** zero-swap.
- **Negative Ablations**: `oMLX` `oQ4e-mtp` with external DFlash2 swapped `58K–99K` pages (only built-in `MTP5` ran zero-swap at `120.1 C=1 / 151.7 C=4`); manual `--ple-memory 4G` regressed `Splash` `C=4` from `252.9 -> 134.1` (`-47%`, keep `--ple-memory auto`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Daily Best (`m1-max-64g-oq4h-fp16-ple-dflash2.yaml`)**: `oQ4h-mtp` (Trellis v2, loads cleanly without `trust_remote_code` unlike `oQ4e-mtp`) + Apple7 FP16 cast + **PLE SSD offload** slashes Wired RAM `-12.2 GB` (`41.97 -> 29.77 GB`, eliminating `35K` swapouts) and lifts **`PP@4K 482.8 -> 694.0 (+43.7%)`**, **`C1 = 74.2` (`1.97x` llama.cpp `37.7`)**, **`TG@4K = 56.3`**, and **`TG@64K = 45.8`** (`sw=0`, `Q=3/3`).
- **Concurrency & 8-Bit Companions**: Single-step `oQ4h-FP16 + PLE offload` delivers **`C4 = 92.3 tok/s` (`2.45x` llama.cpp)** in `27.83 GB` Wired; near-lossless **`oQ8h + PLE offload + DFlash2`** fits strictly zero-swap in `44.07 GB` Wired (`C1=57.0, TG@32K=44.8, C4=62.2`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **Zero-Sudo Full 4-Bit & 64K 3-Bit (`m2-max-32g-oq4h-bf16-ple-ss.yaml` / `m2-max-32g-3bit-fp16-ple-dflash2.yaml`)**: Under macOS's `24.96 GiB` default cap, `oQ4h BF16 + PLE SSD offload` stays strictly zero-swap at **`C1=63.3 / TG@32K=52.7 / C4=96.5`** (`28.30 GB`, `1.23x` `llama.cpp UD-IQ4_XS` `51.5`), while `MLX 3-bit FP16 + DFlash2` saves `3.7 GB` (`24.58 GB`) and verifies full **64K zero-swap** (`794.8 PP@4K / 52.7 TG@64K`).
- **Sudo 28G Cliff Flip — Built-In MTP5 Beats External DFlash2 (`m2-max-32g-oq4h-fp16-ple-mtp5-sudo.yaml`)**: Raising `iogpu.wired_limit_mb=28672` unlocks zero-swap `oQ4h-FP16` across full 64K: zero-extra-RAM **built-in MTP5** jumps **`+33.0%`** to **`84.2 C1 / 75.9 TG@4K / 56.4 TG@64K / 771.2 PP@4K`** (`31.37 GB, sw=0`), while single-step hits **`C4=106.0`** (`29.82 GB, sw=0`). External RadixArk/incoai DFlash2 drafters still trigger `8.6K–15.2K` swaps on 32GB and are excluded.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, 170 GB/s, Zero-Sudo)

- **64K Daily Champion (`m6-32g-splash-ud-iq4-xs-int8-64k.yaml`)**: `Splash 1.9.0` + `incoai/Qwen4-35B-A3B-DFlash2` + `INT8 KV` + `--ple-cache-limit 256M` delivers **`118.57 avg / 155.59 peak / 1,922.85 PP@4K (+25.4% vs 32C M4 Max 36GB!) / 127.17 TG@32K / 105.07 TG@64K / 217.43 C=4`** (`27.15 GB` Wired, `0` swap, `2.73x` Stock `llama.cpp 43.49`, `1.88x` M2 Max 32GB).
- **3-Bit Speed-Max & Zero-Sudo 5-Bit Unlock**: `UD-IQ3_XXS + NVFP4 KV` hits **`119.00 avg / 177.83 peak / 125.92 TG@64K / 218.09 C=4`** in `24.24 GB` Wired; leveraged by M6 32GB's `6.28 GB/s` uncached NVMe streaming, **`UD-Q5_K_XL` unlocks zero-sudo 5-bit at `82.10 avg / 111.67 peak / 85.86 TG@32K`** (`27.15 GB`, `+30%` faster than M2 Max 32GB 4-bit!).
- **Negative Ablations**: `oMLX 0.8.7` running `oQ4h-mtp` + PLE SSD offload triggers `104K–184K` swapouts (`57.6–58.3 tok/s`) on zero-sudo 32GB; `Splash 1.9.0` rejects v1 `omlx_oqh` weights (`requires version 2`).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **64K Lossless BF16 KV Champion (`m4-max-128g-splash-ud-iq4-xs-bf16-64k`)**: `Splash 1.9.1` (`--weights original --kv-format bf16 --ple-memory auto`) hits **`214.33` avg / `288.68` peak / `2,034.4` PP@4K / `267.04` TG@64K / `322.29` C=4** (`30.28 GB` Wired, `0` swap, `2.77x` Stock llama.cpp, `+32.9%` vs `oMLX 0.8.8` `161.23` avg). On 546 GB/s M4 Max, `--ple-memory auto` beats forcing `--ple-memory 16G` (`212.4` vs `202.9` screening, saving `-11.7 GB` Wired) and 4-bit beats 3-bit `UD-IQ3_XXS` (`199.8`) due to the dequant ALU floor.
- **Concurrency & 8-Bit Companions**: `UD-Q4_K_XL` pushes Batch-4 to **`385.98` tok/s** (`198.56` avg, `34.42 GB`); near-lossless 8-bit `UD-Q8_K_XL` sustains **`167.63` avg / `223.40` peak / `318.19` C=4** (`49.52 GB`, faster than 4-bit oMLX!).
### Apple M6 24GB Bare-Metal Verification (E-014 · 12C NAX / Full 170 GB/s / Zero-Sudo)

- **24GB KV-Quantization Inversion Law (`m6-24g-splash-ud-iq4-xs-nvfp4-64k`)**: Unlike 32GB (where INT8 KV wins), inside 24GB's tight `16800M` pool `--kv-format nvfp4` reclaims KV footprint for resident MoE expert caching and beats INT8 KV by **`+5.0%` to `+15.1%`** across every quant (`UD-IQ4_XS` 64K **`95.75 avg / 135.30 peak / 1,576.3 PP@4K / 107.63 TG@64K / 125.63 C=4`**, `2.18x` Stock llama.cpp, `73.6%` of `170 GB/s`, `19.13 GB` Wired zero-swap).
- **3-Bit & 2-Bit 64K Zero-Swap Companions**: `UD-IQ3_XXS` hits **`108.24 avg / 147.66 peak / 175.24 C=4`** (`+7.4%` vs INT8 KV), and `UD-Q2_K_XL` hits **`119.51 avg / 159.64 peak / 116.93 TG@64K / 211.86 C=4`** (`+15.1%` vs INT8 KV, `2.73x` Stock) strictly zero-swap (`llama.cpp` `UD-IQ3_XXS` swaps `19,704` pages).

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, Full 1M Context Zero-Sudo)

- **Full-1M Lossless-KV Champion (`m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m`)**: `Splash 1.9.1` `UD-Q4_K_XL` + `incoai` DFlash2 + lossless BF16 KV delivers **`393.07` avg (`1.81x` Stock) / `523.36` peak / `11,288.5` PP@4K / `316.82` TG@1M / `873.06` C=4** (`69.5 ms` warm TTFT, `79.91 GB` Wired, `0` swap, `714.5 GB/s` effective = `58.2%` of `1,228 GB/s` Roofline; M=1 sparse MoE gather bound).
- **Low-RAM 1M, 8-Bit & Open-Source oMLX Companions**: `NVFP4 KV` slashes peak Wired **`-30.65 GB`** (`79.91 -> 49.26 GB`) while sustaining **`388.52` avg / `332.98` TG@1M / `821.69` C=4**; near-lossless 8-bit `UD-Q8_K_XL` sustains **`254.54` avg / `245.71` TG@512K / `531.63` C=4** (`73.30 GB`); pure open-source `oMLX 0.8.8` `oQ4e-MTP + DFlash2` runs **`306.80` avg / `11,667.9` PP@4K / `421.87` C=4** up to 512K (`70.12 GB`).
