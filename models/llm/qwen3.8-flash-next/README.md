# Qwen3.8-Flash-Next — Apple Silicon Battle-Report Datasheet

> **Slug**: `qwen3.8-flash-next` · **Modality**: LLM / VLM · **Architecture**: `180B Hybrid (125B MoE + 51B N-gram + 4B MTP, 6B active)` · **Upstream**: `mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp` · **License**: `Apache-2.0` · **Min Unified Memory**: **`64 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`64 GB` Unified Memory** minimum · `5` verified profiles across `2` Mac tiers (`M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M1 Max (24-core GPU) / 64GB [**24.4 tok/s**](profiles/m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml) → M5 Ultra / 256GB [**145.5 tok/s**](profiles/m5-ultra-256g-oq8e-mtp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy qwen3.8-flash-next --dry-run
m2m deploy qwen3.8-flash-next
m2m run qwen3.8-flash-next
m2m verify qwen3.8-flash-next
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.8-flash-next/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.8-flash-next/attribution-waterfall-light.svg" />
    <img alt="Qwen3.8-Flash-Next Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/qwen3.8-flash-next/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen3.8-flash-next/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen3.8-flash-next/pareto-and-context-light.svg" />
    <img alt="Qwen3.8-Flash-Next Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/qwen3.8-flash-next/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`10` active verified profiles** across **`4` Apple Silicon tiers** · Min Unified Memory: **`64 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `8-bit` | oMLX 0.8.6rc1 · `oQ8e-MTP` | **145.5** `v1 (peak)` | **5,069.0** (@4K) | — | 209.8 GB | **3.48× vs Stock** · `+9% Pure Opt` | `46.9%` | <a id="result-8c4e8aa7bb6e89152d8f95ea"></a>⭐ [`m5-ultra-256g-oq8e-mtp`](profiles/m5-ultra-256g-oq8e-mtp.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-8c4e8aa7bb6e89152d8f95ea) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Splash 1.9.1 · `GGUF UD-Q4_K_XL` | **109.3** `v2 (5-task avg)` | **985.8** (@4K) | `4.24s` | 94.7 GB | **2.56× vs Stock** · `+22% Pure Opt` | `36.4%` | <a id="result-57b7ee1d6440712a36873a3e"></a>⭐ [`m4-max-128g-splash-ud-q4-k-xl-bf16-64k`](profiles/m4-max-128g-splash-ud-q4-k-xl-bf16-64k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-57b7ee1d6440712a36873a3e) |
| M5 Ultra / 96GB | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **218.8** `v2 (5-task avg)` | **5,551.0** (@4K) | `0.75s` | 83.7 GB | **3.29× vs Stock** · `+186% Pure Opt` | `43.3%` | <a id="result-0b8b89020d74cd6faa4a2679"></a>⭐ [`m5-ultra-96g-splash-ud-iq4-xs-bf16-128k`](profiles/m5-ultra-96g-splash-ud-iq4-xs-bf16-128k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-0b8b89020d74cd6faa4a2679) |
| M5 Ultra / 96GB | `2-bit` | Splash 1.9.1 · `GGUF UD-Q2_K_XL` | **231.7** `v2 (5-task avg)` | **5,477.9** (@4K) | `0.76s` | 76.2 GB | **3.48× vs Stock** | `34.1%` | <a id="result-5b6e04cc7d85b051ec1d42a5"></a>[`m5-ultra-96g-splash-ud-q2-k-xl-bf16-256k`](profiles/m5-ultra-96g-splash-ud-q2-k-xl-bf16-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-5b6e04cc7d85b051ec1d42a5) |
| M5 Ultra / 96GB `sudo` | `4-bit` | Splash 1.9.1 · `GGUF UD-IQ4_XS` | **223.5** `v2 (5-task avg)` | **5,553.3** (@4K) | `0.75s` | 90.3 GB | **3.36× vs Stock** · `+2% Pure Opt` | `44.2%` | <a id="result-ce563479bada237de7623077"></a>[`m5-ultra-96g-splash-ud-iq4-xs-bf16-256k-sudo`](profiles/m5-ultra-96g-splash-ud-iq4-xs-bf16-256k-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-ce563479bada237de7623077) |
| M5 Ultra / 96GB | `3-bit` | Splash 1.9.1 · `GGUF UD-Q3_K_XL` | **220.2** `v2 (5-task avg)` | **5,285.2** (@4K) | `0.79s` | 86.5 GB | **3.31× vs Stock** | `39.5%` | <a id="result-c855e175c04b5bed7ba3324d"></a>[`m5-ultra-96g-splash-ud-q3-k-xl-bf16-256k`](profiles/m5-ultra-96g-splash-ud-q3-k-xl-bf16-256k.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-c855e175c04b5bed7ba3324d) |
| M1 Max (24-core GPU) / 64GB | `2-bit` | llama.cpp b13171 · `GGUF UD-Q2_K_XL` | **24.4** `v1.1 (avg)` | **226.0** (@4K) | `18.71s` | 56.2 GB | **1.08× vs Stock** · `+8% Pure Opt` | `21.0%` | <a id="result-d1a259427239e221b699bdcf"></a>⭐ [`m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2`](profiles/m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-d1a259427239e221b699bdcf) |
| M1 Max (24-core GPU) / 64GB | `2-bit` | llama.cpp b13171 · `GGUF UD-IQ2_XS` | **23.7** `v1.1 (avg)` | **226.1** (@4K) | `18.90s` | 52.4 GB | **1.05× vs Stock** | `18.5%` | <a id="result-383e0ce3c6eef39aac8d8c75"></a>[`m1-max-64g-llamacpp-ud-iq2-xs-ple-dflash2`](profiles/m1-max-64g-llamacpp-ud-iq2-xs-ple-dflash2.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-383e0ce3c6eef39aac8d8c75) |
| M1 Max (24-core GPU) / 64GB | `2-bit` | llama.cpp b13171 · `GGUF UD-Q2_0` | **22.7** `v1.1 (avg)` | **226.0** (@4K) | `19.08s` | 46.3 GB | **1.00× vs Stock** · `+1% Pure Opt` | `24.1%` | <a id="result-62fc47690db1252515fffb49"></a>[`m1-max-64g-llamacpp-ud-q2-0-ple-c4`](profiles/m1-max-64g-llamacpp-ud-q2-0-ple-c4.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-62fc47690db1252515fffb49) |
| M1 Max (24-core GPU) / 64GB `sudo` | `3-bit` | llama.cpp b13171 · `GGUF UD-IQ3_XXS` | **22.5** `v1.1 (avg)` | **228.0** (@4K) | `18.27s` | 59.0 GB | **1.00× vs Stock** | `30.1%` | <a id="result-f9b30dab3b643c5e82c462ca"></a>[`m1-max-64g-llamacpp-ud-iq3-xxs-ple-sudo`](profiles/m1-max-64g-llamacpp-ud-iq3-xxs-ple-sudo.yaml) · [Result](https://model2metal.dev/models/qwen3.8-flash-next/?utm_source=github&utm_medium=model_readme#result-f9b30dab3b643c5e82c462ca) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `oq8e-mtp` | `8-bit` | `oQ8e-MTP` | `3.787` (`KLD 0.000`) | `1.589` (`KLD 0.000`) | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `q3` | `3-bit` | `UD-IQ3_XXS` | `4.939` (`KLD 0.308`) | `1.730` (`KLD 0.117`) | `87.5%` | — | `0.0%` | `PASS` |
| `q2` | `2-bit` | `2-bit` | `5.039` (`KLD 0.306`) | `1.742` (`KLD 0.102`) | `93.8%` | — | `0.0%` | `PASS` |
| `ud-iq4-xs` | `4-bit` | `GGUF UD-IQ4_XS` | `3.147` | `1.522` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `ud-q3-k-xl` | `3-bit` | `GGUF UD-Q3_K_XL` | `3.210` | `1.540` | `100.0%` | `100.0%` | `0.0%` | `PASS` |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `tq8_kv` | `kv_quant` | `0.0039` | `100.0%` | `100.0%` | `PASS` | oMLX TurboQuant 8-bit KV cache verified on 180B Qwen3.8-Flash-Next on M5 Ultra 256GB (KLD delta 0.0039 + 100%/100% 16K/32K 3-Needle). |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Engine**: `oMLX 0.8.6rc1` (`mlx 0.32.5`) · **Date**: `2026-12-07`

### Core Takeaway

On 256 GB M5 Ultra, choose **`oQ8e-mtp` (8-bit, `group_size=64`, 195 GB)** over 6-bit (`oQ6e`): 8-bit `gs=64` satisfies M5's `QxA8` hardware dispatch (`bits ∈ {4,5,8}, gs=64`) while giving near-lossless precision.

Upgrading from `oMLX 0.8.3` to **`oMLX 0.8.6rc1`** (where the legacy `qwen4_gdn_decode_wide_proj` flag was merged into the built-in default path via `#5921`) unlocks substantial prefill & concurrency gains:

### Controlled Upgrade Ablation (`0.8.3` vs `0.8.6rc1`, M5 Ultra 256 GB)

| Metric | `oMLX 0.8.3` (`WideProj` flag) | **`oMLX 0.8.6rc1` (`#5921` built-in)** | Delta |
|---|---:|---:|---:|
| `PP@32K` | 5,693.0 tok/s | **6,181.7 tok/s** | **`+8.6%`** |
| `PP@64K` | 5,525.0 tok/s | **6,117.8 tok/s** | **`+10.7%`** |
| `TG C=1` Peak | 138.5 tok/s *(synth)* | **133.0 tok/s** *(126.0 E2E)* | `-4.0%` |
| `TG@64K` | — | **88.8 tok/s** | Verified |
| `TG C=2@16K` | — | **96.2 tok/s** | Verified |
| `Batch-2` | — | **97.8 tok/s** | Verified |
| `Batch-4` Aggregate | 122.1 tok/s | **157.1 tok/s** | **`+28.7%`** |
| Peak Wired RAM | 212.9 GB | **210.3 GB** | **`-2.6 GB`** |
| Quality Gate | 3/3 PASS | **3/3 PASS** | Zero degradation |

### Roofline & Explicit Trade-off Notes

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**: `active_gb = 8.00 GB` (`4.57` GDN/dense + `2.51` routed `10/512` + `0.92` MTP), `mtp_mult = 2.02`: `eff_bw = (133.0 * 8.00) / 2.02 = 526.7 GB/s` (`eta_BW = 42.9%`, `kernel_bottleneck` due to `10/512` fine-grained scatter + `57.6 GB` PLE lookup).
2. **Transparent 4D Trade-off**: Upgrading to `0.8.6rc1` trades `-4.0%` single-stream `C=1` decode (`138.5 → 133.0 tok/s`) for **`+28.7%` Batch-4 throughput (`122.1 → 157.1 tok/s`)**, **`+8.6%` to `+10.7%` long-prompt Prefill (`>6,100 tok/s` up to 64K)**, and **`-2.6 GB` lower peak Wired RAM (`210.3 GB`)**, making it strictly stronger for agentic / multi-session / long-context deployments.
3. **Configuration Hygiene**: Remove the deprecated `qwen4_gdn_decode_wide_proj` flag on `oMLX >= 0.8.6` (now always-on via `#5921`). Keep `ple_ssd_offload = false` on 256 GB Macs (only use PLE-SSD on 192 GB Macs to save 53.6 GB RAM).

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **Law 03 Confirmed (Disable `TQ8` -> Lossless `BF16 KV`)**: Turning `turboquant_kv_enabled=false` on `oMLX 0.8.6rc1 + omlx_kv_roll_fix.py + MTP5` lifts `C=1` from `133.0` (`E-001 TQ8`) to **`145.5 tok/s`** (+9.4%, +5.0% vs `0.8.3` `138.5`), Admin `Batch-4` to **`184.2`** (+50.9% vs `0.8.3`; real `C=4 187.1`), and `TG@64K` to **`121.1`** (+36.4% vs `88.8`) in `191.1-209.8 GB` Wired (`3/3` passed).
- **Negative Ablation (`qwen4_exp` DFlash2 Hook)**: Hooking `incoai/Qwen3.8-Flash-Next-DFlash2` (`block=8`) succeeded functionally but acceptance capped at `50%-65%` (`107.7 tok/s` C=1) due to `hyper_connection_mixer` vs trained 4-stream mean mismatch. Keep lossless `BF16 KV + MTP5`.

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · World-First `128 GB -> 64 GB` Smooth Unlock!)

- **Zero-Sudo Smooth Champion (`m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml`, `min_ram_gb: 128 -> 64`)**: Offloading ONLY the single `27 GiB` 51.2B N-gram tensor (`-ot 'per_layer_token_embd\.weight=CPU'`) on `llama.cpp b13171` keeps 100% of the 125B MoE in Metal GPU RAM with zero swap: **`UD-Q2_K_XL + incoai DFlash2 Q4`** hits **`TG@4K = 32.6`**, **`TG@32K = 30.0`**, **`PP@4K = 226.0`** (`W=56.16 GB, sw=0, Q=3/3`, Smooth `>=30 tok/s`!).
- **Compact & Dual-State `sudo 58 GiB` Cliff**: Zero-sudo `UD-IQ2_XS + DFlash2` sustains `TG@32K = 32.4` in `52.38 GB`; `UD-Q2_0 -np 4` serves **`C4 = 41.0 tok/s`** in `46.29 GB`. Under `sudo sysctl -w iogpu.wired_limit_mb=59392` (`58.00 GiB`), **`UD-IQ3_XXS` (3.1-bpw, single-step FP16 KV)** crosses the `51.84 GiB` zero-sudo crash cliff cleanly zero-swap (`C1=22.5, TG@32K=21.6, PP@4K=228.0, W=58.95 GB`; adding DFlash2 triggers `51K` swapouts at `60.01 GB` and is excluded).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, 546 GB/s, Zero-Sudo)

- **180B Hybrid Zero-Sudo Flagship (`m4-max-128g-splash-ud-q4-k-xl-bf16-64k`)**: `Splash 1.9.1` `UD-Q4_K_XL` + lossless BF16 KV/State keeps the 125B MoE trunk 100% GPU-resident with 5.0 GB/s NVMe N-gram streaming: **`109.33` avg (`2.56x` Stock `42.72`, `+22.0%` vs oMLX `89.65`) / `153.35` peak / `985.8` PP@4K / `138.25` TG@64K / `187.23` C=4** (`94.67 GB` Wired, `0` swap, `3/3` pass, `0.0%` loop). Negative ablations: `Splash MLX 4-bit` hit `125.0` avg but failed `1/3` smoke; 5-bit `UD-Q5_K_XL` ran `99.53` avg @ 32K in `112.12 GB`.

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 1,228 GB/s, Zero-Sudo)

- **180B Hybrid 4-Bit Zero-Sudo 128K Flagship (`m5-ultra-96g-splash-ud-iq4-xs-bf16-128k`)**: `Splash 1.9.1` `UD-IQ4_XS` + NVMe PLE streaming + lossless BF16 KV achieves **`218.83` avg (`3.29x` Stock llama.cpp, `2.00x` M4 Max 128GB!) / `291.06` peak / `5,551.0` PP@4K / `401.2` TG@128K / `444.4` C=4** (`83.66 GB` peak Wired, `0` swap, Gate 2 real-file audit **100.0% HumanEval [16/16] / 100.0% GSM8K [20/20] / 0.0% loop**). Optional `sudo 86 GiB` companion unlocks native **256K** (`223.54` avg / `396.6` TG@256K / `479.8` C=4).
- **Zero-Sudo Native 256K Companions & Negative Ablations**: `UD-Q3_K_XL` delivers full zero-sudo **256K** at **`220.21` avg / `403.0` TG@256K / `476.0` C=4** (`86.52 GB`, Gate 2 **100%/100%**); `UD-Q2_K_XL` reaches **`231.74` avg / `401.7` TG@256K / `499.7` C=4** in only `76.23 GB`. Negative ablations: `llama.cpp` CPU PLE offload + DFlash2 (`76.54 avg`) triggers `6,368` swaps (`Splash` is `2.86x` faster zero-swap); `UD-Q4_K_XL` (`105 GB`) triggers `96,260` swaps even under `sudo 86 GiB`, pinning `UD-IQ4_XS` as the 96 GB 4-bit ceiling.
