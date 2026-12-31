# Hy4-Flash (224B MoE + Engram) — Apple Silicon Battle-Report Datasheet

> **Slug**: `hy4-flash` · **Modality**: LLM / VLM · **Architecture**: `224B MoE + 64B Engram` · **Upstream**: `mlx-community/Hy4-flash-oQ4h-mtp` · **License**: `Open Weights` · **Min Unified Memory**: **`96 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`96 GB` Unified Memory** minimum · `4` verified profiles across `3` Mac tiers (`M5 Ultra (80-core GPU) / 96GB`, `M4 Max (40-core GPU) / 128GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M4 Max (40-core GPU) / 128GB [**44.8 tok/s**](profiles/m4-max-128g-llamacpp-q4-k-m-mtp2-64k.yaml) → M5 Ultra / 256GB [**78.2 tok/s**](profiles/m5-ultra-256g-oq4h-mtp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy hy4-flash --dry-run
m2m deploy hy4-flash
m2m run hy4-flash
m2m verify hy4-flash
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/hy4-flash/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/hy4-flash/attribution-waterfall-light.svg" />
    <img alt="Hy4-Flash (224B MoE + Engram) Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/hy4-flash/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/hy4-flash/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/hy4-flash/pareto-and-context-light.svg" />
    <img alt="Hy4-Flash (224B MoE + Engram) Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/hy4-flash/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`4` active verified profiles** across **`3` Apple Silicon tiers** · Min Unified Memory: **`96 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 (MTP5 + kv_roll Fix) · `oQ4h-MTP` | **78.2** `v1 (peak)` | **2,503.0** (@4K) | — | 143.5 GB | **1.69× vs Stock** · `+1% Pure Opt` | `39.8%` | <a id="result-11ca45b9b9c5502234715652"></a>⭐ [`m5-ultra-256g-oq4h-mtp`](profiles/m5-ultra-256g-oq4h-mtp.yaml) · [Result](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme#result-11ca45b9b9c5502234715652) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | llama.cpp + … · `GGUF Q4_K_M` | **44.8** `v2 (5-task avg)` | **313.5** (@4K) | `13.21s` | 108.9 GB | **1.62× vs Stock** · `+58% Pure Opt` | `53.4%` | <a id="result-0fa672325671aa1637a7da93"></a>⭐ [`m4-max-128g-llamacpp-q4-k-m-mtp2-64k`](profiles/m4-max-128g-llamacpp-q4-k-m-mtp2-64k.yaml) · [Result](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme#result-0fa672325671aa1637a7da93) |
| M5 Ultra / 96GB | `2-bit` | llama.cpp + … · `GGUF IQ2_AH` | **64.6** `v2 (5-task avg)` | **945.6** (@4K) | `4.34s` | 84.9 GB | **1.53× vs Stock** · `+50% Pure Opt` | `26.1%` | <a id="result-33e0fab7115ab89879607895"></a>⭐ [`m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k`](profiles/m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k.yaml) · [Result](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme#result-33e0fab7115ab89879607895) |
| M5 Ultra / 96GB `sudo` | `2-bit` | llama.cpp + … · `GGUF IQ2_AH` | **65.9** `v2 (5-task avg)` | **841.6** (@4K) | `4.88s` | 91.2 GB | **1.57× vs Stock** · `+2% Pure Opt` | `26.0%` | <a id="result-f6cf6aa880ee5c922ee06cd8"></a>[`m5-ultra-96g-llamacpp-iq2-ah-mtp2-256k-sudo`](profiles/m5-ultra-96g-llamacpp-iq2-ah-mtp2-256k-sudo.yaml) · [Result](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme#result-f6cf6aa880ee5c922ee06cd8) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `oq4h-mtp` | `4-bit` | `oQ4h-MTP` | `25.353` | `1.634` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
| `iq2-ah` | `2-bit` | `GGUF IQ2_AH` | `13.445` | `1.805` | `93.8%` | `100.0%` | `0.0%` | `PASS` |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Keep 100% in unified memory with `MTP5` and lossless BF16 KV: **`2,558 tok/s`** PP@16K (+67%), **`77.2 tok/s`** TG (`128K: 66.3 tok/s`), `149.8 GB` peak wired.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **`oMLX 0.8.6rc1 + kv_roll fix + MTP5`**: Boosts `PP@16K-64K` by `+8.3%` to `+10.0%` (`2,790.8 / 2,765.4 / 2,733.4`), Admin `Batch-4` `+15.8%` (`57.0 -> 66.0`, real `C=4 88.7`), `C=1 78.2`, and cuts Wired RAM `149.8 -> 143.5 GB` (`3/3` passed). Negative ablation: `MTP7` dropped slightly to `74.7 tok/s`—keep `MTP5`.

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · World-First `192 GB -> 128 GB` Zero-Sudo Smooth Unlock!)

- **288B Zero-Sudo Smooth Champion (`m4-max-128g-llamacpp-q4-k-m-mtp2-64k`, `min_ram_gb: 192 -> 128`)**: Built from `ggml-org/llama.cpp@2cbca389f515df455412dafa07e2b1359cc72a6d` + archived [`patches/hy4-flash-mac-minimal.patch`](patches/hy4-flash-mac-minimal.patch). Offloading the 64B Engram table to 5.0 GB/s NVMe keeps the entire 224B `Q4_K_M` MoE trunk + lossless F16 KV resident in **`108.88 GB` Wired (`0` swap, zero-sudo!)**, achieving **Smooth `44.77` avg (`1.62x` unfused AR `27.72`) / `48.06` peak / `313.5` PP@4K / `48.21` TG@64K / `63.86` C=4** (`3/3` pass, `0.0%` loop).
- **Stepwise & Quant Ablations**: Unfused MLA AR (`27.72`) -> Fused Metal MLA AR (`28.35`) -> External DFly K=4 (`42.85`, prose dips to `27.5`, C=4 requires `batch==ubatch`) -> Built-in MTP K=2 (**`44.77` avg / `63.86` C=4**). On 546 GB/s M4 Max, 4-bit `Q4_K_M` (`44.77`) outperforms both 3-bit `Q3_K` (`34.86`) and 2-bit `IQ2_AH` (`35.75`) by `+25–28%` due to non-uniform dequant ALU overhead.

### Apple M5 Ultra 96GB Historic Cross-Tier Unlock (E-016 · World-First `128 GB -> 96 GB` Zero-Sudo Smooth Unlock!)

- **288B Zero-Sudo 128K Smooth Champion (`m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k`, `min_ram_gb: 128 -> 96`)**: Running `AngelSlim/Hy4-flash-GGUF` `IQ2_AH` with 64B Engram NVMe offload, AngelSlim Fused Metal MLA, built-in MTP K=2, and lossless F16 KV hits **Smooth `64.58` avg (`1.53x` Stock AR `42.10`, `+44.2%` faster than M4 Max 128GB `Q4_K_M`!) / `71.14` peak / `945.6` PP@4K / `63.84` TG@128K / `114.43` C=4** (`84.88 GB` peak Wired, `0` swap, Gate 2 real-file audit **93.8% HumanEval [15/16] / 100.0% GSM8K [20/20] / 0.0% loop**). Roofline: `320.8 GB/s` effective (`26.1%` of `1,228 GB/s`, dequant ALU bound on non-uniform `IQ2_AH`).
- **Critical Memory Governance (`--cache-ram 0`) & Negative Ablations**: After keeping the 224B MoE trunk resident on 96 GB, llama.cpp's default 8 GiB prompt RAM cache forces `4,867 MiB` into the macOS compressor; adding `--cache-ram 0 --no-cache-idle-slots --fit off` slashes compressor pressure **`-81.1%`** to `918 MiB` with zero swap. Negative ablations: zero-`sudo` 256K drops to `53.93 avg` (`-16.5%`) near the `77.8 GiB` wired cap — resolved cleanly by optional `sudo 86 GiB` companion (`m5-ultra-96g-llamacpp-iq2-ah-mtp2-256k-sudo`, **`65.94 avg / 54.39 TG@256K / 111.36 C=4`**, `91.20 GB` peak Wired); external DFly draft head suffers `10.0%` loop at 64K and crashes at 128K -> stick to built-in MTP K=2.
