# DeepSeek-V4.1-Flash — Apple Silicon Battle-Report Datasheet

> **Slug**: `deepseek-v4.1-flash` · **Modality**: LLM / VLM · **Architecture**: `552B MoE (MLA + Engram + MTP)` · **Upstream**: `mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp` · **License**: `MIT` · **Min Unified Memory**: **`256 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/deepseek-v4.1-flash/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`256 GB` Unified Memory** minimum · `2` verified profiles across `1` Mac tiers (`M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M5 Ultra / 256GB [**108.2 tok/s**](profiles/m5-ultra-256g-oq25e-mtp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy deepseek-v4.1-flash --dry-run
m2m deploy deepseek-v4.1-flash
m2m run deepseek-v4.1-flash
m2m verify deepseek-v4.1-flash
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/deepseek-v4.1-flash/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/deepseek-v4.1-flash/attribution-waterfall-light.svg" />
    <img alt="DeepSeek-V4.1-Flash Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/deepseek-v4.1-flash/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/deepseek-v4.1-flash/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/deepseek-v4.1-flash/pareto-and-context-light.svg" />
    <img alt="DeepSeek-V4.1-Flash Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/deepseek-v4.1-flash/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`2` active verified profiles** across **`1` Apple Silicon tiers** · Min Unified Memory: **`256 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `2-bit` | oMLX 0.8.3 · `oQ2.5e-MTP` | **108.2** `v1 (peak)` | **1,547.0** (@4K) | — | 223.0 GB | **1.97× vs Stock** · `+28% Pure Opt` | `75.4%` | <a id="result-f84178208ba269943bb7c517"></a>⭐ [`m5-ultra-256g-oq25e-mtp`](profiles/m5-ultra-256g-oq25e-mtp.yaml) · [Result](https://model2metal.dev/models/deepseek-v4.1-flash/?utm_source=github&utm_medium=model_readme#result-f84178208ba269943bb7c517) |
| M5 Ultra / 256GB `sudo` | `8-bit` | oMLX 0.8.3 · `FP8` | **31.2** `v1 (peak)` | **602.8** (@4K) | — | 220.8 GB | **3.95× vs Stock** | `96.2%` | <a id="result-bfcf134a3871026243224294"></a>[`m5-ultra-256g-fp8-double-hybrid`](profiles/m5-ultra-256g-fp8-double-hybrid.yaml) · [Result](https://model2metal.dev/models/deepseek-v4.1-flash/?utm_source=github&utm_medium=model_readme#result-bfcf134a3871026243224294) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `oq25e-mtp` | `2-bit` | `oQ2.5e-MTP` | — | — | `93.8%` | `100.0%` | `0.0%` | `PASS` |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Two verified production paths on **256 GB Apple M5 Ultra**:
1. **Speed & Daily Driver (`oQ2.5e-mtp`, 319 GB)**: **3,252 tok/s PP@32K (+98%)** · **108.2 tok/s TG (+97%)** · 100% experts in unified memory, Engram table on SSD.
2. **Official Unquantized FP8 (`510.3 GB` Double-Hybrid)**: **1,024–1,031 tok/s PP@32K** · **26.6–31.2 tok/s TG (+395% vs baseline)** by combining Engram SSD offload (-213 GB) + 70% MoE residency + A8 + CED + MTP5.

### Winning Settings
- **Enable `CED Prefill` + `M5 QxA8 (min64)` + `MTP depth=5`**.
- **Disable TurboQuant KV** — MLA KV cache is already tiny (`TQ8` saves just 0.29 GB at 32K while costing 10–15% throughput).
- For **510 GB FP8**: turn ON `deepseek_v41_engram_ssd_offload=true` first so `moe-offload-fit` jumps from `5%` to `75%`, then pin `resident_fraction=0.70` (peaks at `220.8 GB`, safely below the `234.9 GB` guard).

### E-002 Version-Pinning Warning — Pin `oMLX 0.8.3` for Balanced Decode/Batch (2026-12-08)

- **Mixed / Negative Decode Ablation on `oMLX 0.8.6rc1`**: While `0.8.6rc1` (`CED + Q4A8 + Engram SSD + MTP5`) raised `PP@32K` `+16.0%` (`3,252 -> 3,773.8`) and `PP@64K` `+17.3%` (`2,153 -> 2,525.7`) with `TG@64K=107.1` (`3/3` passed), short coding decode (`68.1`, `MTP7 69.5`) and `Batch-4` (**`-39.0%`**, `99.3 -> 60.6 tok/s`) regressed significantly.
- **Recommendation**: Keep **`oMLX 0.8.3`** pinned as the primary profile.
