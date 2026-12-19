# Hy4-Flash (224B MoE + Engram) — Apple Silicon Battle-Report Datasheet

> **Slug**: `hy4-flash` · **Modality**: LLM / VLM · **Architecture**: `224B MoE + 64B Engram` · **Upstream**: `mlx-community/Hy4-flash-oQ4h-mtp` · **License**: `Open Weights` · **Min Unified Memory**: **`192 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`192 GB` Unified Memory** minimum · `1` verified profiles across `1` Mac tiers (`M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M5 Ultra / 256GB [**78.2 tok/s**](profiles/m5-ultra-256g-oq4h-mtp.yaml)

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

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`1` active verified profiles** across **`1` Apple Silicon tiers** · Min Unified Memory: **`192 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `4-bit` | oMLX 0.8.6rc1 (MTP5 + kv_roll Fix) · `oQ4h-MTP` | **78.2** `v1 (peak)` | **2,503.0** (@4K) | — | 143.5 GB | **1.69× vs Stock** · `+1% Pure Opt` | `39.8%` | <a id="result-11ca45b9b9c5502234715652"></a>⭐ [`m5-ultra-256g-oq4h-mtp`](profiles/m5-ultra-256g-oq4h-mtp.yaml) · [Result](https://model2metal.dev/models/hy4-flash/?utm_source=github&utm_medium=model_readme#result-11ca45b9b9c5502234715652) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `oq4h-mtp` | `4-bit` | `oQ4h-MTP` | `25.353` | `1.634` | `100.0%` | `100.0%` | `0.0%` | `PASS` |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Keep 100% in unified memory with `MTP5` and lossless BF16 KV: **`2,558 tok/s`** PP@16K (+67%), **`77.2 tok/s`** TG (`128K: 66.3 tok/s`), `149.8 GB` peak wired.

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **`oMLX 0.8.6rc1 + kv_roll fix + MTP5`**: Boosts `PP@16K-64K` by `+8.3%` to `+10.0%` (`2,790.8 / 2,765.4 / 2,733.4`), Admin `Batch-4` `+15.8%` (`57.0 -> 66.0`, real `C=4 88.7`), `C=1 78.2`, and cuts Wired RAM `149.8 -> 143.5 GB` (`3/3` passed). Negative ablation: `MTP7` dropped slightly to `74.7 tok/s`—keep `MTP5`.
