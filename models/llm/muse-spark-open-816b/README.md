# Muse-Spark-Open-816B-A42B — Apple Silicon Battle-Report Datasheet

> **Slug**: `muse-spark-open-816b` · **Modality**: LLM / VLM · **Architecture**: `820B MoE (42B active)` · **Upstream**: `unsloth/Muse-Spark-Open-816B-A42B-GGUF` · **License**: `Open Weights` · **Min Unified Memory**: **`256 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/muse-spark-open-816b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`256 GB` Unified Memory** minimum · `1` verified profiles across `1` Mac tiers (`M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M5 Ultra / 256GB [**30.5 tok/s**](profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy muse-spark-open-816b --dry-run
m2m deploy muse-spark-open-816b
m2m run muse-spark-open-816b
m2m verify muse-spark-open-816b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/muse-spark-open-816b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/muse-spark-open-816b/attribution-waterfall-light.svg" />
    <img alt="Muse-Spark-Open-816B-A42B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/muse-spark-open-816b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/muse-spark-open-816b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/muse-spark-open-816b/pareto-and-context-light.svg" />
    <img alt="Muse-Spark-Open-816B-A42B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/muse-spark-open-816b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`1` active verified profiles** across **`1` Apple Silicon tiers** · Min Unified Memory: **`256 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `2-bit` | llama.cpp b12991 · `GGUF UD-IQ2_XXS` | **30.5** `v1 (peak)` | **711.9** (@4K) | — | 226.0 GB | **1.33× vs Stock** · `+3% Pure Opt` | `36.8%` | <a id="result-8b67d65b3d13c59b873123f5"></a>⭐ [`m5-ultra-256g-ud-iq2-xxs-llamacpp`](profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml) · [Result](https://model2metal.dev/models/muse-spark-open-816b/?utm_source=github&utm_medium=model_readme#result-8b67d65b3d13c59b873123f5) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `ud-iq2-xxs` | `2-bit` | `UD-IQ2_XXS` | — | — | — | — | `0.0%` | `PASS` |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Fitting the 820B checkpoint 100% into 256 GB RAM with Unsloth `UD-IQ2_XXS` (`210.06 GiB`) beats 470 GB `Q4_K` SSD streaming by **~13×** (`30.53 tok/s` vs `~2 tok/s`, zero swap `0.4–0.5 MB/s` SSD even at 80K context!).

### Key Findings (13-Config Sweep on `llama.cpp b12991`)
1. **`-b 8192 -ub 8192` + lossless `-ctk f16`**: Lifts PP@4K **+32.6%** (`536.7 → 711.9 tok/s`) and beats `q8_0` KV by `+7.6%` at 16K thanks to Metal 4 `fa_tensor`.
2. **Always use `-lm mmap`**: `none` and `dio` thrash 210 GiB off NVMe (`8.1 GB/s`) with zero inference gain.
3. **Avoid `--temp 0` thinking loop**: Use `temp=0.6, top_p=0.95, min_p=0.01, presence_penalty=0.5` — passed **6/6** hard reasoning benchmarks (LRU trace, 12-ball balance, 3-box fruit logic).
