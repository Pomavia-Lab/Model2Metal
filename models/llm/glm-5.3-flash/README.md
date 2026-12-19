# GLM-5.3-Flash — Apple Silicon Battle-Report Datasheet

> **Slug**: `glm-5.3-flash` · **Modality**: LLM / VLM · **Architecture**: `320B MoE (18B active, KDA + MTP)` · **Upstream**: `mlx-community/GLM-5.3-Flash-MLX-4bit-MTP` · **License**: `MIT` · **Min Unified Memory**: **`256 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/glm-5.3-flash/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`256 GB` Unified Memory** minimum · `1` verified profiles across `1` Mac tiers (`M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M5 Ultra / 256GB [**168.1 tok/s**](profiles/m5-ultra-256g-4bit-mtp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy glm-5.3-flash --dry-run
m2m deploy glm-5.3-flash
m2m run glm-5.3-flash
m2m verify glm-5.3-flash
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/glm-5.3-flash/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/glm-5.3-flash/attribution-waterfall-light.svg" />
    <img alt="GLM-5.3-Flash Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/glm-5.3-flash/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/glm-5.3-flash/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/glm-5.3-flash/pareto-and-context-light.svg" />
    <img alt="GLM-5.3-Flash Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/glm-5.3-flash/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`1` active verified profiles** across **`1` Apple Silicon tiers** · Min Unified Memory: **`256 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `4-bit` | oMLX 0.8.3 · `MLX 4-bit` | **168.1** `v1 (peak)` | **2,374.0** (@4K) | — | 195.9 GB | **2.36× vs Stock** · `+41% Pure Opt` | `75.6%` | <a id="result-82f8aa4e879abe7566b49058"></a>⭐ [`m5-ultra-256g-4bit-mtp`](profiles/m5-ultra-256g-4bit-mtp.yaml) · [Result](https://model2metal.dev/models/glm-5.3-flash/?utm_source=github&utm_medium=model_readme#result-82f8aa4e879abe7566b49058) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `mlx-4bit` | `4-bit` | `MLX 4-bit` | `3.935` | `1.589` | `93.8%` | `95.0%` | `0.0%` | `PASS` |

| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `tq8_kv` | `kv_quant` | `0.0000` | `100.0%` | `100.0%` | `PASS` | oMLX TurboQuant 8-bit KV cache verified on 320B GLM-5.3-Flash on M5 Ultra 256GB (100%/100% 16K/32K 3-Needle). |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Pure-RAM + `MTP5` + `TQ8` delivers **`2,374 tok/s`** prefill (+136%), **`168.1 tok/s`** peak decode, and **`155.9 tok/s`** at 128K context (`195.9 GB` peak wired).

### E-002 Version-Pinning Warning — DO NOT Upgrade to `oMLX 0.8.6rc1` (2026-12-08)

- **Critical Negative Ablation**: Controlled cold-cache testing on `oMLX 0.8.6rc1` (across `BF16 KV`, `TQ8`, `MTP5`, and `MTP7`) showed a severe **-38.0% decode regression** (`168.1 -> 104.4 tok/s` C=1, `Batch-4 78.0`, `3/3` quality passed).
- **Mandatory Pin**: Keep `GLM-5.3-Flash-MLX-4bit-MTP` pinned to **`oMLX 0.8.3`** until upstream fixes the `0.8.6rc1` decode regression.
