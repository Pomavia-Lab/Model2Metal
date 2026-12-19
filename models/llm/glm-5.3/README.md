# GLM-5.3 (753B MoE) — Apple Silicon Battle-Report Datasheet

> **Slug**: `glm-5.3` · **Modality**: LLM / VLM · **Architecture**: `753B MoE (78L, 256 experts, 40B active + NextN MTP)` · **Upstream**: `unsloth/GLM-5.3-GGUF` · **License**: `MIT` · **Min Unified Memory**: **`256 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/glm-5.3/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`256 GB` Unified Memory** minimum · `1` verified profiles across `1` Mac tiers (`M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M5 Ultra / 256GB [**46.8 tok/s**](profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy glm-5.3 --dry-run
m2m deploy glm-5.3
m2m run glm-5.3
m2m verify glm-5.3
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/glm-5.3/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/glm-5.3/attribution-waterfall-light.svg" />
    <img alt="GLM-5.3 (753B MoE) Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/glm-5.3/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/glm-5.3/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/glm-5.3/pareto-and-context-light.svg" />
    <img alt="GLM-5.3 (753B MoE) Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/glm-5.3/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`1` active verified profiles** across **`1` Apple Silicon tiers** · Min Unified Memory: **`256 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `2-bit` | llama.cpp b13056 · `GGUF UD-IQ2_M` | **46.8** `v1 (peak)` | **318.9** (@4K) | — | 252.8 GB | **31.2× vs Stock** · `+69% Pure Opt` | `39.6%` | <a id="result-a6a481242c526de0a7baf185"></a>⭐ [`m5-ultra-256g-ud-iq2-m-mtp-llamacpp`](profiles/m5-ultra-256g-ud-iq2-m-mtp-llamacpp.yaml) · [Result](https://model2metal.dev/models/glm-5.3/?utm_source=github&utm_medium=model_readme#result-a6a481242c526de0a7baf185) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `ud-iq2-m` | `2-bit` | `UD-IQ2_M` | `3.951` | `1.777` | `93.8%` | `100.0%` | `0.0%` | `PASS` |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

### Recommended on 256 GB M5 Ultra: Pure-RAM `UD-IQ2_M` + Built-in NextN MTP (`43.2 tok/s`)

Fitting `unsloth/GLM-5.3-GGUF` (`UD-IQ2_M`, 6 shards = `222.19 GiB` / `238.58 GB`, including built-in `blk.78.nextn.*` MTP weights) entirely in 256 GB Unified Memory eliminates the `8.68 GB/s` NVMe SSD bottleneck (`2.3 tok/s` -> **`43.2 tok/s`**, **`18.8×` faster** than 4-bit MoE offload and **`28.8×` faster** than unpinned baseline):

- **Metal 4 Micro-Batch & Lossless MLA `f16` KV (`-b 8192 -ub 8192 -ctk f16 -ctv f16`)**: Boosts 1K prefill to **`387.2 tok/s`** (`226.0 tok/s` @ 4K, `189.9 tok/s` @ 16K). Because `glm-dsa` already compresses KV via MLA (`kv_lora_rank=512`), `f16` KV hits Metal 4 `fa_tensor` hardware cores directly and beats `q8_0` KV by **+19.6% PP / +10.5% TG** and `q4_0` KV by **+15.0% TG @ 32K** (`22.91` vs `19.93 tok/s`) with **`0.13–0.15 MB/s`** steady NVMe I/O (zero swap).
- **Built-in NextN MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 4`)**: Accelerates pure single-step decode (`27.74 tok/s`) to **`43.21 tok/s`** (`80–83%` draft acceptance on math/code; **`33.69 tok/s`** sustained across 1,536-token long reasoning + Red-Black Tree synthesis) within `235.4 GiB` (`252.8 GB`) wired memory.

```bash
./models/llm/glm-5.3/run_pure_ram.sh /path/to/GLM-5.3-UD-IQ2_M-00001-of-00006.gguf mtp
```

### Alternative Reference: 4-bit MLX MoE SSD Offload (`2.3 tok/s`)

If running the `418.3 GB` 4-bit MLX checkpoint (`mlx-community/GLM-5.3-4bit`) on 256 GB RAM via `oMLX`, pin `moe_resident_fraction=0.47` + `TQ4` KV (`0.48` hits HTTP 507 guard; `0.51` aborts at 16K) to sustain `8.68 GB/s` NVMe (`2.3 tok/s`).

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **`llama.cpp b13056` (`commit d7e1e799b`)**: Lifts NextN MTP (`n_max=4`) peak decode `+8.2%` (`43.2 -> 46.8 tok/s`), `PP@1.65K` `+5.0%` (`318.9`), `PP@7.25K` `+3.1%` (`206.2`, with `16K` chunk throughput reaching `393.4 tok/s`), and `TG@7.25K` `+7.0%` (`24.9`).
- **256 GB Memory Boundary**: `f16` KV stays zero-swap up to `~16K`; at `30K` (`pt=30439`) Wired hits `259.3 GB` (> `249 GB` ceiling) and swaps. Switch to `-ctk q8_0 -ctv q8_0` above `20K`.
