# FLUX.2-klein-9B — Apple Silicon Battle-Report Datasheet

> **Slug**: `flux2-klein-9b` · **Modality**: Image Generation · **Architecture**: `9B DiT (4-step distilled)` · **Upstream**: `black-forest-labs/FLUX.2-klein-9B` · **License**: `FLUX Non-Commercial License` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `13` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**28.60s**](profiles/m6-16g-mflux-2stage-4bit.yaml) → M5 Ultra / 256GB [**3.66s**](profiles/m5-ultra-256g-mflux-8bit.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy flux2-klein-9b --dry-run
m2m deploy flux2-klein-9b
m2m run flux2-klein-9b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `59.11s` · `M4` `102.6s`, `6.8 GB` Wired, `4.06×` vs PyTorch MPS)**:
  ```bash
  python3 -m model2metal.runners.dit_2stage --arch flux2-9b \
    --model-dir ~/Models/flux2-klein-9b --quantize 4 --steps 4 --width 1024 --height 1024 \
    --prompt "A tranquil Japanese courtyard in autumn" --out-png out.png && open out.png
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/flux2-klein-9b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/flux2-klein-9b/attribution-waterfall-light.svg" />
    <img alt="FLUX.2-klein-9B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/flux2-klein-9b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/flux2-klein-9b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/flux2-klein-9b/pareto-and-context-light.svg" />
    <img alt="FLUX.2-klein-9B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/flux2-klein-9b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`23` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` · 4 steps | **3.66s** `warm · v1.0` | 30.0 GB | **2.46× vs Stock** · `+56% Pure Opt` | `72.0%` | <a id="result-bfbf3b415f45a4557ddc9d73"></a>⭐ [`m5-ultra-256g-mflux-8bit`](profiles/m5-ultra-256g-mflux-8bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-bfbf3b415f45a4557ddc9d73) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + torch 2.15.0 · `BF16` | `1024x1024` · 4 steps | **3.45s** `warm · v1.0` | 50.0 GB | **2.61× vs Stock** | `83.0%` | <a id="result-6912c3c8082c189e84b8a3d5"></a>[`m5-ultra-256g-mps-warm-bf16`](profiles/m5-ultra-256g-mps-warm-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-6912c3c8082c189e84b8a3d5) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **22.90s** `warm · v2.0` | 26.9 GB | **1.02× vs Stock** · `+5% Pure Opt` | `47.0%` | <a id="result-e6505685aefc9b3c037ade81"></a>⭐ [`m4-max-128g-mflux-bf16`](profiles/m4-max-128g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-e6505685aefc9b3c037ade81) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **24.15s** `warm · v2.0` | 10.9 GB | **0.97× vs Stock** | `44.5%` | <a id="result-d50811cc49a36b51d1424bfa"></a>[`m4-max-128g-draw-things-i8x`](profiles/m4-max-128g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-d50811cc49a36b51d1424bfa) |
| M5 Ultra / 96GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **3.22s** `warm · v2.0` | 42.4 GB | **2.12× vs Stock** · `+14% Pure Opt` | `88.7%` | <a id="result-7db178074ae9aa1a10178aaa"></a>⭐ [`m5-ultra-96g-mflux-8bit-int8qmm`](profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-7db178074ae9aa1a10178aaa) |
| M5 Ultra / 96GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **3.93s** `warm · v2.0` | 45.8 GB | **1.74× vs Stock** | `72.7%` | <a id="result-4d918f6f2eb6997c39749d96"></a>[`m5-ultra-96g-mflux-bf16`](profiles/m5-ultra-96g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-4d918f6f2eb6997c39749d96) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **6.82s** `warm · v2.0` | 27.6 GB | **0.58× vs Stock** | `41.9%` | <a id="result-4e5aac92d6fc21c6ce6aac2c"></a>[`m5-ultra-96g-draw-things-i8x`](profiles/m5-ultra-96g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-4e5aac92d6fc21c6ce6aac2c) |
| M1 Max (24-core GPU) / 64GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 4 steps | **50.80s** `warm · v1.1` | 10.6 GB | **1.91× vs Stock** · `+3% Pure Opt` | `50.0%` | <a id="result-8ccc2ca152a5955e91c7873e"></a>⭐ [`m1-max-64g-mflux-2stage-bf16-fp16`](profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-8ccc2ca152a5955e91c7873e) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **20.76s** `warm · v1.1` | 10.2 GB | **8.13× vs Stock** · `+38% Pure Opt` | `64.8%` | <a id="result-f3eecf4f3f66c34052a9aaef"></a>⭐ [`m4-max-36g-draw-things-i8x`](profiles/m4-max-36g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-f3eecf4f3f66c34052a9aaef) |
| M4 Max (32-core GPU) / 36GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **28.66s** `warm · v1.1` | 10.7 GB | **5.89× vs Stock** · `+7% Pure Opt` | `47.1%` | <a id="result-b2ef036e95eea0e320d8bf05"></a>[`m4-max-36g-mflux-2stage-bf16`](profiles/m4-max-36g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-b2ef036e95eea0e320d8bf05) |
| M2 Max (30-core GPU) / 32GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 4 steps | **36.74s** `warm · v1.1` | 10.0 GB | **4.45× vs Stock** · `+7% Pure Opt` | `50.2%` | <a id="result-29f8298fcac74dde65eadf7a"></a>⭐ [`m2-max-32g-mflux-2stage-bf16-fp16`](profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-29f8298fcac74dde65eadf7a) |
| M6 (12-core GPU) / 32GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **20.43s** `warm · v2.0` | 9.7 GB | **8.10× vs Stock** · `+55% Pure Opt` | `94.1%` | <a id="result-8e1cc187314fa452e6483cb0"></a>⭐ [`m6-32g-mflux-2stage-8bit-int8qmm`](profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-8e1cc187314fa452e6483cb0) |
| M6 (12-core GPU) / 32GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **23.59s** `warm · v2.0` | 12.9 GB | **7.02× vs Stock** · `+34% Pure Opt` | `81.5%` | <a id="result-7a273598e8d18139fda952ab"></a>[`m6-32g-mflux-2stage-bf16`](profiles/m6-32g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-7a273598e8d18139fda952ab) |
| M4 (10-core GPU) / 24GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 4 steps | **102.58s** `warm · v1.0` | 7.5 GB | **3.07× vs Stock** · `+25% Pure Opt` | `71.7%` | <a id="result-85e058d618e9f562f2b59ae3"></a>⭐ [`m4-24g-mflux-2stage-8bit`](profiles/m4-24g-mflux-2stage-8bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-85e058d618e9f562f2b59ae3) |
| M4 (10-core GPU) / 24GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 4 steps | **102.63s** `warm · v1.0` | 6.1 GB | **3.06× vs Stock** | `71.7%` | <a id="result-c926b7a3cbe4cc584d470077"></a>[`m4-24g-mflux-2stage-4bit`](profiles/m4-24g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-c926b7a3cbe4cc584d470077) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 4 steps | **59.11s** `warm · v1.0` | 6.8 GB | **4.06× vs Stock** · `+80% Pure Opt` | `72.1%` | <a id="result-5e18e216e4890f0fd6750503"></a>⭐ [`m4-pro-24g-mflux-2stage-4bit`](profiles/m4-pro-24g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-5e18e216e4890f0fd6750503) |
| M4 Pro (16-core GPU) / 24GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 4 steps | **60.28s** `warm · v1.0` | 6.6 GB | **3.98× vs Stock** | `72.1%` | <a id="result-2156fa7f6a4f735956425503"></a>[`m4-pro-24g-mflux-2stage-8bit`](profiles/m4-pro-24g-mflux-2stage-8bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-2156fa7f6a4f735956425503) |
| M6 (12-core GPU) / 24GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **20.99s** `warm · v2.0` | 9.6 GB | **16.8× vs Stock** · `+35% Pure Opt` | `72.2%` | <a id="result-db1ac0aeb8e1f06bdf8582ae"></a>⭐ [`m6-24g-mflux-2stage-8bit-int8qmm`](profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-db1ac0aeb8e1f06bdf8582ae) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **21.23s** `warm · v2.0` | 7.7 GB | **16.6× vs Stock** · `+34% Pure Opt` | `72.2%` | <a id="result-1bc92ab23cd730250300e616"></a>[`m6-24g-draw-things-i8x`](profiles/m6-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-1bc92ab23cd730250300e616) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 4 steps | **96.18s** `2-stage e2e · v2.0` | 3.7 GB | — | `72.1%` | <a id="result-da78c8c3eb2cfddfdd5541a2"></a>⭐ [`m1-pro-16g-draw-things-i8x`](profiles/m1-pro-16g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-da78c8c3eb2cfddfdd5541a2) |
| M4 (10-core GPU) / 16GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 4 steps | **103.99s** `warm · v1.1` | 4.9 GB | **3.74× vs Stock** · `+0% Pure Opt` | `71.7%` | <a id="result-bbcc9fc81d7441d81d25b930"></a>⭐ [`m4-16g-mflux-2stage-4bit`](profiles/m4-16g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-bbcc9fc81d7441d81d25b930) |
| M4 (10-core GPU) / 16GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 4 steps | **104.15s** `warm · v1.1` | 6.2 GB | **3.74× vs Stock** · `+2% Pure Opt` | `71.7%` | <a id="result-de3a8c63645132ec2c42e5e1"></a>[`m4-16g-mflux-2stage-8bit`](profiles/m4-16g-mflux-2stage-8bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-de3a8c63645132ec2c42e5e1) |
| M6 (12-core GPU) / 16GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 4 steps | **28.60s** `warm · v1.1` | 5.9 GB | **15.0× vs Stock** · `+3% Pure Opt` | `67.3%` | <a id="result-0aba4e8998a88fb2144ddfe8"></a>⭐ [`m6-16g-mflux-2stage-4bit`](profiles/m6-16g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-9b/?utm_source=github&utm_medium=model_readme#result-0aba4e8998a88fb2144ddfe8) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16` | `BF16/FP16` | `BF16` | `1.0000` | `0.0000` | `PASS` | Lossless BF16 reference across 3 fixed seed=42 prompts at 1024x1024 (black-forest-labs/FLUX.2-klein-9B). |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | `0.9276` | `0.0256` | `PASS` | MLX 8-bit (gs=64) DiT measured on M5 Ultra 256GB vs black-forest-labs/FLUX.2-klein-9B BF16 reference at 1024x1024 across 3 fixed seed=42 prompts. |
| `i8x` | `8-bit` | `i8x` | `0.9301` | `0.0252` | `PASS` | 8-bit symmetric block (gs=64, i8x) DiT measured on M5 Ultra 256GB vs black-forest-labs/FLUX.2-klein-9B BF16 reference at 1024x1024. |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `bf16_to_fp16` | `weight_surgery` | `0.9236` | `0.0271` | `PASS` | Apple7/8 native FP16 DiT execution path (233 tensors cast) vs BF16 reference at 1024x1024 on M5 Ultra 256GB. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

- **Persistent server speed**: `diffusers` MPS BF16 hits **`3.45s`** @ 1024² and **`4.69s`** @ 1536×864.
- **Memory efficiency (fits 24 GB Mac mini!)**: `mflux` MLX **8-bit** runs cold end-to-end in **`5.7s`** using just **`20.0 GB`** (and **`23.3 GB`** at 2K vs `117.7 GB` in PyTorch MPS — **5× less memory!**).
- **Typography caveat**: Visually verified crisp English signage, but garbled Chinese characters — use `MiniMax H3-Image`, `Z-Image-Turbo`, or `Qwen-Image-2.1` for CJK signage.

### E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 32 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `3.68s -> 3.68s` (`0.0%`), confirming `78.2%` M5 Ultra Compute Roofline saturation. Keep eager warm `mflux` profile unchanged.

### E-003 Engineering Traceability & 24 GB M4 Pro Zero-Swap Fix (2026-12-09)

- **Root-Causing `mflux #832` Swap Storm on 24 GB**: Stock `mflux` Python API eagerly loads `18 GB DiT + 16 GB Qwen3-8B TE = 34 GB BF16` before quantizing (`>420s` timeout, `5.75M–8.40M` swapouts); stock `mflux CLI --low-ram` still hits `106.35s` (`1.39M` swapouts) and `PyTorch MPS` hits `239.75s` (`9.49M` swapouts).
- **M2M Two-Stage Component Eviction (`scripts/m2m_dit_24gb.py`)**: Stage 1 loads/quantizes only `text_encoder`, caches embeddings, and frees TE before Stage 2 loads `transformer` + `vae`, slashing latency **`4.06x`** to **`59.11s` (4-bit)** and **`60.28s` (near-lossless 8-bit, only `+1.17s`)** at **`6.63–6.81 GB` Wired / `swapouts=0`** (`nan=False`, `std=66.1–68.3`).

### E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Zero-Swap `mflux #832` Fix (`m4-24g-mflux-2stage-8bit.yaml` / `4bit.yaml`)**: Stock PyTorch MPS CPU offload takes `314.50s` (`9.35M` swapouts) and stock `mflux CLI --low-ram` takes `128.06s` (`1.32M` swapouts). `scripts/m2m_dit_24gb.py` achieves **`102.58s` (8-bit, `7.53 GB` Wired)** and **`102.63s` (4-bit, `6.13 GB` Wired, 16 GB-ready)** with **`swapouts=0`** (**`3.07x`** vs MPS, `1.70x` compute scaling vs 16c M4 Pro `60.28s`, `nan=False`, `std=68.6–69.2`).

#### Mac mini M4 16GB (E-006 · `24G -> 16G` Zero-Swap Unlock)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 4-step) | Peak MLX / Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 seq offload | `389.12s` | `— / 5.75 GB` | `5,116,434` | `1.00×` |
| Stock `mflux CLI --low-ram` | MLX 8-bit | `274.19s` | `— / 5.65 GB` | `3,547,408` | `1.42×` |
| [`m4-16g-mflux-2stage-4bit.yaml`](profiles/m4-16g-mflux-2stage-4bit.yaml) ★ | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q4 | **`103.99s`** / `120.60s` | `6.58 / 4.93 GB` | **`0`** | **`3.74×`** |
| [`m4-16g-mflux-2stage-8bit.yaml`](profiles/m4-16g-mflux-2stage-8bit.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q8 | `104.15s` / `120.54s` | `10.81 / 6.15 GB` | **`0`** | `3.74×` |

- Evicting the 8B Qwen3 text encoder before loading the 9B DiT + `VAEBlockDecoder.LOW_MEMORY` eliminates `3.55M–5.12M` swapouts and matches 24GB M4 compute-bound speed (`103.99s` vs `102.58s`).

### Apple M6 16GB Bare-Metal Verification (E-007)

- **15.04x Speedup & Clean Zero-IO Recheck**: On `Apple M6 16GB` (12-core NAX GPU), `m2m_dit_16gb.py` `MLX 4-bit` achieves **`28.60s` warm / `28.56s` cold** (`5.88 GB` Wired, `6.58 GB` MLX, strictly **`0` swap**, `nan=False, std=68.67`) — **`15.04x`** faster than PyTorch MPS (`430.04s`, `5.17M` swaps), `10.3x` faster than stock `mflux --low-ram` (`294.45s`, `3.77M` swaps), `3.64x` M4 16GB, and **`2.07x` faster than 16-core M4 Pro 24GB (`59.11s`)**.
- **Strict Zero-Swap Filtering**: Dedicated zero-background-IO rechecks proved `Q4` is strictly `0` swap while `Q6` (`28.45s`, `7,112` swaps) and `Q8` (`28.75s`, `122,628` swaps) touch swap on display-attached 16GB M6; only zero-swap `Q4` is admitted to primary profiles.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` completes `1024x1024` 4-step in **`20.76s`** warm (`cold 26.36s`, 3-seed `[26.36, 20.64, 20.87]`, `10.23 GB` Wired, `swapouts=0`) — **`8.13x`** faster than PyTorch 2.15 MPS CPU offload (`168.85s`, `5.63M` swaps), **`1.73x`** faster than resident `mflux Q8` (`35.83s`, `58K` swaps), and **`1.38x`** faster than M2M 2-Stage BF16.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: `M2M 2-Stage` runs lossless BF16 zero-swap in **`28.66s`** (`10.69 GB` Wired / `18.73 GB` MLX, `5.89x` MPS), beating even quantized 2-Stage `Q8/Q4` (`30.71s/30.78s`) and resident `mflux Q8/Q4` (`35.83s/35.30s`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage BF16 + --compute-precision float16` completes `1024x1024` 4-step in **`50.80s`** (`cold 50.78s`, `10.58 GB` Wired, `sw=0`) — **`1.11x`** faster than Draw Things `i8x` (`56.27s`), **`1.49x`** faster than stock `mflux Q8` (`75.89s`), and **`1.91x`** faster than PyTorch MPS (`96.80s`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Smooth `<=45s` Open-Source Sweep (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` enters **Smooth** at **`36.74s`** (`cold 37.18s`, `10.02 GB` Wired, `sw=0`) — **`4.45x`** faster than PyTorch MPS (`163.55s` with `3.11M` swaps!) and **`1.20x`** faster than Draw Things `i8x` (`43.95s`), beating quantized 8-bit (`39.48s`) and 4-bit (`40.08s`).
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, `MLX 0.33.0 INT8_QMM=1`, Zero-Sudo)

- **Giant-Killer M6 NAX Champion (`m6-32g-mflux-2stage-8bit-int8qmm.yaml`)**: `MLX 0.33.0` `MLX_ENABLE_INT8_QMM=1` cuts 8-bit 4-step `1024x1024` latency **`-21.4%`** (`26.00s -> 20.43s` warm, `9.68 GB` Wired, `0` swap, `SSIM=0.9082` vs BF16) — **`8.10x` Stock PyTorch MPS (`165.53s / 4.59M swaps`)**, **`1.55x` Draw Things `i8x` (`31.58s`)**, and **beating 32-core M4 Max 36GB (`20.76s`)!**
- **Lossless BF16 Companion (`m6-32g-mflux-2stage-bf16.yaml`)**: **`23.59s`** warm (`12.88 GB` Wired, `0` swap, `7.02x` MPS / `1.34x` Draw Things `i8x`).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, Zero-Sudo)

- **Apple9 Lossless BF16 Champion (`m4-max-128g-mflux-bf16`)**: `mflux 0.25.0` **100% Lossless BF16 (`22.90s` warm / `23.81s` cold, `26.89 GB` Wired, `0` swap)** beats Stock `PyTorch MPS` (`23.45s` / `44.05 GB`, saving `-17.2 GB` Wired), `Draw Things i8x` (`24.15s`, `10.94 GB` low-RAM companion), and `mflux Q8` (`25.00s`).
### Apple M6 24GB Bare-Metal Verification (E-014 · `macOS 27.3` Metal 4 + MLX 0.33.0 NAX)

- **16.83x Over Stock MPS (`11.15M` swaps -> `0`)**: `mflux 2-Stage Q8 (INT8_QMM=1)` cuts latency **`-26.0%`** vs `INT8_QMM=0` (`28.36s -> 20.99s warm`, `9.61 GB` Wired, **`SSIM=0.9031`** vs BF16), while `Draw Things i8x` surges `+49%` on `macOS 27.3` to **`21.23s warm`** in only **`7.72 GB` Wired / `16.5 GB` disk**. Negative ablation: `mflux BF16` swaps `1.69M` pages on 24GB (`54.08s`) and is excluded.

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 122.4 TFLOPS)

- **NAX `INT8_QMM=1` 3.22-Second Champion (`m5-ultra-96g-mflux-8bit-int8qmm`)**: `mflux 0.25.0` Q8 + `MLX_ENABLE_INT8_QMM=1` delivers **`3.22s` warm / `6.32s` cold** (`-12.0%` pure NAX gain, `2.12x` Draw Things `6.82s`, **`122.4 TFLOPS = 88.7%` peak compute**, `SSIM = 0.9667 / 23.18 dB` vs BF16, `42.38 GB` Wired, `0` swap). Companions: lossless `mflux BF16` **`3.93s` warm** (`45.79 GB`) and low-RAM `Draw Things i8x` (`27.64 GB`).
