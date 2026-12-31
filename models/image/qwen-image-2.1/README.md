# Qwen-Image-2.1 & Turbo — Apple Silicon Battle-Report Datasheet

> **Slug**: `qwen-image-2.1` · **Modality**: Image Generation · **Architecture**: `7B DiT + 17.5 GB Text Encoder (33 GB)` · **Upstream**: `Qwen/Qwen-Image-2.1` · **License**: `Qwen Research License` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `13` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**56.71s**](profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) → M5 Ultra / 256GB [**5.00s**](profiles/m5-ultra-256g-turbo-8bit.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy qwen-image-2.1 --dry-run
m2m deploy qwen-image-2.1
m2m run qwen-image-2.1
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `102.3s` · `M4` `174.1s`, crisp CJK/English typography, zero swap)**:
  ```bash
  python3 -m model2metal.runners.dit_2stage --arch qwen21 \
    --model-dir ~/Models/qwen-image-2.1 --quantize 8 --steps 8 --width 1024 --height 1024 \
    --prompt "A movie poster reading 'Apple Silicon AI' with neon reflections" --out-png out.png && open out.png
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen-image-2.1/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen-image-2.1/attribution-waterfall-light.svg" />
    <img alt="Qwen-Image-2.1 & Turbo Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/qwen-image-2.1/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/qwen-image-2.1/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/qwen-image-2.1/pareto-and-context-light.svg" />
    <img alt="Qwen-Image-2.1 & Turbo Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/qwen-image-2.1/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`24` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` · 8 steps | **5.00s** `warm · v1.0` | 39.0 GB | **5.32× vs Stock** · `+224% Pure Opt` | `76.8%` | <a id="result-c9506e59b39d5a42ebe39721"></a>⭐ [`m5-ultra-256g-turbo-8bit`](profiles/m5-ultra-256g-turbo-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-c9506e59b39d5a42ebe39721) |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` · 30 steps | **16.21s** `warm · v1.0` | 38.0 GB | **1.64× vs Stock** | `75.0%` | <a id="result-394993725a4bd2e84a1e370d"></a>[`m5-ultra-256g-mflux-8bit`](profiles/m5-ultra-256g-mflux-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-394993725a4bd2e84a1e370d) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **30.59s** `warm · v2.0` | 18.4 GB | **1.35× vs Stock** · `+25% Pure Opt` | `47.3%` | <a id="result-209cefbc6c14027af7dabde0"></a>⭐ [`m4-max-128g-draw-things-i8x`](profiles/m4-max-128g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-209cefbc6c14027af7dabde0) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 8 steps | **38.31s** `warm · v2.0` | 52.3 GB | **1.08× vs Stock** | `37.7%` | <a id="result-023ae3a8663991e0a34448f9"></a>[`m4-max-128g-mflux-bf16`](profiles/m4-max-128g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-023ae3a8663991e0a34448f9) |
| M5 Ultra / 96GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 8 steps | **4.57s** `warm · v2.0` | 74.6 GB | **2.01× vs Stock** · `+15% Pure Opt` | `83.8%` | <a id="result-f9ad0108992a746b9f235708"></a>⭐ [`m5-ultra-96g-mflux-8bit-int8qmm`](profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-f9ad0108992a746b9f235708) |
| M5 Ultra / 96GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 8 steps | **5.87s** `warm · v2.0` | 77.5 GB | **1.56× vs Stock** | `65.2%` | <a id="result-e7655aae960cf8ec2a962d22"></a>[`m5-ultra-96g-mflux-bf16`](profiles/m5-ultra-96g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-e7655aae960cf8ec2a962d22) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **9.17s** `warm · v2.0` | 33.8 GB | **0.64× vs Stock** | `41.7%` | <a id="result-6304f8b82bbcecce70c5335e"></a>[`m5-ultra-96g-draw-things-i8x`](profiles/m5-ultra-96g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-6304f8b82bbcecce70c5335e) |
| M1 Max (24-core GPU) / 64GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 8 steps | **83.53s** `warm · v1.1` | 18.8 GB | **1.53× vs Stock** · `+3% Pure Opt` | `40.4%` | <a id="result-f728c07f2b970dff5bf74693"></a>⭐ [`m1-max-64g-mflux-2stage-bf16-fp16`](profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-f728c07f2b970dff5bf74693) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **30.97s** `warm · v1.1` | 11.6 GB | **1.69× vs Stock** · `+67% Pure Opt` | `58.4%` | <a id="result-a1b413d45655ecf6408220ee"></a>⭐ [`m4-max-36g-draw-things-i8x`](profiles/m4-max-36g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-a1b413d45655ecf6408220ee) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 8 steps | **52.88s** `warm · v1.1` | 12.7 GB | **0.99× vs Stock** | `34.1%` | <a id="result-e519bce3cc34051d305203ce"></a>[`m4-max-36g-mflux-2stage-turbo-8bit`](profiles/m4-max-36g-mflux-2stage-turbo-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-e519bce3cc34051d305203ce) |
| M2 Max (30-core GPU) / 32GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 8 steps | **64.74s** `warm · v1.1` | 19.6 GB | **1.48× vs Stock** · `+4% Pure Opt` | `37.7%` | <a id="result-cfe911d7f534a9f5f1aab887"></a>⭐ [`m2-max-32g-mflux-2stage-bf16-fp16`](profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-cfe911d7f534a9f5f1aab887) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **67.38s** `warm · v1.1` | 10.3 GB | **1.42× vs Stock** · `+1% Pure Opt` | `36.3%` | <a id="result-323fda2e541283e67caf7036"></a>[`m2-max-32g-draw-things-i8x`](profiles/m2-max-32g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-323fda2e541283e67caf7036) |
| M6 (12-core GPU) / 32GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 8 steps | **33.93s** `warm · v2.0` | 11.7 GB | **1.24× vs Stock** · `+3% Pure Opt` | `76.1%` | <a id="result-341461176696fe9f996e46b0"></a>⭐ [`m6-32g-mflux-2stage-8bit-int8qmm`](profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-341461176696fe9f996e46b0) |
| M6 (12-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **35.01s** `warm · v2.0` | 10.6 GB | **1.20× vs Stock** · `+10% Pure Opt` | `73.7%` | <a id="result-ee4e30048900a986da4e359d"></a>[`m6-32g-draw-things-i8x`](profiles/m6-32g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-ee4e30048900a986da4e359d) |
| M6 (12-core GPU) / 32GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 8 steps | **38.53s** `warm · v2.0` | 18.8 GB | **1.09× vs Stock** | `67.3%` | <a id="result-d8078d6a24cab741e692a7b9"></a>[`m6-32g-mflux-2stage-bf16`](profiles/m6-32g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-d8078d6a24cab741e692a7b9) |
| M4 (10-core GPU) / 24GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 8 steps | **174.06s** `warm · v1.0` | 12.8 GB | **1.09× vs Stock** · `+0% Pure Opt` | `71.7%` | <a id="result-bd3a617dcf4ceffd8a3adfc5"></a>⭐ [`m4-24g-mflux-2stage-turbo-8bit`](profiles/m4-24g-mflux-2stage-turbo-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-bd3a617dcf4ceffd8a3adfc5) |
| M4 (10-core GPU) / 24GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 8 steps | **174.37s** `warm · v1.0` | 16.2 GB | **1.09× vs Stock** | `71.7%` | <a id="result-29eccad6641198e9d6ee23ae"></a>[`m4-24g-mflux-2stage-turbo-4bit`](profiles/m4-24g-mflux-2stage-turbo-4bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-29eccad6641198e9d6ee23ae) |
| M4 Pro (16-core GPU) / 24GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 8 steps | **102.27s** `warm · v1.0` | 16.2 GB | **1.11× vs Stock** · `+1% Pure Opt` | `72.1%` | <a id="result-f5527ea2361663477deb1895"></a>⭐ [`m4-pro-24g-mflux-2stage-turbo-4bit`](profiles/m4-pro-24g-mflux-2stage-turbo-4bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-f5527ea2361663477deb1895) |
| M4 Pro (16-core GPU) / 24GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 8 steps | **103.28s** `warm · v1.0` | 12.3 GB | **1.10× vs Stock** | `72.1%` | <a id="result-a8cc7cfcb04b06f410616a5c"></a>[`m4-pro-24g-mflux-2stage-turbo-8bit`](profiles/m4-pro-24g-mflux-2stage-turbo-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-a8cc7cfcb04b06f410616a5c) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **30.56s** `warm · v2.0` | 9.8 GB | **9.07× vs Stock** · `+10% Pure Opt` | `72.2%` | <a id="result-7b0e87e3914f3d4e8c5b0458"></a>⭐ [`m6-24g-draw-things-i8x`](profiles/m6-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-7b0e87e3914f3d4e8c5b0458) |
| M6 (12-core GPU) / 24GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 8 steps | **33.76s** `warm · v2.0` | 12.1 GB | **8.21× vs Stock** · `+28% Pure Opt` | `72.2%` | <a id="result-14ea9775e8eaf2cdbb784bba"></a>[`m6-24g-mflux-2stage-8bit-int8qmm`](profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-14ea9775e8eaf2cdbb784bba) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | mflux 0.24.0 · `MLX 8-bit` | `1024x1024` · 8 steps | **166.72s** `2-stage e2e · v2.0` | 9.4 GB | **1.33× vs Stock** · `+33% Pure Opt` | `72.1%` | <a id="result-c5db89bd65f8d057125cf791"></a>⭐ [`m1-pro-16g-mflux-lowram-8bit-fp16`](profiles/m1-pro-16g-mflux-lowram-8bit-fp16.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-c5db89bd65f8d057125cf791) |
| M4 (10-core GPU) / 16GB | `4-bit` | mflux 0.24.0 CLI --low-ram · `MLX 4-bit` | `1024x1024` · 8 steps | **194.29s** `2-stage e2e · v1.1` | 7.3 GB | **1.00× vs Stock** · `+0% Pure Opt` | `71.7%` | <a id="result-f288b9f8f486c9c95bdfb5da"></a>🟠 [`m4-16g-mflux-lowram-turbo-4bit`](profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-f288b9f8f486c9c95bdfb5da) |
| M6 (12-core GPU) / 16GB | `8-bit` | mflux 0.24.0 CLI --low-ram · `MLX 8-bit` | `1024x1024` · 8 steps | **56.71s** `2-stage e2e · v1.1` | 7.7 GB | **1.03× vs Stock** | `45.4%` | <a id="result-528b722e85f66fd011e3478f"></a>⭐ [`m6-16g-mflux-lowram-turbo-8bit`](profiles/m6-16g-mflux-lowram-turbo-8bit.yaml) · [Result](https://model2metal.dev/models/qwen-image-2.1/?utm_source=github&utm_medium=model_readme#result-528b722e85f66fd011e3478f) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16` | `BF16/FP16` | `BF16` | `1.0000` | `0.0000` | `PASS` | Lossless BF16 reference across 3 fixed seed=42 prompts at 1024x1024 (Qwen/Qwen-Image-2.1-Turbo). |
| `mlx-8bit-turbo` | `8-bit` | `MLX 8-bit` | `0.9458` | `0.0261` | `PASS` | MLX 8-bit Turbo 8-step DiT measured on M5 Ultra 256GB vs Qwen/Qwen-Image-2.1-Turbo BF16 reference at 1024x1024 across 3 fixed seed=42 prompts. |
| `mlx-8bit-base` | `8-bit` | `MLX 8-bit` | `0.9458` | `0.0261` | `PASS` | MLX 8-bit DiT quantization measured on M5 Ultra 256GB vs Qwen/Qwen-Image-2.1-Turbo BF16 reference at 1024x1024. |
| `i8x` | `8-bit` | `i8x` | `0.9417` | `0.0266` | `PASS` | 8-bit symmetric block (gs=64, i8x) DiT measured on M5 Ultra 256GB vs Qwen/Qwen-Image-2.1-Turbo BF16 reference at 1024x1024. |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `bf16_to_fp16` | `weight_surgery` | `0.9181` | `0.0440` | `PASS` | Apple7/8 native FP16 DiT execution path (297 tensors cast) vs BF16 reference at 1024x1024 on M5 Ultra 256GB. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

`mflux` MLX **8-bit** is the clear winner (`21.1s` @ 1024²×30 vs `24.2s` BF16 vs `26.6s` PyTorch MPS). Avoid `4-bit` (`21.2s`, hurts Chinese typography). Turbo 8-step cuts 2K from `106.1s` to **`35.2s` (3.0×)**.

### E-002 Negative Ablation — `mx.compile` Recompilation Overhead (2026-12-08)

- Wrapping 32 DiT blocks with `mx.compile` (`cosine=1.0`) regressed Turbo 8-step latency `-8.4%` (`5.00s -> 5.42s`) due to graph capture/recompilation overhead at `76.8%` Compute Roofline. Keep eager warm `mflux` profile unchanged.

### E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `48 GB -> 24 GB` Unlock (`min_ram_gb: 24`)**: Leveraging lazy TE eviction and cached prompt embeddings in `scripts/m2m_dit_24gb.py`, 8-step Turbo `1024x1024` runs zero-swap on 24 GB M4 Pro in **`102.27s` (4-bit, `16.24 GB` Wired)** and **`103.28s` (near-lossless 8-bit, `12.30 GB` Wired, only `+1.01s`)** vs `113.24–113.44s` single-shot cold CLI (`swapouts=0`, `nan=False`, `std=54.7–57.1`).
- **Negative Ablation**: `StepCache 0.5` on 8-step distilled Turbo achieved zero step skips (`L1=0.00`, `102.10s`) and is not used.

### E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Zero-Swap `48 GB -> 24 GB` Base M4 (`m4-24g-mflux-2stage-turbo-8bit.yaml` / `4bit.yaml`)**: `scripts/m2m_dit_24gb.py` runs 8-step Turbo `1024x1024` zero-swap in **`174.06s` (near-lossless 8-bit, `12.80 GB` Wired)** and **`174.37s` (4-bit, `16.20 GB` Wired)** vs `190.11–190.77s` single-shot cold `mflux CLI --low-ram` (`1.09x`, exact `1.69x` GPU compute ratio vs 16c M4 Pro `103.28s`, `nan=False`, `std=65.5–69.2`).

#### Mac mini M4 16GB (E-006 · Experimental `48G -> 16G` Zero-Swap Profile — `min_ram_gb` Kept at `24 GB`)

| Profile / Ablation | Engine & Quant | Gen (`1024×1024`, 8-step) | Peak MLX / Wired | Swapouts | Status |
|---|---|---:|---:|---:|---|
| [`m4-16g-mflux-lowram-turbo-4bit.yaml`](profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) 🟠 | Stock `mflux CLI --low-ram` Q4 (`MemorySaver`) | **`194.29s`** *(Q8 `194.94s`)* | `— / 7.35 GB` | **`0`** | **Experimental (`>180s`, Zero-Swap)** |
| `m2m_dit_16gb.py` VL-Evict Q4 *(ablation)* | `m.qwen_vl_encoder = None` + `TilingConfig()` | `179.50s` warm | `8.70 GB` *(-53.2% vs 18.58 GB)* / `7.19 GB` | `170,352` *(stage handoff)* | Rejected on 16GB (transient swap) |

- **4D Cost & Usability Gate Decision**: While fixing `mflux 0.24.0`'s `m.qwen_vl_encoder` leak slashed Peak MLX by `-53.2%` (`18.58 -> 8.70 GB`), it still incurred `170K` transient swapouts during initial VL->DiT handoff on 16GB; we therefore ship only the strictly **zero-swap** `mflux CLI --low-ram` profile (`194.29s`, `7.35 GB` Wired) as an isolated **`experimental`** profile (`tier_recommended: false`, `min_ram_gb` remains `24 GB` since `194.29s > 180s` usable image ceiling).

### Apple M6 16GB Bare-Metal Verification (E-007) — `min_ram_gb: 24 -> 16` Legally Unlocked

- **From Experimental to Usable (`3.44x` Faster than M4 16GB)**: On `Apple M6 16GB` (12-core NAX GPU), stock zero-swap `mflux CLI --low-ram` runs near-lossless **8-bit Turbo in `56.71s`** (`4-bit`: `58.51s`) with strictly **`0` swap** in `7.71 GB` Wired (`nan=False, std=50.58`) — **`3.44x`** faster than M4 16GB (`194.94s` experimental) and **`1.82x` faster than 16-core M4 Pro 24GB (`103.28s`)**, legally satisfying the `<=180s` Usable gate to lower `min_ram_gb` from `24` to **`16 GB`**.
- **Strict Zero-Swap Pruning**: Warm `m2m_dit_16gb.py` (`VL-Evict`) reaches `44.01s` (`Q6`) / `44.62s` (`Q4`) / `46.64s` (`Q8`), but still incurs `204K-225K` stage-switch swapouts and is excluded from public profiles in favor of strictly zero-swap `--low-ram 8-bit`.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **First Non-Ultra Mac in Smooth `<=45s` Tier (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` delivers **`30.97s`** warm (`cold 33.96s`, 3-seed `[33.96, 31.01, 30.93]`, `11.62 GB` Wired, `swapouts=0`) — **`-41.4%` (`1.69x`)** faster than stock resident `mflux Q8` (`52.20s`, `252K` swaps) and M2M 2-Stage Q8 (`52.88s`). `i4x` runs `30.52s` (`-0.45s` delta), confirming `i8x` as the clear near-lossless winner.
- **Pure Open-Source Zero-Swap (`m4-max-36g-mflux-2stage-turbo-8bit.yaml`)**: Cuts MLX peak `-63%` (`35.22 -> 12.88 GB`) and eliminates all `252,260` swapouts at steady **`52.88s`** (`12.65 GB` Wired; `Q4 = 52.99s @ 8.89 GB`; `step-cache=0.15` gave zero 8-step gain at `53.00s`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Lossless BF16 Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage BF16 + --compute-precision float16` completes `1024x1024` 8-step Turbo in **`83.53s`** (`cold 85.70s`, `18.83 GB` Wired, `sw=0`) — **`1.07x`** faster than Draw Things `i8x` (`89.47s`, `i4x=88.97s`) and **`1.53x`** faster than stock resident `mflux Q8` (`127.89s`, `432` swaps) while preserving full unquantized BF16 CJK typography.

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **4-for-4 Open-Source Sweep (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` finishes 1K 8-step in **`64.74s`** (`cold 69.08s`, `19.59 GB` Wired, `sw=0`) — **`1.48x` (`-32.4%`)** faster than stock `mflux Q8 BF16` (`95.75s`) and faster than Draw Things `i8x` (`67.38s`).
- **Low-RAM Companion (`m2-max-32g-draw-things-i8x.yaml`)**: Cuts Peak Wired by **`-9.28 GB`** (`10.31 GB`, `sw=0`) at `67.38s` (`i4x=67.85s`).
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, `MLX 0.33.0 INT8_QMM=1`, Zero-Sudo)

- **4-for-4 Open-Source Sweep (`m6-32g-mflux-2stage-8bit-int8qmm.yaml`)**: `MLX_ENABLE_INT8_QMM=1` cuts 8-bit 8-step `1024x1024` latency **`-19.2%`** (`42.00s -> 33.93s` warm, `11.74 GB` Wired, `0` swap) while **raising SSIM vs BF16 (`0.9061 -> 0.9156`)** — **`1.91x` faster than M2 Max 32GB (`64.74s`)** and faster than Draw Things `i8x` (`35.01s`).
- **Companions**: Lossless BF16 (`38.53s`, `18.75 GB` Wired) and compact-disk `Draw Things i8x` (`35.01s`, `10.60 GB` Wired, `16.6 GB` disk) all stay strictly zero-swap and Smooth (`<=45s`).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, Zero-Sudo)

- **Dual Smooth Champions (`<=45s`)**: `Draw Things CLI i8x` leads at **`30.59s`** (`18.44 GB` Wired, `1.35x` `mflux Q8` `41.27s`, `0` swap); open-source `mflux 0.25.0` **100% Lossless BF16** hits **`38.31s`** (`52.26 GB`, beating `mflux Q8` by `+7.7%` on Apple9, `0` swap).
### Apple M6 24GB Bare-Metal Verification (E-014 · `macOS 27.3` Metal 4 Record)

- **New All-Time Apple M6 Record (`30.56s`, `9.07x` Stock MPS)**: `Draw Things CLI i8x` reaches **`30.56s warm`** (`9.85 GB` Wired / `16.6 GB` disk, `0` swap — beating M6 32GB's `33.93s`!), alongside open-source `mflux Q8 INT8_QMM=1` at **`33.76s warm`** (`-21.6%` vs `INT8_QMM=0 43.05s`, **`SSIM=0.9133`** vs BF16, `12.11 GB` Wired). Negative ablation: `mflux BF16` swaps `227K` pages on 24GB (`46.20s`) and is excluded.

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 4.57s SSIM 0.9904)

- **NAX `INT8_QMM=1` 4.57-Second Champion (`m5-ultra-96g-mflux-8bit-int8qmm`)**: `mflux 0.25.0` Q8 Turbo + `MLX_ENABLE_INT8_QMM=1` renders `1024x1024` (8 steps) in **`4.57s` warm / `10.01s` cold** (`-13.3%` pure NAX gain, `2.01x` Draw Things `9.17s`, **`115.6 TFLOPS = 83.8%` peak compute**, near-lossless **`SSIM = 0.9904 / 29.12 dB`** vs BF16, `74.61 GB` Wired, `0` swap). Companions: lossless `mflux BF16` **`5.87s` warm** (`77.55 GB`) and low-RAM `Draw Things i8x` (`33.76 GB`).
