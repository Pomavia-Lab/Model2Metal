# Z-Image-Turbo — Apple Silicon Battle-Report Datasheet

> **Slug**: `z-image-turbo` · **Modality**: Image Generation · **Architecture**: `6B DiT (31 GB total, 8–9 steps)` · **Upstream**: `Tongyi-MAI/Z-Image-Turbo` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `15` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**38.29s**](profiles/m6-16g-mflux-2stage-4bit.yaml) → M5 Ultra / 256GB [**5.44s**](profiles/m5-ultra-256g-mflux-warm-8bit.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy z-image-turbo --dry-run
m2m deploy z-image-turbo
m2m run z-image-turbo
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `49.83s` · `M4` `64.05s`, `3.04×–3.25×` vs PyTorch MPS, zero swap)**:
  ```bash
  brew install drawthingsai/draw-things/draw-things-cli
  draw-things-cli generate --model z_image_turbo_1.0_i8x.ckpt \
    --prompt "A neon-lit Tokyo ramen shop at night, photorealistic, crisp signage" \
    --steps 8 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/z-image-turbo/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/z-image-turbo/attribution-waterfall-light.svg" />
    <img alt="Z-Image-Turbo Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/z-image-turbo/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/z-image-turbo/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/z-image-turbo/pareto-and-context-light.svg" />
    <img alt="Z-Image-Turbo Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/z-image-turbo/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`27` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 · `MLX 8-bit` | `1024x1024` · 8 steps | **5.44s** `warm · v1.0` | 46.0 GB | **1.64× vs Stock** · `+6% Pure Opt` | `79.3%` | <a id="result-87d116516e293222fece814e"></a>⭐ [`m5-ultra-256g-mflux-warm-8bit`](profiles/m5-ultra-256g-mflux-warm-8bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-87d116516e293222fece814e) |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 (MLX 0.32.5) · `MLX 8-bit` | `1024x1024` · 8 steps | **7.90s** `2-stage e2e · v1.0` | 36.8 GB | **1.13× vs Stock** | `72.1%` | <a id="result-4acebc6e32acc1e10a2a680a"></a>[`m5-ultra-256g-mflux-8bit`](profiles/m5-ultra-256g-mflux-8bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-4acebc6e32acc1e10a2a680a) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **26.52s** `warm · v2.0` | 9.6 GB | **1.47× vs Stock** · `+37% Pure Opt` | `61.2%` | <a id="result-6d297bfed39581c78fd87ebb"></a>⭐ [`m4-max-128g-draw-things-i8x`](profiles/m4-max-128g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-6d297bfed39581c78fd87ebb) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 9 steps | **36.33s** `warm · v2.0` | 15.1 GB | **1.07× vs Stock** · `+10% Pure Opt` | `44.5%` | <a id="result-0b95800ab5c192881458cfc3"></a>[`m4-max-128g-mflux-bf16`](profiles/m4-max-128g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-0b95800ab5c192881458cfc3) |
| M5 Ultra / 96GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 9 steps | **4.87s** `warm · v2.0` | 46.0 GB | **1.51× vs Stock** · `+13% Pure Opt` | `76.1%` | <a id="result-761f9aef9f1ef510f64fbeb3"></a>⭐ [`m5-ultra-96g-mflux-8bit-int8qmm`](profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-761f9aef9f1ef510f64fbeb3) |
| M5 Ultra / 96GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 9 steps | **5.88s** `warm · v2.0` | 49.3 GB | **1.25× vs Stock** | `63.0%` | <a id="result-3759444403f194cd28a3faaa"></a>[`m5-ultra-96g-mflux-bf16`](profiles/m5-ultra-96g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-3759444403f194cd28a3faaa) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **7.34s** `warm · v2.0` | 22.4 GB | **0.80× vs Stock** | `50.5%` | <a id="result-2dbaae07285c726571a83435"></a>[`m5-ultra-96g-draw-things-i8x`](profiles/m5-ultra-96g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-2dbaae07285c726571a83435) |
| M1 Max (24-core GPU) / 64GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 8 steps | **70.77s** `warm · v1.1` | 9.5 GB | **1.94× vs Stock** · `+8% Pure Opt` | `53.8%` | <a id="result-a16f095df37e93abcde9e0d0"></a>⭐ [`m1-max-64g-mflux-2stage-bf16-fp16`](profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-a16f095df37e93abcde9e0d0) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 8 steps | **25.89s** `warm · v1.1` | 10.1 GB | **2.42× vs Stock** · `+60% Pure Opt` | `78.2%` | <a id="result-1a5067a1de5fc67d28a5b6cb"></a>⭐ [`m4-max-36g-draw-things-i8x`](profiles/m4-max-36g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-1a5067a1de5fc67d28a5b6cb) |
| M4 Max (32-core GPU) / 36GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 8 steps | **41.48s** `warm · v1.1` | 8.6 GB | **1.51× vs Stock** · `+27% Pure Opt` | `48.8%` | <a id="result-8fc7f42b3fc6961b878d3760"></a>[`m4-max-36g-mflux-2stage-bf16`](profiles/m4-max-36g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-8fc7f42b3fc6961b878d3760) |
| M2 Max (30-core GPU) / 32GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 8 steps | **53.14s** `warm · v1.1` | 7.9 GB | **4.13× vs Stock** · `+8% Pure Opt` | `52.1%` | <a id="result-cee53cd10c47bf76728a6891"></a>⭐ [`m2-max-32g-mflux-2stage-bf16-fp16`](profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-cee53cd10c47bf76728a6891) |
| M6 (12-core GPU) / 32GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 9 steps | **28.79s** `warm · v2.0` | 7.8 GB | **2.20× vs Stock** · `+43% Pure Opt` | `96.6%` | <a id="result-3c502442fd3e17c3263f70f2"></a>⭐ [`m6-32g-mflux-2stage-8bit-int8qmm`](profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-3c502442fd3e17c3263f70f2) |
| M6 (12-core GPU) / 32GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 9 steps | **40.35s** `warm · v2.0` | 8.6 GB | **1.57× vs Stock** · `+2% Pure Opt` | `71.7%` | <a id="result-949d84a0c25c76350ecfb656"></a>[`m6-32g-mflux-2stage-bf16`](profiles/m6-32g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-949d84a0c25c76350ecfb656) |
| M4 (10-core GPU) / 24GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 8 steps | **64.05s** `warm · v1.0` | 6.9 GB | **3.25× vs Stock** · `+121% Pure Opt` | `71.7%` | <a id="result-7164c4382e03087744b6db6d"></a>⭐ [`m4-24g-draw-things-i8x`](profiles/m4-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-7164c4382e03087744b6db6d) |
| M4 (10-core GPU) / 24GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 8 steps | **141.30s** `warm · v1.0` | 6.7 GB | **1.47× vs Stock** | `71.7%` | <a id="result-51cd41af5a141d04320bc59e"></a>[`m4-24g-mflux-2stage-bf16`](profiles/m4-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-51cd41af5a141d04320bc59e) |
| M4 Pro (16-core GPU) / 24GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 8 steps | **49.83s** `warm · v1.0` | 7.5 GB | **3.04× vs Stock** · `+62% Pure Opt` | `72.1%` | <a id="result-9609c44e529b6906d4ef6800"></a>⭐ [`m4-pro-24g-draw-things-i8x`](profiles/m4-pro-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-9609c44e529b6906d4ef6800) |
| M4 Pro (16-core GPU) / 24GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 8 steps | **80.51s** `warm · v1.0` | 6.8 GB | **1.88× vs Stock** | `72.1%` | <a id="result-b07a526eec833244f5514c5d"></a>[`m4-pro-24g-mflux-2stage-bf16`](profiles/m4-pro-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-b07a526eec833244f5514c5d) |
| M4 Pro (16-core GPU) / 24GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 8 steps | **88.12s** `warm · v1.0` | 6.7 GB | **1.72× vs Stock** | `72.1%` | <a id="result-92ca1cafcb4b2534646a954b"></a>[`m4-pro-24g-mflux-2stage-8bit`](profiles/m4-pro-24g-mflux-2stage-8bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-92ca1cafcb4b2534646a954b) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 9 steps | **25.67s** `warm · v2.0` | 7.9 GB | **5.30× vs Stock** · `+13% Pure Opt` | `72.2%` | <a id="result-de147b05c9af0f778d6842c6"></a>⭐ [`m6-24g-draw-things-i8x`](profiles/m6-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-de147b05c9af0f778d6842c6) |
| M6 (12-core GPU) / 24GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 9 steps | **28.94s** `warm · v2.0` | 7.1 GB | **4.70× vs Stock** · `+27% Pure Opt` | `72.2%` | <a id="result-fc357607560d9f95883eeb04"></a>[`m6-24g-mflux-2stage-8bit-int8qmm`](profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-fc357607560d9f95883eeb04) |
| M6 (12-core GPU) / 24GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 9 steps | **42.18s** `warm · v2.0` | 8.3 GB | **3.22× vs Stock** | `72.2%` | <a id="result-4df8f300f2c3534b74697a38"></a>[`m6-24g-mflux-2stage-bf16`](profiles/m6-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-4df8f300f2c3534b74697a38) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 8 steps | **113.44s** `2-stage e2e · v2.0` | 3.3 GB | **1.65× vs Stock** · `+16% Pure Opt` | `72.1%` | <a id="result-8f6928eeb8d7723b9edff9ca"></a>⭐ [`m1-pro-16g-draw-things-i8x`](profiles/m1-pro-16g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-8f6928eeb8d7723b9edff9ca) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | mflux 0.24.0 + M2M 2-Stage · `MLX 8-bit` | `1024x1024` · 8 steps | **131.56s** `2-stage e2e · v2.0` | 7.0 GB | **1.43× vs Stock** · `+43% Pure Opt` | `72.1%` | <a id="result-6de3f7aea73d316b3b207aa5"></a>[`m1-pro-16g-mflux-2stage-8bit-fp16`](profiles/m1-pro-16g-mflux-2stage-8bit-fp16.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-6de3f7aea73d316b3b207aa5) |
| M4 (10-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 8 steps | **74.41s** `warm · v1.1` | 4.7 GB | **8.78× vs Stock** · `+105% Pure Opt` | `71.7%` | <a id="result-138b6166b32924693baa67f2"></a>⭐ [`m4-16g-draw-things-i8x`](profiles/m4-16g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-138b6166b32924693baa67f2) |
| M4 (10-core GPU) / 16GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 8 steps | **152.54s** `warm · v1.1` | 4.9 GB | **4.28× vs Stock** · `+0% Pure Opt` | `71.7%` | <a id="result-634eabb5294b0ea9220c4e21"></a>[`m4-16g-mflux-2stage-4bit`](profiles/m4-16g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-634eabb5294b0ea9220c4e21) |
| M6 (12-core GPU) / 16GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 8 steps | **38.29s** `warm · v1.1` | 4.9 GB | **12.5× vs Stock** · `+1% Pure Opt` | `75.6%` | <a id="result-1a131e3db3c0eb5554163e87"></a>⭐ [`m6-16g-mflux-2stage-4bit`](profiles/m6-16g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-1a131e3db3c0eb5554163e87) |
| M6 (12-core GPU) / 16GB | `8-bit` | mflux 0.24.0 + … · `MLX 8-bit` | `1024x1024` · 8 steps | **38.94s** `warm · v1.1` | 6.1 GB | **12.3× vs Stock** | `74.6%` | <a id="result-3501c48f428ff7ef69f17cf8"></a>[`m6-16g-mflux-2stage-8bit`](profiles/m6-16g-mflux-2stage-8bit.yaml) · [Result](https://model2metal.dev/models/z-image-turbo/?utm_source=github&utm_medium=model_readme#result-3501c48f428ff7ef69f17cf8) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `i8x` | `8-bit` | `i8x` | `0.8188` | `0.1325` | `PASS` | 8-bit symmetric block (gs=64, i8x) DiT measured on M5 Ultra 256GB vs Tongyi-MAI/Z-Image-Turbo BF16 reference at 1024x1024. |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `bf16_to_fp16` | `weight_surgery` | `0.9388` | `0.0349` | `PASS` | Apple7/8 native FP16 DiT execution path (521 tensors cast) vs BF16 reference at 1024x1024 on M5 Ultra 256GB. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Best 32 GB+ bilingual photorealistic speed model: **`7.9s`** (mflux 8-bit, 8 steps), **`8.9s`** (BF16, 9 steps), **`10.8s`** (`1536×864`), **`8.2s`** warm diffusers MPS (`31.4 GB` wired). Keep resolution ≤1536 (forcing 2048² causes text duplication).

### E-002 Engineering Traceability & Ablations (2026-12-08)

- **Resident Warm Runner (`run_warm.py`)**: Separating one-time model load (`0.86s`) and first-run Metal JIT from steady-state inference cuts `1024x1024` 8-step Q8 `-31.1%` (`7.90s -> 5.44s`, `1.64x` vs `8.90s` BF16; `peak_mlx=27.99 GiB`), `1344x768` 16:9 `-50.6%` (`10.8s -> 5.33s`, `2.03x`), and lossless BF16 warm to `5.78s` (`NaN=False`, `std=60.1-67.9`).

### E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Lossless BF16 Unlock (`min_ram_gb: 24`)**: Stock `mflux CLI --low-ram` (`ZImageInitializer` eager 31 GB load, `#832`) times out (`>420s`, `7.52M` swapouts) and `PyTorch MPS` CPU offload takes `151.62s` (`3.13M` swapouts).
- **Compute-Bound BF16 Wins via `scripts/m2m_dit_24gb.py`**: Evicting the Text Encoder before loading DiT unlocks **completely lossless BF16** at **`80.51s`** (`1024x1024`, 8 steps, **`1.88x`** vs MPS, **`6.81 GB` Wired / `swapouts=0`**, `std=63.00`)—`9.5%` faster than 8-bit (`88.12s`) because M4 Pro 16c GPU is compute-bound without dequantization overhead. 8-bit companion (`5.5–6.7 GB` Wired) supports `1024²` and `1344x768` (`87.23s`) cleanly for 16 GB-friendly budgets.

### E-004 Engineering Traceability & 24 GB Base M4 Cross-Engine Breakthrough (2026-12-09)

- **Cross-Tier Breakthrough (`m4-24g-draw-things-i8x.yaml`)**: Stock `mflux CLI --low-ram` times out `>600s` (`9.17M` swapouts) and PyTorch MPS takes `208.33s` (`3.32M` swapouts). **`Draw Things CLI v1.20260430` (`z_image_turbo_1.0_i8x.ckpt`)** renders `1024x1024` (8 steps) in **`64.05s`** (cold `67.96s`, **`6.94 GB` Wired**, `swapouts=0`, `std=65.86`) — **`3.25x`** faster than PyTorch MPS, **`2.21x`** faster than two-stage `mflux BF16` (`141.30s`), and **`20.4%` faster than 16-core M4 Pro running `mflux` (`80.51s`)** via full 16-core ANE + Metal FlashAttention.
- **Open-Source Lossless BF16 Companion (`m4-24g-mflux-2stage-bf16.yaml`)**: `scripts/m2m_dit_24gb.py` runs lossless BF16 zero-swap in **`141.30s`** (`6.66 GB` Wired, `std=64.83`, `1.75x` GPU compute ratio vs M4 Pro `80.51s`).

### E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **Cross-Engine Speed Champion (`m4-pro-24g-draw-things-i8x.yaml`)**: Backtesting **`Draw Things CLI v1.20260430` (`z_image_turbo_1.0_i8x.ckpt`)** on 16-core M4 Pro 24 GB (`macOS 26.3.1` zero-sudo) renders `1024x1024` (8 steps) across 3 independent seeds (`54.54s / 49.83s / 49.58s`) at **`49.83s` warm median** — **`1.62x` (`-38.1%`)** faster than two-stage `mflux BF16` (`80.51s`), **`3.04x`** faster than PyTorch MPS (`151.62s`), and **`1.29x`** faster than base M4 (`64.05s`, confirming shared 16-core ANE utilization) in **`7.46 GB` Wired / `swapouts=0`** (`nan=False`, `std=65.86`). Existing `mflux` BF16/8-bit profiles remain as open-source lossless companions.

#### Mac mini M4 16GB (E-006 · `32G -> 16G` Zero-Swap Unlock)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 8-step) | Peak MLX / Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| Stock `mflux CLI --low-ram` Q8 | Stock mflux 0.24.0 | **>600s Timeout** | `— / 5.32 GB` | `7,630,889` | — |
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 seq offload | `653.44s` | `— / 5.72 GB` | `6,788,320` | `1.00×` |
| [`m4-16g-draw-things-i8x.yaml`](profiles/m4-16g-draw-things-i8x.yaml) ★ | Draw Things CLI v1.20260430 `i8x` | **`74.41s`** / `74.68s` | `— / 4.73 GB` | **`0`** | **`8.78×`** |
| [`m4-16g-mflux-2stage-4bit.yaml`](profiles/m4-16g-mflux-2stage-4bit.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q4 | `152.54s` / `169.12s` | `4.69 / 4.86 GB` | **`0`** | `4.28×` |

- **16GB Quantization Cliff**: Open-source `m2m_dit_16gb.py` is strictly zero-swap at `Q4` (`152.54s`, `4.86 GB`) and `Q6` (`155.44s`, `5.47 GB`), shows minor swap (`464` pages) at `Q8`, and hits the 16GB cliff at `BF16` (`12.93 GB` MLX, `3.70M` swapouts).

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Open-Source MLX Beats 16-Core M4 Pro 24GB Draw Things `i8x`**: While PyTorch MPS (`>480s`, `4.79M` swaps), stock `mflux --low-ram` (`>420s`, `5.08M` swaps), and 2-stage BF16 (`>660s`, `7.53M` swaps) all tripped the Option-A redline timeout on M6 16GB, `m2m_dit_16gb.py` delivers **`38.29s` (`4-bit`, `4.89 GB` Wired, `75.6%` Compute Peak)** and **`38.94s` (`8-bit`, `6.14 GB` Wired)** — both strictly **`0` swap**, `3.98x` faster than M4 16GB mflux (`152.5s`), and **`1.30x` faster than 16-core M4 Pro 24GB Draw Things `i8x` (`49.83s`)** (`6-bit`: `38.54s`, `0` swap).
- **Network Disclosure**: Draw Things CDN (`static.libnnc.org`) was ISP-throttled to `77 KB/s` on the test node and skipped; open-source MLX already delivers Smooth (`<=45s`) sub-40s generation.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` hits **`25.89s`** warm (`cold 30.80s`, 3-seed `[30.80, 25.91, 25.87]`, `10.06 GB` Wired, `swapouts=0`, `78.2%` Compute Peak) — **`2.42x`** faster than stock resident `mflux BF16` (`62.65s`, `2.06M` swaps), **`1.81x`** faster than PyTorch MPS (`46.81s`, `101K` swaps), and **`1.60x`** faster than M2M 2-Stage BF16.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: Eliminates all `2.06M` swaps from stock `mflux` to hit **`41.48s`** (`-33.8%`, `8.63 GB` Wired / `12.93 GB` MLX, Smooth `<=45s`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: Even on 64GB Macs, stock resident `mflux BF16` suffers `270,667` swapouts (`94.31s`) from `#832` eager loading. `M2M 2-Stage BF16 + --compute-precision float16` eliminates all swaps and finishes `1024x1024` 8-step in **`70.77s`** (`9.48 GB` Wired, `sw=0`) — **`1.08x`** faster than Draw Things `i8x` (`76.27s`), **`1.33x`** stock `mflux BF16`, and **`1.94x`** PyTorch MPS (`137.19s`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` finishes 1K 8-step in **`53.14s`** (`cold 53.95s`, `7.93 GB` Wired, `sw=0`) — **`4.13x`** faster than PyTorch MPS (`219.29s`), **`1.10x`** faster than Draw Things `i8x` (`58.35s`), and `-14.5%` vs BF16 (`62.17s`).
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, `MLX 0.33.0 INT8_QMM=1`, Zero-Sudo)

- **M6 NAX `INT8_QMM=1` Champion (`m6-32g-mflux-2stage-8bit-int8qmm.yaml`)**: `MLX_ENABLE_INT8_QMM=1` cuts 8-bit 9-step `1024x1024` latency **`-22.4%`** (`37.09s -> 28.79s` warm, `7.79 GB` Wired, `0` swap, `SSIM=0.8530` vs BF16) — **`2.20x` Stock PyTorch MPS (`63.40s / 998K swaps`)** and **`1.43x` Draw Things `i8x` (`41.21s`)**.
- **Lossless BF16 Smooth Companion (`m6-32g-mflux-2stage-bf16.yaml`)**: **`40.35s`** warm (`<=45s` Smooth, `8.62 GB` Wired, `0` swap, still faster than Draw Things `i8x`).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, Zero-Sudo)

- **Dual Smooth Champions (`<=45s`)**: `Draw Things CLI i8x` (8-step) leads at **`26.52s`** (`9.59 GB` Wired, `1.47x` Stock MPS `38.86s`, `0` swap); open-source `mflux 0.25.0` **100% Lossless BF16** hits **`36.33s`** (`15.09 GB`, beating `mflux Q8` `40.11s` & MPS `38.86s`, `0` swap).
### Apple M6 24GB Bare-Metal Verification (E-014 · `macOS 27.3` Metal 4 Record)

- **New All-Time Apple M6 Record (`25.67s`, `5.30x` Stock MPS)**: `macOS 27.3` Metal 4 accelerates `Draw Things CLI i8x` by **`+60.5%`** over `macOS 27.0` (`41.21s -> 25.67s warm`, `7.91 GB` Wired, `0` swap), flipping ahead of open-source `mflux Q8 INT8_QMM=1` (**`28.94s`**, `-21.5%` vs `INT8_QMM=0 36.85s`, `SSIM 0.855`). Lossless `mflux BF16` stays 🟢 Smooth at **`42.18s warm`** (`8.26 GB` Wired, `0` swap).

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 4.87s NAX Champion)

- **NAX `INT8_QMM=1` 4.87-Second Champion (`m5-ultra-96g-mflux-8bit-int8qmm`)**: `mflux 0.25.0` Q8 + `MLX_ENABLE_INT8_QMM=1` renders `1024x1024` (9 steps) in **`4.87s` warm / `8.55s` cold** (`-11.5%` pure NAX gain, `1.51x` Draw Things `7.34s`, `SSIM = 0.9492 / 21.48 dB` vs BF16, `46.03 GB` Wired, `0` swap). Companions: lossless `mflux BF16` **`5.88s` warm** (`49.28 GB`) and low-RAM `Draw Things i8x` (`22.40 GB`).
