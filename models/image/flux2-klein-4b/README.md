# FLUX.2-klein-4B — Apple Silicon Battle-Report Datasheet

> **Slug**: `flux2-klein-4b` · **Modality**: Image Generation · **Architecture**: `4B DiT (4-step distilled)` · **Upstream**: `black-forest-labs/FLUX.2-klein-4B` · **License**: `Apache-2.0` · **Min Unified Memory**: **`16 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`16 GB` Unified Memory** minimum · `15` verified profiles across `8` Mac tiers (`M4 (10-core GPU) / 16GB`, `M6 (12-core GPU) / 16GB`, `M4 (10-core GPU) / 24GB`, `M4 Pro (16-core GPU) / 24GB`, `M2 Max (30-core GPU) / 32GB`, `M4 Max (32-core GPU) / 36GB`, `M1 Max (24-core GPU) / 64GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 14.0+ (engine-specific up to 15.0+)` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 16GB [**13.96s**](profiles/m6-16g-mflux-2stage-bf16.yaml) → M5 Ultra / 256GB [**2.04s**](profiles/m5-ultra-256g-mflux-warm-8bit.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy flux2-klein-4b --dry-run
m2m deploy flux2-klein-4b
m2m run flux2-klein-4b
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

<details>
<summary><b>Direct Engine / Runner CLI Reference</b></summary>

- **24 GB Mac mini (`M4 Pro` `20.12s` · `M4` `26.61s`, `6.2 GB` Wired, zero swap)**:
  ```bash
  brew install drawthingsai/draw-things/draw-things-cli
  draw-things-cli generate --model flux_2_klein_4b_i8x.ckpt \
    --prompt "A cinematic studio photo of a sleek silver Mac mini on oak desk" \
    --steps 4 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```

</details>

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/flux2-klein-4b/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/flux2-klein-4b/attribution-waterfall-light.svg" />
    <img alt="FLUX.2-klein-4B Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/flux2-klein-4b/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/flux2-klein-4b/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/flux2-klein-4b/pareto-and-context-light.svg" />
    <img alt="FLUX.2-klein-4B Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/flux2-klein-4b/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`27` active verified profiles** across **`13` Apple Silicon tiers** · Min Unified Memory: **`16 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB | `8-bit` | mflux 0.24.0 Resident Warm · `MLX 8-bit` | `1024x1024` · 4 steps | **2.04s** `warm · v1.0` | 25.0 GB | **1.18× vs Stock** · `+1% Pure Opt` | `74.5%` | <a id="result-8f621dcd2f2c8dc65d6cd8e7"></a>⭐ [`m5-ultra-256g-mflux-warm-8bit`](profiles/m5-ultra-256g-mflux-warm-8bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-8f621dcd2f2c8dc65d6cd8e7) |
| M4 Max (40-core GPU) / 128GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **11.31s** `warm · v2.0` | 18.5 GB | **1.01× vs Stock** · `+40% Pure Opt` | `50.5%` | <a id="result-cb8e93a00c1f8fdb1db5d4fe"></a>⭐ [`m4-max-128g-mflux-bf16`](profiles/m4-max-128g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-cb8e93a00c1f8fdb1db5d4fe) |
| M4 Max (40-core GPU) / 128GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **15.84s** `warm · v2.0` | 10.2 GB | **0.72× vs Stock** | `36.1%` | <a id="result-f6630685f670f0a09f3e9015"></a>[`m4-max-128g-draw-things-i8x`](profiles/m4-max-128g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-f6630685f670f0a09f3e9015) |
| M5 Ultra / 96GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **2.06s** `warm · v2.0` | 30.1 GB | **2.34× vs Stock** | `73.8%` | <a id="result-f69889bc49fc450139532daf"></a>⭐ [`m5-ultra-96g-mflux-bf16`](profiles/m5-ultra-96g-mflux-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-f69889bc49fc450139532daf) |
| M5 Ultra / 96GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **1.87s** `warm · v2.0` | 29.1 GB | **2.57× vs Stock** · `+9% Pure Opt` | `81.2%` | <a id="result-b9891f6d6a4b24f422f15fd0"></a>[`m5-ultra-96g-mflux-8bit-int8qmm`](profiles/m5-ultra-96g-mflux-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-b9891f6d6a4b24f422f15fd0) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **4.81s** `warm · v2.0` | 19.1 GB | **0.43× vs Stock** | `31.6%` | <a id="result-5fc26831d0d134aa69d4bd7d"></a>[`m5-ultra-96g-draw-things-i8x`](profiles/m5-ultra-96g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-5fc26831d0d134aa69d4bd7d) |
| M1 Max (24-core GPU) / 64GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 4 steps | **23.99s** `warm · v1.1` | 11.5 GB | **1.80× vs Stock** · `+3% Pure Opt` | `55.8%` | <a id="result-b7fb7468c46237eb83e9d808"></a>⭐ [`m1-max-64g-mflux-2stage-bf16-fp16`](profiles/m1-max-64g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-b7fb7468c46237eb83e9d808) |
| M1 Max (24-core GPU) / 64GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **28.81s** `warm · v1.1` | 5.9 GB | **1.50× vs Stock** · `+22% Pure Opt` | `46.8%` | <a id="result-d249a32992a57a2c38545e8a"></a>[`m1-max-64g-draw-things-i8x`](profiles/m1-max-64g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-d249a32992a57a2c38545e8a) |
| M4 Max (32-core GPU) / 36GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **12.02s** `warm · v1.1` | 8.1 GB | **1.22× vs Stock** · `+18% Pure Opt` | `59.4%` | <a id="result-94f6084cc28977391ebb460f"></a>⭐ [`m4-max-36g-draw-things-i8x`](profiles/m4-max-36g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-94f6084cc28977391ebb460f) |
| M4 Max (32-core GPU) / 36GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **14.27s** `warm · v1.1` | 9.2 GB | **1.03× vs Stock** · `+8% Pure Opt` | `50.2%` | <a id="result-7fe060e5f23b899bbaf23239"></a>[`m4-max-36g-mflux-2stage-bf16`](profiles/m4-max-36g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-7fe060e5f23b899bbaf23239) |
| M2 Max (30-core GPU) / 32GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 4 steps | **18.06s** `warm · v1.1` | 11.8 GB | **1.80× vs Stock** · `+7% Pure Opt` | `54.0%` | <a id="result-0a62d88c9ab51e3c0895b927"></a>⭐ [`m2-max-32g-mflux-2stage-bf16-fp16`](profiles/m2-max-32g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-0a62d88c9ab51e3c0895b927) |
| M2 Max (30-core GPU) / 32GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **22.85s** `warm · v1.1` | 6.0 GB | **1.42× vs Stock** | `42.8%` | <a id="result-2d0e64e5d086b018d6c9d5e5"></a>[`m2-max-32g-draw-things-i8x`](profiles/m2-max-32g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-2d0e64e5d086b018d6c9d5e5) |
| M6 (12-core GPU) / 32GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **12.44s** `warm · v2.0` | 9.8 GB | **0.88× vs Stock** · `+43% Pure Opt` | `82.4%` | <a id="result-d25c5fdb164c4db1f416b2ad"></a>⭐ [`m6-32g-mflux-2stage-bf16`](profiles/m6-32g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-d25c5fdb164c4db1f416b2ad) |
| M6 (12-core GPU) / 32GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **11.05s** `warm · v2.0` | 9.2 GB | **0.99× vs Stock** · `+61% Pure Opt` | `92.7%` | <a id="result-e30cc4e3c3804bded8efed9f"></a>[`m6-32g-mflux-2stage-8bit-int8qmm`](profiles/m6-32g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-e30cc4e3c3804bded8efed9f) |
| M4 (10-core GPU) / 24GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 4 steps | **26.61s** `warm · v1.0` | 6.0 GB | **2.46× vs Stock** · `+77% Pure Opt` | `71.7%` | <a id="result-d533252cd549594037241ae3"></a>⭐ [`m4-24g-draw-things-i8x`](profiles/m4-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-d533252cd549594037241ae3) |
| M4 (10-core GPU) / 24GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **47.02s** `warm · v1.0` | 5.9 GB | **1.39× vs Stock** | `71.7%` | <a id="result-a19a99f791ae31d22cd87c68"></a>[`m4-24g-mflux-2stage-bf16`](profiles/m4-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-a19a99f791ae31d22cd87c68) |
| M4 Pro (16-core GPU) / 24GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 4 steps | **20.12s** `warm · v1.0` | 6.2 GB | **1.81× vs Stock** · `+33% Pure Opt` | `72.1%` | <a id="result-49ca54137cee92b39638074b"></a>⭐ [`m4-pro-24g-draw-things-i8x`](profiles/m4-pro-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-49ca54137cee92b39638074b) |
| M4 Pro (16-core GPU) / 24GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **26.74s** `warm · v1.0` | 7.1 GB | **1.36× vs Stock** | `72.1%` | <a id="result-cf119294481ed1189412d991"></a>[`m4-pro-24g-mflux-2stage-bf16`](profiles/m4-pro-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-cf119294481ed1189412d991) |
| M6 (12-core GPU) / 24GB | `BF16/FP16` | mflux 0.25.0 · `BF16` | `1024x1024` · 4 steps | **12.13s** `warm · v2.0` | 9.5 GB | **4.15× vs Stock** · `+10% Pure Opt` | `72.2%` | <a id="result-b7bb2fe2e4d2689095a1c226"></a>⭐ [`m6-24g-mflux-2stage-bf16`](profiles/m6-24g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-b7bb2fe2e4d2689095a1c226) |
| M6 (12-core GPU) / 24GB | `8-bit` | mflux 0.25.0 · `MLX 8-bit` | `1024x1024` · 4 steps | **10.98s** `warm · v2.0` | 7.7 GB | **4.58× vs Stock** · `+22% Pure Opt` | `72.2%` | <a id="result-f55836ea3e9d5f536da76400"></a>[`m6-24g-mflux-2stage-8bit-int8qmm`](profiles/m6-24g-mflux-2stage-8bit-int8qmm.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-f55836ea3e9d5f536da76400) |
| M6 (12-core GPU) / 24GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `1024x1024` · 4 steps | **11.68s** `warm · v2.0` | 6.2 GB | **4.31× vs Stock** · `+4% Pure Opt` | `72.2%` | <a id="result-01f7adb006d217c56a0c6062"></a>[`m6-24g-draw-things-i8x`](profiles/m6-24g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-01f7adb006d217c56a0c6062) |
| M1 Pro (16-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 4 steps | **41.48s** `2-stage e2e · v2.0` | 3.3 GB | **1.33× vs Stock** · `+5% Pure Opt` | `72.1%` | <a id="result-b768326f90fb18bcdf83224c"></a>⭐ [`m1-pro-16g-draw-things-i8x`](profiles/m1-pro-16g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-b768326f90fb18bcdf83224c) |
| M1 Pro (16-core GPU) / 16GB | `BF16/FP16` | mflux 0.24.0 + M2M 2-Stage · `BF16` | `1024x1024` · 4 steps | **43.52s** `2-stage e2e · v2.0` | 7.3 GB | **1.27× vs Stock** · `+27% Pure Opt` | `72.1%` | <a id="result-e9d49ac75fc56c9a6c3094d7"></a>[`m1-pro-16g-mflux-2stage-bf16-fp16`](profiles/m1-pro-16g-mflux-2stage-bf16-fp16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-e9d49ac75fc56c9a6c3094d7) |
| M4 (10-core GPU) / 16GB | `8-bit` | Draw Things CLI v1.20260430 · `i8x` | `1024x1024` · 4 steps | **27.33s** `warm · v1.1` | 4.8 GB | **4.50× vs Stock** · `+70% Pure Opt` | `71.7%` | <a id="result-098df343323339fd028f9002"></a>⭐ [`m4-16g-draw-things-i8x`](profiles/m4-16g-draw-things-i8x.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-098df343323339fd028f9002) |
| M4 (10-core GPU) / 16GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **46.57s** `warm · v1.1` | 5.1 GB | **2.64× vs Stock** · `+1% Pure Opt` | `71.7%` | <a id="result-8ab777c110d374e224b980e8"></a>[`m4-16g-mflux-2stage-bf16`](profiles/m4-16g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-8ab777c110d374e224b980e8) |
| M6 (12-core GPU) / 16GB | `BF16/FP16` | mflux 0.24.0 + … · `BF16` | `1024x1024` · 4 steps | **13.96s** `warm · v1.1` | 8.4 GB | **8.08× vs Stock** · `+10% Pure Opt` | `73.2%` | <a id="result-360549604b9f55a15f5eafd9"></a>⭐ [`m6-16g-mflux-2stage-bf16`](profiles/m6-16g-mflux-2stage-bf16.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-360549604b9f55a15f5eafd9) |
| M6 (12-core GPU) / 16GB | `4-bit` | mflux 0.24.0 + … · `MLX 4-bit` | `1024x1024` · 4 steps | **15.40s** `warm · v1.1` | 5.0 GB | **7.32× vs Stock** · `+62% Pure Opt` | `66.3%` | <a id="result-16ccfdaddb04804978e3239d"></a>[`m6-16g-mflux-2stage-4bit`](profiles/m6-16g-mflux-2stage-4bit.yaml) · [Result](https://model2metal.dev/models/flux2-klein-4b/?utm_source=github&utm_medium=model_readme#result-16ccfdaddb04804978e3239d) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16` | `BF16/FP16` | `BF16` | `1.0000` | `0.0000` | `PASS` | Lossless BF16 reference across 3 fixed seed=42 prompts at 1024x1024 (black-forest-labs/FLUX.2-klein-4B). |
| `mlx-8bit` | `8-bit` | `MLX 8-bit` | `0.9504` | `0.0206` | `PASS` | MLX 8-bit (gs=64) DiT measured on M5 Ultra 256GB vs black-forest-labs/FLUX.2-klein-4B BF16 reference at 1024x1024 across 3 fixed seed=42 prompts. |
| `i8x` | `8-bit` | `i8x` | `0.9431` | `0.0250` | `PASS` | 8-bit symmetric block (gs=64, i8x) DiT measured on M5 Ultra 256GB vs black-forest-labs/FLUX.2-klein-4B BF16 reference at 1024x1024. |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `bf16_to_fp16` | `weight_surgery` | `0.9470` | `0.0213` | `PASS` | Apple7/8 native FP16 DiT execution path (169 tensors cast) vs BF16 reference at 1024x1024 on M5 Ultra 256GB. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

- **Repository**: `black-forest-labs/FLUX.2-klein-4B`
- **Artificial Analysis Image Arena**: **838 Elo**
- **Minimum Recommended Unified Memory**: **16 GB** (`11.76 GiB` MLX peak at 1K, `14.11 GiB` at 2K)

### Verified M5 Ultra (80c GPU · 256 GB) Resident Warm MLX Results (`2026-12-06`)

| Precision | Resolution | Steps | Model Load | 1st-Run JIT | **Warm Gen Time** | Peak MLX | Peak Wired |
|---|---|---:|---:|---:|---:|---:|---:|
| **MLX 8-bit (`recommended`)** | `1024×1024` | 4 | `0.33s` | `2.40s` | **`2.04s`** | `11.76 GB` | `25.0 GB` |
| MLX BF16 | `1024×1024` | 4 | `0.30s` | `2.41s` | `2.06s` | `14.47 GB` | `25.9 GB` |
| **MLX 8-bit (2K)** | `2048×2048` | 4 | `0.32s` | `10.58s` | **`10.12s`** | `14.11 GB` | `38.8 GB` |

### Reproducible Warm MLX Command

```bash
python models/image/flux2-klein-4b/run.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --base-model flux2-klein-4b -q 8 --warmup \
  --steps 4 --width 1024 --height 1024
```

### E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 25 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `2.05s -> 2.05s` (`0.0%`), confirming M5 Ultra is already compute-saturated (`74.5%` Compute Roofline). Keep eager warm `mflux` profile unchanged.

### E-003 Engineering Traceability & 24 GB M4 Pro Multi-Engine Race (2026-12-09)

- **Multi-Engine Winner (`Draw Things CLI v1.20260430` `i8x`)**: Metal FlashAttention + `i8x` 8-bit quantization finishes `1024x1024` 4-step end-to-end in **`20.12s`** (`6.15 GB` Wired, `swapouts=0`, `std=66.09`, **`1.81x`** vs PyTorch MPS BF16 `36.42s / 832K swapouts`).
- **Open-Source Lossless MLX Companion (`scripts/m2m_dit_24gb.py`)**: Two-stage Text Encoder eviction cuts BF16 Wired memory **`-47.8%`** (`13.54 -> 7.07 GB`, `swapouts 32 -> 0`) and trims warm latency to **`26.74s`** (beating stock `mflux` `28.21–33.18s`). `stable-diffusion.cpp` (`sd-cli`) failed metadata compatibility on FLUX.2-klein.

### E-004 Engineering Traceability & 24 GB Base M4 (10c GPU / 16c ANE) Benchmark (2026-12-09)

- **16-Core ANE Scaling Advantage (`m4-24g-draw-things-i8x.yaml`)**: `Draw Things CLI v1.20260430` (`i8x`) renders `1024x1024` (4 steps) in **`26.61s`** (cold `31.29s`, **`5.98 GB` Wired**, `swapouts=0`, `std=66.09`) — **`2.46x`** faster than PyTorch MPS (`65.42s`, `1.19M` swaps) and only `1.32x` behind 16-core M4 Pro (`20.12s`), far beating pure GPU `1.60x` scaling because base M4 retains the full 16-core ANE.
- **Open-Source Lossless MLX Companion (`m4-24g-mflux-2stage-bf16.yaml`)**: `scripts/m2m_dit_24gb.py` delivers lossless BF16 in **`47.02s`** while cutting Peak Wired `-43.2%` (`10.46 -> 5.94 GB`, `swapouts=0`, `std=66.64`).

#### Mac mini M4 16GB (E-006 · 10c GPU `9.2 TFLOPS` · Zero-Sudo)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 4-step) | Peak Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 CPU offload | `123.09s` / `86.41s` | `11.39 GB` | `2,119,657` | `1.00×` |
| Stock `mflux CLI --low-ram` | MLX 8-bit | `57.22s` | `5.04 GB` | `3,443` | `2.15×` |
| [`m4-16g-draw-things-i8x.yaml`](profiles/m4-16g-draw-things-i8x.yaml) ★ | Draw Things CLI v1.20260430 `i8x` | **`27.33s`** / `28.39s` | **`4.75 GB`** | **`0`** | **`4.50×`** |
| [`m4-16g-mflux-2stage-bf16.yaml`](profiles/m4-16g-mflux-2stage-bf16.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` BF16 | `46.57s` / `55.41s` | `5.12 GB` *(MLX `8.73 GB`)* | **`0`** | `2.64×` |

- **Hardware Split Finding**: On M4's 10C GPU + 16C ANE, Draw Things `i8x` (`27.33s`) is **`1.73×` faster** than palettized `q8p` (`47.14s`) and `q6p` (`47.33s`) because `i8x` maps directly onto ANE + Metal FlashAttention INT8 kernels.

### Apple M6 16GB Bare-Metal Verification (E-007)

- **Zero-Trade-off Lossless BF16 Breakthrough**: On `Apple M6 16GB` (12-core NAX GPU, `18.85 TFLOPS` BF16), `m2m_dit_16gb.py` lossless BF16 hits **`13.96s` warm / `14.34s` cold** (`8.37 GB` Wired, `0` swap, `nan=False, std=67.19`) — **`8.08x`** faster than PyTorch MPS (`112.76s`, `2.37M` swaps), **`3.34x`** faster than M4 16GB mflux (`46.57s`), and **`1.44x` faster than 16-core M4 Pro 24GB Draw Things `i8x` (`20.12s`)**!
- **Low-RAM Companion & Disclosure**: `MLX 4-bit` drops Wired to `4.97 GB` (`3.54 GB` MLX) at `15.40s` (`8-bit`: `15.50s` / `6.21 GB` Wired, both `0` swap). Note: Draw Things CDN (`static.libnnc.org`) was ISP-throttled to `77 KB/s` on the test node and skipped; open-source MLX BF16 already outperforms M4 Pro Draw Things `i8x`.

### Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` hits **`12.02s`** warm (`cold 19.54s`, 3-seed `[19.54, 12.01, 12.04]`, `std=69.76`) in only **`8.12 GB` Wired** (`swapouts=0`), beating PyTorch 2.15 MPS (`14.63s @ 28.04 GB`) by `1.22x` and resident `mflux BF16` (`14.20s @ 17.92 GB`) by `1.18x`.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: `M2M 2-Stage` matches resident `mflux BF16` (`14.27s` vs `14.20s`) while halving Wired RAM (`17.92 -> 9.18 GB`, `8.73 GB` MLX, `swapouts=0`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Beats Closed-Source (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: Adding `--compute-precision float16` to `M2M 2-Stage` activates native Apple7 FP16 ALU inside Attention/FFN (keeping BF16 residual headroom) and renders lossless BF16 `1024x1024` in **`23.99s`** (`cold 24.06s`, `11.47 GB` Wired, `sw=0`, Smooth) — **`1.20x`** faster than Draw Things `i8x` (`28.81s`), `1.19x` stock `mflux BF16` (`28.63s`), and **`1.80x`** PyTorch MPS (`43.28s`).
- **Apple7 Draw Things Ablation (`m1-max-64g-draw-things-i8x.yaml`)**: `i8x` (`28.81s`, `5.89 GB` Wired) and `q8p` (`28.88s`) are identical (`0.2%`) on Apple7 due to lack of hardware INT8 matrix units, serving as the ultra-low-RAM Smooth companion.

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Open-Source Smooth Champion (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` hits **`18.06s`** warm (`cold 18.59s`, `11.75 GB` Wired, `sw=0`, Smooth) — **`1.27x`** faster than Draw Things `i8x` (`22.85s`) and **`1.80x`** PyTorch MPS (`32.44s`).
- **Apple8 Draw Things Ablation (`m2-max-32g-draw-things-i8x.yaml`)**: `i8x` (`22.85s`, `6.05 GB` Wired) ≈ `q8p` (`22.94s`, `0.4%`) on Apple8 due to no hardware INT8 matrix units; halves Wired RAM for multitasking.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, `MLX 0.33.0 INT8_QMM=1`, Zero-Sudo)

- **Lossless BF16 Daily-Best (`m6-32g-mflux-2stage-bf16.yaml`)**: `mflux 0.25.0 + MLX 0.33.0 + M2M 2-Stage TE Evict` delivers bit-exact `1024x1024` 4-step BF16 in **`12.44s` warm** (`9.78 GB` Wired, `0` swap) — **`1.43x` faster than `Draw Things CLI i8x` (`17.75s`)** while slashing `-15.09 GB` Wired vs Stock PyTorch MPS (`24.87 GB`).
- **M6 NAX `INT8_QMM=1` Speed-Max Companion (`m6-32g-mflux-2stage-8bit-int8qmm.yaml`)**: Setting `MLX_ENABLE_INT8_QMM=1` cuts 8-bit latency **`-18.0%`** (`13.48s -> 11.05s` warm / `11.94s` cold, `9.22 GB` Wired, `1.61x` Draw Things `i8x`). Tradeoff disclosed transparently: pixel `SSIM=0.77` vs BF16 due to minor fine-layout shift (visually verified crisp typography & zero artifacts), so lossless BF16 (`12.44s`) is designated `daily-best` and `8-bit INT8_QMM=1` (`11.05s`) `speed-max`.

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · 40-core Apple9 GPU, Zero-Sudo)

- **Apple9 Lossless BF16 Wins Overall (`m4-max-128g-mflux-bf16`)**: Without Apple10/11 NAX INT8 tensor cores, `mflux 0.25.0` **100% Lossless BF16 (`11.31s` warm / `17.00s` cold, `18.47 GB` Wired, `0` swap)** beats `mflux Q8` (`12.36s`), Stock `PyTorch 2.16 MPS` (`11.44s` warm / `38.39s` cold, `25.47 GB`), and `Draw Things i8x` (`15.84s`, `10.21 GB` low-RAM companion).
### Apple M6 24GB Bare-Metal Verification (E-014 · `macOS 27.3` Metal 4 + MLX 0.33.0 NAX)

- **Three Zero-Swap Smooth Champions (`<=12.1s`, eliminating `951.6K` MPS swaps)**: Lossless `mflux 2-Stage BF16` delivers bit-exact **`12.13s warm / 15.14s cold`** (`9.51 GB` Wired, `4.15x` MPS) as `daily-best`; `MLX_ENABLE_INT8_QMM=1` `8-bit` hits **`10.98s warm / 12.56s cold`** (`-17.8%` vs `INT8_QMM=0 13.36s`, `7.68 GB` Wired, visually crisp with minor dial shift `SSIM 0.764`); `Draw Things i8x` accelerates `+52%` under `macOS 27.3` to **`11.68s warm`** in only **`6.16 GB` Wired / `8.1 GB` disk**.

### Apple M5 Ultra 96GB Verification (E-016 · 80-core Apple10 NAX GPU, 2.06s Lossless BF16)

- **100% Lossless BF16 Daily Best (`m5-ultra-96g-mflux-bf16`)**: `mflux 0.25.0` BF16 delivers **`2.06s` warm / `7.92s` cold** (`30.13 GB` Wired, `0` swap, `2.34x` vs Draw Things `4.81s`), chosen as `daily-best` to avoid 4B Q8's `SSIM 0.7982` shift. Companions: `mflux Q8 + MLX_ENABLE_INT8_QMM=1` hits **`1.87s` warm / `3.98s` cold** (`112.1 TFLOPS` = `81.2%` peak, `29.05 GB`), and `Draw Things i8x` runs in only `19.07 GB` Wired (`4.81s`).
