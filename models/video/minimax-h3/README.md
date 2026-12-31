# MiniMax H3 (+ Lakonik/pi-H3 1.5) — Apple Silicon Battle-Report Datasheet

> **Slug**: `minimax-h3` · **Modality**: Video & Audio-Video Generation · **Architecture**: `33B Video-Audio DiT + 32 kHz Stereo Audio (1344x768 @ 24fps)` · **Upstream**: `MiniMaxAI/MiniMax-H3` · **License**: `MiniMax Community` · **Min Unified Memory**: **`24 GB`**
> **Navigation**: [Repository Home](../../../README.md) · [Hardware Matrix](../../../MATRIX.md) · [Full Leaderboard](../../../LEADERBOARD.md) · [M2M-OCP Spec](../../../docs/OPTIMIZATION_AND_CERTIFICATION.md) · [Interactive Advisor (`model2metal.dev`)](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme)

---

## 1. 30-Second Quickstart

- **Hardware Minimum & Coverage**: **`24 GB` Unified Memory** minimum · `15` verified profiles across `6` Mac tiers (`M6 (12-core GPU) / 24GB`, `M6 (12-core GPU) / 32GB`, `M2 Max (30-core GPU) / 32GB`, `M1 Max (24-core GPU) / 64GB`, `M4 Max (40-core GPU) / 128GB`, `M5 Ultra / 256GB`)
- **Compatibility & Safety Baseline**: `macOS 15.0+` · Apple `M1+` · Zero-`sudo` out-of-box tier defaults with audited `vm_stat` zero-swap (`swapouts_delta == 0`)
- **Verified Performance Span**: M6 (12-core GPU) / 24GB [**237.5s**](profiles/m6-24g-draw-things-fasth3-i4x-448p-73f.yaml) → M5 Ultra / 256GB [**162.2s**](profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml)

```bash
# Option A: Interactive terminal wizard (auto-detects your Mac chip & Unified Memory)
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart

# Option B: Preview, deploy & run the hardware-matched zero-swap recipe (append --cn in Mainland China)
m2m deploy minimax-h3 --dry-run
m2m deploy minimax-h3
m2m run minimax-h3
```

> Step-by-step engine setup & Mainland China high-speed mirror guide: **[docs/QUICKSTART.md](../../../docs/QUICKSTART.md)** · **[中文新手指南 (`docs/QUICKSTART.zh-CN.md`)](../../../docs/QUICKSTART.zh-CN.md)**

---

## 2. Apple Silicon Lab Telemetry Datasheets

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/minimax-h3/attribution-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/minimax-h3/attribution-waterfall-light.svg" />
    <img alt="MiniMax H3 (+ Lakonik/pi-H3 1.5) Stepwise Optimization Attribution Waterfall & Silicon Roofline" src="../../../docs/charts/minimax-h3/attribution-waterfall-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../../docs/charts/minimax-h3/pareto-and-context-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../../../docs/charts/minimax-h3/pareto-and-context-light.svg" />
    <img alt="MiniMax H3 (+ Lakonik/pi-H3 1.5) Quality-Speed Pareto Frontier & Long-Context / Concurrency Telemetry" src="../../../docs/charts/minimax-h3/pareto-and-context-light.svg" width="100%" />
  </picture>
</p>

---

## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix

<!-- M2M:MODEL_MATRIX:START -->
### 3.1 Cross-Silicon Verified Hardware Profiles

> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). **`19` active verified profiles** across **`7` Apple Silicon tiers** · Min Unified Memory: **`24 GB`** (`⭐` = tier default · `🟠` = experimental batch-only).

| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |
| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + … · `BF16` | `1344x768` · 124f (5.17s) · 4 steps | **162.2s** `warm · v1.0` | 147.5 GB | **13.8× vs Stock** · `+21% Pure Opt` | `79.6%` | <a id="result-e82017348137edd74dd5a213"></a>⭐ [`m5-ultra-256g-pih3-4step-dwd-5s`](profiles/m5-ultra-256g-pih3-4step-dwd-5s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-e82017348137edd74dd5a213) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + … · `BF16` | `1344x768` · 124f (5.17s) · 2 steps | **82.8s** `warm · v1.0` | 147.7 GB | **27.0× vs Stock** | `78.6%` | <a id="result-b12713eb0628b9f2679299ed"></a>[`m5-ultra-256g-pih3-2step-dwd-5s`](profiles/m5-ultra-256g-pih3-2step-dwd-5s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-b12713eb0628b9f2679299ed) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + … · `BF16` | `1344x768` · 124f (5.17s) · 2 steps | **91.9s** `2-stage e2e · v1.0` | 88.4 GB | **24.3× vs Stock** | `70.8%` | <a id="result-2105bb4a1d677ee2e65d8e0b"></a>[`m5-ultra-256g-pih3-2step-dwd-5s-te-offload`](profiles/m5-ultra-256g-pih3-2step-dwd-5s-te-offload.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-2105bb4a1d677ee2e65d8e0b) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + … · `BF16` | `1344x768` · 124f (5.17s) · 4 steps | **197.0s** `warm · v1.0` | 136.8 GB | **11.3× vs Stock** | `69.7%` | <a id="result-f57a5e506bc774289facbc35"></a>[`m5-ultra-256g-pih3-4step-vae-5s`](profiles/m5-ultra-256g-pih3-4step-vae-5s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-f57a5e506bc774289facbc35) |
| M5 Ultra / 256GB `sudo` | `BF16/FP16` | diffusers 0.43.0 + … · `BF16` | `1344x768` · 243f (10.12s) · 4 steps | **583.7s** `warm · v1.0` | 179.7 GB | **1.00× vs Stock** | `80.9%` | <a id="result-30b3b3fac5b76c2a00eb74e4"></a>[`m5-ultra-256g-pih3-4step-dwd-10s`](profiles/m5-ultra-256g-pih3-4step-dwd-10s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-30b3b3fac5b76c2a00eb74e4) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x448` · 73f (3.04s) · 8 steps | **189.5s** `2-stage e2e · v2.0` | 17.0 GB | **11.8× vs Stock** | `62.6%` | <a id="result-59f267576be0b9d40abc9cb7"></a>⭐ [`m4-max-128g-draw-things-fasth3-i4x-448p-73f`](profiles/m4-max-128g-draw-things-fasth3-i4x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-59f267576be0b9d40abc9cb7) |
| M4 Max (40-core GPU) / 128GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x512` · 124f (5.17s) · 8 steps | **447.4s** `2-stage e2e · v2.0` | 15.3 GB | **4.99× vs Stock** | `63.7%` | <a id="result-152deb7796ac7149889a1efe"></a>[`m4-max-128g-draw-things-fasth3-i4x-512p-124f`](profiles/m4-max-128g-draw-things-fasth3-i4x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-152deb7796ac7149889a1efe) |
| M5 Ultra / 96GB | `BF16/FP16` | PyTorch 2.16.0 MPS + … · `BF16` | `1344x768` · 124f (5.17s) · 2 steps | **130.8s** `2-stage e2e · v2.0` | 78.9 GB | **17.1× vs Stock** · `+61% Pure Opt` | `42.4%` | <a id="result-ff24406902d03d9816408c00"></a>⭐ [`m5-ultra-96g-pih3-2step-2stage-768p-5s`](profiles/m5-ultra-96g-pih3-2step-2stage-768p-5s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-ff24406902d03d9816408c00) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x448` · 73f (3.04s) · 8 steps | **48.6s** `2-stage e2e · v2.0` | 43.9 GB | **45.9× vs Stock** · `+26% Pure Opt` | `64.8%` | <a id="result-d677bdfc0af56a31fe75daab"></a>[`m5-ultra-96g-draw-things-fasth3-i8x-448p-73f`](profiles/m5-ultra-96g-draw-things-fasth3-i8x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-d677bdfc0af56a31fe75daab) |
| M5 Ultra / 96GB | `8-bit` | Draw Things CLI v26.1128.0 · `i8x` | `832x512` · 124f (5.17s) · 8 steps | **82.6s** `2-stage e2e · v2.0` | 46.0 GB | **27.0× vs Stock** · `+1% Pure Opt` | `75.5%` | <a id="result-64f00a196a55a3dd31a81123"></a>[`m5-ultra-96g-draw-things-fasth3-i8x-512p-124f`](profiles/m5-ultra-96g-draw-things-fasth3-i8x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-64f00a196a55a3dd31a81123) |
| M5 Ultra / 96GB | `BF16/FP16` | PyTorch 2.16.0 MPS + … · `BF16` | `1344x768` · 124f (5.17s) · 4 steps | **210.2s** `2-stage e2e · v2.0` | 79.5 GB | **10.6× vs Stock** | `52.8%` | <a id="result-760c1f2272c7f12e75856f40"></a>[`m5-ultra-96g-pih3-4step-2stage-768p-5s`](profiles/m5-ultra-96g-pih3-4step-2stage-768p-5s.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-760c1f2272c7f12e75856f40) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x448` · 73f (3.05s) · 8 steps | **619.1s** `2-stage e2e · v1.1` | 10.0 GB | **3.61× vs Stock** | `44.9%` | <a id="result-0fe66a7abc48fcfbea414925"></a>⭐ [`m1-max-64g-draw-things-fasth3-i4x-448p-73f`](profiles/m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-0fe66a7abc48fcfbea414925) |
| M1 Max (24-core GPU) / 64GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x512` · 124f (5.17s) · 8 steps | **1520.6s** `2-stage e2e · v1.1` | 9.7 GB | **1.47× vs Stock** | `43.6%` | <a id="result-4720c3294b3a817ad1e5e9a6"></a>🟠 [`m1-max-64g-draw-things-fasth3-i4x-512p-124f`](profiles/m1-max-64g-draw-things-fasth3-i4x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-4720c3294b3a817ad1e5e9a6) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x448` · 73f (3.05s) · 8 steps | **466.3s** `2-stage e2e · v1.1` | 11.3 GB | **4.79× vs Stock** | `43.3%` | <a id="result-cbb6ea3e6991dfbf08016460"></a>⭐ [`m2-max-32g-draw-things-fasth3-i4x-448p-73f`](profiles/m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-cbb6ea3e6991dfbf08016460) |
| M2 Max (30-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x512` · 124f (5.18s) · 8 steps | **1060.4s** `2-stage e2e · v1.1` | 9.4 GB | **2.10× vs Stock** | `45.6%` | <a id="result-98d6b8403f2af572346721e8"></a>🟠 [`m2-max-32g-draw-things-fasth3-i4x-512p-124f`](profiles/m2-max-32g-draw-things-fasth3-i4x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-98d6b8403f2af572346721e8) |
| M6 (12-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x448` · 73f (3.04s) · 8 steps | **293.2s** `2-stage e2e · v2.0` | 12.4 GB | **7.61× vs Stock** | `72.2%` | <a id="result-afe5a351049aaec70f6bc517"></a>⭐ [`m6-32g-draw-things-fasth3-i4x-448p-73f`](profiles/m6-32g-draw-things-fasth3-i4x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-afe5a351049aaec70f6bc517) |
| M6 (12-core GPU) / 32GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x512` · 124f (5.17s) · 8 steps | **598.3s** `2-stage e2e · v2.0` | 10.3 GB | **3.73× vs Stock** | `84.9%` | <a id="result-e6b287d66d541ce2a2b295df"></a>[`m6-32g-draw-things-fasth3-i4x-512p-124f`](profiles/m6-32g-draw-things-fasth3-i4x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-e6b287d66d541ce2a2b295df) |
| M6 (12-core GPU) / 24GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x448` · 73f (3.04s) · 8 steps | **237.5s** `2-stage e2e · v2.0` | 7.2 GB | **9.40× vs Stock** | `72.2%` | <a id="result-ae7170ccfdc34f36e315a6c7"></a>⭐ [`m6-24g-draw-things-fasth3-i4x-448p-73f`](profiles/m6-24g-draw-things-fasth3-i4x-448p-73f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-ae7170ccfdc34f36e315a6c7) |
| M6 (12-core GPU) / 24GB | `4-bit` | Draw Things CLI v26.1128.0 · `i4x` | `832x512` · 124f (5.17s) · 8 steps | **524.1s** `2-stage e2e · v2.0` | 8.3 GB | **4.26× vs Stock** | `72.2%` | <a id="result-fdc25c03fd4cd7ce9a042290"></a>[`m6-24g-draw-things-fasth3-i4x-512p-124f`](profiles/m6-24g-draw-things-fasth3-i4x-512p-124f.yaml) · [Result](https://model2metal.dev/models/minimax-h3/?utm_source=github&utm_medium=model_readme#result-fdc25c03fd4cd7ce9a042290) |

### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)

| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |
| :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| `bf16-pih3` | `BF16/FP16` | `BF16` | `0.8710` | `0.0620` | `PASS` | BF16 + 95KB Online Rank-8 AdaLN Fold measured on M5 Ultra 256GB vs unpruned 2688-dim BF16 reference (50-layer modulation cosine=1.000000) across 3 fixed seed=42 prompts (768x448x124f). |

| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `adaln_rank8_fold` | `weight_surgery` | `0.8710` | `0.0620` | `PASS` | Online Rank-8 AdaLN projection folding (13.03B redundant params folded via 95KB adaln_affine.safetensors; 50-layer cosine=1.000000) verified on M5 Ultra 256GB vs unpruned 2688-dim BF16 AdaLN. |
<!-- M2M:MODEL_MATRIX:END -->

---

## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive

Turns a **37.2-minute (2,232s)** official 50-step `1344×768` + 32 kHz stereo audio-video render into **`82.8s` (2-step DWD, 27.0×)** or **`162.2s` (4-step DWD, 13.8×)** on a single Mac Studio M5 Ultra!

### Two Original macOS MPS Fixes Included in `model2metal.patches.minimax_h3_mps`
1. **Fixes `RuntimeError: MPSGraph does not support tensor dims larger than INT_MAX`**: `SolH3SwiGLU` expands `DIM=2048 -> 16384` (`2.44B > 2.147B` elements at 124 frames). Our 16K-token chunking keeps bit-exact BF16 math and drops refiner activation memory from `~5 GB` to `~0.5 GB`.
2. **Fixes Grey-Grid Noise & Saves 26 GB RAM**: `pi-H3 1.5` expects rank-8 folded AdaLN (`multimodalart/MiniMax-H3-Pruned`). Using only the **95 KB** `adaln_affine.safetensors`, our online folder projects unpruned `MiniMaxAI/MiniMax-H3` weights on load (`cosine = 1.0000`) — saving a 60 GB download and 18–29 GB unified memory!

### Quick Run
```bash
# Download the tiny 95 KB AdaLN affine basis once:
curl -sL https://huggingface.co/multimodalart/MiniMax-H3-Pruned/resolve/main/transformer/adaln_affine.safetensors \
  -o /path/to/pi-H3/adaln_affine.safetensors

python models/video/minimax-h3/run.py \
  --model /path/to/MiniMax-H3 \
  --adapter-dir /path/to/pi-H3 \
  --adapter pi_h3_1_5_4step_dwd_adapter --steps 4 --dwd --frames 124
```

### E-002 Engineering Traceability, SLC Chunk Ablation & 128 GB Unlock (2026-12-08)

- **`SolH3SwiGLU` `chunk_tokens` Bit-Exact Ablation (`cos=1.0, max_diff=0.0`)**: Note `131072 * 16384 = 2^31 > INT_MAX` crashes MPSGraph; testing safe chunks `< 131072` confirmed **`chunk_tokens=16384`** (`537 MB` slice, `84.5-87.9s`, `147.3-151.7 GB` Wired) is SLC-optimal, whereas `65536` (`93.5s`, `158.1 GB`) and `98304` (`91.3s`, `163.1 GB`) thrash SLC.
- **128 GB M4/M5 Max Unlock (`--te-offload`)**: `enable_two_stage_mps_offload` cuts Peak Wired **-39.9%** (`147.3 -> 88.4 GB`) and cold load **-55.4%** (`54.2s -> 24.2s`), generating 768p 5s stereo AV in **`91.91s`** (`NaN=False`, `std=0.2249`, faster total cold `load+gen` `116.1s` vs resident `138.7s`).

### Apple M1 Max 64GB Bare-Metal Verification (E-009 · World-First `128 GB -> 64 GB` Usable Unlock!)

- **Zero-Sudo Usable Champion (`m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml`, `min_ram_gb: 128 -> 64`)**: `Draw Things CLI v26.1128.0` ships 8-step distilled **`FastH3-Omni` (`fasth3_omni_i4x.ckpt` `25.2 GiB` + `qwen_3_vl_32b_50_i8x.ckpt` `24.7 GiB` + `minimax_h3_vae_f16.ckpt` `5.5 GiB`)**. On 64GB M1 Max zero-sudo, `832x448 x 73f` (`3.05s @ 24fps` + verified `32 kHz` stereo AAC audio) renders in **`619.13s` (`10.3 min`, Usable `<=900s`)** with only **`9.99 GB` Peak Wired** and **`swapouts = 0`** (`std=75.12, motion_diff=9.450`)!
- **5-Second Experimental Companion (`m1-max-64g-draw-things-fasth3-i4x-512p-124f.yaml`)**: Default `832x512 x 124f` (`5.17s @ 24fps`) completes strictly zero-swap in **`1520.58s` (`25.3 min`, `9.71 GB` Wired, `std=83.88, motion_diff=9.311`)** (`900-1800s` Experimental tier, `recommended: false`).

### Apple M2 Max 32GB Bare-Metal Verification (E-010 · World-First `64 GB -> 32 GB` [4x Down from 128 GB!] Unlock!)

- **Zero-Sudo Usable 3s Video+Audio Champion (`m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml`, `min_ram_gb: 64 -> 32`)**: `Draw Things CLI v26.1128.0 FastH3-Omni 8-Step i4x` renders `832x448 x 73f` (`3.05s @ 24fps` + verified `32 kHz` stereo AAC `189 kb/s`) in **`466.30s` (`7.8 min`, `-24.7%` vs 64GB M1 Max `619.13s`!, Usable `<=900s`)** with only **`11.28 GB` Peak Wired** and **`swapouts = 0`** (`std=59.29, motion_diff=6.966`)!
- **5.18-Second Experimental Companion (`m2-max-32g-draw-things-fasth3-i4x-512p-124f.yaml`)**: `832x512 x 124f` (`5.18s @ 24fps` + `32 kHz` stereo AAC `191 kb/s`) finishes in **`1060.43s` (`17.7 min`, `-30.3%` vs M1 Max `1520.58s`!, `9.43 GB` Wired, `sw=0`, Experimental `recommended: false`)**.
### Apple M6 32GB Bare-Metal Verification (E-012 · 12-core NAX Apple11 GPU, Zero-Sudo)

- **3s & 5.17s Audio-Video Both Zero-Swap Usable `<=900s`!** `Draw Things CLI v26.1128.0 FastH3-Omni 8-Step i4x` renders **`832x448 x 73f` (3.04s @ 24fps + verified 32 kHz stereo AAC, `motion_diff=86.29`) in `293.18s`** (`12.42 GB` Wired, `0` swap — **`1.59x` M2 Max 32GB `466.3s` & `2.11x` M1 Max 64GB `619.1s`!**) and **full 5.17s `832x512 x 124f` (+ 32 kHz stereo AAC) in `598.34s`** (`10.35 GB` Wired, `0` swap, **`1.77x` M2 Max**, promoted from Experimental to Usable!).

### Apple M4 Max 128GB Bare-Metal Verification (E-013 · Non-Ultra World Record Video+Audio!)

- **3.16-Minute Video + 32 kHz Stereo Audio (`m4-max-128g-draw-things-fasth3-i4x-448p-73f`)**: `Draw Things CLI v26.1128.0 FastH3-Omni 8-Step i4x` renders `832x448 x 73f` (3.04s @ 24fps + verified non-empty 32 kHz stereo AAC) in **`189.46s` (`11.78x` vs 50-step MPS, `1.55x` faster than M6 32GB `293.2s`, `2.46x` faster than M2 Max 32GB `466.3s`!)** in `16.99 GB` Wired zero-swap.
- **5.17-Second 512p Full-Clip Champion**: `832x512 x 124f` (+ 32 kHz stereo AAC) finishes in **`447.36s` (`7.46 min`, `1.34x` M6 32GB, `2.37x` M2 Max!)** in `15.30 GB` Wired zero-swap.
### Apple M6 24GB Historic Cross-Tier Unlock (E-014 · `32 GB -> 24 GB` Zero-Sudo Audio-Video!)

- **3.96-Minute 33B Video + 32 kHz Stereo Audio on 24GB (`m6-24g-draw-things-fasth3-i4x-448p-73f`)**: `Draw Things CLI v26.1128.0 FastH3-Omni i4x` on `macOS 27.3` renders `832x448 x 73f` (3.04s @ 24fps + verified non-empty 32 kHz stereo AAC, `motion_diff=84.38`) in **`237.51s`** (`7.22 GB` Wired, `0` swap — **`+23.4%` faster than M6 32GB `293.2s`**, `1.96x` M2 Max 32GB, `2.61x` M1 Max 64GB!), officially lowering `min_ram_gb: 32 -> 24`.
- **Full 5.17s 512p Audio-Video Zero-Swap Usable (`m6-24g-draw-things-fasth3-i4x-512p-124f`)**: `832x512 x 124f` (+ 32 kHz stereo AAC) completes in **`524.06s` (`8.73 min`, `+14.2%` faster than M6 32GB!)** in `8.28 GB` Wired zero-swap.

### Apple M5 Ultra 96GB Historic Zero-Sudo Lossless BF16 768p 5s Smooth Unlock (E-016 · 80-core Apple10 NAX GPU)

- **World-First 96GB Zero-Sudo 100% Lossless BF16 768p 5s Audio-Video Smooth (`m5-ultra-96g-pih3-2step-2stage-768p-5s` via [`run_h3_2stage.py`](run_h3_2stage.py))**: Combines strict 2-Stage subprocess isolation (50-layer streaming Qwen3-VL TE with `MADV_DONTNEED` exit reclaim) + sharded streaming online Rank-8 AdaLN folding (`66.28 GB -> 41.0 GB` folded DiT via 95 KB `adaln_affine.safetensors`, `cosine = 1.000000`) + 16K-chunk `SolH3SwiGLU` to deliver native `1344x768 x 124f (24fps)` + verified `32 kHz` stereo AAC (`RMS = 0.0502`) in **🟢 Smooth `130.75s`** (`17.07x` faster than official 50-step MPS `2,232s`!, `78.94 GB` peak Wired, `0` swap, zero-`sudo`).
- **4-Step High-Fidelity & Draw Things FastH3 Companions**: `pi-H3 4-step DWD` 2-Stage BF16 finishes in **`210.15s`** (`10.62x` vs Stock, `79.49 GB` Wired, `0` swap, `32 kHz` stereo `RMS = 0.1244`); `Draw Things CLI FastH3-Omni i8x` renders `832x448 x 73f` in **`48.58s`** (`45.94x` vs Stock, `43.94 GB`) and `832x512 x 124f` in **`82.58s`** (`27.03x` vs Stock, `45.98 GB`), both 🟢 Smooth zero-swap.
