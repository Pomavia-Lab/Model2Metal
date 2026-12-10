# Law 05 — Two-Tier Image & Video Diffusion Engine Selection on Apple Silicon

Diffusion acceleration on Apple Silicon splits cleanly by **memory & GPU tier**: the fastest engine on a **16–24 GB Mac mini** is often *different* from the fastest engine on a **256 GB Mac Studio**.

## 1. Mainstream 16–32 GB Base & Pro Macs: `Draw Things CLI (i8x)` + `mflux` 2-Stage Evict

On 16–24 GB Macs (`M4` / `M4 Pro`), stock `diffusers` PyTorch MPS or monolithic `mflux` either swaps heavily (`150–240s`) or OOMs. Two specialized paths dominate with **`0 MB/s` swap and zero `sudo`**:

| Model (`1024×1024`) | Winning 24 GB Engine & Quant | M4 Pro · 24 GB | M4 · 24 GB | Speedup vs Stock | Peak Wired |
|---|---|---:|---:|---:|---:|
| **`FLUX.2-klein-4B`** *(4-step)* | **Draw Things CLI `i8x` (8-bit S, Metal FA)** | **20.12s** | **26.61s** | **2.46×** | **6.0–6.2 GB** *(16 GB ready!)* |
| **`Z-Image-Turbo`** *(8-step)* | **Draw Things CLI `i8x` (8-bit S, Metal FA)** | **49.83s** | **64.05s** | **3.04–3.25×** | **6.9–7.5 GB** *(16 GB ready!)* |
| **`FLUX.2-klein-9B`** *(4-step)* | **`mflux` + M2M 2-Stage TE-Evict (`4-bit` / `8-bit`)** | **59.11s** *(8-bit: 60.3s)* | **102.6s** | **4.06×** | **6.8–7.5 GB** *(16 GB ready!)* |
| **`Qwen-Image-2.1 Turbo`** *(8-step)* | **`mflux` + M2M 2-Stage TE-Evict (`4-bit` / `8-bit`)** | **102.3s** *(8-bit: 103.3s)* | **174.1s** | **1.11×** *(0-swap unlock)* | **12.8–16.2 GB** |
| **`Wan2.2-T2V-A14B`** *(480p 81f)* | **Native `mlx-video` 3-Stage Pre-Fused `4-bit` / `6-bit`** | **1453.9s** *(24m)* | **2512.3s** | **1.30×** *(0-swap unlock)* | **11.1–13.3 GB** |

- **Why `Draw Things CLI (i8x)` crushes `mflux` on `FLUX.2-klein-4B` & `Z-Image-Turbo`**: Custom Metal FlashAttention kernels + fused 8-bit `i8x` weight packing + ANE scheduling cut `Z-Image-Turbo` from `80.5s` (`mflux` 2-stage BF16) down to **`49.83s` (`-38.1%`)** while using half the memory (`7.5 GB`).
- **Why 4-bit vs 8-bit differs on 16–24 GB vs 256 GB**: On `24 GB`, `mflux` 2-stage **`4-bit`** is only `1%–2%` faster than `8-bit`, **but saves 4–5 GB Wired RAM**—the exact margin that unlocks `16 GB` entry Macs (`6.8 GB` peak on `FLUX.2-klein-9B`) and keeps `Qwen-Image-2.1` zero-swap! When RAM allows (`24 GB+` for `FLUX.2-9B`, or `≥64 GB` generally), pick **`8-bit` or lossless `BF16`** for sharpest CJK typography.

## 2. Workstation 128–512 GB Macs: Resident Warm `mflux 8-bit` & PyTorch MPS

With abundant unified memory (`M5 Ultra 256 GB`), keeping Text Encoders + DiT + VAE warm in memory eliminates reload overhead:
- **Never use 4-bit MLX on 256 GB**: `<1%–3%` speedup over `8-bit` while degrading Chinese calligraphy strokes; stick to **Resident Warm `mflux 8-bit` / `BF16`**: `FLUX.2-klein-4B` **`2.04s`**, `FLUX.2-klein-9B` **`3.66s`**, `Qwen-Image-2.1 Turbo` **`5.00s`**, `Z-Image-Turbo` **`5.44s`**.
- **2K High-Resolution Memory Cliff**: At `2048×2048`, `mflux` holds `FLUX.2-klein-9B` in **`35.4 GB` wired**, whereas PyTorch MPS balloons to **`117.7 GB` (`5×` higher)**.
- **`MiniMax H3-Image` (34B DiT, 6-step no-CFG)**: Native BF16 PyTorch MPS hits **`13.18s` @ 2K** (`145.7 GB` resident) or **`31.31s` @ 2K in `82.9 GB`** via our 2-stage TE offload (unlocking `128 GB` M4/M5 Max).

## 3. Video Diffusion: 14×–27× Speedups via Distillation + Original Metal/MPS Patches
Undistilled video DiTs take **30–37 minutes** even on an 80-core M5 Ultra. Four techniques bring them down to **1.4–2.7 minutes**:
1. **Step Distillation + CFG Removal**: `MiniMax H3` + `pi-H3 1.5` (`4-step`: **`162.2s`, `13.8×`**; `2-step`: **`82.8s`, `27.0×`** with 32 kHz stereo audio); `Wan2.2-T2V-A14B` + `lightx2v` 4-step dual-LoRA (`FlowMatchEuler shift=5.0`, `guidance=1.0`): **`82.5s` (`21.4×`)** at 480p, **`357.3s`** at 720p.
2. **Decoderless Video (DWD) + `SolH3SwiGLU` 16K Chunking (`model2metal.patches.minimax_h3_mps`)**: Shaves **`34.8s` (+21.5%)** off 768p renders while eliminating `MPSGraph INT_MAX` (`2.44B > 2.147B` elements) crashes.
3. **Lossless Rank-8 AdaLN Folding**: Folds 50 layers of `Linear(2688 → 96768)` onto a 95 KB subspace (`1.45e-5` RMS error), saving **`26 GB` RAM** on the fly.
4. **BF16 Video VAE & Training-Free Caching**: `AutoencoderKLWan` in `bf16` saves **`10.6–17.9 GB`** and `30.1s` pixel-identically; for undistilled runs, `FirstBlockCache (threshold=0.12)` gives **`2.15×`** lossless speedup (`1,765s → 819.4s`).
