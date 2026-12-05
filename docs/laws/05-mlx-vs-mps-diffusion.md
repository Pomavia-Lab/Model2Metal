# Law 05 — MLX (`mflux`) vs. PyTorch MPS (`diffusers`) for Image & Video Generation

## 1. Image Diffusion: MLX 8-bit/BF16 Sweet Spot & 5× Memory Advantage at 2K
Across three independent architectures (`Qwen-Image-2.1`, `Z-Image-Turbo`, `FLUX.2-klein-9B`) on Apple M5 Ultra:
- **Never use 4-bit MLX quantization on M5 Ultra**: Across all three models, `4-bit` yields **<1%–3% speedup** over `8-bit` while visibly degrading text typography (garbled Chinese strokes / spurious banners) and over-saturating colors. **Always choose `BF16` or `8-bit`.**
- **High-resolution memory cliff**: At `2048×2048`, `mflux` MLX holds `FLUX.2-klein-9B` in **`23.3 GB`** MLX memory (`35.4 GB` wired), whereas `diffusers` PyTorch MPS balloons to **`117.7 GB` wired (5× higher!)** for only a ~14% speed edge (`17.46s` vs `20.3s`).
- **Engine speed split**:
  - `Qwen-Image-2.1`: `mflux` 8-bit (`21.1s`) beats `diffusers` MPS (`26.6s`) by **+22%**.
  - `Z-Image-Turbo`: Warm `diffusers` MPS (`8.2s`) and `mflux` 8-bit (`7.9s`) tie.
  - `MiniMax H3-Image` (137 GB, 6-step distilled no-CFG): Currently `diffusers` MPS only — and dominates both speed & quality (`3.6s` @ 1K, `14.6s` @ 2K, `70.8s` @ 4K, perfect CJK+EN calligraphy).

## 2. Video Diffusion: 14×–27× Speedups on Desktop Apple Silicon
Undistilled flagship video models are prohibitively slow on desktop GPUs (`MiniMax H3` 50 steps = **37.2 min**; `Wan2.2-14B` 40 steps CFG = **29.4 min**). Four techniques transform them into **1–3 minute** interactive tools:
1. **Step Distillation + CFG Removal**:
   - `MiniMax H3` + `pi-H3 1.5` (`4 steps`: **162.2s, 13.8×**; `2 steps`: **82.8s, 27.0×** — including 32 kHz stereo audio!).
   - `Wan2.2-T2V-A14B` + `lightx2v` 4-step dual-LoRA (`FlowMatchEuler shift=5.0`, `guidance=1.0`): **82.5s (21.4× speedup)** at 480p, **357.3s** at 720p HD.
2. **Decoderless Video (DWD) + MPS `INT_MAX` Chunking**:
   - Skipping the 3D video VAE via `pi-H3 1.5` DWD shaves **34.8s (+21.5%)** off every 5s 768p render (`197.0s → 162.2s`), once `SolH3SwiGLU` is chunked to 16K tokens to avoid `MPSGraph INT_MAX` (`2.44B > 2.147B` elements) crashes (`model2metal.patches.minimax_h3_mps`).
3. **Lossless Rank-8 AdaLN Folding (Saves 26 GB RAM)**:
   - Folding `MiniMax H3`'s 50 layers of `Linear(2688 → 96768)` onto the 8-dim affine subspace (`adaln_affine.safetensors`, 95 KB) drops 13B redundant weights (`1.45e-5` RMS error) on the fly.
4. **BF16 Video VAE + Training-Free Caching**:
   - Switching `AutoencoderKLWan` from `fp32 → bf16` on M5 Ultra MPS produces **pixel-identical, zero-NaN frames** while saving **`10.6 GB`** (480p: `90.0 GB` wired) to **`17.9 GB`** (720p: `109.8 GB` wired — fits 128 GB Mac Studio!) and **30.1s** decode time.
   - When distillation LoRAs aren't desired, Diffusers 0.43 **`FirstBlockCache (threshold=0.12)`** works out-of-the-box on `Wan2.2` for a **2.15× lossless speedup** (`1,765s → 819.4s`), beating `TaylorSeerCache` (`843.9s`, which silently matches 0 modules on `WanTransformer3DModel` unless explicitly configured with `skip_predict_identifiers=[r"blocks\.\d+"], cache_identifiers=[r"proj_out"]`).
