# Wan2.2-T2V-A14B — Apple Silicon MPS Optimization Guide

Complete 7-configuration sweep on **Apple M5 Ultra 256 GB** (`81 frames = 5.06s @ 16fps`):

| Mode | Resolution | Steps / CFG | VAE | Gen Time | Speedup | Peak Wired |
|---|---|---:|---|---:|---:|---:|
| Official Baseline | 832×480 | 40 / 4.0+3.0 | FP32 | 1,765.3 s (29.4m) | 1.0× | 99.5 GB |
| Training-free `TaylorSeerCache` *(regex fixed)* | 832×480 | 40 / 4.0+3.0 | FP32 | 843.9 s (14.1m) | **2.09×** | 100.9 GB |
| **Training-free `FirstBlockCache` (No-LoRA Best)** | 832×480 | 40 / 4.0+3.0 | FP32 | **819.4 s (13.7m)** | **2.15×** | 105.0 GB |
| `lightx2v` 8-step Dual-LoRA | 832×480 | 8 / 1.0 | FP32 | 170.8 s (2.8m) | **10.3×** | 99.5 GB |
| `lightx2v` 4-step Dual-LoRA + FP32 VAE | 832×480 | 4 / 1.0 | FP32 | 89.1 s (1.5m) | **19.8×** | 100.6 GB |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 480p)** | 832×480 | 4 / 1.0 | **BF16** | **82.5 s (1.4m)** | **21.4×** | **90.0 GB** |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 720p)** | **1280×720** | 4 / 1.0 | **BF16** | **357.3 s (6.0m)** | — | **109.8 GB** |
## E-002 Engineering Traceability & Dual-Resident MLX 8-bit Trade-off (2026-12-08)

- **Dual-Resident MLX 8-bit (`run_mlx.py` with hoisted cross-KV)**: Keeps both fused 14B 8-bit DiTs resident with zero mid-render disk swap: `480p` `92.75s` (`36.86 GiB` MLX / `73.17 GB` Wired) and `720p` **`373.69s`** (`45.06 GiB` MLX / `99.81 GB` Wired, `-10.0 GB` vs MPS BF16 `109.8 GB`, `NaN=False`, `std=37.22`). Speed primary remains PyTorch MPS BF16 (`82.5s` / `357.3s`); MLX 8-bit serves 64/128 GB low-RAM tiers.
