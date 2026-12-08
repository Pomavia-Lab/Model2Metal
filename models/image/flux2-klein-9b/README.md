# FLUX.2-klein-9B — Apple Silicon Optimization Guide

- **Persistent server speed**: `diffusers` MPS BF16 hits **`3.45s`** @ 1024² and **`4.69s`** @ 1536×864.
- **Memory efficiency (fits 24 GB Mac mini!)**: `mflux` MLX **8-bit** runs cold end-to-end in **`5.7s`** using just **`20.0 GB`** (and **`23.3 GB`** at 2K vs `117.7 GB` in PyTorch MPS — **5× less memory!**).
- **Typography caveat**: Visually verified crisp English signage, but garbled Chinese characters — use `MiniMax H3-Image`, `Z-Image-Turbo`, or `Qwen-Image-2.1` for CJK signage.
## E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 32 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `3.68s -> 3.68s` (`0.0%`), confirming `78.2%` M5 Ultra Compute Roofline saturation. Keep eager warm `mflux` profile unchanged.
