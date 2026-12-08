# Z-Image-Turbo — Apple Silicon Optimization Guide

Best 32 GB+ bilingual photorealistic speed model: **`7.9s`** (mflux 8-bit, 8 steps), **`8.9s`** (BF16, 9 steps), **`10.8s`** (`1536×864`), **`8.2s`** warm diffusers MPS (`31.4 GB` wired). Keep resolution ≤1536 (forcing 2048² causes text duplication).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Resident Warm Runner (`run_warm.py`)**: Separating one-time model load (`0.86s`) and first-run Metal JIT from steady-state inference cuts `1024x1024` 8-step Q8 `-31.1%` (`7.90s -> 5.44s`, `1.64x` vs `8.90s` BF16; `peak_mlx=27.99 GiB`), `1344x768` 16:9 `-50.6%` (`10.8s -> 5.33s`, `2.03x`), and lossless BF16 warm to `5.78s` (`NaN=False`, `std=60.1-67.9`).
