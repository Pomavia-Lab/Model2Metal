# Z-Image-Turbo — Apple Silicon Optimization Guide

Best 32 GB+ bilingual photorealistic speed model: **`7.9s`** (mflux 8-bit, 8 steps), **`8.9s`** (BF16, 9 steps), **`10.8s`** (`1536×864`), **`8.2s`** warm diffusers MPS (`31.4 GB` wired). Keep resolution ≤1536 (forcing 2048² causes text duplication).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Resident Warm Runner (`run_warm.py`)**: Separating one-time model load (`0.86s`) and first-run Metal JIT from steady-state inference cuts `1024x1024` 8-step Q8 `-31.1%` (`7.90s -> 5.44s`, `1.64x` vs `8.90s` BF16; `peak_mlx=27.99 GiB`), `1344x768` 16:9 `-50.6%` (`10.8s -> 5.33s`, `2.03x`), and lossless BF16 warm to `5.78s` (`NaN=False`, `std=60.1-67.9`).
## E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Lossless BF16 Unlock (`min_ram_gb: 24`)**: Stock `mflux CLI --low-ram` (`ZImageInitializer` eager 31 GB load, `#832`) times out (`>420s`, `7.52M` swapouts) and `PyTorch MPS` CPU offload takes `151.62s` (`3.13M` swapouts).
- **Compute-Bound BF16 Wins via `scripts/m2m_dit_24gb.py`**: Evicting the Text Encoder before loading DiT unlocks **completely lossless BF16** at **`80.51s`** (`1024x1024`, 8 steps, **`1.88x`** vs MPS, **`6.81 GB` Wired / `swapouts=0`**, `std=63.00`)—`9.5%` faster than 8-bit (`88.12s`) because M4 Pro 16c GPU is compute-bound without dequantization overhead. 8-bit companion (`5.5–6.7 GB` Wired) supports `1024²` and `1344x768` (`87.23s`) cleanly for 16 GB-friendly budgets.
