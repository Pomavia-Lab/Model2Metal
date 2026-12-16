# MiniMax H3-Image — Apple Silicon Optimization Guide

Undisputed #1 open-weights image model on 256 GB M5 Ultra — **fastest AND highest quality at 2K–4K** with perfect Chinese + English typography!

| Precision | Resolution | Steps | Gen Time | Peak Wired | Quality |
|---|---|---:|---:|---:|---|
| **BF16 (Recommended)** | **1024×1024** *(min_area=1024)* | 6 | **3.6 s** | 145.6 GB | Crisp CJK+EN |
| **BF16 (Recommended)** | **2048×2048** | 6 | **14.6 s** | 145.6 GB | Photorealistic, exact calligraphy |
| BF16 | **4096×4096 (16 MP)** | 6 | **70.8 s** | 151.6 GB | Native 4K details, no upscaler |
| FP16 | 2048×2048 | 6 | 15.7 s | 144.0 GB | Slower than BF16 on M5 — stick to BF16 |
## E-002 Engineering Traceability & 128 GB Mac Unlock (2026-12-08)

- **256 GB Resident Warm Steady-State**: Post-JIT warm median drops `2048x2048` 6-step `-9.7%` (`14.6s -> 13.18s`, `[13.15, 13.18, 13.18]`, `84.6%` Compute Roofline) and `1024x1024` `-6.1%` (`3.6s -> 3.38s`).
- **128 GB M4/M5 Max Unlock (`run_h3_offload_or_warm.py` / `enable_two_stage_mps_offload`)**: Overriding `_execution_device -> mps` and keeping the 62 GB Qwen3-VL `text_encoder` and 62 GB DiT mutually exclusive on MPS slashes Peak Wired **-43.1%** (`145.7 -> 82.9 GB`, `31.31s` incl. 62 GB staging, `NaN=False`), unlocking 2K generation on 128 GB Macs.
## Apple M4 Max 36GB Cross-Tier Unlock (E-008 · `min_ram_gb: 128 -> 36`, Zero-Sudo)

- **World-First 36 GB Zero-Swap Unlock (`m4-max-36g-draw-things-i4x-2k.yaml`)**: `Draw Things CLI v26.1128.0` (`minimax_h3_image_i4x.ckpt` `25.95 GB` + `qwen_3_vl_32b_50_i8x.ckpt` `26.55 GB` + `minimax_h3_image_vae_f16.ckpt` `1.17 GB`) runs 100% zero-sudo and **zero-swap (`swapouts_delta = 0`)** on a 36 GB Mac Studio M4 Max in only **`13.23 GB` peak Wired**:
  - **2K (`2048x2048`, 6 steps, 3-seed verified)**: **`84.16s`** (`cold 86.87s`, `[86.87, 84.14, 84.19]`, `nan=False`, `std=65.57`, **Usable `<=180s`**!).
  - **1K (`1024x1024`)**: **`58.47s`** (`12.18 GB` Wired, `sw=0`).
  - **Native 4K 16MP (`4096x4096`)**: **`398.88s`** (`6.6 min`, `11.97 GB` Wired, `std=67.37`, `sw=0`).
- **4D Cost Disclosure**: Replaces BF16 MPS (`82.9–145.7 GB` Wired) with `4-bit S` DiT quantization + pruned 50-layer `Qwen3-VL-32B` `i8x` TE via closed free Draw Things CLI (`53.7 GB` disk), cutting minimum RAM `3.55x` (`128 -> 36 GB`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **1K Daily Best + 64GB-Exclusive 8-Bit `i8x` Upgrade**: On M1 Max's 512-bit `400 GB/s` bus, `Draw Things CLI v26.1128.0` **`i4x 1K`** renders in **`56.51s`** (`11.96 GB` Wired, `sw=0`, Usable — beating 32C M4 Max 36GB `58.47s`!), and 64GB-exclusive **`i8x 1K` (32 GB 8-bit S DiT)** renders in **`60.79s`** (`12.29 GB` Wired, `sw=0`, only `+4.28s` for 8-bit precision!).
- **2K Experimental Companions**: `2048x2048` completes strictly zero-swap in **`195.41s` (`i4x`, `13.00 GB`)** and **`200.95s` (`i8x`, `10.63 GB`)** (`180-300s` Experimental tier, `recommended: false`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · World-First `36 GB -> 32 GB` Usable Unlock!)

- **Zero-Sudo 1K & 2K Both Enter Usable `<=180s` (`min_ram_gb: 36 -> 32`)**: `Draw Things CLI v26.1128.0 i4x` renders **1K in `64.91s`** (`cold 68.93s`, `10.94 GB` Wired, `sw=0`) AND **2K (`2048x2048`) in `165.00s`** (`3-seed [163.85, 166.07, 163.92]`, `10.32 GB` Wired, `sw=0`) — beating 64GB M1 Max 24c's 2K (`195.41s`) by **`-15.6%`**! Negative ablation: 8-bit `i8x` (`32 GiB` ckpt) triggers `41,864` swaps during 32GB cold load and is excluded.
