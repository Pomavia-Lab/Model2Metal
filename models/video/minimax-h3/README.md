# MiniMax H3 (+ `Lakonik/pi-H3 1.5`) — Apple Silicon MPS Optimization Guide

Turns a **37.2-minute (2,232s)** official 50-step `1344×768` + 32 kHz stereo audio-video render into **`82.8s` (2-step DWD, 27.0×)** or **`162.2s` (4-step DWD, 13.8×)** on a single Mac Studio M5 Ultra!

## Two Original macOS MPS Fixes Included in `model2metal.patches.minimax_h3_mps`
1. **Fixes `RuntimeError: MPSGraph does not support tensor dims larger than INT_MAX`**: `SolH3SwiGLU` expands `DIM=2048 -> 16384` (`2.44B > 2.147B` elements at 124 frames). Our 16K-token chunking keeps bit-exact BF16 math and drops refiner activation memory from `~5 GB` to `~0.5 GB`.
2. **Fixes Grey-Grid Noise & Saves 26 GB RAM**: `pi-H3 1.5` expects rank-8 folded AdaLN (`multimodalart/MiniMax-H3-Pruned`). Using only the **95 KB** `adaln_affine.safetensors`, our online folder projects unpruned `MiniMaxAI/MiniMax-H3` weights on load (`cosine = 1.0000`) — saving a 60 GB download and 18–29 GB unified memory!

## Quick Run
```bash
# Download the tiny 95 KB AdaLN affine basis once:
curl -sL https://huggingface.co/multimodalart/MiniMax-H3-Pruned/resolve/main/transformer/adaln_affine.safetensors \
  -o /path/to/pi-H3/adaln_affine.safetensors

python models/video/minimax-h3/run.py \
  --model /path/to/MiniMax-H3 \
  --adapter-dir /path/to/pi-H3 \
  --adapter pi_h3_1_5_4step_dwd_adapter --steps 4 --dwd --frames 124
```
## E-002 Engineering Traceability, SLC Chunk Ablation & 128 GB Unlock (2026-12-08)

- **`SolH3SwiGLU` `chunk_tokens` Bit-Exact Ablation (`cos=1.0, max_diff=0.0`)**: Note `131072 * 16384 = 2^31 > INT_MAX` crashes MPSGraph; testing safe chunks `< 131072` confirmed **`chunk_tokens=16384`** (`537 MB` slice, `84.5-87.9s`, `147.3-151.7 GB` Wired) is SLC-optimal, whereas `65536` (`93.5s`, `158.1 GB`) and `98304` (`91.3s`, `163.1 GB`) thrash SLC.
- **128 GB M4/M5 Max Unlock (`--te-offload`)**: `enable_two_stage_mps_offload` cuts Peak Wired **-39.9%** (`147.3 -> 88.4 GB`) and cold load **-55.4%** (`54.2s -> 24.2s`), generating 768p 5s stereo AV in **`91.91s`** (`NaN=False`, `std=0.2249`, faster total cold `load+gen` `116.1s` vs resident `138.7s`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · World-First `128 GB -> 64 GB` Usable Unlock!)

- **Zero-Sudo Usable Champion (`m1-max-64g-draw-things-fasth3-i4x-448p-73f.yaml`, `min_ram_gb: 128 -> 64`)**: `Draw Things CLI v26.1128.0` ships 8-step distilled **`FastH3-Omni` (`fasth3_omni_i4x.ckpt` `25.2 GiB` + `qwen_3_vl_32b_50_i8x.ckpt` `24.7 GiB` + `minimax_h3_vae_f16.ckpt` `5.5 GiB`)**. On 64GB M1 Max zero-sudo, `832x448 x 73f` (`3.05s @ 24fps` + verified `32 kHz` stereo AAC audio) renders in **`619.13s` (`10.3 min`, Usable `<=900s`)** with only **`9.99 GB` Peak Wired** and **`swapouts = 0`** (`std=75.12, motion_diff=9.450`)!
- **5-Second Experimental Companion (`m1-max-64g-draw-things-fasth3-i4x-512p-124f.yaml`)**: Default `832x512 x 124f` (`5.17s @ 24fps`) completes strictly zero-swap in **`1520.58s` (`25.3 min`, `9.71 GB` Wired, `std=83.88, motion_diff=9.311`)** (`900-1800s` Experimental tier, `recommended: false`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · World-First `64 GB -> 32 GB` [4x Down from 128 GB!] Unlock!)

- **Zero-Sudo Usable 3s Video+Audio Champion (`m2-max-32g-draw-things-fasth3-i4x-448p-73f.yaml`, `min_ram_gb: 64 -> 32`)**: `Draw Things CLI v26.1128.0 FastH3-Omni 8-Step i4x` renders `832x448 x 73f` (`3.05s @ 24fps` + verified `32 kHz` stereo AAC `189 kb/s`) in **`466.30s` (`7.8 min`, `-24.7%` vs 64GB M1 Max `619.13s`!, Usable `<=900s`)** with only **`11.28 GB` Peak Wired** and **`swapouts = 0`** (`std=59.29, motion_diff=6.966`)!
- **5.18-Second Experimental Companion (`m2-max-32g-draw-things-fasth3-i4x-512p-124f.yaml`)**: `832x512 x 124f` (`5.18s @ 24fps` + `32 kHz` stereo AAC `191 kb/s`) finishes in **`1060.43s` (`17.7 min`, `-30.3%` vs M1 Max `1520.58s`!, `9.43 GB` Wired, `sw=0`, Experimental `recommended: false`)**.
