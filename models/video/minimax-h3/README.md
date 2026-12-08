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
