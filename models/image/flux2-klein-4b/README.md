# FLUX.2-klein-4B on Apple Silicon (Model2Metal)

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy**:
  ```bash
  m2m deploy flux2-klein-4b --cn && m2m run flux2-klein-4b
  ```
- **24 GB Mac mini (`M4 Pro` `20.12s` · `M4` `26.61s`, `6.2 GB` Wired, zero swap)**:
  ```bash
  brew install drawthingsai/draw-things/draw-things-cli
  draw-things-cli generate --model flux_2_klein_4b_i8x.ckpt \
    --prompt "A cinematic studio photo of a sleek silver Mac mini on oak desk" \
    --steps 4 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```
- **256 GB Mac Studio (`M5 Ultra` `2.04s` warm)**: See [`m5-ultra-256g-mflux-warm-8bit.yaml`](profiles/m5-ultra-256g-mflux-warm-8bit.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

- **Repository**: `black-forest-labs/FLUX.2-klein-4B`
- **Artificial Analysis Image Arena**: **838 Elo**
- **Minimum Recommended Unified Memory**: **16 GB** (`11.76 GiB` MLX peak at 1K, `14.11 GiB` at 2K)

## Verified M5 Ultra (80c GPU · 256 GB) Resident Warm MLX Results (`2026-12-06`)

| Precision | Resolution | Steps | Model Load | 1st-Run JIT | **Warm Gen Time** | Peak MLX | Peak Wired |
|---|---|---:|---:|---:|---:|---:|---:|
| **MLX 8-bit (`recommended`)** | `1024×1024` | 4 | `0.33s` | `2.40s` | **`2.04s`** | `11.76 GB` | `25.0 GB` |
| MLX BF16 | `1024×1024` | 4 | `0.30s` | `2.41s` | `2.06s` | `14.47 GB` | `25.9 GB` |
| **MLX 8-bit (2K)** | `2048×2048` | 4 | `0.32s` | `10.58s` | **`10.12s`** | `14.11 GB` | `38.8 GB` |

## Reproducible Warm MLX Command

```bash
python models/image/flux2-klein-4b/run.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --base-model flux2-klein-4b -q 8 --warmup \
  --steps 4 --width 1024 --height 1024
```
## E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 25 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `2.05s -> 2.05s` (`0.0%`), confirming M5 Ultra is already compute-saturated (`74.5%` Compute Roofline). Keep eager warm `mflux` profile unchanged.
## E-003 Engineering Traceability & 24 GB M4 Pro Multi-Engine Race (2026-12-09)

- **Multi-Engine Winner (`Draw Things CLI v1.20260430` `i8x`)**: Metal FlashAttention + `i8x` 8-bit quantization finishes `1024x1024` 4-step end-to-end in **`20.12s`** (`6.15 GB` Wired, `swapouts=0`, `std=66.09`, **`1.81x`** vs PyTorch MPS BF16 `36.42s / 832K swapouts`).
- **Open-Source Lossless MLX Companion (`scripts/m2m_dit_24gb.py`)**: Two-stage Text Encoder eviction cuts BF16 Wired memory **`-47.8%`** (`13.54 -> 7.07 GB`, `swapouts 32 -> 0`) and trims warm latency to **`26.74s`** (beating stock `mflux` `28.21–33.18s`). `stable-diffusion.cpp` (`sd-cli`) failed metadata compatibility on FLUX.2-klein.
## E-004 Engineering Traceability & 24 GB Base M4 (10c GPU / 16c ANE) Benchmark (2026-12-09)

- **16-Core ANE Scaling Advantage (`m4-24g-draw-things-i8x.yaml`)**: `Draw Things CLI v1.20260430` (`i8x`) renders `1024x1024` (4 steps) in **`26.61s`** (cold `31.29s`, **`5.98 GB` Wired**, `swapouts=0`, `std=66.09`) — **`2.46x`** faster than PyTorch MPS (`65.42s`, `1.19M` swaps) and only `1.32x` behind 16-core M4 Pro (`20.12s`), far beating pure GPU `1.60x` scaling because base M4 retains the full 16-core ANE.
- **Open-Source Lossless MLX Companion (`m4-24g-mflux-2stage-bf16.yaml`)**: `scripts/m2m_dit_24gb.py` delivers lossless BF16 in **`47.02s`** while cutting Peak Wired `-43.2%` (`10.46 -> 5.94 GB`, `swapouts=0`, `std=66.64`).
