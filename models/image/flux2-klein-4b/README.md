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
### Mac mini M4 16GB (E-006 · 10c GPU `9.2 TFLOPS` · Zero-Sudo)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 4-step) | Peak Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 CPU offload | `123.09s` / `86.41s` | `11.39 GB` | `2,119,657` | `1.00×` |
| Stock `mflux CLI --low-ram` | MLX 8-bit | `57.22s` | `5.04 GB` | `3,443` | `2.15×` |
| [`m4-16g-draw-things-i8x.yaml`](profiles/m4-16g-draw-things-i8x.yaml) ★ | Draw Things CLI v1.20260430 `i8x` | **`27.33s`** / `28.39s` | **`4.75 GB`** | **`0`** | **`4.50×`** |
| [`m4-16g-mflux-2stage-bf16.yaml`](profiles/m4-16g-mflux-2stage-bf16.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` BF16 | `46.57s` / `55.41s` | `5.12 GB` *(MLX `8.73 GB`)* | **`0`** | `2.64×` |

- **Hardware Split Finding**: On M4's 10C GPU + 16C ANE, Draw Things `i8x` (`27.33s`) is **`1.73×` faster** than palettized `q8p` (`47.14s`) and `q6p` (`47.33s`) because `i8x` maps directly onto ANE + Metal FlashAttention INT8 kernels.
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Zero-Trade-off Lossless BF16 Breakthrough**: On `Apple M6 16GB` (12-core NAX GPU, `18.85 TFLOPS` BF16), `m2m_dit_16gb.py` lossless BF16 hits **`13.96s` warm / `14.34s` cold** (`8.37 GB` Wired, `0` swap, `nan=False, std=67.19`) — **`8.08x`** faster than PyTorch MPS (`112.76s`, `2.37M` swaps), **`3.34x`** faster than M4 16GB mflux (`46.57s`), and **`1.44x` faster than 16-core M4 Pro 24GB Draw Things `i8x` (`20.12s`)**!
- **Low-RAM Companion & Disclosure**: `MLX 4-bit` drops Wired to `4.97 GB` (`3.54 GB` MLX) at `15.40s` (`8-bit`: `15.50s` / `6.21 GB` Wired, both `0` swap). Note: Draw Things CDN (`static.libnnc.org`) was ISP-throttled to `77 KB/s` on the test node and skipped; open-source MLX BF16 already outperforms M4 Pro Draw Things `i8x`.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` hits **`12.02s`** warm (`cold 19.54s`, 3-seed `[19.54, 12.01, 12.04]`, `std=69.76`) in only **`8.12 GB` Wired** (`swapouts=0`), beating PyTorch 2.15 MPS (`14.63s @ 28.04 GB`) by `1.22x` and resident `mflux BF16` (`14.20s @ 17.92 GB`) by `1.18x`.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: `M2M 2-Stage` matches resident `mflux BF16` (`14.27s` vs `14.20s`) while halving Wired RAM (`17.92 -> 9.18 GB`, `8.73 GB` MLX, `swapouts=0`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Beats Closed-Source (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: Adding `--compute-precision float16` to `M2M 2-Stage` activates native Apple7 FP16 ALU inside Attention/FFN (keeping BF16 residual headroom) and renders lossless BF16 `1024x1024` in **`23.99s`** (`cold 24.06s`, `11.47 GB` Wired, `sw=0`, Smooth) — **`1.20x`** faster than Draw Things `i8x` (`28.81s`), `1.19x` stock `mflux BF16` (`28.63s`), and **`1.80x`** PyTorch MPS (`43.28s`).
- **Apple7 Draw Things Ablation (`m1-max-64g-draw-things-i8x.yaml`)**: `i8x` (`28.81s`, `5.89 GB` Wired) and `q8p` (`28.88s`) are identical (`0.2%`) on Apple7 due to lack of hardware INT8 matrix units, serving as the ultra-low-RAM Smooth companion.
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Open-Source Smooth Champion (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` hits **`18.06s`** warm (`cold 18.59s`, `11.75 GB` Wired, `sw=0`, Smooth) — **`1.27x`** faster than Draw Things `i8x` (`22.85s`) and **`1.80x`** PyTorch MPS (`32.44s`).
- **Apple8 Draw Things Ablation (`m2-max-32g-draw-things-i8x.yaml`)**: `i8x` (`22.85s`, `6.05 GB` Wired) ≈ `q8p` (`22.94s`, `0.4%`) on Apple8 due to no hardware INT8 matrix units; halves Wired RAM for multitasking.
