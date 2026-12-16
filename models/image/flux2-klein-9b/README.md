# FLUX.2-klein-9B — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(downloads weights + configures packaged zero-swap 2-stage runner)*:
  ```bash
  pip install "mflux==0.24.0" "mlx>=0.32.5"
  m2m deploy flux2-klein-9b --cn && m2m run flux2-klein-9b
  ```
- **24 GB Mac mini (`M4 Pro` `59.11s` · `M4` `102.6s`, `6.8 GB` Wired, `4.06×` vs PyTorch MPS)**:
  ```bash
  python3 -m model2metal.runners.dit_2stage --arch flux2-9b \
    --model-dir ~/Models/flux2-klein-9b --quantize 4 --steps 4 --width 1024 --height 1024 \
    --prompt "A tranquil Japanese courtyard in autumn" --out-png out.png && open out.png
  ```
- **256 GB Mac Studio (`M5 Ultra` `3.66s` warm)**: See [`m5-ultra-256g-mflux-8bit.yaml`](profiles/m5-ultra-256g-mflux-8bit.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

- **Persistent server speed**: `diffusers` MPS BF16 hits **`3.45s`** @ 1024² and **`4.69s`** @ 1536×864.
- **Memory efficiency (fits 24 GB Mac mini!)**: `mflux` MLX **8-bit** runs cold end-to-end in **`5.7s`** using just **`20.0 GB`** (and **`23.3 GB`** at 2K vs `117.7 GB` in PyTorch MPS — **5× less memory!**).
- **Typography caveat**: Visually verified crisp English signage, but garbled Chinese characters — use `MiniMax H3-Image`, `Z-Image-Turbo`, or `Qwen-Image-2.1` for CJK signage.
## E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 32 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `3.68s -> 3.68s` (`0.0%`), confirming `78.2%` M5 Ultra Compute Roofline saturation. Keep eager warm `mflux` profile unchanged.
## E-003 Engineering Traceability & 24 GB M4 Pro Zero-Swap Fix (2026-12-09)

- **Root-Causing `mflux #832` Swap Storm on 24 GB**: Stock `mflux` Python API eagerly loads `18 GB DiT + 16 GB Qwen3-8B TE = 34 GB BF16` before quantizing (`>420s` timeout, `5.75M–8.40M` swapouts); stock `mflux CLI --low-ram` still hits `106.35s` (`1.39M` swapouts) and `PyTorch MPS` hits `239.75s` (`9.49M` swapouts).
- **M2M Two-Stage Component Eviction (`scripts/m2m_dit_24gb.py`)**: Stage 1 loads/quantizes only `text_encoder`, caches embeddings, and frees TE before Stage 2 loads `transformer` + `vae`, slashing latency **`4.06x`** to **`59.11s` (4-bit)** and **`60.28s` (near-lossless 8-bit, only `+1.17s`)** at **`6.63–6.81 GB` Wired / `swapouts=0`** (`nan=False`, `std=66.1–68.3`).
## E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Zero-Swap `mflux #832` Fix (`m4-24g-mflux-2stage-8bit.yaml` / `4bit.yaml`)**: Stock PyTorch MPS CPU offload takes `314.50s` (`9.35M` swapouts) and stock `mflux CLI --low-ram` takes `128.06s` (`1.32M` swapouts). `scripts/m2m_dit_24gb.py` achieves **`102.58s` (8-bit, `7.53 GB` Wired)** and **`102.63s` (4-bit, `6.13 GB` Wired, 16 GB-ready)** with **`swapouts=0`** (**`3.07x`** vs MPS, `1.70x` compute scaling vs 16c M4 Pro `60.28s`, `nan=False`, `std=68.6–69.2`).
### Mac mini M4 16GB (E-006 · `24G -> 16G` Zero-Swap Unlock)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 4-step) | Peak MLX / Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 seq offload | `389.12s` | `— / 5.75 GB` | `5,116,434` | `1.00×` |
| Stock `mflux CLI --low-ram` | MLX 8-bit | `274.19s` | `— / 5.65 GB` | `3,547,408` | `1.42×` |
| [`m4-16g-mflux-2stage-4bit.yaml`](profiles/m4-16g-mflux-2stage-4bit.yaml) ★ | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q4 | **`103.99s`** / `120.60s` | `6.58 / 4.93 GB` | **`0`** | **`3.74×`** |
| [`m4-16g-mflux-2stage-8bit.yaml`](profiles/m4-16g-mflux-2stage-8bit.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q8 | `104.15s` / `120.54s` | `10.81 / 6.15 GB` | **`0`** | `3.74×` |

- Evicting the 8B Qwen3 text encoder before loading the 9B DiT + `VAEBlockDecoder.LOW_MEMORY` eliminates `3.55M–5.12M` swapouts and matches 24GB M4 compute-bound speed (`103.99s` vs `102.58s`).
## Apple M6 16GB Bare-Metal Verification (E-007)

- **15.04x Speedup & Clean Zero-IO Recheck**: On `Apple M6 16GB` (12-core NAX GPU), `m2m_dit_16gb.py` `MLX 4-bit` achieves **`28.60s` warm / `28.56s` cold** (`5.88 GB` Wired, `6.58 GB` MLX, strictly **`0` swap**, `nan=False, std=68.67`) — **`15.04x`** faster than PyTorch MPS (`430.04s`, `5.17M` swaps), `10.3x` faster than stock `mflux --low-ram` (`294.45s`, `3.77M` swaps), `3.64x` M4 16GB, and **`2.07x` faster than 16-core M4 Pro 24GB (`59.11s`)**.
- **Strict Zero-Swap Filtering**: Dedicated zero-background-IO rechecks proved `Q4` is strictly `0` swap while `Q6` (`28.45s`, `7,112` swaps) and `Q8` (`28.75s`, `122,628` swaps) touch swap on display-attached 16GB M6; only zero-swap `Q4` is admitted to primary profiles.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` completes `1024x1024` 4-step in **`20.76s`** warm (`cold 26.36s`, 3-seed `[26.36, 20.64, 20.87]`, `10.23 GB` Wired, `swapouts=0`) — **`8.13x`** faster than PyTorch 2.15 MPS CPU offload (`168.85s`, `5.63M` swaps), **`1.73x`** faster than resident `mflux Q8` (`35.83s`, `58K` swaps), and **`1.38x`** faster than M2M 2-Stage BF16.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: `M2M 2-Stage` runs lossless BF16 zero-swap in **`28.66s`** (`10.69 GB` Wired / `18.73 GB` MLX, `5.89x` MPS), beating even quantized 2-Stage `Q8/Q4` (`30.71s/30.78s`) and resident `mflux Q8/Q4` (`35.83s/35.30s`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage BF16 + --compute-precision float16` completes `1024x1024` 4-step in **`50.80s`** (`cold 50.78s`, `10.58 GB` Wired, `sw=0`) — **`1.11x`** faster than Draw Things `i8x` (`56.27s`), **`1.49x`** faster than stock `mflux Q8` (`75.89s`), and **`1.91x`** faster than PyTorch MPS (`96.80s`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Smooth `<=45s` Open-Source Sweep (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` enters **Smooth** at **`36.74s`** (`cold 37.18s`, `10.02 GB` Wired, `sw=0`) — **`4.45x`** faster than PyTorch MPS (`163.55s` with `3.11M` swaps!) and **`1.20x`** faster than Draw Things `i8x` (`43.95s`), beating quantized 8-bit (`39.48s`) and 4-bit (`40.08s`).
