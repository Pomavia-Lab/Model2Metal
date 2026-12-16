# Z-Image-Turbo — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy**:
  ```bash
  m2m deploy z-image-turbo --cn && m2m run z-image-turbo
  ```
- **24 GB Mac mini (`M4 Pro` `49.83s` · `M4` `64.05s`, `3.04×–3.25×` vs PyTorch MPS, zero swap)**:
  ```bash
  brew install drawthingsai/draw-things/draw-things-cli
  draw-things-cli generate --model z_image_turbo_1.0_i8x.ckpt \
    --prompt "A neon-lit Tokyo ramen shop at night, photorealistic, crisp signage" \
    --steps 8 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```
- **256 GB Mac Studio (`M5 Ultra` `5.44s` warm)**: See [`m5-ultra-256g-mflux-warm-8bit.yaml`](profiles/m5-ultra-256g-mflux-warm-8bit.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

Best 32 GB+ bilingual photorealistic speed model: **`7.9s`** (mflux 8-bit, 8 steps), **`8.9s`** (BF16, 9 steps), **`10.8s`** (`1536×864`), **`8.2s`** warm diffusers MPS (`31.4 GB` wired). Keep resolution ≤1536 (forcing 2048² causes text duplication).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Resident Warm Runner (`run_warm.py`)**: Separating one-time model load (`0.86s`) and first-run Metal JIT from steady-state inference cuts `1024x1024` 8-step Q8 `-31.1%` (`7.90s -> 5.44s`, `1.64x` vs `8.90s` BF16; `peak_mlx=27.99 GiB`), `1344x768` 16:9 `-50.6%` (`10.8s -> 5.33s`, `2.03x`), and lossless BF16 warm to `5.78s` (`NaN=False`, `std=60.1-67.9`).
## E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Lossless BF16 Unlock (`min_ram_gb: 24`)**: Stock `mflux CLI --low-ram` (`ZImageInitializer` eager 31 GB load, `#832`) times out (`>420s`, `7.52M` swapouts) and `PyTorch MPS` CPU offload takes `151.62s` (`3.13M` swapouts).
- **Compute-Bound BF16 Wins via `scripts/m2m_dit_24gb.py`**: Evicting the Text Encoder before loading DiT unlocks **completely lossless BF16** at **`80.51s`** (`1024x1024`, 8 steps, **`1.88x`** vs MPS, **`6.81 GB` Wired / `swapouts=0`**, `std=63.00`)—`9.5%` faster than 8-bit (`88.12s`) because M4 Pro 16c GPU is compute-bound without dequantization overhead. 8-bit companion (`5.5–6.7 GB` Wired) supports `1024²` and `1344x768` (`87.23s`) cleanly for 16 GB-friendly budgets.
## E-004 Engineering Traceability & 24 GB Base M4 Cross-Engine Breakthrough (2026-12-09)

- **Cross-Tier Breakthrough (`m4-24g-draw-things-i8x.yaml`)**: Stock `mflux CLI --low-ram` times out `>600s` (`9.17M` swapouts) and PyTorch MPS takes `208.33s` (`3.32M` swapouts). **`Draw Things CLI v1.20260430` (`z_image_turbo_1.0_i8x.ckpt`)** renders `1024x1024` (8 steps) in **`64.05s`** (cold `67.96s`, **`6.94 GB` Wired**, `swapouts=0`, `std=65.86`) — **`3.25x`** faster than PyTorch MPS, **`2.21x`** faster than two-stage `mflux BF16` (`141.30s`), and **`20.4%` faster than 16-core M4 Pro running `mflux` (`80.51s`)** via full 16-core ANE + Metal FlashAttention.
- **Open-Source Lossless BF16 Companion (`m4-24g-mflux-2stage-bf16.yaml`)**: `scripts/m2m_dit_24gb.py` runs lossless BF16 zero-swap in **`141.30s`** (`6.66 GB` Wired, `std=64.83`, `1.75x` GPU compute ratio vs M4 Pro `80.51s`).
## E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **Cross-Engine Speed Champion (`m4-pro-24g-draw-things-i8x.yaml`)**: Backtesting **`Draw Things CLI v1.20260430` (`z_image_turbo_1.0_i8x.ckpt`)** on 16-core M4 Pro 24 GB (`macOS 26.3.1` zero-sudo) renders `1024x1024` (8 steps) across 3 independent seeds (`54.54s / 49.83s / 49.58s`) at **`49.83s` warm median** — **`1.62x` (`-38.1%`)** faster than two-stage `mflux BF16` (`80.51s`), **`3.04x`** faster than PyTorch MPS (`151.62s`), and **`1.29x`** faster than base M4 (`64.05s`, confirming shared 16-core ANE utilization) in **`7.46 GB` Wired / `swapouts=0`** (`nan=False`, `std=65.86`). Existing `mflux` BF16/8-bit profiles remain as open-source lossless companions.
### Mac mini M4 16GB (E-006 · `32G -> 16G` Zero-Swap Unlock)

| Profile / Baseline | Engine & Quant | Warm / Cold (`1024×1024`, 8-step) | Peak MLX / Wired | Swapouts | Speedup |
|---|---|---:|---:|---:|---:|
| Stock `mflux CLI --low-ram` Q8 | Stock mflux 0.24.0 | **>600s Timeout** | `— / 5.32 GB` | `7,630,889` | — |
| PyTorch 2.15 MPS *(baseline)* | Diffusers BF16 seq offload | `653.44s` | `— / 5.72 GB` | `6,788,320` | `1.00×` |
| [`m4-16g-draw-things-i8x.yaml`](profiles/m4-16g-draw-things-i8x.yaml) ★ | Draw Things CLI v1.20260430 `i8x` | **`74.41s`** / `74.68s` | `— / 4.73 GB` | **`0`** | **`8.78×`** |
| [`m4-16g-mflux-2stage-4bit.yaml`](profiles/m4-16g-mflux-2stage-4bit.yaml) | `mflux 0.24.0` + `scripts/m2m_dit_16gb.py` Q4 | `152.54s` / `169.12s` | `4.69 / 4.86 GB` | **`0`** | `4.28×` |

- **16GB Quantization Cliff**: Open-source `m2m_dit_16gb.py` is strictly zero-swap at `Q4` (`152.54s`, `4.86 GB`) and `Q6` (`155.44s`, `5.47 GB`), shows minor swap (`464` pages) at `Q8`, and hits the 16GB cliff at `BF16` (`12.93 GB` MLX, `3.70M` swapouts).
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Open-Source MLX Beats 16-Core M4 Pro 24GB Draw Things `i8x`**: While PyTorch MPS (`>480s`, `4.79M` swaps), stock `mflux --low-ram` (`>420s`, `5.08M` swaps), and 2-stage BF16 (`>660s`, `7.53M` swaps) all tripped the Option-A redline timeout on M6 16GB, `m2m_dit_16gb.py` delivers **`38.29s` (`4-bit`, `4.89 GB` Wired, `75.6%` Compute Peak)** and **`38.94s` (`8-bit`, `6.14 GB` Wired)** — both strictly **`0` swap**, `3.98x` faster than M4 16GB mflux (`152.5s`), and **`1.30x` faster than 16-core M4 Pro 24GB Draw Things `i8x` (`49.83s`)** (`6-bit`: `38.54s`, `0` swap).
- **Network Disclosure**: Draw Things CDN (`static.libnnc.org`) was ISP-throttled to `77 KB/s` on the test node and skipped; open-source MLX already delivers Smooth (`<=45s`) sub-40s generation.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Speed Champion (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` hits **`25.89s`** warm (`cold 30.80s`, 3-seed `[30.80, 25.91, 25.87]`, `10.06 GB` Wired, `swapouts=0`, `78.2%` Compute Peak) — **`2.42x`** faster than stock resident `mflux BF16` (`62.65s`, `2.06M` swaps), **`1.81x`** faster than PyTorch MPS (`46.81s`, `101K` swaps), and **`1.60x`** faster than M2M 2-Stage BF16.
- **Pure Open-Source Lossless BF16 (`m4-max-36g-mflux-2stage-bf16.yaml`)**: Eliminates all `2.06M` swaps from stock `mflux` to hit **`41.48s`** (`-33.8%`, `8.63 GB` Wired / `12.93 GB` MLX, Smooth `<=45s`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: Even on 64GB Macs, stock resident `mflux BF16` suffers `270,667` swapouts (`94.31s`) from `#832` eager loading. `M2M 2-Stage BF16 + --compute-precision float16` eliminates all swaps and finishes `1024x1024` 8-step in **`70.77s`** (`9.48 GB` Wired, `sw=0`) — **`1.08x`** faster than Draw Things `i8x` (`76.27s`), **`1.33x`** stock `mflux BF16`, and **`1.94x`** PyTorch MPS (`137.19s`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Open-Source Unquantized Champion (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` finishes 1K 8-step in **`53.14s`** (`cold 53.95s`, `7.93 GB` Wired, `sw=0`) — **`4.13x`** faster than PyTorch MPS (`219.29s`), **`1.10x`** faster than Draw Things `i8x` (`58.35s`), and `-14.5%` vs BF16 (`62.17s`).
