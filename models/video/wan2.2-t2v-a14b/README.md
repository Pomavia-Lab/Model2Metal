# Wan2.2-T2V-A14B — Apple Silicon MPS Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(downloads `Wan2.2-T2V-A14B-Diffusers` + `lightx2v` 4-step LoRAs)*:
  ```bash
  pip install "mlx>=0.32.5" mlx-video safetensors transformers huggingface_hub pillow "imageio[ffmpeg]"
  m2m deploy wan2.2-t2v-a14b --cn && m2m run wan2.2-t2v-a14b
  ```
- **24 GB Mac mini (`M4 Pro` `12.2 min` @ 49f Usable / `24.2 min` @ 81f Exp · `M4` `21.1 min` @ 49f Exp, `11–13 GB` Wired, zero swap)**: Uses [`wan22_mlx_24gb.py`](wan22_mlx_24gb.py) (`--bits 4` or `--bits 6`) to eliminate PyTorch MPS's 14.85M swapouts. (M4 24GB 81f clips exceed the 30-minute usability gate at `41.9 min` and are documented below as negative ablations rather than admitted profiles.)
- **256 GB Mac Studio (`M5 Ultra` `82.5s` @ 480p / `357.3s` @ 720p)**: See [`m5-ultra-256g-lightning4-480p-bf16vae.yaml`](profiles/m5-ultra-256g-lightning4-480p-bf16vae.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

Complete 7-configuration sweep on **Apple M5 Ultra 256 GB** (`81 frames = 5.06s @ 16fps`):

| Mode | Resolution | Steps / CFG | VAE | Gen Time | Speedup | Peak Wired |
|---|---|---:|---|---:|---:|---:|
| Official Baseline | 832×480 | 40 / 4.0+3.0 | FP32 | 1,765.3 s (29.4m) | 1.0× | 99.5 GB |
| Training-free `TaylorSeerCache` *(regex fixed)* | 832×480 | 40 / 4.0+3.0 | FP32 | 843.9 s (14.1m) | **2.09×** | 100.9 GB |
| **Training-free `FirstBlockCache` (No-LoRA Best)** | 832×480 | 40 / 4.0+3.0 | FP32 | **819.4 s (13.7m)** | **2.15×** | 105.0 GB |
| `lightx2v` 8-step Dual-LoRA | 832×480 | 8 / 1.0 | FP32 | 170.8 s (2.8m) | **10.3×** | 99.5 GB |
| `lightx2v` 4-step Dual-LoRA + FP32 VAE | 832×480 | 4 / 1.0 | FP32 | 89.1 s (1.5m) | **19.8×** | 100.6 GB |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 480p)** | 832×480 | 4 / 1.0 | **BF16** | **82.5 s (1.4m)** | **21.4×** | **90.0 GB** |
| **`lightx2v` 4-step Dual-LoRA + BF16 VAE (Best 720p)** | **1280×720** | 4 / 1.0 | **BF16** | **357.3 s (6.0m)** | — | **109.8 GB** |
## E-002 Engineering Traceability & Dual-Resident MLX 8-bit Trade-off (2026-12-08)

- **Dual-Resident MLX 8-bit (`run_mlx.py` with hoisted cross-KV)**: Keeps both fused 14B 8-bit DiTs resident with zero mid-render disk swap: `480p` `92.75s` (`36.86 GiB` MLX / `73.17 GB` Wired) and `720p` **`373.69s`** (`45.06 GiB` MLX / `99.81 GB` Wired, `-10.0 GB` vs MPS BF16 `109.8 GB`, `NaN=False`, `std=37.22`). Speed primary remains PyTorch MPS BF16 (`82.5s` / `357.3s`); MLX 8-bit serves 64/128 GB low-RAM tiers.
## E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Zero-Swap Cliff (`models/video/wan2.2-t2v-a14b/wan22_mlx_24gb.py`, `min_ram_gb: 24`)**: Running UMT5-XXL -> High-Noise 14B -> Low-Noise 14B -> BF16 Tiled 3D VAE strictly sequentially with `mx.set_cache_limit(1 GB)` replaces PyTorch MPS sequential offload (`load=303s + gen=1598s = 1901.0s`, **`14.85M` swapouts**) with **`37x` faster load (`8.1–8.5s`)** and **zero swap**:
  - **MLX 6-bit (24 GB High-Precision Zero-Swap Champion)**: `12.27 GB`/expert, `peak_mlx=18.29 GB`, `13.29 GB` Wired, **`swapouts=0`**, `832x480 x 81f` in **`1469.94s`** (only `+1.1%` vs 4-bit, higher contrast `std=58.76` & motion `5.742`).
  - **MLX 4-bit (Fastest / Compact)**: `8.20 GB`/expert, `peak_mlx=15.02 GB`, `13.33 GB` Wired, **`swapouts=0`**, `81f` in **`1453.88s`** (`49f` 3s preview in **`730.20s`**).
  - **Negative Ablation (MLX 8-bit)**: `15.78 GB`/expert pushes `peak_mlx` to `21.57 GB`, crossing the 24 GB cliff and triggering **`3,368,474` swapouts**—rejected on 24 GB Macs.
## E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Exact 24 GB Zero-Swap Cliff Reproduced (`m4-24g-mlx4-seq-480p-49f.yaml` Experimental; 81f archived below as >30 min unusable)**: `wan22_mlx_24gb.py` cuts cold load **`40.3x`** (`385.13s -> 9.56s`) and eliminates PyTorch MPS's **`14.89M` swapouts** (`2861.13s` total):
  - **MLX 4-bit 49f (Admitted Experimental 3s Profile)**: `832x480 x 49f` in **`1268.46s`** (`21.1 min`, `12.63 GB` MLX / `11.26 GB` Wired, `swapouts=0`, `std=44.66 / mot=4.884`, `tier_recommended: false`).
  - **81f Usability Gate Archive (Rejected >30 min)**: `81f` 4-bit (`2512.29s`, `41.9 min`) and 6-bit (`2543.43s`, `42.4 min`) run zero-swap (`15.02–18.29 GB` MLX) but exceed the 30-minute hard usability ceiling and are intentionally excluded from admitted YAML profiles.
  - **Negative Ablation (MLX 8-bit)**: `peak_mlx=21.57 GB` again triggers **`3,238,118` swapouts** and is rejected on 24 GB Macs.
### Mac mini M4 16GB (E-006 · Experimental `experimental` Profile — `min_ram_gb` Kept at `24 GB`)

- **Out-of-Box Baseline**: `PyTorch 2.15 MPS` sequential CPU offload **OOM-crashes on 16GB** while loading shard `8/12` (`2.75M` swapouts).
- **Experimental 16GB Unlock ([`m4-16g-mlx3-4stage-480p-49f.yaml`](profiles/m4-16g-mlx3-4stage-480p-49f.yaml))**: [`wan22_mlx_16gb.py`](wan22_mlx_16gb.py) fuses LightX2V rank-64 LoRA shard-by-shard (`<2.5 GB` conversion RAM) and isolates all 4 stages (`UMT5-XXL -> High-Noise 14B -> Low-Noise 14B -> Tiled 3D VAE`) in clean OS subprocesses. At **`3-bit 49f` (`832×480`, 3s)**, Peak MLX drops to **`11.00 GiB`** (inside 16GB's `11.84 GiB` Metal limit) / **`6.08 GB` Wired** in **`1306.9s` (`21.8 min`)**, cutting swap `-99.1%` vs 4-bit (`1.28M -> 11,668` one-time Stage-1 UMT5 pages, ~`186 MB`). `6-bit 49f` hits the 16GB cliff (`15.58 GiB`, `2.56M` swaps).
- **4D Cost Decision**: Because Stage 1 still triggers ~`186 MB` one-time UMT5 swap and takes `21.8 min` per 3s clip, `meta.yaml` keeps `min_ram_gb: 24` and ships `m4-16g-mlx3-4stage-480p-49f.yaml` explicitly as an experimental `low-ram` profile (`tier_recommended: false`).
## Apple M6 16GB Bare-Metal Verification (E-007) — `min_ram_gb: 24 -> 16` Legally Unlocked

- **From Experimental to Usable Video (`3.31x` Faster than M4 16GB)**: On `Apple M6 16GB` (12-core NAX GPU), `wan22_mlx_16gb.py` (`3-bit`, 4-stage OS subprocess isolation, `832x480` 49f 3.06s clip) finishes in **`378.59s` gen (`6.3 min`) / `482.57s` total (`8.0 min`)** (`te=95.3s`, `dit=337.4s`, `vae=41.2s`, `Peak MLX = 11.00 GiB` inside `11.84 GiB` Metal cap, `6.62 GB` Wired, `nan=False, std=53.78, motion_diff=5.686`) — **`3.31x`** faster than M4 16GB (`1,252.2s` experimental) and **`1.93x` faster than 16-core M4 Pro 24GB 4-bit 49f (`730.2s`)**, legally satisfying the `<=900s` Usable video gate (`min_ram_gb: 24 -> 16`).
- **4D Cost & Swap Boundary Disclosure**: `3-bit 49f` incurs `44,436` one-time Stage-1 `UMT5-XXL` BF16 swapouts (~`700 MB`) while Stages 2-4 (Dual 14B DiT + Tiled 3D VAE) run cleanly inside Metal memory. `3-bit 81f` (`746.4s` gen, `1.58M` swaps), `4-bit 49f` (`394.5s`, `1.61M` swaps), and `4-bit 81f` (`763.2s`, `2.22M` swaps) are excluded from primary profiles due to heavy swap pressure.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **Out-of-Box Baseline**: `PyTorch 2.15 MPS` sequential CPU offload (`480p 49f`, LightX2V 4-step) takes **`887.95s` total** (`load=242.9s + gen=644.8s`) and triggers **`13,936,959` swapouts**.
- **Speed Champion (`Draw Things CLI v26.1128.0 i8x + Verified Lightning v1.1`)**:
  - **`832x512` (`+6.7%` more pixels than 480p for 64px alignment)**: **`49f = 292.18s` (`4.9 min`, `3.04x` MPS total, `11.59 GB` Wired, `sw=0`)** and **full 5.06s `81f = 650.33s` (`10.8 min`, Usable `<=900s`, `14.97 GB` Wired, `sw=0`)** (`832x448` preset runs `244.11s` / `515.16s`).
  - **Critical LoRA Gate Discovery**: Custom `--config-json` `loras[]` **must include `"version": "wan_v2.1_14b"`** — omitting it causes Draw Things CLI to silently skip Lightning LoRAs (`std` collapses `60.1 -> 12.2–22.3`, `motion_diff 4.44 -> 1.2–1.6`).
- **36GB-Exclusive Pure Open-Source 8-bit Unlock (`wan22_mlx_24gb.py --bits 8`)**: Unlike 24GB Macs (where MLX 8-bit triggered `3.37M` swaps), 36GB M4 Max runs near-lossless 8-bit strictly **zero-swap** (`peak_mlx=19.18–24.25 GB` inside `28.08 GiB` cap): **`480p 49f = 385.9s`** (`Q4 380.7s`), **full 5.06s `480p 81f = 769.4s` (`12.8 min`, Usable `<=900s`, `Q4 762.5s / Q6 773.0s`)**, and **native `1280x720 49f = 1354.8s` (`22.6 min` Exp, strictly `sw=0` vs Draw Things `1280x704` `1011.9s` with `59,752` swaps)**.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Speed Champion (`m1-max-64g-draw-things-i8x-448p-49f.yaml`)**: `Draw Things CLI v26.1128.0 i8x + Verified Lightning v1.1` renders `832x448 49f` in **`587.55s` (`9.8 min`, `7.94 GB` Wired, `sw=0`, Usable `<=900s`)** — **`2.45x`** faster than PyTorch MPS gen (`1437.81s`, `1656.0s` total, `11.13M` swaps). `832x512 49f` runs `682.75s`; `832x448 81f` runs `1149.33s` (Experimental); `1280x704 49f` hit `63%` at `1858.3s` and was early-stopped (`>1800s` Unusable).
- **Level-4 Apple7 FP16 Surgery Rescues Pure Open-Source MLX (`m1-max-64g-mlx8-fp16-480p-49f.yaml`)**: Adding `--dtype fp16` to `wan22_mlx_24gb.py` slashes near-lossless 8-bit `480p 49f` **`-24.9%`** (`908.57s -> 681.97s`, `14.63 GB` Wired, `sw=0`, Usable — matching Draw Things `512p 682.75s` and `2.11x` MPS!), and rescues `4-bit FP16 81f (5s)` from **`1814.09s` (Unusable)** down to **`1335.00s` (`-26.4%`, Experimental, beating DT `512p 81f 1343.66s`)**.
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Speed Champion (`m2-max-32g-draw-things-i8x-448p-49f.yaml`)**: `Draw Things CLI v26.1128.0 i8x` + Verified Lightning v1.1 renders `832x448 x 49f` in **`433.61s` (`7.2 min`, `9.00 GB` Wired, `sw=0`, Usable)** — **`3.17x`** faster than PyTorch MPS total (`1374.41s / 13.94M swaps`); `832x512 49f = 504.72s`, `832x448 81f = 913.42s` (Experimental).
- **Pure Open-Source Level-4 Apple8 FP16 (`m2-max-32g-mlx8-fp16-480p-49f.yaml`)**: `--dtype fp16` cuts DiT `-26.5%` (`623.2 -> 458.2s`), delivering near-lossless **8-bit 480p 49f in `528.42s` gen (`538.14s` total, `14.28 GB` Wired, `sw=0`)** — matching 4-bit (`525.90s`) within `+0.48%` and beating MPS `2.55x`; `8-bit 81f = 1036.34s` (Experimental).
