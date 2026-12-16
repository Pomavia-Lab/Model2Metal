# Qwen-Image-2.1 & Turbo — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(pulls `Qwen/Qwen-Image-2.1-Turbo` + configures packaged 2-stage zero-swap runner)*:
  ```bash
  pip install "mflux==0.24.0" "mlx>=0.32.5"
  m2m deploy qwen-image-2.1 --cn && m2m run qwen-image-2.1
  ```
- **24 GB Mac mini (`M4 Pro` `102.3s` · `M4` `174.1s`, crisp CJK/English typography, zero swap)**:
  ```bash
  python3 -m model2metal.runners.dit_2stage --arch qwen21 \
    --model-dir ~/Models/qwen-image-2.1 --quantize 8 --steps 8 --width 1024 --height 1024 \
    --prompt "A movie poster reading 'Apple Silicon AI' with neon reflections" --out-png out.png && open out.png
  ```
- **256 GB Mac Studio (`M5 Ultra` `5.00s` warm Turbo)**: See [`m5-ultra-256g-turbo-8bit.yaml`](profiles/m5-ultra-256g-turbo-8bit.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

`mflux` MLX **8-bit** is the clear winner (`21.1s` @ 1024²×30 vs `24.2s` BF16 vs `26.6s` PyTorch MPS). Avoid `4-bit` (`21.2s`, hurts Chinese typography). Turbo 8-step cuts 2K from `106.1s` to **`35.2s` (3.0×)**.
## E-002 Negative Ablation — `mx.compile` Recompilation Overhead (2026-12-08)

- Wrapping 32 DiT blocks with `mx.compile` (`cosine=1.0`) regressed Turbo 8-step latency `-8.4%` (`5.00s -> 5.42s`) due to graph capture/recompilation overhead at `76.8%` Compute Roofline. Keep eager warm `mflux` profile unchanged.
## E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `48 GB -> 24 GB` Unlock (`min_ram_gb: 24`)**: Leveraging lazy TE eviction and cached prompt embeddings in `scripts/m2m_dit_24gb.py`, 8-step Turbo `1024x1024` runs zero-swap on 24 GB M4 Pro in **`102.27s` (4-bit, `16.24 GB` Wired)** and **`103.28s` (near-lossless 8-bit, `12.30 GB` Wired, only `+1.01s`)** vs `113.24–113.44s` single-shot cold CLI (`swapouts=0`, `nan=False`, `std=54.7–57.1`).
- **Negative Ablation**: `StepCache 0.5` on 8-step distilled Turbo achieved zero step skips (`L1=0.00`, `102.10s`) and is not used.
## E-004 Engineering Traceability & 24 GB Base M4 (10c GPU) Benchmark (2026-12-09)

- **Zero-Swap `48 GB -> 24 GB` Base M4 (`m4-24g-mflux-2stage-turbo-8bit.yaml` / `4bit.yaml`)**: `scripts/m2m_dit_24gb.py` runs 8-step Turbo `1024x1024` zero-swap in **`174.06s` (near-lossless 8-bit, `12.80 GB` Wired)** and **`174.37s` (4-bit, `16.20 GB` Wired)** vs `190.11–190.77s` single-shot cold `mflux CLI --low-ram` (`1.09x`, exact `1.69x` GPU compute ratio vs 16c M4 Pro `103.28s`, `nan=False`, `std=65.5–69.2`).
### Mac mini M4 16GB (E-006 · Experimental `48G -> 16G` Zero-Swap Profile — `min_ram_gb` Kept at `24 GB`)

| Profile / Ablation | Engine & Quant | Gen (`1024×1024`, 8-step) | Peak MLX / Wired | Swapouts | Status |
|---|---|---:|---:|---:|---|
| [`m4-16g-mflux-lowram-turbo-4bit.yaml`](profiles/m4-16g-mflux-lowram-turbo-4bit.yaml) 🟠 | Stock `mflux CLI --low-ram` Q4 (`MemorySaver`) | **`194.29s`** *(Q8 `194.94s`)* | `— / 7.35 GB` | **`0`** | **Experimental (`>180s`, Zero-Swap)** |
| `m2m_dit_16gb.py` VL-Evict Q4 *(ablation)* | `m.qwen_vl_encoder = None` + `TilingConfig()` | `179.50s` warm | `8.70 GB` *(-53.2% vs 18.58 GB)* / `7.19 GB` | `170,352` *(stage handoff)* | Rejected on 16GB (transient swap) |

- **4D Cost & Usability Gate Decision**: While fixing `mflux 0.24.0`'s `m.qwen_vl_encoder` leak slashed Peak MLX by `-53.2%` (`18.58 -> 8.70 GB`), it still incurred `170K` transient swapouts during initial VL->DiT handoff on 16GB; we therefore ship only the strictly **zero-swap** `mflux CLI --low-ram` profile (`194.29s`, `7.35 GB` Wired) as an isolated **`experimental`** profile (`tier_recommended: false`, `min_ram_gb` remains `24 GB` since `194.29s > 180s` usable image ceiling).
## Apple M6 16GB Bare-Metal Verification (E-007) — `min_ram_gb: 24 -> 16` Legally Unlocked

- **From Experimental to Usable (`3.44x` Faster than M4 16GB)**: On `Apple M6 16GB` (12-core NAX GPU), stock zero-swap `mflux CLI --low-ram` runs near-lossless **8-bit Turbo in `56.71s`** (`4-bit`: `58.51s`) with strictly **`0` swap** in `7.71 GB` Wired (`nan=False, std=50.58`) — **`3.44x`** faster than M4 16GB (`194.94s` experimental) and **`1.82x` faster than 16-core M4 Pro 24GB (`103.28s`)**, legally satisfying the `<=180s` Usable gate to lower `min_ram_gb` from `24` to **`16 GB`**.
- **Strict Zero-Swap Pruning**: Warm `m2m_dit_16gb.py` (`VL-Evict`) reaches `44.01s` (`Q6`) / `44.62s` (`Q4`) / `46.64s` (`Q8`), but still incurs `204K-225K` stage-switch swapouts and is excluded from public profiles in favor of strictly zero-swap `--low-ram 8-bit`.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · 32-core GPU, Zero-Sudo)

- **First Non-Ultra Mac in Smooth `<=45s` Tier (`m4-max-36g-draw-things-i8x.yaml`)**: `Draw Things CLI v26.1128.0 i8x` delivers **`30.97s`** warm (`cold 33.96s`, 3-seed `[33.96, 31.01, 30.93]`, `11.62 GB` Wired, `swapouts=0`) — **`-41.4%` (`1.69x`)** faster than stock resident `mflux Q8` (`52.20s`, `252K` swaps) and M2M 2-Stage Q8 (`52.88s`). `i4x` runs `30.52s` (`-0.45s` delta), confirming `i8x` as the clear near-lossless winner.
- **Pure Open-Source Zero-Swap (`m4-max-36g-mflux-2stage-turbo-8bit.yaml`)**: Cuts MLX peak `-63%` (`35.22 -> 12.88 GB`) and eliminates all `252,260` swapouts at steady **`52.88s`** (`12.65 GB` Wired; `Q4 = 52.99s @ 8.89 GB`; `step-cache=0.15` gave zero 8-step gain at `53.00s`).
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Open-Source Lossless BF16 Champion (`m1-max-64g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage BF16 + --compute-precision float16` completes `1024x1024` 8-step Turbo in **`83.53s`** (`cold 85.70s`, `18.83 GB` Wired, `sw=0`) — **`1.07x`** faster than Draw Things `i8x` (`89.47s`, `i4x=88.97s`) and **`1.53x`** faster than stock resident `mflux Q8` (`127.89s`, `432` swaps) while preserving full unquantized BF16 CJK typography.
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **4-for-4 Open-Source Sweep (`m2-max-32g-mflux-2stage-bf16-fp16.yaml`)**: `M2M 2-Stage` lossless BF16 + `--compute-precision float16` finishes 1K 8-step in **`64.74s`** (`cold 69.08s`, `19.59 GB` Wired, `sw=0`) — **`1.48x` (`-32.4%`)** faster than stock `mflux Q8 BF16` (`95.75s`) and faster than Draw Things `i8x` (`67.38s`).
- **Low-RAM Companion (`m2-max-32g-draw-things-i8x.yaml`)**: Cuts Peak Wired by **`-9.28 GB`** (`10.31 GB`, `sw=0`) at `67.38s` (`i4x=67.85s`).
