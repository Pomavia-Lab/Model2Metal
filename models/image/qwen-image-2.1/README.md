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
