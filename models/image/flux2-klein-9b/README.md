# FLUX.2-klein-9B — Apple Silicon Optimization Guide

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
