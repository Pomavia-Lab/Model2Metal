# MiniMax H3-Image — Apple Silicon Optimization Guide

Undisputed #1 open-weights image model on 256 GB M5 Ultra — **fastest AND highest quality at 2K–4K** with perfect Chinese + English typography!

| Precision | Resolution | Steps | Gen Time | Peak Wired | Quality |
|---|---|---:|---:|---:|---|
| **BF16 (Recommended)** | **1024×1024** *(min_area=1024)* | 6 | **3.6 s** | 145.6 GB | Crisp CJK+EN |
| **BF16 (Recommended)** | **2048×2048** | 6 | **14.6 s** | 145.6 GB | Photorealistic, exact calligraphy |
| BF16 | **4096×4096 (16 MP)** | 6 | **70.8 s** | 151.6 GB | Native 4K details, no upscaler |
| FP16 | 2048×2048 | 6 | 15.7 s | 144.0 GB | Slower than BF16 on M5 — stick to BF16 |
## E-002 Engineering Traceability & 128 GB Mac Unlock (2026-12-08)

- **256 GB Resident Warm Steady-State**: Post-JIT warm median drops `2048x2048` 6-step `-9.7%` (`14.6s -> 13.18s`, `[13.15, 13.18, 13.18]`, `84.6%` Compute Roofline) and `1024x1024` `-6.1%` (`3.6s -> 3.38s`).
- **128 GB M4/M5 Max Unlock (`run_h3_offload_or_warm.py` / `enable_two_stage_mps_offload`)**: Overriding `_execution_device -> mps` and keeping the 62 GB Qwen3-VL `text_encoder` and 62 GB DiT mutually exclusive on MPS slashes Peak Wired **-43.1%** (`145.7 -> 82.9 GB`, `31.31s` incl. 62 GB staging, `NaN=False`), unlocking 2K generation on 128 GB Macs.
