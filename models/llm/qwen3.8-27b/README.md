# Qwen3.8-27B — Apple Silicon Optimization Guide

Headline proof of M5 Law 02: pure GPU M5 `Q4A8(m64)` hits **`2,768.6 tok/s`** PP@2K (**+57.1%** faster than 10-round calibrated Dual-ANE `1,762.5 tok/s`), **`52.1 tok/s`** TG, and **`156.5 tok/s`** Batch-4.
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Drafter Quantization Law on Large 3.85 GB 5120-dim Drafter**: Attaching `incoai/Qwen3.8-27B-DFlash2` (`block=8`) + `omlx_kv_roll_fix.py` on `oMLX 0.8.6rc1` shows dramatic bandwidth liberation as the drafter is quantized (target 27B Dense output remains 100% rejection-sampled lossless, `3/3` passed):
  - Single-step `0.8.6rc1` coding: `44.8 tok/s` (`0.8.3` synth `52.1`)
  - `DFlash2 BF16` (`3.85 GB`): `119.7 tok/s`
  - `DFlash2 Q8 (gs=64)` (`~1.9 GB`): `137.2 tok/s`
  - **`DFlash2 Q4 (gs=64)` (`~0.96 GB`): `154.5 tok/s` (2.96x vs 0.8.3, `C=4 300.2` +91.8%, `TG@64K 124.1` 2.98x, Wired `25.3-31.7 GB` down from `43.8 GB`)**.
