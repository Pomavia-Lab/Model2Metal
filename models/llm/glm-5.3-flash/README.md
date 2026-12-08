# GLM-5.3-Flash — Apple Silicon Optimization Guide

Pure-RAM + `MTP5` + `TQ8` delivers **`2,374 tok/s`** prefill (+136%), **`168.1 tok/s`** peak decode, and **`155.9 tok/s`** at 128K context (`195.9 GB` peak wired).
## E-002 Version-Pinning Warning — DO NOT Upgrade to `oMLX 0.8.6rc1` (2026-12-08)

- **Critical Negative Ablation**: Controlled cold-cache testing on `oMLX 0.8.6rc1` (across `BF16 KV`, `TQ8`, `MTP5`, and `MTP7`) showed a severe **-38.0% decode regression** (`168.1 -> 104.4 tok/s` C=1, `Batch-4 78.0`, `3/3` quality passed).
- **Mandatory Pin**: Keep `GLM-5.3-Flash-MLX-4bit-MTP` pinned to **`oMLX 0.8.3`** until upstream fixes the `0.8.6rc1` decode regression.
