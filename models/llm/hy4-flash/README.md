# Hy4-Flash — Apple Silicon Optimization Guide

Keep 100% in unified memory with `MTP5` and lossless BF16 KV: **`2,558 tok/s`** PP@16K (+67%), **`77.2 tok/s`** TG (`128K: 66.3 tok/s`), `149.8 GB` peak wired.
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **`oMLX 0.8.6rc1 + kv_roll fix + MTP5`**: Boosts `PP@16K-64K` by `+8.3%` to `+10.0%` (`2,790.8 / 2,765.4 / 2,733.4`), Admin `Batch-4` `+15.8%` (`57.0 -> 66.0`, real `C=4 88.7`), `C=1 78.2`, and cuts Wired RAM `149.8 -> 143.5 GB` (`3/3` passed). Negative ablation: `MTP7` dropped slightly to `74.7 tok/s`—keep `MTP5`.
