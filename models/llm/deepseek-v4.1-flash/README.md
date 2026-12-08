# DeepSeek-V4.1-Flash — Apple Silicon Optimization Guide

Two verified production paths on **256 GB Apple M5 Ultra**:
1. **Speed & Daily Driver (`oQ2.5e-mtp`, 319 GB)**: **3,252 tok/s PP@32K (+98%)** · **108.2 tok/s TG (+97%)** · 100% experts in unified memory, Engram table on SSD.
2. **Official Unquantized FP8 (`510.3 GB` Double-Hybrid)**: **1,024–1,031 tok/s PP@32K** · **26.6–31.2 tok/s TG (+395% vs baseline)** by combining Engram SSD offload (-213 GB) + 70% MoE residency + A8 + CED + MTP5.

## Winning Settings
- **Enable `CED Prefill` + `M5 QxA8 (min64)` + `MTP depth=5`**.
- **Disable TurboQuant KV** — MLA KV cache is already tiny (`TQ8` saves just 0.29 GB at 32K while costing 10–15% throughput).
- For **510 GB FP8**: turn ON `deepseek_v41_engram_ssd_offload=true` first so `moe-offload-fit` jumps from `5%` to `75%`, then pin `resident_fraction=0.70` (peaks at `220.8 GB`, safely below the `234.9 GB` guard).
## E-002 Version-Pinning Warning — Pin `oMLX 0.8.3` for Balanced Decode/Batch (2026-12-08)

- **Mixed / Negative Decode Ablation on `oMLX 0.8.6rc1`**: While `0.8.6rc1` (`CED + Q4A8 + Engram SSD + MTP5`) raised `PP@32K` `+16.0%` (`3,252 -> 3,773.8`) and `PP@64K` `+17.3%` (`2,153 -> 2,525.7`) with `TG@64K=107.1` (`3/3` passed), short coding decode (`68.1`, `MTP7 69.5`) and `Batch-4` (**`-39.0%`**, `99.3 -> 60.6 tok/s`) regressed significantly.
- **Recommendation**: Keep **`oMLX 0.8.3`** pinned as the primary profile.
