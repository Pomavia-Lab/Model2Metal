# DeepSeek-V4.1-Flash — Apple Silicon Optimization Guide

Two verified production paths on **256 GB Apple M5 Ultra**:
1. **Speed & Daily Driver (`oQ2.5e-mtp`, 319 GB)**: **3,252 tok/s PP@32K (+98%)** · **108.2 tok/s TG (+97%)** · 100% experts in unified memory, Engram table on SSD.
2. **Official Unquantized FP8 (`510.3 GB` Double-Hybrid)**: **1,024–1,031 tok/s PP@32K** · **26.6–31.2 tok/s TG (+395% vs baseline)** by combining Engram SSD offload (-213 GB) + 70% MoE residency + A8 + CED + MTP5.

## Winning Settings
- **Enable `CED Prefill` + `M5 QxA8 (min64)` + `MTP depth=5`**.
- **Disable TurboQuant KV** — MLA KV cache is already tiny (`TQ8` saves just 0.29 GB at 32K while costing 10–15% throughput).
- For **510 GB FP8**: turn ON `deepseek_v41_engram_ssd_offload=true` first so `moe-offload-fit` jumps from `5%` to `75%`, then pin `resident_fraction=0.70` (peaks at `220.8 GB`, safely below the `234.9 GB` guard).
