# Qwen3.8-Flash-Next — Apple Silicon Optimization Guide

On 256 GB M5 Ultra, choose **`oQ8e-mtp` (8-bit, `group_size=64`, 195 GB)** over 6-bit (`oQ6e`): 8-bit `gs=64` satisfies M5's `QxA8` hardware dispatch (`bits ∈ {4,5,8}, gs=64`) while giving near-lossless precision!

## Hidden Switch: `qwen4_gdn_decode_wide_proj = true`
- Without WideProj: PP@4K `3,362` / TG@32K `63.8 tok/s`
- **With WideProj + Q8A8 + TQ8 + MTP5**: PP@4K **`5,069`** / PP@32K **`5,693–5,700`** / PP@128K **`5,390`** / TG **`138.5`** (128K: `92.3 tok/s`).
- Keep `ple_ssd_offload = false` on 256 GB (only use PLE-SSD on 192 GB Macs to save 53.6 GB RAM).
