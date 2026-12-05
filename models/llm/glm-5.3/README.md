# GLM-5.3 (753B) — Apple Silicon Hybrid Offload Guide

On 256 GB M5 Ultra, `resident_fraction=0.47` + `TQ4` is the exact safe cliff (`0.48` -> HTTP 507; `0.51` -> 16K guard abort), boosting decode +53% over default `0.25` (`1.5 -> 2.3 tok/s`, `8.68 GB/s` SSD).
