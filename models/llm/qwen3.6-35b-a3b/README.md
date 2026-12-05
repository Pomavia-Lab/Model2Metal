# Qwen3.6-35B-A3B — Apple Silicon Optimization Guide

On M5 Ultra, **disable Dual-ANE** and **disable TurboQuant KV**: M5 `Q4A8(m64)` hits **`11,086.6 tok/s`** PP@2K (+38.1% over tuned Dual-ANE), **`181.1 tok/s`** TG, and **`473.9 tok/s`** Batch-4.
