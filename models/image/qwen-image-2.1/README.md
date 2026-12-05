# Qwen-Image-2.1 & Turbo — Apple Silicon Optimization Guide

`mflux` MLX **8-bit** is the clear winner (`21.1s` @ 1024²×30 vs `24.2s` BF16 vs `26.6s` PyTorch MPS). Avoid `4-bit` (`21.2s`, hurts Chinese typography). Turbo 8-step cuts 2K from `106.1s` to **`35.2s` (3.0×)**.
