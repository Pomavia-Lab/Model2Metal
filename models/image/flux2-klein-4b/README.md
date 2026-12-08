# FLUX.2-klein-4B on Apple Silicon (Model2Metal)

- **Repository**: `black-forest-labs/FLUX.2-klein-4B`
- **Artificial Analysis Image Arena**: **838 Elo**
- **Minimum Recommended Unified Memory**: **16 GB** (`11.76 GiB` MLX peak at 1K, `14.11 GiB` at 2K)

## Verified M5 Ultra (80c GPU · 256 GB) Resident Warm MLX Results (`2026-12-06`)

| Precision | Resolution | Steps | Model Load | 1st-Run JIT | **Warm Gen Time** | Peak MLX | Peak Wired |
|---|---|---:|---:|---:|---:|---:|---:|
| **MLX 8-bit (`recommended`)** | `1024×1024` | 4 | `0.33s` | `2.40s` | **`2.04s`** | `11.76 GB` | `25.0 GB` |
| MLX BF16 | `1024×1024` | 4 | `0.30s` | `2.41s` | `2.06s` | `14.47 GB` | `25.9 GB` |
| **MLX 8-bit (2K)** | `2048×2048` | 4 | `0.32s` | `10.58s` | **`10.12s`** | `14.11 GB` | `38.8 GB` |

## Reproducible Warm MLX Command

```bash
python models/image/flux2-klein-4b/run.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --base-model flux2-klein-4b -q 8 --warmup \
  --steps 4 --width 1024 --height 1024
```
## E-002 Negative Ablation — `mx.compile` Roofline Saturation Check (2026-12-08)

- Wrapping all 25 DiT blocks with `mx.compile` (`cosine=1.0`) yielded `2.05s -> 2.05s` (`0.0%`), confirming M5 Ultra is already compute-saturated (`74.5%` Compute Roofline). Keep eager warm `mflux` profile unchanged.
