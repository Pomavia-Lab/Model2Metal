# Muse-Spark-Open-816B-A42B — Apple Silicon `llama.cpp` Metal 4 Guide

Fitting the 820B checkpoint 100% into 256 GB RAM with Unsloth `UD-IQ2_XXS` (`210.06 GiB`) beats 470 GB `Q4_K` SSD streaming by **~13×** (`30.53 tok/s` vs `~2 tok/s`, zero swap `0.4–0.5 MB/s` SSD even at 80K context!).

## Key Findings (13-Config Sweep on `llama.cpp b12991`)
1. **`-b 8192 -ub 8192` + lossless `-ctk f16`**: Lifts PP@4K **+32.6%** (`536.7 → 711.9 tok/s`) and beats `q8_0` KV by `+7.6%` at 16K thanks to Metal 4 `fa_tensor`.
2. **Always use `-lm mmap`**: `none` and `dio` thrash 210 GiB off NVMe (`8.1 GB/s`) with zero inference gain.
3. **Avoid `--temp 0` thinking loop**: Use `temp=0.6, top_p=0.95, min_p=0.01, presence_penalty=0.5` — passed **6/6** hard reasoning benchmarks (LRU trace, 12-ball balance, 3-box fruit logic).
