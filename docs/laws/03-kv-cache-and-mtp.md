# Law 03 — KV-Cache Compression (TurboQuant) & Speculative MTP Sweet Spots

## Never Enable KV Quantization Blindly — Match the Attention Architecture

| Attention Architecture | Representative Models | Optimal KV Policy | Verified M5 Ultra 256GB Evidence |
|---|---|---|---|
| **MLA (Multi-Head Latent Attention)** | `DeepSeek-V4.1-Flash` | **OFF (Lossless BF16 KV)** | MLA KV is already tiny (`TQ8` saves only `0.29 GB` at 32K). Disabling TQ boosts speed **+10%–15%** across all buckets with zero precision loss. |
| **Hybrid Linear GDN (≤35B)** | `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Hy4-flash` | **OFF (Lossless BF16 KV)** | Only 1/4 layers use full attention KV. Turning OFF `TQ8` boosts `Qwen3.6-35B` decode by **+38%** (`131.3 → 181.1 tok/s`). |
| **Large Long-Context / GQA** | `Gemma-4-26B-A4B`, `Qwen3.8-Flash-Next (≥32K)`, `GLM-5.3-Flash` | **ON (`TQ8` or `TQ4`)** | `Gemma-4` + `TQ4` jumps **+56.3%** at 64K decode (`75.9 → 118.6 tok/s`); `Qwen3.8-Flash-Next` + `TQ8` jumps **+60.5%** at 64K (`71.7 → 115.1 tok/s`). |

## Architecture-Specific Hidden Turbo Switches
- **DeepSeek-V4.1**: Enable **`CED Prefill` + `M5 QxA8 (min64)` + `Lightning MTP (depth=5)`**. `CED` alone lifts 32K prefill **+74%**; combined with `QxA8` total gain reaches **+98.1%** (`1,642 → 3,252 tok/s`).
- **Qwen3.8-Flash-Next (`qwen4_exp`)**: Always enable **`qwen4_gdn_decode_wide_proj = true`** — boosts 4K prefill **+51%** (`3,362 → 5,077 tok/s`) and doubles decode (`63.8 → 138.5 tok/s`).
- **MTP Depth Sweet Spot**: Across DeepSeek-V4.1, Qwen3.8-Flash-Next, GLM-5.3-Flash, and Inkling-2-Mini, **`mtp_adaptive_max_depth = 5`** consistently outperforms both `depth=3` (under-speculated) and `depth=8` (verification rollback overhead).
- **`llama.cpp` Metal 4 (`fa_tensor`)**: On M5 Ultra (`b12991+`), set **`-b 8192 -ub 8192 -ctk f16 -ctv f16 -lm mmap`** for ≤32K contexts (`+32.6%` prefill over default `-ub 512`, and lossless `f16` KV beats `q8_0` KV by `+7.6%` at 16K thanks to native `fa_tensor` FP16!). Only drop to `-ctk q4_0 -ctv q4_0` for 48K–80K ultra-long contexts.
