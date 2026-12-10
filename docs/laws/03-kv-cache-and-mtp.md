# Law 03 — Speculative Decoding (DFlash2 / MTP) & Architecture-Matched KV Compression

Speculative decoding and KV-cache compression deliver **2× to 4.7×** real-world speedups on Apple Silicon—but only when matched to the model's attention architecture and memory tier.

## 1. The External Drafter Quantization & DFlash2 Law (`E-002` ～ `E-005`)

Block-diffusion drafters (`incoai` **DFlash2**) beat traditional single-step autoregressive decoding across both **24 GB Base Macs** (`Splash v1.8.0`) and **256 GB Workstations** (`oMLX 0.8.6rc1`):

| Hardware Tier | Model | Winning Engine & Speculative Recipe | Stock Baseline | Tuned Decode | Speedup |
|---|---|---|---:|---:|---:|
| **M4 · 24 GB** (`120 GB/s`) | `Qwen3.6-35B-A3B` | `Splash 1.8.0` `UD-Q2_K_XL + DFlash2 + bf16 state` | `32.8` *(Ollama)* | **130.5 tok/s** *(C=4: 140)* | **3.98×** |
| **M4 · 24 GB** (`120 GB/s`) | `Qwen4-35B-A3B` | `Splash 1.8.0` `UD-Q2_K_XL + incoai DFlash2 (ctx16K)` | `27.9` *(llama.cpp)* | **68.8 tok/s** *(C=4: 107)* | **2.46×** |
| **M4 Pro · 24 GB** (`273 GB/s`) | `Qwen3.6-35B-A3B` | `Splash 1.8.0` `UD-Q2_K_XL / UD-IQ3_XXS + DFlash2` | `58.5` *(Ollama)* | **203.1 tok/s** *(C=4: 228)* | **3.47×** |
| **M4 Pro · 24 GB** (`273 GB/s`) | `Qwen4-35B-A3B` | `Splash 1.8.0` `UD-Q2_K_XL + DFlash2 (32K + nvfp4 KV)` | `44.8` *(llama.cpp)* | **119.5 tok/s** *(C=4: 179)* | **2.67×** |
| **M4 Pro · 24 GB** (`273 GB/s`) | `Inkling-2-Mini` | `Splash 1.8.0` `UD-Q3_K_XL + DFlash2 (INT8 KV)` | `19.6` *(Ollama)* | **92.3 tok/s** *(C=4: 124)* | **4.71×** |
| **M5 Ultra · 256 GB** | `Qwen3.6-35B-A3B` | `oMLX 0.8.6rc1` `4-bit Q4A8 + Q8 DFlash2 (0.50 GB)` | `163.3` *(Stock oMLX)* | **449.7 tok/s** *(64K: 332)* | **2.75×** |
| **M5 Ultra · 256 GB** | `Qwen4-35B-A3B` | `oMLX 0.8.6rc1` `oQ4e + Q8 DFlash2 (0.40 GB)` | `198.9` *(Stock oMLX)* | **345.4 / 360.6 tok/s** | **1.81×** |
| **M5 Ultra · 256 GB** | `Qwen3.8-27B` | `oMLX 0.8.6rc1` `4-bit + Q4 DFlash2 (0.96 GB)` | `50.8` *(Stock oMLX)* | **154.5 tok/s** *(C=4: 300)* | **3.04×** |

**Key Drafter Law**: Because verification is exact (`temperature=0` lossless), **quantizing an external BF16 drafter (`3.85 GB`) down to Q4/Q8 (`0.40–0.96 GB`, `gs=64`)** simultaneously **saves 3–12 GB Wired RAM** (unlocking 24 GB zero-swap on `Gemma-4-26B`!) and **accelerates draft steps by 2×–3×** with zero loss in final output quality.

## 2. Never Enable KV Quantization Blindly — Match the Attention Architecture

| Attention Architecture | Representative Models | Optimal KV Policy | Verified Bare-Metal Evidence |
|---|---|---|---|
| **MLA (Multi-Head Latent Attention)** | `DeepSeek-V4.1-Flash` | **OFF (Lossless BF16 KV)** | MLA KV is already tiny (`TQ8` saves only `0.29 GB` at 32K). Disabling TQ boosts speed **+10%–15%** with zero precision loss. |
| **Hybrid Linear GDN (`oMLX`, ample RAM)** | `Qwen3.6-35B`, `Qwen3.8-27B`, `Hy4-Flash` | **OFF (BF16 KV)** on 256 GB | Only 1/4 layers use full attention KV; disabling `TQ8` in `oMLX` boosts `Qwen3.6` single-step decode by **+38%**. |
| **Tight 24 GB Long-Context / High Concurrency (`Splash 1.8.0`)** | `Qwen4-35B-A3B` (`32K` / `1M` ctx) | **`--kv-format nvfp4`** | On 24 GB M4 Pro, `nvfp4` KV doubles zero-swap context (`16K → 32K`) while boosting `C=4` concurrency **+7.8% to +30.4%** (`179.2` @ 16K / `87.6` @ 1M 4-bit) because smaller KV leaves more unified memory for expert residency. |
| **Large GQA / Long-Context (`oMLX`)** | `Gemma-4-26B-A4B`, `Qwen3.8-Flash-Next (≥32K)` | **ON (`TQ4` or `TQ8`) + `kv_roll` fix** | `Gemma-4` + `TQ4` + 2-line `kv_roll.py` O(1) patch jumps **+71.6%** at 64K (`88.0 → 151.0 tok/s` on M5 Ultra) and enables 32K zero-swap on 24 GB M4 (`44.4 tok/s`). |

## 3. Architecture-Specific Turbo Switches & Version Pins
- **64K `kv_roll.py` O(1) Patch (`model2metal.patches.omlx_kv_roll_fix`)**: Eliminates an $O(N)$ KV rollback stall in `oMLX 0.8.6rc1` that otherwise drops 64K speculative decode by up to `-42%`.
- **Engine Version Pin Warning**: Keep **`oMLX 0.8.3`** pinned for **`DeepSeek-V4.1-Flash`** and **`GLM-5.3-Flash`** (where `0.8.6rc1` regresses throughput); use **`oMLX 0.8.6rc1`** for `Qwen4`, `Qwen3.6`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Gemma-4`, `Inkling-2-Mini`, and `Hy4-Flash`.
- **DeepSeek-V4.1 & Qwen3.8-Flash-Next**: Enable `CED Prefill` + `M5 QxA8 (min64)` + `mtp_adaptive_max_depth = 5` (`+98.1%` prefill); for `Qwen3.8-Flash-Next`, always set `qwen4_gdn_decode_wide_proj = true` (`+51%` prefill, `2.17×` decode).
- **`llama.cpp` Metal 4 (`fa_tensor`, `b13056+`)**: Set `-b 8192 -ub 8192 -ctk f16 -ctv f16 -lm mmap` for ≤20K contexts (`+32.6%` prefill, `+7.6%` decode); switch to `-ctk q8_0` above 20K on `GLM-5.3` to avoid 259 GB swap.
