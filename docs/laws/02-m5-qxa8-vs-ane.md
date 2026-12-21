# Law 02 — The GPU-vs-ANE Crossover Law (M4 → M4 Pro → M5 Ultra → M6 Base)

Optimizing Apple Silicon prefill and decode is **not a blanket per-generation switch**. Bare-metal controlled sweeps across **Base M4 (`10c GPU, 120 GB/s`)**, **M4 Pro (`16c GPU, 273 GB/s`)**, **M5 Ultra (`80c GPU, 1,228 GB/s`)**, and **Base M6 (`12c NAX GPU, 153 GB/s`)** reveal that the optimal GPU-vs-ANE split depends on **three variables together**: GPU core count, whether the quantization path hits Metal 4 `QxA8`, and zero-`sudo` context headroom.

## 1. Cross-Generation Measured Evidence (Pomavia Lab)

| Chip & GPU Tier | Bandwidth | Representative Model | ANE FFN ON | Pure GPU (`--disable-ane` / `QxA8`) | Optimal Policy |
|---|---:|---|---|---|---|
| **Base M4 (10c GPU · 24 GB)** | `120 GB/s` | `Qwen3.8-27B` (`Splash 1.8.0` + `bf16` state) | **PP `168.1` (+146.7%) · TG `25.4 tok/s` (`90.1%` Roofline!)** | PP `68.1` · TG `22.9` | **KEEP ANE ON** — 16-core ANE massively augments the 10-core GPU |
| **M4 Pro (16c GPU · 24 GB)** | `273 GB/s` | `Qwen3.8-27B` & `Inkling-2-Mini` (`Splash 1.8.0`) | **PP `274–278` (+138.8%)** · TG `33.0–39.7` | PP `109.0` · **TG `40.0` (27B) / `92.3` (Inkling)** | **Workload Split** — ANE ON for long-prompt RAG/prefill; `--disable-ane` reclaims ANE scratchpad for max decode & tight 24 GB fit |
| **M5 Ultra (80c GPU · 256 GB)** | `1,228 GB/s` | `Qwen3.8-27B` / `Qwen3.6-35B` (`oMLX`) | PP `1,762.5` / `8,029.3` | **M5 `Q4A8`: PP `2,768.6` (+57.1%) / `11,086.6` (+38.1%)** | **DISABLE ANE** — 80c Metal 4 GPU Neural Accelerators (`QxA8`) decisively beat Dual-ANE |
| **Base M6 (12c NAX GPU · 16 GB)** | `153 GB/s` | `Qwen3.8-27B` (`Splash 1.8.0`, `UD-IQ2_XXS`, zero-`sudo`) | **PP@4K `566.9` (+82.3%)** · avg `42.1` · TG@4K `58.0` · `4K` ctx (`13.06 GB`) | PP@4K `311.0` · avg `41.0` · **TG@4K `62.3` · `16K` ctx (4×)** (`12.63 GB`) | **Workload Split (Counterexample to "M5+ Always Off")** — Sub-4-bit GGUF bypasses `QxA8`, so 16c ANE still lifts 12c dense prefill +82.3%; `--disable-ane` trades prefill for 4× zero-`sudo` context & higher `TG@4K` |

## 2. Actionable Engineering Rules by GPU Tier, Quant Path & Context Budget

- **Compact M3–M4 Base (7c–10c GPU, `68–120 GB/s`, ANE-capable engines)**:
  - Enable **ANE FFN offload** in `Splash v1.8.0` (requires M3+ and macOS 26.4+ natively; pair with `--state-format bf16` so ANE shard retries succeed inside 24 GB zero-swap). On Base M4, ANE lifts 27B Dense prefill from `68 tok/s` to `168 tok/s` while hitting **90.1% of physical DRAM bandwidth**. (On M1/M2 where Splash cannot run, ANE offload applies only to engines with ANE support such as Draw Things.)
- **Mid-Tier M4 Pro (16c–20c GPU, `273 GB/s`)**:
  - **Prefill-heavy / RAG workloads**: Keep ANE enabled (`+136%` to `+139%` prefill).
  - **Decode-speed & high-precision 24 GB ceiling**: Pass **`--disable-ane`** to free ~1.5–2 GB of ANE compiler/scratch buffers, letting `UD-Q3_K_XL` dense & MoE models hit higher steady decode (`40.0 tok/s` on 27B; `92.3 tok/s` on `Inkling-2-Mini`).
- **Large-GPU M5+ Running `QxA8` MLX/oMLX (e.g., M5 Ultra 80c GPU, `bits ∈ {4, 5, 8}`, `group_size = 64`)**:
  - **Disable ANE prefill**, enable **`a8_prefill_enabled = true`**, and lower **`a8_prefill_min_tokens = 64`** (default `128`/`256` misses short-to-medium prompts).
- **Compact-GPU M6 (12c NAX GPU, 16 GB) Running Low-Bit GGUF Dense Models via Splash**:
  - Do **not** blindly apply `--disable-ane` across all M5/M6 silicon. When sub-4-bit GGUF (`UD-IQ2_XXS`) runs outside the `QxA8` fast path on a 12-core GPU, keeping ANE ON boosts `Qwen3.8-27B` `PP@4K` by **+82.3%** (`311.0 → 566.9 tok/s`, `4K` zero-`sudo` ctx).
  - Pass **`--disable-ane`** specifically when you need **long zero-`sudo` context (`16K` vs `4K`)**, slightly lower Wired RAM (`12.63` vs `13.06 GB`), or peak `TG@4K` (`62.3` vs `58.0 tok/s`).

## 3. M5/M6 `QxA8` Quantization Routing Trap (`bits ∈ {4, 5, 8}` AND `group_size = 64`)

Inspection of oMLX's `qwen35_oq_a8.py` and `m5_gather_qmm_a8.py` kernels reveals strict hardware dispatch preconditions on Metal 4 Neural Accelerators:
- **Fast path (`QxA8`)**: Requires **`bits ∈ {4, 5, 8}`** AND **`group_size = 64`**.
- **Silent fallback to slow A16**: Picking `oQ6e` (`bits=6`), `4-bit (gs=32)`, or `oQ4e (gs=128)` silently bypasses `QxA8`!

This explains both why **`Qwen3.8-Flash-Next-oQ8e-mtp` (8-bit, `gs=64`, 195 GB)** simultaneously delivers near-lossless 8-bit quality AND unlocks M5 `Q8A8` to hit **`6,215 tok/s` prefill** on 256 GB M5 Ultra, and why compact-GPU M6 running sub-4-bit GGUF dense models can still benefit from ANE prefill.
