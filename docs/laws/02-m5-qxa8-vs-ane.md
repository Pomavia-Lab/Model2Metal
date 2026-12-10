# Law 02 — The M4 → M4 Pro → M5 GPU-vs-ANE Crossover Law

Optimizing Apple Silicon prefill and decode is **not one-size-fits-all across generations**. Bare-metal controlled sweeps across **Base M4 (`10c GPU, 120 GB/s`)**, **M4 Pro (`16c GPU, 273 GB/s`)**, and **M5 Ultra (`80c GPU, 1,228 GB/s`)** reveal a sharp **three-regime hardware crossover** between the 16-core Apple Neural Engine (ANE) and GPU matrix engines:

## 1. Cross-Generation Measured Evidence (Pomavia Lab)

| Chip & GPU Tier | Bandwidth | Representative Model | ANE FFN ON | Pure GPU (`--disable-ane` / `QxA8`) | Optimal Policy |
|---|---:|---|---|---|---|
| **Base M4 (10c GPU · 24 GB)** | `120 GB/s` | `Qwen3.8-27B` (`Splash 1.8.0` + `bf16` state) | **PP `168.1` (+146.7%) · TG `25.4 tok/s` (`90.1%` Roofline!)** | PP `68.1` · TG `22.9` | **KEEP ANE ON** — 16-core ANE massively augments the 10-core GPU |
| **M4 Pro (16c GPU · 24 GB)** | `273 GB/s` | `Qwen3.8-27B` & `Inkling-2-Mini` (`Splash 1.8.0`) | **PP `274–278` (+138.8%)** · TG `33.0–39.7` | PP `109.0` · **TG `40.0` (27B) / `92.3` (Inkling)** | **Workload Split** — ANE ON for long-prompt RAG/prefill; `--disable-ane` reclaims ANE scratchpad for max decode & tight 24 GB fit |
| **M5 Ultra (80c GPU · 256 GB)** | `1,228 GB/s` | `Qwen3.8-27B` / `Qwen3.6-35B` (`oMLX`) | PP `1,762.5` / `8,029.3` | **M5 `Q4A8`: PP `2,768.6` (+57.1%) / `11,086.6` (+38.1%)** | **DISABLE ANE COMPLETELY** — Metal 4 GPU Neural Accelerators (`QxA8`) crush Dual-ANE |

## 2. Actionable Engineering Rules by Chip Family

- **M1–M4 Base (7c–10c GPU, `68–120 GB/s`)**:
  - Enable **ANE FFN offload** in `Splash v1.8.0` (paired with `--state-format bf16` so ANE shard retries succeed inside 24 GB zero-swap). On Base M4, ANE turns 27B Dense prefill from sluggish (`68 tok/s`) into responsive (`168 tok/s`) while hitting **90.1% of physical DRAM bandwidth**.
- **M4 Pro (16c–20c GPU, `273 GB/s`)**:
  - **Prefill-heavy / RAG workloads**: Keep ANE enabled (`+136%` to `+139%` prefill).
  - **Decode-speed & high-precision 24 GB ceiling**: Pass **`--disable-ane`** to free ~1.5–2 GB of ANE compiler/scratch buffers, letting `UD-Q3_K_XL` dense & MoE models hit higher steady decode (`40.0 tok/s` on 27B; `92.3 tok/s` on `Inkling-2-Mini`).
- **M5 / M5 Pro / M5 Max / M5 Ultra (Metal 4 GPU Neural Accelerators)**:
  - **Disable ANE prefill completely**, enable **`a8_prefill_enabled = true`**, and lower **`a8_prefill_min_tokens = 64`** (default `128`/`256` misses short-to-medium prompts).

## 3. M5 `QxA8` Quantization Routing Trap (`bits ∈ {4, 5, 8}` AND `group_size = 64`)

Inspection of oMLX's `qwen35_oq_a8.py` and `m5_gather_qmm_a8.py` kernels reveals strict hardware dispatch preconditions on M5:
- **Fast path (`QxA8`)**: Requires **`bits ∈ {4, 5, 8}`** AND **`group_size = 64`**.
- **Silent fallback to slow A16**: Picking `oQ6e` (`bits=6`), `4-bit (gs=32)`, or `oQ4e (gs=128)` silently bypasses M5 `QxA8`!

This explains why **`Qwen3.8-Flash-Next-oQ8e-mtp` (8-bit, `gs=64`, 195 GB)** simultaneously delivers near-lossless 8-bit quality AND unlocks M5 `Q8A8` to hit **`6,215 tok/s` prefill** on 256 GB M5 Ultra.
