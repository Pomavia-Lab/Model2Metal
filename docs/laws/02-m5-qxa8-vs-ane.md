# Law 02 — M5 `QxA8` Tensor Prefill vs. Dual-ANE (Why Old M1–M4 Advice Reverses)

One of the biggest traps when migrating optimization guides from Apple M1–M4 to **Apple M5 / M5 Max / M5 Ultra** (Metal 4 Neural Accelerators) is blindly enabling Dual-ANE prefill.

## Measured Proof on M5 Ultra (80-core GPU · `ane-tune` 10-round sweep)

| Model | Pure GPU A16 (`@2K/4K`) | GPU + Dual-ANE Tuned (`@2K`) | **M5 `Q4A8` Pure GPU (`@2K`)** | `Q4A8` vs Dual-ANE |
|---|---:|---:|---:|---:|
| `Qwen3.8-27B-4bit` *(Dense)* | 1,627 tok/s | 1,762.5 tok/s *(MLP 15%, GDN 37.5%)* | **2,768.6 tok/s** | **+57.1%** |
| `Qwen3.6-35B-A3B-4bit` *(MoE)* | 4,108 tok/s | 8,029.3 tok/s | **11,086.6 tok/s** | **+38.1%** |

**Rule of Thumb**:
- **M1–M4**: Dual-ANE prefill can provide positive gains on dense / hybrid GDN layers.
- **M5 Series**: **Disable ANE prefill completely**, enable **`a8_prefill_enabled = true`**, and lower **`a8_prefill_min_tokens = 64`** (default `128`/`256` misses short-to-medium prompts).

## Quantization Routing Trap (`bits ∈ {4, 5, 8}` AND `group_size = 64`)

Inspection of oMLX 0.8.3's `qwen35_oq_a8.py` and `m5_gather_qmm_a8.py` kernels reveals strict hardware dispatch preconditions:
- **Fast path (`QxA8`)**: Requires **`bits ∈ {4, 5, 8}`** AND **`group_size = 64`**.
- **Silent fallback to slow A16**: Picking `oQ6e` (`bits=6`), `4-bit (gs=32)`, or `oQ4e (gs=128)` silently bypasses M5 `QxA8`!

This explains why **`Qwen3.8-Flash-Next-oQ8e-mtp` (8-bit, `gs=64`, 195 GB)** simultaneously delivers near-lossless 8-bit quality AND unlocks M5 `Q8A8` to hit **`5,700 tok/s` prefill** on 256 GB M5 Ultra.
