# Qwen3.6-35B-A3B — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(auto-matches your Mac chip & RAM, zero-swap)*:
  ```bash
  m2m deploy qwen3.6-35b-a3b --cn && m2m run qwen3.6-35b-a3b
  ```
- **24 GB Mac mini (`M4 Pro` `202.2–203.1 tok/s` · `M4` `130.5 tok/s`, zero `sudo`)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ3_XXS \
    --language-only --max-memory 18G --host 127.0.0.1 --port 8000
  # Connect Cherry Studio / Chatbox to http://127.0.0.1:8000/v1, then verify live speed:
  m2m verify qwen3.6-35b-a3b
  ```
- **256 GB Mac Studio (`M5 Ultra` `449.7 tok/s`)**: See [`m5-ultra-256g-4bit-q4a8-dflash.yaml`](profiles/m5-ultra-256g-4bit-q4a8-dflash.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Engine**: `oMLX 0.8.6rc1` (`mlx 0.32.5`) · **Date**: `2026-12-07`

## Core Takeaway

On M5 Ultra, keep **Dual-ANE OFF** (Law 02) and **TurboQuant KV OFF** (Law 03), upgrade to **`oMLX 0.8.6rc1`** (`mlx 0.32.5` M5 NAX fused Gated DeltaNet + `#5874` GDN DFlash fix), and attach **`modal-labs/Qwen3.6-35B-A3B-DFlash`** (`0.77 GB`):

- **Recommended (`DFlash + Q4A8`)**: **`305.3 tok/s`** peak TG (`+68.6%` vs `0.8.3`, `292.6 E2E`, `267.7 sampled`), **`11,046.1 tok/s`** PP@16K, **`195.9 tok/s`** TG@64K (`+36.6%`), **`497.0 tok/s`** real-coding Batch-4 in **`32.3 GB`** Wired.
- **Drafter-Free Companion (`Q4A8` only)**: **`264.4 tok/s`** peak TG (`+46.0%` vs `0.8.3` pure engine speedup), **`410.9 tok/s`** synthetic Batch-4 in **`30.0 GB`** Wired.

## Controlled Ablation (`0.8.3` vs `0.8.6rc1` vs `0.8.6rc1 + DFlash`, M5 Ultra 256 GB)

| Profile / Variant | Engine | PP@4K | PP@16K | PP@64K | TG C=1 | TG@64K | Batch-4 | Wired | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Legacy `Q4A8(m64)` (`0.8.3`) | `oMLX 0.8.3` | 10,233.0 | 10,257.0 | 6,627.0 | 181.1 | 143.4 | 473.9 *(synth)* | 42.5 GB | 3/3 |
| Drafter-Free `Q4A8(m64)` (`M5 NAX`) | `oMLX 0.8.6rc1` | 5,037.0 | 10,614.1 | 6,801.0 | **264.4** *(+46.0%)* | 123.9 | 410.9 *(synth)* | **30.0 GB** | 3/3 |
| **`Q4A8(m64) + DFlash` (`⭐ Recommended`)** | **`oMLX 0.8.6rc1`** | **11,041.1** | **11,046.1** | **6,960.6** | **305.3** *(+68.6%)* | **195.9** *(+36.6%)* | **497.0** *(real code)* | **32.3 GB** | **3/3** |

## Roofline & Trade-off Notes

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**:
   - Drafter-free (`1.67 GB` active, `mtp_mult=1.00`): `264.4 * 1.67 = 441.5 GB/s` (`36.0%` `kernel_bottleneck`, jumped from `24.6%` on `0.8.3` thanks to `mlx 0.32.5` M5 NAX GDN fusion).
   - `DFlash` (`1.67 + 0.772 = 2.442 GB` active, `mtp_mult=1.15`): `305.3 * 2.442 / 1.15 = 648.3 GB/s` (`52.8%` `kernel_bottleneck`, `+28.2 pp` bandwidth utilization jump vs `0.8.3`).
2. **Real Coding vs High-Entropy Synthetic Batch Caveat**: On real structured prompts (coding/reasoning), DFlash accepts `2.78 tok/cycle @ 72.9%` and scales to `497.0 tok/s` at `C=4`. On high-entropy random-token synthetic batches, acceptance drops and aggregate throughput falls to `132.9 tok/s` — keep the drafter-free `m5-ultra-256g-4bit-q4a8.yaml` profile (`410.9 tok/s` synthetic Batch-4) if your workload is pure random-token batching.
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **DFlash2 + Drafter Quantization Law**: Replacing `modal-labs` DFlash v1 (`305.3 tok/s`) with `incoai/Qwen3.6-35B-A3B-DFlash2` (`block=8`) + `omlx_kv_roll_fix.py` delivers **`449.7 tok/s`** `C=1` coding (**+47.3%** vs E-001, **2.75x** vs stock `163.3`), `430.2` sampled, **`597.0 tok/s`** real coding `C=4`, and **`332.1 tok/s`** `TG@64K` (**+69.5%** vs `195.9`) in `29.0-31.5 GB` Wired (`3/3` quality passed).
- **Controlled Drafter Precision Sweep (lossless rejection-sampled)**: `BF16` drafter = `448.5 tok/s`, **`Q8 (gs=64)` = `449.7 tok/s` (optimal)**, `Q4 (gs=64)` = `425.0 tok/s`.
## E-003 Engineering Traceability & 24 GB M4 Pro Cross-Tier Unlock (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Unlock (`min_ram_gb: 24`)**: Under zero-sudo stock `17.76 GiB` Metal cap (where `oMLX` 3-bit hits 16K OOM and Ollama/llama.cpp plateau at `57–61 tok/s`), `Splash v1.7.8` Metal 4 MPP + `DFlash2` unlocks `UD-Q2_K_XL` at **`203.1 tok/s` `TG@4K`** (`160.6 C=1`, **`228.1 C=4`**, `PP@4K 922.0`, **`3.47x`** vs Ollama, `+10.8%` above Splash's official 24 GB M6 record) in just **`16.60 GB` Wired / `swapouts=0`** (`3/3` passed).
- **High-Precision 3-bit Companion (`Unsloth UD-MLX-3bit`)**: Reaches `194.5 tok/s` `TG@4K` and the fastest 16K decode (`172.5 tok/s`, `44.2%` DRAM Roofline) in `18.83 GB` Wired (`swapouts=0`, `3/3` passed).
## E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Cross-Tier `32 GB -> 24 GB` Base M4 Champion (`m4-24g-splash-ud-q2-k-xl-bf16state.yaml`)**: `Splash v1.8.0` + **`--state-format bf16`** pushes `UD-Q2_K_XL` + DFlash2 to **`130.45 tok/s` `TG@4K`** (**`3.98x`** Ollama `32.75`, **`+8.7%`** vs `Splash 1.7.8` `120.05`, **`+6.2%`** vs `fp32` state `122.88`), `TG@1K 111.41`, `TG@16K 103.94`, **`C=4 140.22`**, `PP@4K 541.3` in only **`16.36 GB` Wired / `swapouts=0`** (`66.5 GB/s`, **`55.4%` DRAM Roofline** vs `37.9%` on M4 Pro — `1.56x` ratio vs `2.275x` theoretical bandwidth).
- **3-bit Precision Companion (`m4-24g-splash-ud-iq3-xxs.yaml`)**: Beats `UD-MLX-3bit` while saving `1.32 GB` Wired (`17.52 GB`): `TG@1K 114.34`, `TG@4K 114.05`, `TG@16K 100.77`, `C=4 137.51` (`3/3` pass).
- **Negative Ablation**: Clamping `--max-context 16384` broke `16K` prompt headroom without net gain; `mlx-lm`/`vllm-mlx`/`oMLX` 3-bit stalled at 4K or OOMed at 16K (`18.8 GB`).
## E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **3-bit Precision Upgrade (`m4-pro-24g-splash-ud-iq3-xxs.yaml`, `Splash v1.8.0`)**: On M4 Pro 24 GB (`273 GB/s`, `macOS 26.3.1`), `UD-IQ3_XXS` with default `fp32` state delivers **`202.15 tok/s` `TG@4K`**, **`180.70 tok/s` `TG@16K` (`+4.8%` vs `UD-MLX-3bit` `172.5`)**, and **`219.95 tok/s` `C=4`** (`118.9 GB/s`, `43.6%` DRAM Roofline) while cutting Wired RAM by **`1.18 GB`** (`18.83 -> 17.65 GB`, `swapouts=0`, `3/3` pass).
- **Controlled State-Format Ablation**: Because `UD-IQ3_XXS` already has memory headroom on 24 GB, switching to `--state-format bf16` slightly regresses `TG@16K` (`180.70 -> 158.00`, `-12.6%`) — keep default `fp32` state here. `UD-Q2_K_XL` (`bf16` state hits `C=4 229.90`, `TG@4K 199.43` within `<5%` of `E-003` `203.1`) retains its original profile.
### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 35B MoE from `32 GB -> 16 GB` above **100+ tok/s** with **zero swap** (`3/3` pass):

| Profile / Baseline | Engine & Flags | PP@4K | TG@4K / 16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-IQ2_XXS` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails; llama.cpp `41.1`) | `388.6` *(1K)* | `41.1` *(1K)* / `—` | — | `12.22 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-bf16state.yaml) ★ | Splash 1.8.0 + `--weights auto --state-format bf16 --max-memory 11000M` | `539.4` | **`104.2`** / `92.8` | `95.2` *(ctx16K `124.4`)* | `11.92 GB` | `49.9 GB/s` (`41.6%`) |
| [`m4-16g-splash-ud-iq2-m-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-m-bf16state.yaml) | Splash 1.8.0 `UD-IQ2_M` (`2.7 bpw`) + `--state-format bf16` | `548.4` | `92.5` / **`96.3`** | `72.9` *(ctx16K `118.9`)* | `11.94 GB` | `53.3 GB/s` (`44.4%`) |
| [`m4-16g-splash-ud-iq1-m-bf16state.yaml`](profiles/m4-16g-splash-ud-iq1-m-bf16state.yaml) | Splash 1.8.0 `UD-IQ1_M` (`1.75 bpw`) + `--state-format bf16` | `536.3` | **`112.9`** / **`109.7`** | `103.7` *(ctx16K `132.5`)* | `12.04 GB` | `46.1 GB/s` (`38.4%`) |

- **Serving Tip**: Keeping default context preserves long-context headroom (`TG@16K 92.8–109.7`); for 4-stream batch serving add `--max-context 16384` to lift `C=4` to `124.4` (`UD-IQ2_XXS`, `3.01×` Ollama) or `132.5` (`UD-IQ1_M`, `3.20×`).
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 153.0 GB/s, macOS 27.2.1)`, zero-`sudo` (`11000M`).
- **Results & Multi-Quant Sweep**: All 4 Splash 1.8.0 quantizations (`UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_M`, `UD-Q2_K_XL`) pass `3/3` with zero swap in `12.1-12.4 GB` Wired:
  - Daily Champion `UD-IQ2_XXS ctx32K --disable-ane`: **`167.7 tok/s` TG@16K**, `165.9` TG@4K (`2.70x` Ollama `62.0`), `1,894.0` PP@4K; switching to `ctx16K` with ANE ON lifts `C=4` to **`253.6 tok/s`** (beating 24GB M4 Pro `228.1`!).
  - Extreme Speed `UD-IQ1_M ctx16K --disable-ane`: **`188.4 tok/s` TG@4K** (`3.04x` Ollama, `273.7 C=4` with ANE ON).
  - High-Precision `UD-Q2_K_XL ctx16K --disable-ane`: **`107.7 C=1 / 99.1 TG@4K / 183.6 C=4`** (`UD-IQ2_M` hits `133.7 TG@4K / 145.4 C=4`; `llama.cpp` `UD-IQ2_M / Q2_K_XL` swap `10.6K-26.1K` pages).

## Cross-macOS & M1/M2 Compatibility Companion Profiles (`macOS 14+` / `M1+`)

For Macs on macOS 14/15 or M1/M2 where Splash (`macOS 26.4+ · M3+`) is unavailable, four bare-metal verified zero-swap `llama.cpp` `compat` companion profiles (`min_macos: "14.0"`, `min_chip: "m1"`, `3/3` quality, all `Smooth`) are included:
- `24GB M4 Pro`: [`m4-pro-24g-llamacpp-ud-q2-k-xl.yaml`](profiles/m4-pro-24g-llamacpp-ud-q2-k-xl.yaml) — `61.0 tok/s` TG / `637.0` PP@4K (`14.3 GB` Wired)
- `24GB M4`: [`m4-24g-llamacpp-ud-q2-k-xl.yaml`](profiles/m4-24g-llamacpp-ud-q2-k-xl.yaml) — `40.1 tok/s` TG / `397.8` PP@4K (`14.2 GB` Wired)
- `16GB M4`: [`m4-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m4-16g-llamacpp-ud-iq2-xxs.yaml) — `41.1 tok/s` TG / `378.9` PP@4K (`12.36 GB` Wired)
- `16GB M6`: [`m6-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m6-16g-llamacpp-ud-iq2-xxs.yaml) — `62.3 tok/s` TG / `1,152.4` PP@4K (`13.09 GB` Wired)
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Zero-Sudo Full 4-bit & Concurrency Champions (`Splash v1.8.0 + DFlash2`)**:
  - **`UD-Q4_K_XL (64K)`**: **`226.2 TG@1K`** (`2.90x` Ollama `78.0`), **`212.4 TG@4K`** (ANE), `1,919.8 PP@4K`, `152.6 TG@32K`, **`348.2–357.1 C=4`** in `28.49 GB` Wired zero-swap.
  - **`MXFP4_MOE (ANE)`**: Batch-4 concurrency record **`367.8 tok/s`**, `213.7 C=1`, `1,919.1 PP@4K` (`27.54 GB` Wired).
  - **`UD-IQ3_XXS`**: Compact `18.84 GB` Wired multitasker hitting **`227.0 C=1 / 186.7 TG@16K / 339.8 C=4`**.
- **Optional `sudo 32 GiB` (`31800M`) Residency Cliff Unlocks**:
  - **`UD-Q6_K` (100% resident 6-bit!)**: Flips `72% -> 100%` expert residency, jumping **`TG@1K` `+52.9%` (`167.3 -> 255.8 tok/s`, `61.2%` Roofline)** and `TG@4K` `+33.1%` (`197.3`) zero-swap.
  - **`UD-Q5_K_XL` (4-lane)**: Jumps **`C=4` `+26.2%` (`273.0 -> 344.4`)** and `TG@4K` `+21.6%` (`204.5`, `TG@1K 219.6`) zero-swap.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **4-Bit FP16 Speed Champion (`m1-max-64g-4bit-fp16-dflash2.yaml`)**: Casting BF16 scales/norms to native Apple7 FP16 lifts `oMLX 0.8.6rc2 + incoai DFlash2` **`PP@4K 602.3 -> 874.0 (+45.1%)`**, **`TG@4K 76.9 -> 111.5 (+45.0%)`**, **`C1 98.6 -> 119.0 (+20.7%, 2.33x Ollama)`**, and **`TG@32K 43.4 -> 60.3 (+38.9%)`** in `29.26 GB` Wired (`sw=0`, `Q=3/3`).
- **64GB 8-Bit FP16 Beats 4-Bit on Long Context & Concurrency (`m1-max-64g-8bit-fp16-dflash2.yaml`)**: Byte-aligned `8-bit FP16 + DFlash2` reaches **`TG@16K = 89.3 (+51.9% vs BF16)`**, **`TG@32K = 73.5 (+49.7%, beating 4-bit 60.3!)`**, and **`C4 = 104.9 (+22.3%, beating 4-bit 94.8!)`** in `46.62 GB` Wired (`sw=0`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **Zero-Copy FP16 + DFlash2 Q8 Champion (`m2-max-32g-4bit-fp16-dflash2-q8.yaml`)**: `activation_fp16_enabled` boosts `PP@4K +44.7%` (`749.8 -> 1,084.2`) while Q8 DFlash2 hits **`147.9` peak / `160.5 TG@1K` / `111.9 TG@32K` / `77.1 TG@64K`** (`2.52x` Ollama `58.6`, `64.2%` Near-Roofline, `27.74 GB` zero-swap; non-thinking `Q=3/3` at `118.1 C1` cleanly avoids temp=0 greedy thinking loop on `python_fib`).
- **Concurrency King & Sudo 28G 5-Bit**: Drafter-free 4-bit FP16 hits **`C4=168.0 tok/s`** (`2.86x` Ollama C1, `+45.4%` vs `llama.cpp C4=115.6`, `27.00 GB`). Under `sudo 28G`, `llama.cpp UD-Q5_K_XL` unlocks strictly zero-swap 5-bit (`65.5 C1 / 923.6 PP@4K / 49.0 TG@32K`, `29.87 GB`, `Q=3/3`), whereas MLX 5-bit swaps `118K–195K`.
