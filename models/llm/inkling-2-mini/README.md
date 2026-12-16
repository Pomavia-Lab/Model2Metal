# Inkling-2-Mini — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(auto-matches your Mac chip & RAM, zero-swap)*:
  ```bash
  m2m deploy inkling-2-mini --cn && m2m run inkling-2-mini
  ```
- **24 GB Mac mini (`M4 Pro` `92.3 tok/s` · `M4` `56.1 tok/s`, zero `sudo`, `4.71×` vs Ollama)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Inkling-2-Mini-GGUF:UD-Q3_K_XL \
    --disable-ane --max-memory 18G --host 127.0.0.1 --port 8000
  m2m verify inkling-2-mini
  ```
- **256 GB Mac Studio (`M5 Ultra` `171.8 tok/s`)**: See [`m5-ultra-256g-oq4e-mtp.yaml`](profiles/m5-ultra-256g-oq4e-mtp.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

`MTP5` + lossless BF16 KV pushes PP@4K to **`3,714 tok/s`** (+121%) and decode to **`102.8 tok/s`** (+85%).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **MTP7 + `0.8.6rc1` + `kv_roll` Fix**: Expanding built-in DSpark speculative depth from `MTP5` (`158.4 tok/s`, `MTP_fixed5 160.9`) to **`MTP7`** with lossless `BF16 KV` lifts `C=1` coding to **`171.8 tok/s`** (**+67.1%** vs `0.8.3` `102.8`, **3.69x** vs stock `46.5`), `PP@64K` to **`5,370.3`** (+92.6%), `C=4` real coding to `216.8` (synth `168.8`), and cuts Wired RAM `46.5 -> 30.8 GB` (`3/3` quality passed).
- **Negative Ablation**: Forcing `dflash_enabled=true, mtp_enabled=false` regressed to `105.6 tok/s`—keep `mtp_enabled=true`.
## E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **Multi-Engine Race Winner (`Splash v1.7.8` + `splash_macos26_3_build.patch`)**: Under zero-sudo `17.76 GiB` Metal cap (`oMLX` / `mlx-lm` `oQ4e-mtp` rejected by stock working-set guard; `Ollama` `19.6 tok/s`, `llama.cpp` `13.4–16.5 tok/s`), `Splash v1.7.8` Metal 4 MPP + `DFlash2` + `INT8 KV` + `ANE On` hits **`91.9 tok/s` `TG@1K`** (`75.2 C=1`, `80.0 TG@16K`, **`114.6 C=4`**, `PP@16K 472.4`, **`4.70x`** vs Ollama, `49.3%` DRAM Roofline) in **`18.98 GB` Wired / `swapouts=0`** (`UD-Q3_K_XL`), with compact companion `UD-IQ3_XXS` reaching **`119.1 tok/s` `C=4`** in **`16.78 GB` Wired** (`3/3` passed).
- **Controlled Negative Ablation (`--kv-format bf16`)**: Switching KV from default `INT8` to `BF16` evicted resident Loop-MoE weights on 24 GB and regressed `C=1` `-21.2%` (`75.2 -> 59.3`), `TG@16K` `-27.9%` (`80.0 -> 57.7`), and `C=4` `-23.4%` (`114.6 -> 87.7`). Keep `INT8 KV` on 24 GB Macs.
## E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Splash v1.8.0 Upgrade (`+12.8%` vs `1.7.8`, `m4-24g-splash-ud-q3-k-xl.yaml`)**: On 10-core base M4 (`120 GB/s`, macOS 27.2.1 zero-sudo), native `Splash v1.8.0` (`UD-Q3_K_XL` + DFlash2 + INT8 KV) reaches **`56.07 tok/s` `TG@4K`** (**`3.63x`** vs Ollama `15.46`, **`+12.8%`** vs same-machine `Splash v1.7.8` `49.70`, `82.1 GB/s` = **`68.4%` DRAM Roofline**), `C=1 43.76`, `TG@16K 47.20`, `C=4 71.90`, `PP@4K 292.5` (`18.81 GB` Wired / `swapouts=0`, `3/3` pass). Adding `--disable-ane` lifts `C=1` to `48.59` and `C=4` to `74.23`.
- **Compact Companion (`m4-24g-splash-ud-iq3-xxs.yaml`)**: Saves `2.21 GB` Wired (`16.60 GB`) while sustaining `TG@16K 49.65` and `C=4 73.30` (`swapouts=0`).
- **Negative Ablations**: `--kv-format bf16` evicts active Loop weights (`TG@4K -38%` to `34.85`, `C=4 -23%` to `55.33`); `oMLX`/`mlx-lm`/`vllm-mlx` `oQ4e-mtp` hit the `18.3 GB` zero-sudo Metal cap (HTTP 507).
## E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **Splash v1.8.0 Upgrade on M4 Pro 24 GB (`273 GB/s`, `macOS 26.3.1` via 2-line build patch)**:
  - **`UD-Q3_K_XL` (`m4-pro-24g-splash-ud-q3-k-xl.yaml`, `--disable-ane`)**: Surpasses `1.7.8` across every headline metric with zero regression — **`TG@4K 92.34`**, `C=1 76.00`, **`C=4 118.26` (`+3.2%`)**, `PP@4K 498.27`, `PP@16K 475.29`, `TG@16K 80.70` (`135.2 GB/s`, `49.5%` DRAM Roofline, `18.86 GB` Wired / `swapouts=0`, `3/3` pass). Enabling ANE raises `PP@4K` to **`512.66` (`+7.3%`)** and `TG@16K` to **`85.94` (`+7.4%`)** at `18.74 GB` Wired.
  - **`UD-IQ3_XXS` (`m4-pro-24g-splash-ud-iq3-xxs.yaml`)**: Jumps `TG@1K` **`+12.5%`** (`79.3 -> 89.24 tok/s`) and sets a new 24 GB concurrency peak of **`124.20 tok/s` `C=4` (`+4.3%`)** (`123.5 GB/s`, `45.2%` Roofline) in only **`16.53 GB` Wired** (`swapouts=0`, `3/3` pass).
### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked from `24 GB -> 16 GB` with **zero swap** (`swapouts_delta = 0`, `3/3` quality pass) under `macOS 27.2.1` default zero-sudo limits (`Splash v1.8.0` max `--max-memory 11000M`):

| Profile / Baseline | Engine & Flags | TG@4K | TG@16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-Q2_K_XL` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails) | `16.9` *(C=1)* | — | — | `11.76 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-ctx32k.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ctx32k.yaml) ★ | Splash 1.8.0 + `--weights auto --max-context 32768 --max-memory 11000M` | **`62.1`** (`3.67×`) | `52.7` | `59.6` *(ctx16K `74.4`)* | `12.18 GB` | `67.4 GB/s` (`56.2%`) |
| [`m4-16g-splash-ud-q2-k-xl-ctx16k.yaml`](profiles/m4-16g-splash-ud-q2-k-xl-ctx16k.yaml) | Splash 1.8.0 + `--weights auto --max-context 16384 --disable-ane` | `50.5` (`2.99×`) | — | `64.9` (`+46.5%`) | `12.05 GB` | `62.1 GB/s` (`51.7%`) |
| [`m4-16g-splash-ud-iq1-m.yaml`](profiles/m4-16g-splash-ud-iq1-m.yaml) | Splash 1.8.0 `UD-IQ1_M` extreme speed | **`63.0`** (`3.77×`) | **`63.7`** | `70.9` | `11.90 GB` | `60.3 GB/s` (`50.2%`) |

- **Key Mechanism & Negative Ablation**: Combining `--weights auto` (Q8_0 non-expert projections) with `--max-memory 11000M` flips Splash out of partial SSD streaming into resident Metal execution (`+29.0%` TG@4K / `+46.5%` C=4 on `UD-Q2_K_XL`), letting 16GB M4 `UD-IQ2_XXS` (`62.1`) even outrun 24GB M4 `UD-Q3_K_XL` (`56.1`). Never set `--kv-format bf16` on 16GB: it crashes `C=4` by `-65.2%` (`53.99 -> 18.81 tok/s`).
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 18.85 TFLOPS BF16, 153.0 GB/s LPDDR5X-9600, macOS 27.2.1)` — dual-mode tested under stock zero-`sudo` (`11.84 GiB` / `11000M`) and optional elevated wired limit (`13.50 GiB` / `12800M`).
- **M6 NAX GPU vs ANE Law**: Unlike M4, M6's 12-core NAX GPU outpaces ANE on Inkling MoE — disabling ANE on `UD-IQ2_XXS ctx32K` lifts `PP@4K` `+5.0%` (`1,102.6 -> 1,157.6`) and `TG@16K` `+5.6%` (`98.8 -> 104.3`), reaching **`115.2 tok/s` TG@4K** (`4.09x` Ollama `28.1`, `1.85x` M4 16GB, beating 24GB M4 Pro `92.3`!; `UD-IQ1_M` hits **`123.8 tok/s`**) with `3/3` quality and zero swap.
- **Residency Cliff Flip (`sudo` Contrast)**: Under zero-`sudo` `11000M`, `UD-Q2_K_XL`'s `7,746 MiB` routed experts stream in `12/13` chunks (`61.8 tok/s` TG@4K, TTFT `1.0s`). Raising `iogpu.wired_limit_mb=13824` (`12800M`) crosses the **100% resident cliff** (`Routed experts load with their layers`), rocketing `TG@4K` **`+74.8%` (`61.8 -> 108.0 tok/s`)**, `TG@1K` **`+94.8%` (`110.7 tok/s`)**, and cutting TTFT `5x` (`0.2s`) at zero swap. `--kv-format nvfp4` is rejected by Inkling (`takes int8 or bf16`).

## Cross-macOS & M1/M2 Compatibility Companion Profile (`macOS 14+` / `M1+`)

- `24GB M4 Pro`: [`m4-pro-24g-llamacpp-ud-iq3-xxs.yaml`](profiles/m4-pro-24g-llamacpp-ud-iq3-xxs.yaml) (`min_macos: "14.0"`, `min_chip: "m1"`, `role_tag: compat`) — bare-metal verified zero-swap `llama.cpp` companion at `16.5 tok/s` TG / `91.6` PP@4K (`14.2 GB` Wired, `Usable`, `3/3` quality) for Macs that cannot run Splash (`macOS 26.4+ · M3+`).
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Full 4-bit & Near-Lossless 8-bit 100% Residency Zero-Sudo**: `Splash v1.8.0 + DFlash2` keeps 100% of routed experts resident even at 8-bit (`15,553 MiB`) inside the stock `28.08 GiB` Metal cap:
  - **4-bit 64K Daily (`m4-max-36g-splash-ud-q4-k-xl-ctx64k.yaml`)**: **`91.0 C=1`** (`32K` hits **`98.4 TG@1K`**, `2.66x` Ollama `34.2`), **`84.4 TG@32K`**, **`166.1–169.0 C=4`**, `PP@4K 995.4–1,001.2` in `25.23 GB` Wired zero-swap.
  - **3-bit Speed (`m4-max-36g-splash-ud-q3-k-xl.yaml`)**: **`108.8 C=1`** (`3.18x` Ollama), `88.6 TG@16K`, `161.2–168.1 C=4` in `20.64 GB` Wired.
  - **8-bit Near-Lossless (`m4-max-36g-splash-ud-q8-k-xl.yaml`)**: **`84.7 TG@1K / 80.7 C=1`** (`3.14x` llama.cpp Q8 `27.0`; `307.5 GB/s = 75.0%` Roofline) and **`159.1 C=4`** in `25.99 GB` Wired zero-swap.
- **Negative Ablations**: `oMLX` `oQ4e-mtp` peaks at `81.2 C=1 / 97.1 C=4` (`mtp_fixed_depth=7` regresses to `53.3`; `loopcd_enabled=True` drops to `68.8`); `llama.cpp + DSpark` caps at `24.5–27.0`.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Daily Best (`m1-max-64g-oq4e-fp16-dflash2.yaml`)**: `Splash v1.8.1` refuses Apple7 (`EXIT_CODE=70`). On `oMLX 0.8.6rc2`, casting `oQ4e-mtp` scales/norms to native Apple7 FP16 (`scripts/convert_mlx_bf16_to_fp16.py`) + `incoai/Inkling-2-Mini-DFlash2` hits **`51.6 tok/s` C=1 (`4.82x` Ollama `10.7`)**, **`44.4 tok/s` TG@4K (`5.29x` Ollama `8.4`)**, and **`447.9 tok/s` PP@4K (`+11.0%` vs BF16)** in `26.90 GB` Wired (`sw=0`, `Q=3/3`).
- **64GB 8-Bit & Concurrency Companions**: Byte-aligned `MLX 8-bit + incoai DFlash2` peaks at **`53.3 tok/s` (`4.98x` Ollama)** and holds `29.5 tok/s` at 64K (`30.00 GB`), beating 6-bit (`43.3`). Single-step `oQ4e-FP16` maximizes multi-user throughput at **`C4 = 59.1 tok/s`** (`25.95 GB`, `sw=0`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo)

- **Roofline Optimal M2 Max Champion (`m2-max-32g-oq4e-fp16-dflash2-q8.yaml`)**: Zero-disk-copy `activation_fp16_enabled` + `incoai` DFlash2 **Q8 (`b=8`)** reaches **`77.3 tok/s` peak (`5.90x` `llama.cpp` `13.1`; `345.9 GB/s = 86.5%` DRAM Roofline!)**, `PP@4K=562.5`, `TG@4K=58.5`, `TG@32K=48.6`, `C4=72.6` in `26.83 GB` Wired zero-swap (`Ollama 0.40.10` unsupported `Q=0/3`; DFlash2 Q4 also verified to 64K at `43.4 tok/s`).
- **Concurrency & Low-RAM Companions**: Drafter-free `oQ4e` FP16 single-step hits **`C4=81.5 tok/s` (`86.3%` DRAM Roofline)** in `26.51 GB`; `oQ3e` FP16 + DFlash2 saves `2.5 GB` (`24.30 GB`) with fastest prefill (`598.8 PP@4K`). Negative ablation: `MLX-Affine ~8-bit` swapped `100K–159K` even under `sudo 28G`.
