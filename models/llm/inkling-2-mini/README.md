# Inkling-2-Mini — Apple Silicon Optimization Guide

`MTP5` + lossless BF16 KV pushes PP@4K to **`3,714 tok/s`** (+121%) and decode to **`102.8 tok/s`** (+85%).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **MTP7 + `0.8.6rc1` + `kv_roll` Fix**: Expanding built-in DSpark speculative depth from `MTP5` (`158.4 tok/s`, `MTP_fixed5 160.9`) to **`MTP7`** with lossless `BF16 KV` lifts `C=1` coding to **`171.8 tok/s`** (**+67.1%** vs `0.8.3` `102.8`, **3.69x** vs stock `46.5`), `PP@64K` to **`5,370.3`** (+92.6%), `C=4` real coding to `216.8` (synth `168.8`), and cuts Wired RAM `46.5 -> 30.8 GB` (`3/3` quality passed).
- **Negative Ablation**: Forcing `dflash_enabled=true, mtp_enabled=false` regressed to `105.6 tok/s`—keep `mtp_enabled=true`.
## E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **Multi-Engine Race Winner (`Splash v1.7.8` + `splash_macos26_3_build.patch`)**: Under zero-sudo `17.76 GiB` Metal cap (`oMLX` / `mlx-lm` `oQ4e-mtp` rejected by stock working-set guard; `Ollama` `19.6 tok/s`, `llama.cpp` `13.4–16.5 tok/s`), `Splash v1.7.8` Metal 4 MPP + `DFlash2` + `INT8 KV` + `ANE On` hits **`91.9 tok/s` `TG@1K`** (`75.2 C=1`, `80.0 TG@16K`, **`114.6 C=4`**, `PP@16K 472.4`, **`4.70x`** vs Ollama, `49.3%` DRAM Roofline) in **`18.98 GB` Wired / `swapouts=0`** (`UD-Q3_K_XL`), with compact companion `UD-IQ3_XXS` reaching **`119.1 tok/s` `C=4`** in **`16.78 GB` Wired** (`3/3` passed).
- **Controlled Negative Ablation (`--kv-format bf16`)**: Switching KV from default `INT8` to `BF16` evicted resident Loop-MoE weights on 24 GB and regressed `C=1` `-21.2%` (`75.2 -> 59.3`), `TG@16K` `-27.9%` (`80.0 -> 57.7`), and `C=4` `-23.4%` (`114.6 -> 87.7`). Keep `INT8 KV` on 24 GB Macs.
