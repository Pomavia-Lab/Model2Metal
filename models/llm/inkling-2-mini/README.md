# Inkling-2-Mini — Apple Silicon Optimization Guide

`MTP5` + lossless BF16 KV pushes PP@4K to **`3,714 tok/s`** (+121%) and decode to **`102.8 tok/s`** (+85%).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **MTP7 + `0.8.6rc1` + `kv_roll` Fix**: Expanding built-in DSpark speculative depth from `MTP5` (`158.4 tok/s`, `MTP_fixed5 160.9`) to **`MTP7`** with lossless `BF16 KV` lifts `C=1` coding to **`171.8 tok/s`** (**+67.1%** vs `0.8.3` `102.8`, **3.69x** vs stock `46.5`), `PP@64K` to **`5,370.3`** (+92.6%), `C=4` real coding to `216.8` (synth `168.8`), and cuts Wired RAM `46.5 -> 30.8 GB` (`3/3` quality passed).
- **Negative Ablation**: Forcing `dflash_enabled=true, mtp_enabled=false` regressed to `105.6 tok/s`—keep `mtp_enabled=true`.
