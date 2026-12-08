# GLM-5.3 (753B MoE) — Pure-RAM `UD-IQ2_M + NextN MTP` vs 4-bit SSD Offload Guide

## Recommended on 256 GB M5 Ultra: Pure-RAM `UD-IQ2_M` + Built-in NextN MTP (`43.2 tok/s`)

Fitting `unsloth/GLM-5.3-GGUF` (`UD-IQ2_M`, 6 shards = `222.19 GiB` / `238.58 GB`, including built-in `blk.78.nextn.*` MTP weights) entirely in 256 GB Unified Memory eliminates the `8.68 GB/s` NVMe SSD bottleneck (`2.3 tok/s` -> **`43.2 tok/s`**, **`18.8×` faster** than 4-bit MoE offload and **`28.8×` faster** than unpinned baseline):

- **Metal 4 Micro-Batch & Lossless MLA `f16` KV (`-b 8192 -ub 8192 -ctk f16 -ctv f16`)**: Boosts 1K prefill to **`387.2 tok/s`** (`226.0 tok/s` @ 4K, `189.9 tok/s` @ 16K). Because `glm-dsa` already compresses KV via MLA (`kv_lora_rank=512`), `f16` KV hits Metal 4 `fa_tensor` hardware cores directly and beats `q8_0` KV by **+19.6% PP / +10.5% TG** and `q4_0` KV by **+15.0% TG @ 32K** (`22.91` vs `19.93 tok/s`) with **`0.13–0.15 MB/s`** steady NVMe I/O (zero swap).
- **Built-in NextN MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 4`)**: Accelerates pure single-step decode (`27.74 tok/s`) to **`43.21 tok/s`** (`80–83%` draft acceptance on math/code; **`33.69 tok/s`** sustained across 1,536-token long reasoning + Red-Black Tree synthesis) within `235.4 GiB` (`252.8 GB`) wired memory.

```bash
./models/llm/glm-5.3/run_pure_ram.sh /path/to/GLM-5.3-UD-IQ2_M-00001-of-00006.gguf mtp
```

## Alternative Reference: 4-bit MLX MoE SSD Offload (`2.3 tok/s`)

If running the `418.3 GB` 4-bit MLX checkpoint (`mlx-community/GLM-5.3-4bit`) on 256 GB RAM via `oMLX`, pin `moe_resident_fraction=0.47` + `TQ4` KV (`0.48` hits HTTP 507 guard; `0.51` aborts at 16K) to sustain `8.68 GB/s` NVMe (`2.3 tok/s`).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **`llama.cpp b13056` (`commit d7e1e799b`)**: Lifts NextN MTP (`n_max=4`) peak decode `+8.2%` (`43.2 -> 46.8 tok/s`), `PP@1.65K` `+5.0%` (`318.9`), `PP@7.25K` `+3.1%` (`206.2`, with `16K` chunk throughput reaching `393.4 tok/s`), and `TG@7.25K` `+7.0%` (`24.9`).
- **256 GB Memory Boundary**: `f16` KV stays zero-swap up to `~16K`; at `30K` (`pt=30439`) Wired hits `259.3 GB` (> `249 GB` ceiling) and swaps. Switch to `-ctk q8_0 -ctv q8_0` above `20K`.
