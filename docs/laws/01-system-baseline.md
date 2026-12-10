# Law 01 — macOS System Baseline, Zero-`sudo` Entry Macs & Unified Memory Limits

Apple Silicon unified-memory tuning splits cleanly into **two regimes** depending on RAM capacity:

1. **16–24 GB Mainstream Base Macs (Zero-`sudo` Default Ceiling)**:
   - On `24 GB` Macs (`Mac mini M4` & `M4 Pro`, default macOS Metal cap `~17.76 GiB`), **all 10 verified Model2Metal 24 GB recipes run at full speed with `0 MB/s` NVMe swap and zero `sudo` kernel changes**.
   - Instead of raising wired limits aggressively on low-RAM laptops/minis (which can starve macOS WindowServer), pair compact quantizations with engine-level memory reclamation:
     - **`Splash v1.8.0`**: `--max-context 16384` (or `32768` + `--kv-format nvfp4`) reclaims gigabytes of over-reserved KV cache back to MoE experts; `--state-format bf16` halves hybrid GDN recurrent state (`339 → 195 MiB/stream`).
     - **`oMLX 0.8.6rc1`**: quantize external drafters to lossless Q4/Q8 (`gs=64`), enable `turboquant_kv=tq4` on GQA models (e.g. `Gemma-4-26B`), and apply `model2metal.patches.omlx_kv_roll_fix` to eliminate 64K degradation.
     - **`mflux` / `mlx-video`**: use 2-stage / 3-stage component eviction (`model2metal.runners.dit_2stage`) so Text Encoders are completely evicted before DiT denoising.
2. **≥64–512 GB Workstations (`iogpu.wired_limit_mb` Unlock)**:
   - Before running `>64 GB` frontier LLMs or 34B–816B diffusion/MoE models, macOS's stock Metal cap (`~66%–75%` of physical RAM) prematurely triggers OOM or hidden swap thrashing while tens of gigabytes sit idle. Raising `iogpu.wired_limit_mb` safely unlocks up to `94%–97%` of physical RAM.

## Recommended `iogpu.wired_limit_mb` & `wired_lwm_mb` Table

| Physical RAM | Zero-`sudo` Default Policy | Optional / Workstation `wired_limit_mb` | `wired_lwm_mb` | OS Headroom |
|---:|---|---:|---:|---:|
| **16 GB** | Zero-`sudo` default (`~11.5–12 GiB`) | `12288` (12.0 GiB) | `10240` (10.0 GiB) | 4.0 GiB |
| **24 GB** *(verified)* | **Zero-`sudo` recommended (`~17.76 GiB`, 10/10 zero-swap)** | `20480` (20.0 GiB, optional) | `18432` (18.0 GiB) | 4.0 GiB |
| 32 GB | Zero-`sudo` for ≤24 GB workloads | `27648` (27.0 GiB) | `25600` (25.0 GiB) | 5.0 GiB |
| 36 GB | Zero-`sudo` for ≤26 GB workloads | `30720` (30.0 GiB) | `28672` (28.0 GiB) | 6.0 GiB |
| 48 GB | Optional for 35B 4-bit + 128K ctx | `41984` (41.0 GiB) | `38912` (38.0 GiB) | 7.0 GiB |
| 64 GB | Recommended for >45 GB models | `57344` (56.0 GiB) | `53248` (52.0 GiB) | 8.0 GiB |
| 128 GB | **Required** for `MiniMax-H3` (`82.9–88.4 GB`) & 100B+ | `118784` (116.0 GiB) | `114688` (112.0 GiB) | 12.0 GiB |
| 192 GB | **Required** for `Hy4-Flash 224B` | `182272` (178.0 GiB) | `176128` (172.0 GiB) | 14.0 GiB |
| **256 GB** *(verified)* | **Required** for 552B–816B & 2K/Video | **`249036` (243.2 GiB)** | **`240844` (235.2 GiB)** | **12.8 GiB** |
| 512 GB | **Required** for pure-RAM FP8 / 4-bit 753B | `501760` (490.0 GiB) | `491520` (480.0 GiB) | 22.0 GiB |

Apply via our helper (`m2m sys-tune` / `scripts/sys_tune.sh`) when needed on workstation tiers:
```bash
sudo sysctl iogpu.wired_limit_mb=249036
sudo sysctl iogpu.wired_lwm_mb=240844
```
*(Settings reset on reboot unless persisted via a LaunchDaemon; always leave at least 4–13 GiB for the macOS kernel and buffer cache.)*

## Eliminate Background Interference & Baseline Engine Flags
1. **Disable sleep & low-power throttling** (for unattended servers / benchmarks):
   ```bash
   sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0
   ```
2. **Prevent Spotlight (`mds_stores`) from indexing large weight folders**:
   ```bash
   touch ~/Models/.metadata_never_index
   ```
3. **Engine Baseline Switches**:
   - **`Splash v1.8.0` (24 GB LLM Champion)**: `--language-only` (saves ~1 GB ViT on text-only tasks), `--max-context 16384|32768`, `--kv-format nvfp4` (doubles context & boosts C=4 on 24 GB), `--state-format bf16` (for GDN models).
   - **`oMLX 0.8.6rc1` (256 GB Workstation & `Gemma-4` 24 GB)**: `chunked_prefill = false`, `prefill_priority = "speed"`, `burst_decode_mode = "aggressive"`, `gpu_keep_warm_interval = 0.5`, plus `model2metal.patches.omlx_kv_roll_fix` for 64K contexts. *(Pin `oMLX 0.8.3` for `DeepSeek-V4.1-Flash` & `GLM-5.3-Flash`.)*
