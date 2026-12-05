# Law 01 — macOS System Baseline & Unified Memory Limits

Before running any >64 GB LLM or diffusion model on Apple Silicon, macOS's default GPU wired-memory cap (`~66%–75%` of physical RAM) will prematurely OOM or trigger heavy swap thrashing even when tens of gigabytes of RAM remain idle.

## Recommended `iogpu.wired_limit_mb` & `wired_lwm_mb` Table

| Physical RAM | Recommended `wired_limit_mb` | Recommended `wired_lwm_mb` | OS Headroom |
|---:|---:|---:|---:|
| 24 GB | `20480` (20.0 GiB) | `18432` (18.0 GiB) | 4.0 GiB |
| 32 GB | `27648` (27.0 GiB) | `25600` (25.0 GiB) | 5.0 GiB |
| 64 GB | `57344` (56.0 GiB) | `53248` (52.0 GiB) | 8.0 GiB |
| 128 GB | `118784` (116.0 GiB) | `114688` (112.0 GiB) | 12.0 GiB |
| 192 GB | `182272` (178.0 GiB) | `176128` (172.0 GiB) | 14.0 GiB |
| **256 GB** *(verified)* | **`249036` (243.2 GiB)** | **`240844` (235.2 GiB)** | **12.8 GiB** |
| 512 GB | `501760` (490.0 GiB) | `491520` (480.0 GiB) | 22.0 GiB |

Apply via our helper script (`scripts/sys_tune.sh`) or manually:
```bash
sudo sysctl iogpu.wired_limit_mb=249036
sudo sysctl iogpu.wired_lwm_mb=240844
```
*(Settings reset on reboot unless persisted via a LaunchDaemon; always leave at least 4–13 GiB for the macOS kernel and buffer cache.)*

## Eliminate Background Interference
1. **Disable sleep & low-power throttling**:
   ```bash
   sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0
   ```
2. **Prevent Spotlight (`mds_stores`) from indexing 400 GB+ weight folders**:
   ```bash
   touch ~/Models/.metadata_never_index
   ```
3. **oMLX Server Baseline Flags** (maximum single-request prefill & warm GPU):
   - `chunked_prefill = false`
   - `prefill_priority = "speed"`
   - `burst_decode_mode = "aggressive"`
   - `gpu_keep_warm_interval = 0.5`
