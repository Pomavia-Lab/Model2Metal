# Law 04 — Sequential Component Offload vs. The SSD Hybrid Inference Physics Wall

Can a Mac run models larger than its unified memory? **Yes — and performance splits into four distinct physics regimes, from zero-overhead sequential stage eviction on 16–24 GB base Macs to NVMe bandwidth-bound MoE streaming on 256 GB workstations.**

| Offload Regime | Target RAM Tier & Models | What Gets Evicted / Offloaded | Disk Read / Step | Measured Bare-Metal Speed | Verdict |
|---|---|---|---:|---|---|
| **Regime 0: Sequential Stage Eviction** (`TE ↔ DiT ↔ VAE`) | **16–24 GB & 128 GB** (`FLUX.2-klein-9B`, `Qwen-Image-2.1`, `Wan2.2`, `MiniMax-H3`) | Text Encoders (`6–62 GB`) evicted completely before DiT denoising (`model2metal.runners.dit_2stage`) | **0 MB/step** during denoising | `FLUX.2-9B` **`59.1s` in `6.8 GB`**; `MiniMax-H3` **`91.9s` in `88.4 GB`** | **Production-ready** (unlocks 32–256 GB models on 16–128 GB Macs!) |
| **Regime 1: Lookup-Table Offload** (`Engram` / `PLE`) | **256 GB** (`DeepSeek-V4.1-Flash oQ2.5e` 319 GB, `Qwen3.8-Flash-Next`) | Sparse N-gram embedding tables | KB–MB random reads | **PP `3,252–5,410` / TG `108–120 tok/s`** | **Production-ready** (near-zero penalty) |
| **Regime 2: Active MoE Expert Streaming** | **256 GB** (`GLM-5.3-4bit` 753B, 418 GB) | Cold active expert weight matrices | ~4–5 GB / token | **PP `89` / TG `2.2–2.3 tok/s`** | Offline / research only |
| **Regime 2B: Double-Hybrid (Engram + High-Residency MoE)** | **256 GB** (`DeepSeek-V4.1-Flash` 510 GB unquantized FP8) | 213 GB Engram + 30% cold FP8 experts (`70%` resident!) | ~0.25–0.35 GB / token | **PP `1,024–1,031` / TG `26.6–31.2 tok/s`** | **Usable interactive speed!** |

## Regime 0: Why Sequential Component Eviction Unlocks 16–24 GB & 128 GB Macs
Modern diffusion & video pipelines stack three mutually exclusive weight blocks that never execute at the same instant: **Text Encoder (LLM/T5/Qwen) → DiT Transformer → VAE Decoder**.
- Stock `mflux` and `diffusers` keep all three resident at once, forcing a 24 GB Mac into catastrophic `20+ GB` NVMe swap thrashing (`240s+` or OOM) on `FLUX.2-klein-9B` and `Qwen-Image-2.1`.
- Our package-native **`model2metal.runners.dit_2stage`** (and `Wan2.2` 3-stage sequential MLX) runs Stage 1 Text Encoding, calls `mx.clear_cache()` / `del text_encoder`, and only then loads the DiT — cutting peak wired RAM on `FLUX.2-klein-9B` down to **`6.8 GB`** (`4.06×` faster on 24 GB M4 Pro, and 16 GB-ready!) and cutting `MiniMax-H3` from `147.3 GB → 88.4 GB` (`-40%`, unlocking 128 GB M4/M5 Max!).

## The NVMe Streaming Bandwidth Equation (Regimes 1–2B)
- M5 Ultra Unified Memory bandwidth: **`~1,228 GB/s`**
- Internal 2 TB Apple NVMe SSD (`F_NOCACHE` sequential read): **`11.18 GB/s`** (sustained multi-threaded `os.pread`: **`8.5–8.9 GB/s`**)
- **Physical decode ceiling**:
  $$\text{TG}_{\max} \approx \frac{\text{Effective NVMe Bandwidth (GB/s)}}{\text{Cold Weight Read per Token (GB/token)}}$$

For `GLM-5.3-4bit` (~4 GB/token streamed from SSD), `8.68 ÷ 4 ≈ 2.17 tok/s` — hitting **`2.2–2.3 tok/s` (>95% of physical SSD limit)**. By contrast, offloading the **212.86 GB Engram table** first on `DeepSeek-V4.1-Flash` (510 GB FP8) raises MoE expert residency from `5% → 70%–75%`, achieving **`1,024 PP / 26.6–31.2 TG tok/s`** (`+395%`).

## Golden Rule: Pure-RAM Always Wins When It Fits
Never stream weights off SSD when a tighter quantization fits 100% in unified memory. On 256 GB M5 Ultra, pure-RAM `UD-IQ2_M` (`222 GiB`) hits **`46.8 tok/s`** on `GLM-5.3` (`20×` faster than 4-bit SSD streaming), and `Muse-Spark-Open-816B` pure-RAM `UD-IQ2_XXS` (`210 GiB`) hits **`30.5 tok/s` (`13×` faster)** with `0.4 MB/s` SSD I/O.
