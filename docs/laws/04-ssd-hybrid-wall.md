# Law 04 — The SSD + Unified Memory Hybrid Inference Physics Wall

Can a 256 GB Mac Studio run 400 GB–510 GB frontier models via SSD offloading? **Yes — but performance splits sharply into two completely different physics regimes.**

| Hybrid Offload Regime | Example Models | What Lives on SSD | SSD Read / Token | Measured M5 Ultra Speed | Production Verdict |
|---|---|---|---:|---|---|
| **Regime 1: Lookup-Table Offload** (`Engram` / `PLE`) | `DeepSeek-V4.1-Flash oQ2.5e` (319 GB), `Qwen3.8-Flash-Next` (`PLE-SSD`) | Sparse N-gram embedding tables | KB–MB random reads | **PP `3,252–5,410` / TG `108–120 tok/s`** | **Production-ready** (near-zero penalty) |
| **Regime 2: Active MoE Expert Streaming** | `GLM-5.3-4bit` (753B, 418 GB) | Cold active expert weight matrices | ~4–5 GB / token | **PP `89` / TG `2.2–2.3 tok/s`** | Offline / research only |
| **Regime 2B: Double-Hybrid (Engram + High-Residency MoE)** | `DeepSeek-V4.1-Flash-1017` (510 GB unquantized FP8) | 213 GB Engram + 30% cold FP8 experts (`70%` resident!) | ~0.25–0.35 GB / token | **PP `1,024–1,031` / TG `26.6–31.2 tok/s`** | **Usable interactive speed!** |

## The Bandwidth Equation
- M5 Ultra Unified Memory bandwidth: **`~1,200 GB/s`**
- Internal 2 TB Apple NVMe SSD (`F_NOCACHE` sequential read): **`11.18 GB/s`** (sustained during multi-threaded `os.pread` expert offload: **`8.5–8.7 GB/s`**)
- **Physical decode ceiling**:
  $$\text{TG}_{\max} \approx \frac{\text{Effective NVMe Bandwidth (GB/s)}}{\text{Cold Weight Read per Token (GB/token)}}$$

For `GLM-5.3-4bit` (40B active ≈ 20 GB/token; even at `47%` residency, ~4 GB/token must stream from SSD):
`8.68 GB/s ÷ 4 GB/token ≈ 2.17 tok/s` — our tuned recipe (`0.47 + TQ4`) hits **`2.2–2.3 tok/s` (>95% of physical hardware limit)**.

By contrast, on `DeepSeek-V4.1-Flash-1017` (510 GB FP8), offloading the **212.86 GB Engram table** first raises MoE expert residency from **`5% → 70%–75%`**, letting M5 Ultra run the **official unquantized 510 GB FP8 checkpoint at `1,024 tok/s` prefill and `26.6–31.2 tok/s` decode** (+395% vs default)!

## Golden Rule: Pure-RAM Always Wins When It Fits
Never offload a model that fits in unified memory. Forcing `PLE-SSD` on 195 GB `Qwen3.8-Flash-Next-oQ8e` saves 53.6 GB RAM but cuts 1K–4K prefill speed by **2.2×**. And for 820B `Muse-Spark-Open-816B`, fitting `UD-IQ2_XXS` (`210 GiB`) 100% in RAM delivers **`711.9 PP / 30.5 TG` (`0.4 MB/s` SSD)** — **13× faster** than streaming a 470 GB `Q4_K` off SSD!
