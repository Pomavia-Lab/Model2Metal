# ⚡ Model2Metal 3-Minute Quickstart (Apple Silicon Bare-Metal Deployment)

> Designed for **24 GB Mac mini (M4 Pro / M4)**, **256 GB Mac Studio (M5 Ultra)**, and every Apple Silicon Mac. Every verified 24 GB recipe runs **zero-`sudo` and zero-swap** under stock macOS Metal limits, bare-metal reproduced by **Pomavia Lab**.

---

## 1. Best Picks Cheat Sheet: What Should I Install First?

### 🔥 24 GB Mac mini (M4 Pro / M4) — Zero `sudo`, Zero Swap

| Use Case | Recommended Model | M4 Pro 24G | M4 24G | Speedup vs Stock | Winning Engine |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **👑 Best Overall Flagship** | [**Qwen4-35B-A3B**](../models/llm/qwen4-35b-a3b/) (AA 25 · 32K ctx) | **110.8 tok/s** *(speed tier 119.5)* | **68.6 tok/s** | **2.45×–2.67×** *(vs llama.cpp)* | `Splash v1.8.0` |
| **⚡ Fastest Instant Reply** | [**Qwen3.6-35B-A3B**](../models/llm/qwen3.6-35b-a3b/) | **202.2 tok/s** *(speed tier 203.1)* | **130.5 tok/s** | **3.46×–3.98×** *(vs Ollama)* | `Splash v1.8.0` |
| **🎨 Fastest Local Image** | [**FLUX.2-klein-4B**](../models/image/flux2-klein-4b/) / [**Z-Image-Turbo**](../models/image/z-image-turbo/) | **20.12s** / **49.83s** | **26.61s** / **64.05s** | **2.46×–3.25×** *(vs PyTorch MPS)* | `Draw Things CLI` |
| **🎬 Offline Local Video** | [**Wan2.2-T2V-A14B**](../models/video/wan2.2-t2v-a14b/) (480p 5s) | **24.2 min** *(12 min @ 49f)* | **41.9 min** | Eliminates 14.85M swaps | `Native MLX` |

---

## 2. Two Zero-Friction Deployment Paths

**Before fetching a deployment recipe**, [register for free or sign in to Model2Metal](https://model2metal.dev/#account). You automatically receive a personal API key immediately. No separate application is needed. Copy the prefilled MCP configuration into your local AI client and restart the MCP server. For terminal use, set `MODEL2METAL_API_KEY` locally using your secret manager. Never paste the key into chat, command arguments, or source control.

Hardware detection, model search, and benchmark results stay public. `m2m_get_model_recipe`, `m2m_download_model`, and `m2m_setup_optimized_runner` require a key, including previews. Use `m2m recommend` to find compatible profile IDs. One recommended profile is returned by default. Select another with `profile_id` in MCP or `--profile <profile_id>` on `m2m show` or `m2m deploy`. If your key is rejected, copy the updated configuration from your account and restart the client.

### Option A: 1-Command Interactive Terminal Wizard (No Cursor / Claude Code Required)

Open macOS **Terminal** and run:

```bash
# Global (Hugging Face)
curl -fsSL https://model2metal.dev/quickstart.sh | bash

# Mainland China mirror (hf-mirror.com)
curl -fsSL https://model2metal.dev/quickstart.sh | bash -s -- --cn

# Or launch directly via uvx
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart
```

The wizard never asks for `sudo`, never modifies system Python, detects your exact chip & RAM, shows your top 3–4 picks, asks before installing any missing engine, and generates a Spotlight-guarded `run_m2m_optimized.sh`.

Or use the full `m2m` CLI directly:

```bash
git clone https://github.com/Pomavia-Lab/Model2Metal.git
cd Model2Metal && pip install -e .

m2m detect                                  # Detect chip, RAM, wired limits & engines
m2m recommend                               # Hardware-aware Best Picks & full list
m2m deploy qwen4-35b-a3b --dry-run          # Preview exact chip+RAM matched recipe
m2m deploy qwen4-35b-a3b                    # Prepare Spotlight-guarded runner script
m2m run qwen4-35b-a3b                       # Start the optimized local server
m2m verify qwen4-35b-a3b                    # 10-second live speed check vs leaderboard
```

### Option B: 1-Sentence AI Agent Deployment (Cursor / Claude Code / Trae / WorkBuddy)

Send this prompt to your local AI coding assistant:

> Read `https://model2metal.dev/ai` and deploy the fastest verified open-source model for my Mac.

---

## 3. macOS Engine Setup & Compatibility Guide

### ① `Splash` (24 GB LLM Champion — Custom Metal 4 MPP + Native DFlash 2)

```bash
brew install incoai/tap/splash
```

- **Native auto-pull**: `splash serve --model repo:quant --draft-model ...` automatically fetches only the target GGUF shard and DFlash 2 drafter on first launch (supports custom `HF_ENDPOINT` / `https://hf-mirror.com`; actual download speed varies by ISP/CDN).
- **macOS & chip requirements**: `Splash v1.8.0` runs natively on **macOS 26.4+ / 27+** and **Apple M3 or newer** (Metal 4 MPP + Sparse Buffers; unsupported on M1/M2). On **macOS 26.3.x**, upgrade to macOS 26.4+ or build from source using [`model2metal/patches/splash_macos26_3_build.patch`](../model2metal/patches/splash_macos26_3_build.patch). Users on **macOS 14/15** or **M1/M2** automatically receive verified zero-swap `llama.cpp` (`min_macos: 14.0`) or `oMLX` (`min_macos: 15.0`) `compat` profiles from `m2m recommend` / `m2m-mcp`.
- **24 GB Zero-Swap Launch (`Qwen4-35B-A3B` 32K)**:
  ```bash
  splash serve \
    --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS \
    --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
    --language-only --max-context 32768 --kv-format nvfp4 \
    --max-memory 18G --host 127.0.0.1 --port 8000
  ```

### ② `oMLX` (24 GB `Gemma-4-26B` & 256 GB Flagship Engine)

```bash
# Gemma-4-26B / Qwen4 / Qwen3.6 / Qwen3.8 / Inkling
pip install "omlx==0.8.6rc1"

# Pin 0.8.3 for DeepSeek-V4.1-Flash & GLM-5.3-Flash
pip install "omlx==0.8.3"
```

- **macOS requirement**: `oMLX` requires **macOS 15.0+ (Sequoia)** on Apple Silicon (`M1+`). Running `m2m deploy gemma-4-26b-a4b` writes `m2m_omlx_settings.json` (Q4 DFlash drafter + TurboQuant KV), `m2m_omlx_recipe.txt`, and `run_m2m_optimized.sh` with the 2-line `omlx_kv_roll_fix` hook pre-wired.

### ③ `Draw Things CLI` (Fastest 24 GB Local Image Generation)

```bash
brew install drawthingsai/draw-things/draw-things-cli
```

- **macOS requirement**: `draw-things-cli` requires **macOS 15.0+ (Sequoia)** on Apple Silicon (`M1+`). Uses compact hardware-accelerated `i8x` `.ckpt` weights (auto-fetched on first run or shared with the Draw Things macOS app Models folder), skipping 30+ GB Diffusers downloads:
  ```bash
  draw-things-cli generate --model flux_2_klein_4b_i8x.ckpt \
    --prompt "A cinematic studio photo of a sleek silver Mac mini on oak desk" \
    --steps 4 --width 1024 --height 1024 --seed 42 --output out.png && open out.png
  ```

### ④ `mflux` + Model2Metal Packaged 2-Stage Zero-Swap Runner (`FLUX.2-klein-9B`, `Qwen-Image-2.1`, Lossless BF16)

```bash
pip install "mflux==0.24.0" "mlx>=0.32.5"
```

- **macOS requirement**: `mflux` (`MLX >= 0.32.5`) and `llama.cpp` run on **macOS 14.0+ (Sonoma)** across **all Apple Silicon (`M1–M6`)**. Invoke directly from any working directory via `python3 -m model2metal.runners.dit_2stage`:
  ```bash
  python3 -m model2metal.runners.dit_2stage \
    --arch flux2-9b --model-dir ~/Models/flux2-klein-9b \
    --quantize 4 --steps 4 --width 1024 --height 1024 \
    --prompt "A tranquil Japanese courtyard in autumn" --out-png out.png && open out.png
  ```

---

## 4. Connect Your Chat UI & Run a 10-Second Speed Check

Once `Splash` or `oMLX` is serving on `http://127.0.0.1:8000`:

1. **Connect Cherry Studio, Chatbox, or Open WebUI**:
   - Provider: **OpenAI Compatible**
   - Base URL: `http://127.0.0.1:8000/v1`
   - API Key: any string (e.g. `m2m`)
2. **Verify your real-time speedup in 10 seconds**:
   ```bash
   m2m verify qwen4-35b-a3b --url http://127.0.0.1:8000/v1
   ```
   Measures live TTFT and steady decode `tok/s` and compares directly against the Out-of-Box Baseline (`Ollama` / `llama.cpp`) and Pomavia Lab's verified bare-metal target for your Mac tier!
