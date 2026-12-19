# Apply tuned settings on your Mac

1. [Find your Mac and model](https://model2metal.dev/models/?utm_source=github&utm_medium=docs) and choose **Apply** on a tested result.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sign in. For an AI assistant, paste the MCP configuration into its private settings, restart the service and send only the separate prompt. Without an AI client, select **Terminal**, run the copied command and enter your key when prompted. Keep both the key and the configuration out of chat.
3. Review system requirements, free space and download size before confirming. Check for a useful reply or a playable sample after launch.

<details><summary>No MCP client? Use Terminal</summary>

Sign in and enter your key at the hidden prompt. Preview first, then replace `--dry-run` with `--start` to confirm the download and optionally verify the first output. Video verification requires ffmpeg.

```bash
uvx --from git+https://github.com/Pomavia-Lab/Model2Metal.git m2m quickstart --dry-run
```

## macOS Engine Setup & Compatibility Guide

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

## Connect Your Chat UI & Run a 10-Second Speed Check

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

</details>
