# Contributing to Model2Metal

Thank you for helping push every frontier AI model to the bare metal on Apple Silicon!

Every verified hardware profile you submit helps thousands of Mac developers skip hours of trial-and-error.

---

## 3-Minute Quick Contribution: Add Your Mac Hardware Profile

We especially welcome profiles for chips/memory tiers not yet covered:
- **M1 / M2 / M3 / M4 / M4 Pro / M4 Max / M5 / M5 Max / M5 Ultra**
- **16 GB · 24 GB · 32 GB · 36 GB · 48 GB · 64 GB · 96 GB · 128 GB · 192 GB · 256 GB · 512 GB**

### Step 1 — Run the model with verified settings
1. Check `docs/laws/01-system-baseline.md` and configure `iogpu.wired_limit_mb` safely for your RAM tier.
2. Benchmark with **cold cache** (`cached_tokens = 0` for LLMs; record both `load_s` and `gen_s` for Image/Video).
3. **Mandatory Quality Check** (no speed numbers on broken noise or garbled loops!):
   - **LLM**: Verify 3 deterministic prompts (`temperature=0`, or official anti-loop sampling when required):
     1. Exact arithmetic: `137 * 249 + 83 = 34196`
     2. Iterative Python `fib(n)` without syntax/logic errors
     3. Short multi-step reasoning check
   - **Image**: Visually inspect output on a prompt containing text typography (confirm zero NaN/garble).
   - **Video**: Visually inspect first (`f0`), middle (`fmid`), and last (`flast`) frames; if audio-video, verify non-clipped WAV `RMS / Peak`.

### Step 2 — Add a Profile YAML
Create a new file under `models/<category>/<model-slug>/profiles/<chip>-<ram>g-<variant>.yaml`:

```yaml
profile_id: m4-max-128g-4bit
chip: Apple M4 Max
ram_gb: 128
macos: "15.4"
engine: oMLX 0.8.3
quantization: MLX 4-bit
mode: pure-ram
recommended: true
contributor: "@your-github-handle"
verified_date: "2026-12-06"
metrics:
  pp_4k_tok_s: 3120.0
  pp_16k_tok_s: 2980.0
  tg_peak_tok_s: 92.4
  peak_wired_gb: 41.2
quality_check:
  passed: true
  summary: "3/3 deterministic checks passed"
recipe:
  launch_cmd: "mlx_lm.server --model ... --port 8080"
```

### Step 3 — Validate & Regenerate the Leaderboard
```bash
pip install -e ".[dev]"
m2m validate
m2m leaderboard
pytest
```

Commit your profile YAML + regenerated `LEADERBOARD.md` and open a Pull Request! GitHub Actions will automatically validate the schema and confirm `LEADERBOARD.md` is in sync.

---

## Contributing a New Model Directory

Place new models under `models/<llm|vlm|image|video>/<model-slug>/`:
- `meta.yaml` — Model metadata (source repo, architecture, license, category, min RAM)
- `README.md` — Concise optimization guide, ablation table, and pitfalls
- `profiles/*.yaml` — At least 1 verified hardware profile
- `run.sh` or `run.py` — One-command reproducible runner (optional but strongly encouraged)

## Contributing an Apple Silicon Patch

Found a bug or bottleneck in `MPSGraph`, `diffusers`, `mflux`, `oMLX`, or `llama.cpp` on macOS (like our 16K-chunked `SolH3SwiGLU` `INT_MAX` fix or 95 KB online AdaLN folding)?
1. Put a clean, self-contained, monkey-patchable module in `model2metal/patches/`.
2. Add a unit test under `tests/` proving numerical equivalence against the unpatched op.
3. Reference it directly from the affected model's `run.py` and `README.md`.
