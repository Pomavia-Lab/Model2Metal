# Contributing to Model2Metal

Thank you for helping push every frontier AI model to the bare metal on Apple Silicon!

## Project Governance: Community Submission + Pomavia Lab Testing (`用户提交 + Pomavia Lab 真机复现`)

Model2Metal follows a strict **Community Submission + Hardware Lab Verification** workflow:

1. **Community Submission (`用户提交`)**: Developers submit reproducible recipes, quantizations, or 4-tier code/kernel patches via GitHub Pull Request or Issue (`m2m challenge`). **Don't own a 256 GB / 512 GB Mac Studio?** You can still submit your recipe or patch — Pomavia Lab will test it on bare-metal Apple Silicon for you!
2. **Automated CI & AST Safety Pre-Check**: CI (`scripts/validate_repo.py` + `scripts/verify_challenge_pr.py`) validates YAML schemas, static AST security (zero `eval`/`exec`/`compile` or network exfiltration), and synthetic small-tensor math equivalence (`cos >= 0.999` on arm64 Metal/MPS).
3. **Pomavia Lab Bare-Metal Reproduction (`Pomavia Lab 真机复现测试`)**: **[Pomavia Lab](https://pomavia.com)** reproduces every candidate on physical Apple Silicon machines (`cold-cache`, `vm_stat` wired RAM audit, `iostat` NVMe swap verification, and mandatory `3/3` quality gate) and signs off with `verified_by: Pomavia Lab`.
4. **Permanent Attribution (`永久记录`)**: Every verified benchmark result and its submitting `contributor` (`@github-handle`) are **permanently recorded** in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), [`LEADERBOARD.md`](LEADERBOARD.md), `models/*/*/profiles/*.yaml`, and [model2metal.dev](https://model2metal.dev). Even if a speed record is later surpassed, your verified contribution remains permanently archived in the ledger and optimization timeline.

---

## ⚡ "Beat This Speed" Challenge (Community Submission -> Pomavia Lab Sign-off)

See a model flagged as **🟠 Kernel Bottleneck (`η_BW < 60%`)** by the Hardware Roofline Gate—or beat any reigning record in the **same Mac Unified Memory tier**?

1. **Scaffold your candidate locally in one command**:
   ```bash
   m2m challenge glm-5.3 --by @your-github --tg 52.4 --pp 415.0 --wired 248.0 \
     --engine "oMLX 0.8.4" --quant "MLX oQ2.5e + NextN" --cmd-str "omlx serve ..." --write
   ```
2. **Verify locally with the CI judge & AST security gate**:
   ```bash
   python scripts/validate_repo.py
   python scripts/verify_challenge_pr.py --base-ref origin/main
   m2m leaderboard && pytest
   ```
3. **Open a Pull Request (or Beat-This-Speed Issue)**: Once automated CI passes, **Pomavia Lab** reproduces your recipe/patch on bare-metal Apple Silicon hardware, stamps `verified_by: Pomavia Lab`, merges the PR, and permanently records both your result and `@github-handle` in [`CONTRIBUTORS.md`](CONTRIBUTORS.md), [`LEADERBOARD.md`](LEADERBOARD.md), and [model2metal.dev](https://model2metal.dev)!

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
verified_by: "Pending Pomavia Lab"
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

Commit your profile YAML + regenerated `LEADERBOARD.md`, `MATRIX.md`, `CONTRIBUTORS.md`, `README.md`, and `README.zh-CN.md`, then open a Pull Request! GitHub Actions validates schema & AST safety, and **Pomavia Lab** reproduces the profile on physical Apple Silicon hardware before permanent ledger sign-off (`verified_by: Pomavia Lab`).

---

## Contributing a New Model Directory

Place new models under `models/<llm|vlm|image|video>/<model-slug>/`:
- `meta.yaml` — Model metadata (source repo, architecture, license, category, min RAM)
- `README.md` — Concise optimization guide, ablation table, and pitfalls
- `profiles/*.yaml` — At least 1 verified hardware profile
- `run.sh` or `run.py` — One-command reproducible runner (optional but strongly encouraged)

## Contributing Heavy Code, Kernel & Weight-Surgery Patches

Many of the biggest Apple Silicon speedups go far beyond CLI flags. Model2Metal supports **4 tiers of optimizations**, kept self-contained inside each model's directory (`models/<cat>/<slug>/patches/`) or shared in `model2metal/patches/` when reusable across families:

| Tier | `recipe.patches[].kind` | Where It Lives | Example |
| :--- | :--- | :--- | :--- |
| **1. Engine Recipe** | *(no patch file)* | `profiles/*.yaml` | `omlx-recipe`, `llama-cli -b 8192 -ctk f16`, `mflux -q 8` |
| **2. Runtime Hook** | `python-hook` | `models/<cat>/<slug>/patches/*.py` | Monkey-patching `SolH3SwiGLU` 16K chunking (`< MPSGraph INT_MAX`), regex fixes |
| **3. Weight Surgery** | `weight-surgery` | `models/<cat>/<slug>/patches/*.py` | Online rank-8 AdaLN subspace folding `(W @ basis.T) @ c + (b + W @ mean)` |
| **4. Engine Diff / Metal Kernel** | `git-diff` / `metal-kernel` | `models/<cat>/<slug>/patches/*.patch` or `*.metal` | Custom `mx.fast.metal_kernel` shader or `llama.cpp` / `mlx-lm` C++/Metal diff pinned to `base_commit` |

### Declaring Patches in `profiles/*.yaml`
```yaml
recipe:
  script: models/video/minimax-h3/run.py
  patches:
    - path: models/video/minimax-h3/patches/custom_kernel.py
      kind: python-hook          # python-hook | git-diff | metal-kernel | weight-surgery
      target_pkg: diffusers==0.43.0
      description: Fuse RoPE + RMSNorm on MPS to eliminate 3 intermediate copies
```

### Mandatory 3-Layer Verification for Code Patches
1. **Synthetic Small-Tensor Equivalence Test (`tests/`)**: Every `python-hook`, `weight-surgery`, or `metal-kernel` PR **must** include a fast unit test on toy dimensions (e.g. `hidden=32, seq=64` — zero multi-GB weight download needed!) asserting `max_abs_err` / `cosine_similarity >= 0.999` against the unpatched reference op. This runs automatically on both `ubuntu-latest` and Apple Silicon `macos-15` (arm64 Metal/MPS) in CI.
2. **Static AST Security Gate (`scripts/validate_repo.py`)**: Patch scripts must not contain dynamic `eval()`, `exec()`, `compile()`, or arbitrary network exfiltration.
3. **Full-Weight Quality Proof**: Attach your real hardware `quality_check` result (3/3 deterministic LLM prompts, typography visual check for images, or `f0/fmid/flast` keyframes + WAV RMS for video) in the PR description.
