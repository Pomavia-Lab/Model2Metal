## ⚡ Community Submission + Pomavia Lab Verification PR

- **Target Model (`slug`)**: `e.g. glm-5.3`
- **Mac Chip & RAM Tier**: `e.g. Apple M5 Ultra (80c GPU) · 256 GB`
- **Permanent Attribution (`contributor`)**: `@your-github-handle`
- **Lab Verification (`verified_by`)**: `Pending Pomavia Lab` *(Pomavia Lab stamps `Pomavia Lab` upon bare-metal hardware reproduction)*
- **Speed / Memory Delta**: `e.g. 43.2 -> 52.8 tok/s (+22.2%) | Roofline η_BW: 36.5% -> 44.6%`
- **Patch Tier**: `Tier 1 (Recipe) / Tier 2 (python-hook) / Tier 3 (weight-surgery) / Tier 4 (metal-kernel | git-diff)`

### Mandatory Automated CI & Pomavia Lab Verification Gates
- [ ] `m2m validate` & `python scripts/validate_repo.py` pass (schema + AST security gate: zero `eval`/`exec`/`compile` or network exfiltration in patches)
- [ ] `python scripts/verify_challenge_pr.py --base-ref origin/main` confirms valid schema, quality check, and speed/tier comparison
- [ ] `m2m leaderboard` regenerated (`LEADERBOARD.md`, `MATRIX.md`, `CONTRIBUTORS.md`, `README.md` & `README.zh-CN.md` in sync)
- [ ] If submitting **Tier 2–4 patches**: added synthetic small-tensor equivalence test in `tests/` (`cosine_similarity >= 0.999` on `ubuntu-latest` + `macos-15` arm64)
- [ ] Ready for **Pomavia Lab** bare-metal reproduction (`cold-cache`, `vm_stat` wired RAM, `iostat` NVMe swap, `3/3` deterministic/visual quality gate) & permanent recording in `CONTRIBUTORS.md`

### Engineering Traceability & 4D Trade-off Audit
- **Experiment / Change ID**: `e.g. E-001` *(link to full ablation & Roofline derivation in `models/<cat>/<slug>/README.md`)*
- **Hypothesis & Architecture Mechanism**: *Why this engine upgrade, drafter, quantization, or patch should improve Apple Silicon throughput or memory*
- **Controlled Ablation Matrix (incl. Negative Trials)**: *Summary of baseline vs candidate vs rejected variants (`cold-cache`, `PP`, `TG`, `64K`, `Batch-4`, `Wired RAM`, `3/3` quality gate)*
- **4D Trade-off Disclosure**:
  1. **Output Quality / Precision**: `Zero-cost lossless / Verified 3/3 pass / Any sampling or precision caveat`
  2. **Peak Wired RAM & Disk Footprint**: `Delta GB (incl. drafter/KV)`
  3. **Long-Context / Concurrency / Cold-Start**: `32K/64K TG & Batch-2/4 deltas`
  4. **Engine & Deployment Complexity**: `Pinned engine version, extra drafter download, or version-regression warnings`
- **File-by-File Implementation Logic**: *Brief map of each changed file (`meta.yaml`, `profiles/*.yaml`, `README.md`, `roofline.py`, `sota_radar.py`, etc.) so any reviewer or automated AI auditor can trace the full update end-to-end*
