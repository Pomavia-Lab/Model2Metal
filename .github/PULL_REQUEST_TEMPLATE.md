## ⚡ Beat This Speed / Hardware Profile PR

- **Target Model (`slug`)**: `e.g. glm-5.3`
- **Mac Chip & RAM Tier**: `e.g. Apple M5 Ultra (80c GPU) · 256 GB`
- **Leaderboard Attribution (`contributor`)**: `@your-github-handle`
- **Speed / Memory Delta**: `e.g. 43.2 -> 52.8 tok/s (+22.2%) | Roofline η_BW: 36.5% -> 44.6%`
- **Patch Tier**: `Tier 1 (Recipe) / Tier 2 (python-hook) / Tier 3 (weight-surgery) / Tier 4 (metal-kernel | git-diff)`

### Mandatory Automated CI & Safety Gates
- [ ] `m2m validate` & `python scripts/validate_repo.py` pass (schema + AST security gate: zero `eval`/`exec`/`compile` or network exfiltration in patches)
- [ ] `python scripts/verify_challenge_pr.py --base-ref origin/main` confirms valid schema, quality check, and speed/tier comparison
- [ ] `m2m leaderboard` regenerated (`LEADERBOARD.md` in sync)
- [ ] If submitting **Tier 2–4 patches**: added synthetic small-tensor equivalence test in `tests/` (`cosine_similarity >= 0.999` on `ubuntu-latest` + `macos-15` arm64)
- [ ] Mandatory real-weight quality check verified (`34196` + `fib(n)` + logic for LLMs; typography/keyframes + WAV RMS for Image/Video)
