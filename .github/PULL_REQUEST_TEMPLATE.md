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
- [ ] `m2m leaderboard` regenerated (`LEADERBOARD.md` & `CONTRIBUTORS.md` in sync)
- [ ] If submitting **Tier 2–4 patches**: added synthetic small-tensor equivalence test in `tests/` (`cosine_similarity >= 0.999` on `ubuntu-latest` + `macos-15` arm64)
- [ ] Ready for **Pomavia Lab** bare-metal reproduction (`cold-cache`, `vm_stat` wired RAM, `iostat` NVMe swap, `3/3` deterministic/visual quality gate) & permanent recording in `CONTRIBUTORS.md`
