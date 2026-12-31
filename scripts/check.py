#!/usr/bin/env python3
"""Unified local offline verification entry point for Model2Metal.

Dual-track workflow:
  - Iteration (`--fast [targets...]`): runs only affected pytest modules with concise
    output (`-q --tb=short`), skipping full-repo validate/leaderboard regeneration checks.
  - Pre-commit / pre-merge (no flags): runs the full offline gate (`m2m validate`,
    `scripts/validate_repo.py`, `m2m leaderboard --check`, and the full pytest suite).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

MODULE_TEST_MAP: dict[str, tuple[str, ...]] = {
    "model2metal/schema.py": ("tests/test_schema_and_registry.py", "tests/test_v2_schema_and_ocp_gates.py"),
    "model2metal/registry.py": (
        "tests/test_schema_and_registry.py",
        "tests/test_v2_registry_and_consumers.py",
    ),
    "model2metal/certify.py": ("tests/test_v2_certify.py",),
    "model2metal/charts.py": ("tests/test_v2_charts.py",),
    "model2metal/cli.py": ("tests/test_cli.py", "tests/test_phase1_quickstart_and_deploy.py"),
    "model2metal/mcp_server.py": ("tests/test_mcp_server.py", "tests/test_mcp_hardening_and_macos_compat.py"),
    "model2metal/recipe_api.py": ("tests/test_recipe_access.py",),
    "model2metal/roofline.py": ("tests/test_v2_schema_and_ocp_gates.py", "tests/test_v2_challenge_and_leaderboard.py"),
    "model2metal/hardware.py": ("tests/test_first_run.py", "tests/test_user_journey.py"),
    "model2metal/engines.py": ("tests/test_phase1_quickstart_and_deploy.py", "tests/test_user_journey.py"),
    "scripts/check.py": ("tests/test_check_script.py",),
    "scripts/validate_repo.py": ("tests/test_check_script.py", "tests/test_schema_and_registry.py"),
    "scripts/build_leaderboard.py": ("tests/test_v2_challenge_and_leaderboard.py", "tests/test_v2_oss_storefront.py"),
    "scripts/backfill_v1_1.py": ("tests/test_backfill_v1_1.py",),
    "scripts/eval_quant_quality.py": ("tests/test_eval_quant_quality.py",),
    "scripts/sanitize_evidence.py": ("tests/test_sanitize_evidence.py",),
    "scripts/sota_radar.py": ("tests/test_sota_radar.py",),
    "scripts/verify_challenge_pr.py": ("tests/test_v2_challenge_and_leaderboard.py",),
}


def _main_repo_root(repo_root: Path = ROOT) -> Path | None:
    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    try:
        first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    if not first_line.startswith("gitdir:"):
        return None
    gitdir = Path(first_line.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (repo_root / gitdir).resolve()
    commondir_file = gitdir / "commondir"
    if not commondir_file.is_file():
        return None
    common = Path(commondir_file.read_text(encoding="utf-8").strip())
    if not common.is_absolute():
        common = (gitdir / common).resolve()
    main_root = common.parent.resolve()
    if main_root == repo_root.resolve() or not (main_root / ".git").exists():
        return None
    return main_root


def _resolve_python_executable(repo_root: Path = ROOT) -> str:
    """Use current interpreter if it has pytest+yaml, else reuse local/main/sibling .venv."""
    try:
        import pytest  # noqa: F401
        import yaml  # noqa: F401

        return sys.executable
    except ImportError:
        pass

    candidates: list[Path] = [repo_root / ".venv/bin/python"]
    main_root = _main_repo_root(repo_root)
    if main_root is not None:
        candidates.append(main_root / ".venv/bin/python")
        candidates.append(main_root.parent / ".venv/bin/python")
    candidates.append(repo_root.parent / ".venv/bin/python")

    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve() if cand.exists() else cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if cand.is_file():
            if main_root is not None and cand.is_relative_to(main_root.parent):
                print(f"[check] reusing shared venv: {cand.parent.parent}", file=sys.stderr)
            return str(cand)
    return sys.executable


def _git_changed_files(repo_root: Path = ROOT) -> list[str]:
    def _run(*args: str) -> list[str]:
        res = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return []
        return [line.rstrip("\r\n") for line in res.stdout.splitlines() if line.strip()]

    changed: set[str] = set()
    for line in _run("status", "--porcelain"):
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if rel:
            changed.add(rel)
    if not changed:
        changed.update(p.strip() for p in _run("diff", "--name-only", "main...HEAD") if p.strip())
    return sorted(changed)


def select_fast_targets(changed: list[str], repo_root: Path = ROOT) -> list[str]:
    """Map changed relative paths to affected pytest modules."""
    selected: list[str] = []
    seen: set[str] = set()

    def add(*items: str) -> None:
        for item in items:
            if item not in seen and (repo_root / item).is_file():
                seen.add(item)
                selected.append(item)

    for rel in changed:
        p = Path(rel)
        if rel.startswith("tests/") and p.name.startswith("test_") and p.suffix == ".py":
            add(rel)
            continue
        if rel == "tests/conftest.py":
            add("tests/test_cli.py", "tests/test_mcp_server.py", "tests/test_user_journey.py")
            continue
        if rel in MODULE_TEST_MAP:
            add(*MODULE_TEST_MAP[rel])
            continue
        if rel.startswith("model2metal/bench/"):
            add("tests/test_v2_bench.py", "tests/test_batch_a_sampler_audit.py")
        elif rel.startswith("model2metal/patches/"):
            add("tests/test_patches_math.py", "tests/test_m1_max_64g_and_patches.py", "tests/test_m2_max_32g_and_patches.py")
        elif rel.startswith(("models/", "machines/")):
            add("tests/test_schema_and_registry.py", "tests/test_v2_registry_and_consumers.py")
        elif rel.startswith("docs/charts/"):
            add("tests/test_v2_charts.py", "tests/test_v2_oss_storefront.py")
        elif rel.startswith("docs/") or rel in ("README.md", "README.zh-CN.md", "LEADERBOARD.md", "MATRIX.md"):
            add("tests/test_v2_docs_contract.py", "tests/test_v2_oss_storefront.py")

    if not selected:
        add("tests/test_schema_and_registry.py")
    return selected


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run full offline Model2Metal gate (default) or fast iteration track (--fast)."
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast iteration mode: run only affected pytest targets (skips validate_repo & leaderboard checks).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show per-test names in pytest output (default: concise -q; failures keep full tracebacks).",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Optional pytest targets/args passed directly to pytest when using --fast.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, extra_pytest = parser.parse_known_args(argv)
    explicit_targets = [*args.targets, *extra_pytest]
    if explicit_targets and not args.fast:
        parser.error("Explicit targets/extra pytest args require --fast")

    python_exe = _resolve_python_executable(ROOT)
    if Path(python_exe).resolve() != Path(sys.executable).resolve():
        res = subprocess.run(
            [python_exe, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
            cwd=ROOT,
            check=False,
        )
        return res.returncode

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) if not existing_pp else f"{ROOT}{os.pathsep}{existing_pp}"

    def run(*cmd: str) -> None:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    pytest_verbosity = ["-v"] if args.verbose else ["-q"]

    if args.fast:
        targets = explicit_targets or select_fast_targets(_git_changed_files(ROOT), ROOT)
        if not explicit_targets:
            print(f"[check --fast] running pytest targets: {', '.join(targets)}", file=sys.stderr)
        run(sys.executable, "-m", "pytest", *pytest_verbosity, "--tb=short", *targets)
        print(
            "[check --fast] skipped m2m validate, validate_repo.py, leaderboard --check & untouched tests; "
            "run 'python scripts/check.py' before commit/merge.",
            file=sys.stderr,
        )
        return 0

    run(sys.executable, "-m", "model2metal.cli", "validate")
    run(sys.executable, "scripts/validate_repo.py")
    run(sys.executable, "-m", "model2metal.cli", "leaderboard", "--check")
    run(sys.executable, "-m", "pytest", *pytest_verbosity, "--tb=short")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
