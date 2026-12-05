#!/usr/bin/env python3
"""Full repository integrity check for Model2Metal CI."""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import find_repo_root, validate_repository
from model2metal.schema import FORBIDDEN_INTERNAL_TERMS

SCAN_SUFFIXES = {".md", ".yaml", ".yml", ".py", ".sh", ".toml"}
IGNORE_SCAN_PATHS = {
    "model2metal/schema.py",
    "scripts/validate_repo.py",
    "tests/test_schema_and_registry.py",
}


def main() -> int:
    repo = find_repo_root(REPO_ROOT)
    records, errs = validate_repository(repo)

    # 1. Verify every recipe.script path referenced in any profile exists on disk.
    for rec in records:
        for prof in rec.profiles:
            script_rel = prof.get("recipe", {}).get("script")
            if script_rel and not (repo / script_rel).is_file():
                errs.append(f"{prof['_file']}: recipe.script '{script_rel}' does not exist")

    # 2. Verify every Python file in the repository compiles cleanly.
    for py_file in sorted(repo.rglob("*.py")):
        rel = py_file.relative_to(repo).as_posix()
        if any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info") for part in py_file.parts):
            continue
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            errs.append(f"{rel}: syntax error: {exc}")

    # 3. Verify no forbidden internal infrastructure strings appear anywhere in public repo files.
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache"} or part.endswith(".egg-info") for part in path.parts):
            continue
        rel = path.relative_to(repo).as_posix()
        if rel in IGNORE_SCAN_PATHS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in FORBIDDEN_INTERNAL_TERMS:
            if term in text:
                errs.append(f"{rel}: contains forbidden internal term '{term}'")

    if errs:
        print(f"REPO VALIDATION FAILED ({len(errs)} errors):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        f"REPO VALIDATION OK: {len(records)} models, "
        f"{sum(len(r.profiles) for r in records)} profiles, all scripts & Python sources verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
