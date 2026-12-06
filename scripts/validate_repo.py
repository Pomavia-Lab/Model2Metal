#!/usr/bin/env python3
"""Full repository integrity check for Model2Metal CI."""
from __future__ import annotations

import ast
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

    # 1. Verify every recipe.script and recipe.patches[].path referenced in any profile exists on disk.
    for rec in records:
        for prof in rec.profiles:
            recipe = prof.get("recipe", {})
            script_rel = recipe.get("script")
            if script_rel and not (repo / script_rel).is_file():
                errs.append(f"{prof['_file']}: recipe.script '{script_rel}' does not exist")
            for pt in recipe.get("patches") or []:
                if isinstance(pt, dict) and pt.get("path") and not (repo / pt["path"]).is_file():
                    errs.append(f"{prof['_file']}: recipe.patches path '{pt['path']}' does not exist")

    # 2. Verify every Python file compiles cleanly + AST security scan on community patch/model scripts.
    BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
    BANNED_PATCH_IMPORTS = {"socket", "urllib", "requests", "httpx", "http", "ftplib", "telnetlib", "subprocess"}
    for py_file in sorted(repo.rglob("*.py")):
        rel = py_file.relative_to(repo).as_posix()
        if any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info") for part in py_file.parts):
            continue
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            errs.append(f"{rel}: syntax error: {exc}")
            continue
        if rel.startswith(("models/", "model2metal/patches/")):
            is_patch_mod = rel.startswith("model2metal/patches/") or "/patches/" in rel
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                    errs.append(f"{rel}:{node.lineno}: forbidden dynamic code execution '{node.func.id}()' in patch/model script")
                if is_patch_mod and isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".")[0]
                        if top_pkg in BANNED_PATCH_IMPORTS:
                            errs.append(f"{rel}:{node.lineno}: forbidden network/process import '{alias.name}' in runtime patch")
                if is_patch_mod and isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".")[0]
                    if top_pkg in BANNED_PATCH_IMPORTS:
                        errs.append(f"{rel}:{node.lineno}: forbidden network/process import '{node.module}' in runtime patch")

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
