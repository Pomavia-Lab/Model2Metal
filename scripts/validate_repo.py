#!/usr/bin/env python3
"""Full repository integrity check for Model2Metal CI."""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import ModelRecord, find_repo_root, load_registry, load_yaml_safe, validate_repository
from model2metal.schema import FORBIDDEN_INTERNAL_TERMS, validate_machine_ledger

SCAN_SUFFIXES = {".md", ".yaml", ".yml", ".py", ".sh", ".toml", ".patch", ".diff"}
IGNORE_SCAN_PATHS = {
    "model2metal/schema.py",
    "scripts/validate_repo.py",
    "tests/test_schema_and_registry.py",
}


def _validate_patch_file(repo: Path, patch_rel: str, owner_label: str) -> list[str]:
    """Validate an in-repo .patch / git-diff file for path confinement, existence, and diff format."""
    errs: list[str] = []
    rel_clean = str(patch_rel or "").strip()
    if not rel_clean:
        return [f"{owner_label}: empty patch path"]
    if rel_clean.startswith(("http://", "https://", "git://", "/")) or ".." in Path(rel_clean).parts:
        return [f"{owner_label}: recipe.patches path '{rel_clean}' must be an in-repo relative path"]

    repo_resolved = repo.resolve()
    target = (repo / rel_clean).resolve()
    try:
        target.relative_to(repo_resolved)
    except ValueError:
        return [f"{owner_label}: recipe.patches path '{rel_clean}' escapes repository root"]

    if not target.is_file():
        return [f"{owner_label}: recipe.patches path '{rel_clean}' does not exist"]

    if target.suffix.lower() in {".patch", ".diff"}:
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errs.append(f"{owner_label}: patch file '{rel_clean}' is not valid UTF-8: {exc}")
            return errs
        if not text.strip():
            errs.append(f"{owner_label}: patch file '{rel_clean}' cannot be empty")
        elif not ("--- " in text and "+++ " in text and "@@" in text):
            errs.append(
                f"{owner_label}: patch file '{rel_clean}' is not a valid unified diff (missing ---/+++/@@ headers)"
            )
    return errs


def validate_repo_tree(repo: Path) -> tuple[list[ModelRecord], list[str]]:
    """Run full repository integrity checks on `repo` and return (records, deduplicated_errors)."""
    records, raw_errs = validate_repository(repo)
    errs: list[str] = list(raw_errs)

    try:
        all_records = load_registry(repo, include_superseded=True)
    except TypeError:
        all_records = records

    # 1. Verify every recipe.script and recipe.patches[].path referenced in any profile (active or superseded).
    for rec in all_records:
        for prof in rec.profiles:
            prof_file = str(prof.get("_file") or f"models/{rec.category}/{rec.slug}")
            recipe = prof.get("recipe") or {}
            if not isinstance(recipe, dict):
                continue
            script_rel = recipe.get("script")
            if script_rel:
                s_clean = str(script_rel).strip()
                if s_clean.startswith("/") or ".." in Path(s_clean).parts or not (repo / s_clean).is_file():
                    errs.append(f"{prof_file}: recipe.script '{script_rel}' does not exist")
            for pt in recipe.get("patches") or []:
                if not isinstance(pt, dict) or not pt.get("path"):
                    continue
                pt_path = str(pt["path"])
                pt_kind = str(pt.get("kind") or "")
                if pt_kind == "git-diff" or pt_path.endswith((".patch", ".diff")):
                    errs.extend(_validate_patch_file(repo, pt_path, prof_file))
                else:
                    errs.extend(_validate_patch_file(repo, pt_path, prof_file))

    # 1b. Validate standalone .patch/.diff files placed under models/*/*/patches/ or model2metal/patches/.
    for patch_glob in ("models/*/*/patches/*.patch", "model2metal/patches/*.patch"):
        for pf in sorted(repo.glob(patch_glob)):
            rel_pf = pf.relative_to(repo).as_posix()
            errs.extend(_validate_patch_file(repo, rel_pf, rel_pf))

    # 1c. Validate machines/*.yaml full-machine certification ledgers if `machines/` directory exists.
    machines_dir = repo / "machines"
    if machines_dir.is_dir():
        known_slugs = {r.slug for r in all_records}
        for mf in sorted(machines_dir.iterdir()):
            if not mf.is_file() or mf.suffix.lower() not in {".yaml", ".yml"}:
                continue
            try:
                mdata: Any = load_yaml_safe(mf.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                errs.append(f"{mf.relative_to(repo).as_posix()}: invalid YAML: {exc}")
                continue
            errs.extend(validate_machine_ledger(mdata, mf, known_model_slugs=known_slugs))

    # 2. Verify every Python file compiles cleanly + AST security scan on community patch/model scripts.
    BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
    BANNED_PATCH_IMPORTS = {"socket", "urllib", "requests", "httpx", "http", "ftplib", "telnetlib", "subprocess"}
    for py_file in sorted(repo.rglob("*.py")):
        rel = py_file.relative_to(repo).as_posix()
        rel_parts = Path(rel).parts
        if any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info") for part in rel_parts):
            continue
        try:
            raw_source = py_file.read_bytes()
            compile(raw_source, str(py_file), "exec")
        except (SyntaxError, ValueError) as exc:
            errs.append(f"{rel}: syntax error: {exc}")
            continue
        if rel.startswith(("models/", "model2metal/patches/")):
            is_patch_mod = rel.startswith("model2metal/patches/") or "/patches/" in rel
            tree = ast.parse(raw_source, filename=str(py_file))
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
        rel = path.relative_to(repo).as_posix()
        rel_parts = Path(rel).parts
        if any(
            part in {".git", "__pycache__", ".pytest_cache", ".worktrees"}
            or part.startswith(".pytest")
            or part.endswith(".egg-info")
            for part in rel_parts
        ):
            continue
        if rel in IGNORE_SCAN_PATHS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in FORBIDDEN_INTERNAL_TERMS:
            if term in text:
                errs.append(f"{rel}: contains forbidden internal term '{term}'")

    return records, list(dict.fromkeys(errs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Full repository integrity check for Model2Metal CI.")
    ap.add_argument("--repo", type=Path, default=None, help="Optional repository root override.")
    args = ap.parse_args(argv)

    repo = args.repo.resolve() if args.repo else find_repo_root(REPO_ROOT)
    records, errs = validate_repo_tree(repo)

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
