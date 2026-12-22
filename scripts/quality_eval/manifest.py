"""Frozen asset manifest & anti-contamination verifier for M2M-QSuite v2.1.

This module intentionally embeds ONLY frozen file paths, expected item counts,
and SHA-256 digests. ZERO raw benchmark prompts, questions, or test cases are
stored inside the public repository.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

SUITE_VERSION: str = "2.1"

FROZEN_MANIFEST_SHA256: str = (
    "e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8"
)

# Exact 13 frozen files from m2m_qsuite_v21/SHA256SUMS.txt
FROZEN_FILE_SHA256: dict[str, str] = {
    "benchmarks/benchmarks_meta.json": (
        "dd9c85cb3feb71c625d561dd1e34656209fe7c3c29d5996e311921ae013d0585"
    ),
    "benchmarks/bfcl_140.jsonl": (
        "6e771d9a2acb159efc62d056300de83cb9dba4bde65930783419a85d5a7f3446"
    ),
    "benchmarks/ifeval_541.jsonl": (
        "ea5afd5e04c16032272cf3358aa0845bc1e51df2b4b4924730d3b1e5087b9010"
    ),
    "benchmarks/lcb_60.jsonl": (
        "50d7fbd33a0f1643813f078250a3324cfba1a1212dadbcfb1e2357c6ccc6b60c"
    ),
    "benchmarks/math_gpqa_100.jsonl": (
        "1331d7ecd05503f23f91eb5b371cd9898e6f38cbccbe8a14ea093d0eca670108"
    ),
    "dataset_manifest.json": (
        "e57e1dbd2b56138309776d29b5c3a819999f2ced78068fd7398879c998c72de8"
    ),
    "kld_corpus/kld_code.txt": (
        "1b77eeedf17c6e37fe84cfaf52453d1d9091a281534e300e48e20dde6961c101"
    ),
    "kld_corpus/kld_corpus_meta.json": (
        "4539cd91e1f247c87f30740bf1f37f036ea2769b650b3130ee9a55e81ae27b88"
    ),
    "kld_corpus/kld_en.txt": (
        "456db66ee06bbbb013054e7a5fd76ebe585f9ff4a807ac88dfcfd3dbcb432223"
    ),
    "kld_corpus/kld_tool.txt": (
        "ec99826ab65db5e70773444713183b7e3566c61e22155ef0931842c7c9cbadbe"
    ),
    "kld_corpus/kld_zh.txt": (
        "fc0ccf193993e39b1abecf82ea0d0b5582d7e5de715fcf0663e4cdc8bd018006"
    ),
    "media_prompts/image_10_prompts.jsonl": (
        "37cdf9952c375301a1d3f7df129f1c562fa4122a13bbe46d982c2d39233006ab"
    ),
    "media_prompts/video_5_prompts.jsonl": (
        "8b67e81c9151f752e5786d33eab02ef7910a821512f35f4b79036d20957c2a81"
    ),
}

EXPECTED_ITEM_COUNTS: dict[str, int] = {
    "lcb_60": 60,
    "bfcl_140": 140,
    "math_gpqa_100": 100,
    "ifeval_541": 541,
    "image_10": 10,
    "video_5": 5,
}

JSONL_PATH_EXPECTED_COUNTS: dict[str, int] = {
    "benchmarks/lcb_60.jsonl": 60,
    "benchmarks/bfcl_140.jsonl": 140,
    "benchmarks/math_gpqa_100.jsonl": 100,
    "benchmarks/ifeval_541.jsonl": 541,
    "media_prompts/image_10_prompts.jsonl": 10,
    "media_prompts/video_5_prompts.jsonl": 5,
}

BENCHMARK_DIMENSION_FILES: dict[str, str] = {
    "code": "benchmarks/lcb_60.jsonl",
    "tool": "benchmarks/bfcl_140.jsonl",
    "reason": "benchmarks/math_gpqa_100.jsonl",
    "instruct": "benchmarks/ifeval_541.jsonl",
}

KLD_DOMAIN_FILES: dict[str, str] = {
    "en": "kld_corpus/kld_en.txt",
    "zh": "kld_corpus/kld_zh.txt",
    "code": "kld_corpus/kld_code.txt",
    "tool": "kld_corpus/kld_tool.txt",
}

MEDIA_PROMPT_FILES: dict[str, str] = {
    "image": "media_prompts/image_10_prompts.jsonl",
    "video": "media_prompts/video_5_prompts.jsonl",
}

VALID_BENCHMARK_DIMENSIONS: tuple[str, ...] = ("code", "tool", "reason", "instruct")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def count_jsonl_items(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    count = 0
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            items.append(obj)
    return items


def verify_suite_dir(suite_dir: Path | str, *, strict: bool = True) -> dict[str, Any]:
    """Verify all 13 frozen SHA-256 digests and JSONL item counts in `suite_dir`.

    Returns:
        {
            "ok": bool,
            "suite_version": "2.1",
            "checked": int,
            "expected_files": 13,
            "mismatches": list[str],
            "missing": list[str],
            "manifest_sha256": str,
            "item_counts": dict[str, int],
        }
    """
    root = Path(suite_dir).expanduser().resolve()
    missing: list[str] = []
    mismatches: list[str] = []
    item_counts: dict[str, int] = {}
    checked = 0
    manifest_sha256 = ""

    for rel_path, expected_hash in sorted(FROZEN_FILE_SHA256.items()):
        target = root / rel_path
        if not target.is_file():
            missing.append(rel_path)
            continue
        actual_hash = sha256_file(target)
        checked += 1
        if rel_path == "dataset_manifest.json":
            manifest_sha256 = actual_hash
        if actual_hash != expected_hash:
            mismatches.append(
                f"{rel_path}: sha256 mismatch (expected {expected_hash}, got {actual_hash})"
            )
        if rel_path in JSONL_PATH_EXPECTED_COUNTS:
            expected_count = JSONL_PATH_EXPECTED_COUNTS[rel_path]
            actual_count = count_jsonl_items(target)
            item_counts[rel_path] = actual_count
            if actual_count != expected_count:
                mismatches.append(
                    f"{rel_path}: item count mismatch (expected {expected_count}, got {actual_count})"
                )

    if strict:
        ok = (
            checked == len(FROZEN_FILE_SHA256)
            and not missing
            and not mismatches
            and manifest_sha256 == FROZEN_MANIFEST_SHA256
        )
    else:
        ok = checked > 0 and not mismatches

    return {
        "ok": ok,
        "suite_version": SUITE_VERSION,
        "checked": checked,
        "expected_files": len(FROZEN_FILE_SHA256),
        "mismatches": mismatches,
        "missing": missing,
        "manifest_sha256": manifest_sha256,
        "item_counts": item_counts,
    }


def load_benchmark_items(
    suite_dir: Path | str,
    dimensions: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load frozen benchmark items keyed by dimension (`code`, `tool`, `reason`, `instruct`)."""
    root = Path(suite_dir).expanduser().resolve()
    selected = list(VALID_BENCHMARK_DIMENSIONS) if dimensions is None else [str(d).strip().lower() for d in dimensions]
    unknown = [d for d in selected if d not in BENCHMARK_DIMENSION_FILES]
    if unknown:
        raise ValueError(
            f"Unknown benchmark dimension(s): {unknown}. Expected subset of {VALID_BENCHMARK_DIMENSIONS}"
        )

    out: dict[str, list[dict[str, Any]]] = {}
    for dim in selected:
        rel_path = BENCHMARK_DIMENSION_FILES[dim]
        file_path = root / rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing frozen benchmark file for '{dim}': {rel_path}")
        rows = _load_jsonl(file_path)
        for row in rows:
            row.setdefault("dimension", dim)
        out[dim] = rows
    return out


def load_kld_corpus(suite_dir: Path | str) -> dict[str, str]:
    """Load the 4-domain frozen M2M-KLD-16K corpus (`en`, `zh`, `code`, `tool`)."""
    root = Path(suite_dir).expanduser().resolve()
    corpus: dict[str, str] = {}
    for domain, rel_path in KLD_DOMAIN_FILES.items():
        file_path = root / rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing frozen KLD corpus file for '{domain}': {rel_path}")
        corpus[domain] = file_path.read_text(encoding="utf-8")
    return corpus


def load_media_prompts(suite_dir: Path | str, kind: str) -> list[dict[str, Any]]:
    """Load frozen media prompts for `kind` (`'image'` or `'video'`)."""
    norm_kind = str(kind or "").strip().lower()
    if norm_kind not in MEDIA_PROMPT_FILES:
        raise ValueError(f"Unknown media prompt kind '{kind}'. Expected one of {tuple(MEDIA_PROMPT_FILES)}")
    root = Path(suite_dir).expanduser().resolve()
    rel_path = MEDIA_PROMPT_FILES[norm_kind]
    file_path = root / rel_path
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing frozen media prompt file for '{norm_kind}': {rel_path}")
    return _load_jsonl(file_path)


def find_default_suite_dir() -> Path | None:
    """Locate the local frozen `m2m_qsuite_v21` directory using env, cache, or workspace paths."""
    candidates: list[Path] = []

    env_dir = os.environ.get("M2M_QSUITE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    candidates.append(Path.home() / ".cache" / "model2metal" / "datasets" / "m2m_qsuite_v21")

    # Relative lookup across ancestors of this module and CWD (works in main repo & .worktrees/)
    seen_roots: set[Path] = set()
    for anchor in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (anchor, *anchor.parents):
            if parent in seen_roots:
                continue
            seen_roots.add(parent)
            candidates.append(parent / "tools" / "m2m_qsuite_v21")
            candidates.append(parent / "code" / "tools" / "m2m_qsuite_v21")

    for cand in candidates:
        if cand.is_dir() and (cand / "dataset_manifest.json").is_file():
            return cand.resolve()
    return None
