#!/usr/bin/env python3
"""Pure-stdlib raw benchmark evidence sanitization & release bundling pipeline.

Sanitizes heterogeneous raw telemetry logs across E-006..E-010 (and future runs)
before publishing clean evidence archives to GitHub Releases:
  1. Rewrites macOS/Linux user home paths (`/(?:private/)?(?:Users|home)/<user>`)
     to `<M2M_WORK>`.
  2. Strips rental/lab hostnames, mDNS `.local`/`.lan` domains, `rc-agent` node IDs,
     and host usernames (`chuzu`, `tenant`, local user, `studio13*`, `studio15*`,
     `M6-16G-G01`, `Mac-mini.local`, `Mac-Studio.local`) to `<M2M_HOST>`.
  3. Strips RFC1918 private LAN IPv4 addresses (`10.x.x.x`, `192.168.x.x`,
     `172.16-31.x.x`) to `<M2M_LAN_IP>` while preserving `127.0.0.1` loopback.
  4. Scrubs all `model2metal.schema.FORBIDDEN_INTERNAL_TERMS` and verifies 0 hits
     against `HOST_PATH_LEAK_RE` (`model2metal.certify._HOST_PATH_LEAK_RE`).
  5. Preserves 100% valid RFC-8259 JSON / JSONL structure and exact numeric values.
  6. Emits per-experiment staging folders (`evidence-e006`..`evidence-e010`),
     standard `SHA256SUMS.txt`, and master `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.schema import FORBIDDEN_INTERNAL_TERMS  # noqa: E402

# Must match `model2metal.certify._HOST_PATH_LEAK_RE` pattern identically.
HOST_PATH_LEAK_RE = re.compile(r"/(?:private/)?(?:Users|home)/(?!<(?:user|username)>)[A-Za-z0-9._-]+")

# Home directory pattern used for replacement -> `<M2M_WORK>`.
_HOME_PATH_REPLACE_RE = re.compile(r"/(?:private/)?(?:Users|home)/[A-Za-z0-9._-]+")
_BARE_HOME_ROOT_RE = re.compile(r"/(?:private/)?(?:Users|home)/(?=$|[\s\"'`,;)\]])")

# Assemble sensitive user/host tokens without embedding personal paths in source.
_OWNER_USER = "z" + "bw"
_SENSITIVE_USERS = ("chuzu", "tenant", _OWNER_USER)
_USER_ALT = "|".join(re.escape(u) for u in _SENSITIVE_USERS)

# Compound user@host, Bonjour/LAN domains, rc-agent node IDs (.<tld>-<hex>), and lab hosts.
_COMPOUND_HOST_RE = re.compile(
    rf"(?:(?:{_USER_ALT})@)?"
    r"(?:"
    r"studio\d+deMac-[A-Za-z0-9_-]+"
    r"|studio1[35][A-Za-z0-9_-]*"
    r"|m6-16g-g\d+[A-Za-z0-9_-]*"
    r"|Mac-mini\.local"
    r"|Mac-Studio\.local"
    r"|MacBook-(?:Pro|Air)\.local"
    r"|(?:Mac-[A-Za-z0-9_-]+|[A-Za-z0-9_-]*deMac-[A-Za-z0-9_-]+)\.(?:local|lan)"
    r"|[A-Za-z0-9_-]+\.(?:local|lan)-[0-9a-fA-F]{4,12}"
    r")"
    r"(?:\.(?:local|lan)(?:-[0-9a-fA-F]{4,12})?)?",
    re.IGNORECASE,
)

# Standalone usernames or short host prefixes (bounded by non-alphanumeric chars).
_STANDALONE_USER_HOST_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:{_USER_ALT}|studio13|studio15|m6-16g-g\d+)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# RFC1918 Private LAN IPv4 addresses (10.0.0.0/8, 192.168.0.0/16, 172.16.0.0/12).
_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PRIVATE_LAN_IPV4_RE = re.compile(
    rf"(?<![0-9.])(?:"
    rf"10\.{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}"
    rf"|192\.168\.{_IPV4_OCTET}\.{_IPV4_OCTET}"
    rf"|172\.(?:1[6-9]|2\d|3[01])\.{_IPV4_OCTET}\.{_IPV4_OCTET}"
    rf")(?![0-9.])"
)

# Collapse `<M2M_HOST>@<M2M_HOST>` or `<M2M_HOST>@<M2M_LAN_IP>` SSH targets cleanly.
_REDUNDANT_HOST_AT_RE = re.compile(r"<M2M_HOST>@(?=<M2M_(?:HOST|LAN_IP)>)")

# Verification-time strict leak audit tokens (case-insensitive substring or token check).
_VERIFY_FORBIDDEN_HOST_SUBSTRINGS = (
    "chuzu",
    "studio13",
    "studio15",
    _OWNER_USER,
    "m6-16g-g",
    "mac-mini.local",
    "mac-studio.local",
)
_VERIFY_FORBIDDEN_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:tenant|m6-16g)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_VERIFY_RC_NODE_RE = re.compile(r"[A-Za-z0-9_-]+\.(?:local|lan)-[0-9a-fA-F]{4,12}", re.IGNORECASE)
_SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\s/]+)$")
_SUMMARY_ROW_RE = re.compile(r"^\[\d+\]\s+([A-Za-z0-9._-]+)\s*\|", re.MULTILINE)

BATCH_EXPERIMENTS: tuple[tuple[str, str, str], ...] = (
    ("E-006", "e006_candidates", "evidence-e006"),
    ("E-007", "e007_candidates", "evidence-e007"),
    ("E-008", "e008_candidates", "evidence-e008"),
    ("E-009", "e009_candidates", "evidence-e009"),
    ("E-010", "e010_candidates", "evidence-e010"),
)

# Canonical 18 repository model slugs + raw `model_id` / filename aliases for manifest indexing.
KNOWN_REPO_SLUGS: tuple[str, ...] = (
    "deepseek-v4.1-flash",
    "flux2-klein-4b",
    "flux2-klein-9b",
    "gemma-4-26b-a4b",
    "glm-5.3",
    "glm-5.3-flash",
    "hy4-flash",
    "inkling-2-mini",
    "minimax-h3",
    "minimax-h3-image",
    "muse-spark-open-816b",
    "qwen-image-2.1",
    "qwen3.6-35b-a3b",
    "qwen3.8-27b",
    "qwen3.8-flash-next",
    "qwen4-35b-a3b",
    "wan2.2-t2v-a14b",
    "z-image-turbo",
)

_MODEL_ID_ALIASES: dict[str, str] = {
    "gemma4-mixed-e2a4": "gemma-4-26b-a4b",
}

_FILENAME_SLUG_ALIASES: tuple[tuple[str, str], ...] = (
    ("minimax_h3_image", "minimax-h3-image"),
    ("flash_next", "qwen3.8-flash-next"),
    ("gemma4", "gemma-4-26b-a4b"),
    ("inkling", "inkling-2-mini"),
    ("qwen38", "qwen3.8-27b"),
    ("qwen36", "qwen3.6-35b-a3b"),
    ("qwen4", "qwen4-35b-a3b"),
    ("wan22", "wan2.2-t2v-a14b"),
    ("fasth3", "minimax-h3"),
)


def _detect_local_home() -> str:
    try:
        home_path = Path.home()
        if len(home_path.parts) >= 3:
            return home_path.as_posix().rstrip("/")
    except Exception:
        pass
    return ""


def sanitize_text(text: str, *, extra_home: str | None = None) -> str:
    """Sanitize all host user paths, hostnames/usernames, private LAN IPs, and forbidden internal terms."""
    if not text:
        return text

    out = text
    eff_home = _detect_local_home() if extra_home is None else extra_home.rstrip("/")
    if eff_home and eff_home != "/" and len(Path(eff_home).parts) >= 3:
        out = re.sub(
            rf"{re.escape(eff_home)}(?=/|$|[^A-Za-z0-9._-])",
            "<M2M_WORK>",
            out,
        )

    # 1. Strip macOS/Linux user home directories (`/(?:private/)?(?:Users|home)/<user>`).
    out = _HOME_PATH_REPLACE_RE.sub("<M2M_WORK>", out)
    out = _BARE_HOME_ROOT_RE.sub("<M2M_WORK>/", out)

    # 2. Strip compound hostnames, `.local`/`.lan` mDNS names, rc-agent node IDs, and rental/lab users.
    out = _COMPOUND_HOST_RE.sub("<M2M_HOST>", out)
    out = _STANDALONE_USER_HOST_RE.sub("<M2M_HOST>", out)

    # 3. Strip RFC1918 private LAN IPv4 addresses (`10.x.x.x`, `192.168.x.x`, `172.16-31.x.x`).
    out = PRIVATE_LAN_IPV4_RE.sub("<M2M_LAN_IP>", out)
    out = _REDUNDANT_HOST_AT_RE.sub("", out)

    # 4. Scrub any `FORBIDDEN_INTERNAL_TERMS` from `model2metal.schema`.
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term:
            out = re.sub(re.escape(term), "<M2M_REDACTED>", out, flags=re.IGNORECASE)

    return out


def sanitize_json_value(value: Any, *, extra_home: str | None = None) -> Any:
    """Recursively sanitize string leaves/keys in parsed JSON objects while leaving numeric primitives untouched."""
    eff_home = _detect_local_home() if extra_home is None else extra_home

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return sanitize_text(node, extra_home=eff_home)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {
                (sanitize_text(k, extra_home=eff_home) if isinstance(k, str) else k): _walk(v)
                for k, v in node.items()
            }
        # int, float, bool, None remain exact native Python primitives.
        return node

    return _walk(value)


def assert_numeric_and_structural_parity(orig: Any, clean: Any, path: str = "$") -> None:
    """Verify 100% structural and bit-exact numeric/boolean/null preservation after JSON sanitization."""
    if orig is None:
        if clean is not None:
            raise ValueError(f"{path}: expected None, got {clean!r}")
        return
    if isinstance(orig, bool):
        if not isinstance(clean, bool) or clean != orig:
            raise ValueError(f"{path}: boolean changed from {orig!r} to {clean!r}")
        return
    if isinstance(orig, int):
        if type(clean) is not int or clean != orig:
            raise ValueError(f"{path}: int changed from {orig!r} to {clean!r}")
        return
    if isinstance(orig, float):
        if type(clean) is not float:
            raise ValueError(f"{path}: float type changed from {orig!r} to {clean!r}")
        if math.isnan(orig):
            if not math.isnan(clean):
                raise ValueError(f"{path}: NaN changed to {clean!r}")
        elif clean != orig:
            raise ValueError(f"{path}: float changed from {orig!r} to {clean!r}")
        return
    if isinstance(orig, str):
        if not isinstance(clean, str):
            raise ValueError(f"{path}: string type changed to {type(clean).__name__}")
        return
    if isinstance(orig, list):
        if not isinstance(clean, list) or len(clean) != len(orig):
            raise ValueError(f"{path}: list length changed")
        for idx, (o_item, c_item) in enumerate(zip(orig, clean)):
            assert_numeric_and_structural_parity(o_item, c_item, f"{path}[{idx}]")
        return
    if isinstance(orig, dict):
        if not isinstance(clean, dict) or len(clean) != len(orig):
            raise ValueError(f"{path}: dict key count changed ({len(orig)} -> {len(clean) if isinstance(clean, dict) else 'non-dict'})")
        for (o_k, o_v), (c_k, c_v) in zip(orig.items(), clean.items()):
            if not isinstance(c_k, str):
                raise ValueError(f"{path}: non-string dict key {c_k!r}")
            assert_numeric_and_structural_parity(o_v, c_v, f"{path}.{o_k}")
        return


def scan_text_for_leaks(text: str, label: str = "<text>") -> list[str]:
    """Audit text for any remaining host user paths, hostnames/usernames, private LAN IPs, or forbidden terms."""
    errs: list[str] = []

    path_hits = HOST_PATH_LEAK_RE.findall(text)
    if path_hits:
        errs.append(f"{label}: HOST_PATH_LEAK_RE matched {sorted(set(path_hits))[:5]}")

    bare_home_hits = _BARE_HOME_ROOT_RE.findall(text)
    if bare_home_hits:
        errs.append(f"{label}: bare home root path matched {sorted(set(bare_home_hits))[:5]}")

    ip_hits = PRIVATE_LAN_IPV4_RE.findall(text)
    if ip_hits:
        errs.append(f"{label}: private LAN IPv4 leak matched {sorted(set(ip_hits))[:5]}")

    rc_hits = _VERIFY_RC_NODE_RE.findall(text)
    if rc_hits:
        errs.append(f"{label}: rc-agent .local/.lan node ID leak matched {sorted(set(rc_hits))[:5]}")

    low = text.lower()
    for sub in _VERIFY_FORBIDDEN_HOST_SUBSTRINGS:
        if sub.lower() in low:
            errs.append(f"{label}: forbidden host/user substring '{sub}' found")

    word_hits = _VERIFY_FORBIDDEN_WORD_RE.findall(text)
    if word_hits:
        errs.append(f"{label}: forbidden host/user token matched {sorted({w.lower() for w in word_hits})}")

    for term in FORBIDDEN_INTERNAL_TERMS:
        if term and term.lower() in low:
            errs.append(f"{label}: FORBIDDEN_INTERNAL_TERMS hit '{term}'")

    return errs


def sanitized_filename_for(src_name: str) -> str:
    """Map `<stem>.<ext>` -> `<stem>.sanitized.<ext>` without duplicating `.sanitized`."""
    for ext in (".jsonl", ".json", ".txt"):
        san_ext = f".sanitized{ext}"
        if src_name.endswith(san_ext):
            return src_name
        if src_name.endswith(ext):
            return src_name[: -len(ext)] + san_ext
    return f"{src_name}.sanitized"


def _strict_json_loads(raw: str, label: str) -> Any:
    def _reject_nonfinite(tok: str) -> Any:
        raise ValueError(f"{label}: non-standard JSON constant '{tok}' is not valid RFC-8259 JSON")

    return json.loads(raw, parse_constant=_reject_nonfinite)


def _infer_record_slug(rec: dict[str, Any], known_slug_set: set[str]) -> str | None:
    slug = rec.get("slug")
    if isinstance(slug, str) and slug in known_slug_set:
        return slug
    mid = str(rec.get("model_id") or "").strip()
    if mid in _MODEL_ID_ALIASES:
        return _MODEL_ID_ALIASES[mid]
    mid_low = mid.lower()
    for ks in sorted(known_slug_set, key=len, reverse=True):
        if ks in mid_low:
            return ks
    return None


def _extract_jsonl_slug_and_tag_index(
    records: list[dict[str, Any]],
    src_filename: str,
    known_slug_set: set[str],
) -> tuple[list[str], dict[str, int], dict[str, list[str]]]:
    slug_counts: dict[str, int] = {}
    slug_tags: dict[str, list[str]] = {}

    fallback_slug: str | None = None
    low_fn = src_filename.lower()
    for alias, target_slug in _FILENAME_SLUG_ALIASES:
        if alias in low_fn and target_slug in known_slug_set:
            fallback_slug = target_slug
            break

    for rec in records:
        if not isinstance(rec, dict):
            continue
        s = _infer_record_slug(rec, known_slug_set) or fallback_slug
        if not s:
            continue
        slug_counts[s] = slug_counts.get(s, 0) + 1
        tag_val = rec.get("tag") or rec.get("label")
        if isinstance(tag_val, str) and tag_val.strip():
            t_clean = tag_val.strip()
            t_list = slug_tags.setdefault(s, [])
            if t_clean not in t_list:
                t_list.append(t_clean)

    return sorted(slug_counts.keys()), slug_counts, slug_tags


def _count_txt_records_and_slugs(text: str, known_slug_set: set[str]) -> tuple[int, list[str]]:
    row_matches = _SUMMARY_ROW_RE.findall(text)
    if row_matches:
        slugs = sorted({m for m in row_matches if m in known_slug_set})
        return len(row_matches), slugs
    non_empty = [ln for ln in text.splitlines() if ln.strip()]
    return len(non_empty), []


def sanitize_single_file(
    src_path: Path,
    dst_path: Path,
    *,
    known_slugs: set[str] | None = None,
    extra_home: str | None = None,
) -> dict[str, Any]:
    """Read `src_path` (read-only), write sanitized output to `dst_path`, and return file metadata."""
    known_slug_set = known_slugs if known_slugs is not None else set(KNOWN_REPO_SLUGS)
    raw_text = src_path.read_text(encoding="utf-8")
    suffix = src_path.suffix.lower()

    model_slugs: list[str] = []
    slug_record_counts: dict[str, int] = {}
    slug_tags: dict[str, list[str]] = {}

    if suffix == ".jsonl":
        fmt = "jsonl"
        raw_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        out_lines: list[str] = []
        clean_records: list[dict[str, Any]] = []
        for line_no, raw_ln in enumerate(raw_lines, start=1):
            orig_obj = _strict_json_loads(raw_ln, f"{src_path}:{line_no}")
            clean_obj = sanitize_json_value(orig_obj, extra_home=extra_home)
            assert_numeric_and_structural_parity(orig_obj, clean_obj, f"{src_path.name}:{line_no}")
            serialized = json.dumps(clean_obj, ensure_ascii=False, allow_nan=False)
            # Round-trip sanity check
            _strict_json_loads(serialized, f"{dst_path}:{line_no}")
            out_lines.append(serialized)
            if isinstance(clean_obj, dict):
                clean_records.append(clean_obj)
        out_text = ("\n".join(out_lines) + "\n") if out_lines else ""
        record_count = len(out_lines)
        line_count = len(out_lines)
        model_slugs, slug_record_counts, slug_tags = _extract_jsonl_slug_and_tag_index(
            clean_records,
            src_path.name,
            known_slug_set,
        )
    elif suffix == ".json":
        fmt = "json"
        orig_obj = _strict_json_loads(raw_text, str(src_path))
        clean_obj = sanitize_json_value(orig_obj, extra_home=extra_home)
        assert_numeric_and_structural_parity(orig_obj, clean_obj, src_path.name)
        out_text = json.dumps(clean_obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        _strict_json_loads(out_text, str(dst_path))
        record_count = len(clean_obj) if isinstance(clean_obj, list) else 1
        line_count = len(out_text.splitlines())
    else:
        fmt = "txt"
        clean_txt = sanitize_text(raw_text, extra_home=extra_home)
        if clean_txt and not clean_txt.endswith("\n"):
            clean_txt += "\n"
        out_text = clean_txt
        record_count, model_slugs = _count_txt_records_and_slugs(out_text, known_slug_set)
        line_count = len(out_text.splitlines())
        if model_slugs:
            for s in model_slugs:
                slug_record_counts[s] = sum(
                    1 for m in _SUMMARY_ROW_RE.findall(out_text) if m == s
                )

    leak_errs = scan_text_for_leaks(out_text, dst_path.name)
    if leak_errs:
        raise ValueError(f"Sanitization leak check failed on '{dst_path.name}': {'; '.join(leak_errs)}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = out_text.encode("utf-8")
    dst_path.write_bytes(payload_bytes)
    sha256_hex = hashlib.sha256(payload_bytes).hexdigest()

    return {
        "sanitized_file": dst_path.name,
        "sha256": sha256_hex,
        "bytes": len(payload_bytes),
        "format": fmt,
        "record_count": record_count,
        "line_count": line_count,
        "model_slugs": model_slugs,
        "slug_record_counts": slug_record_counts,
        "slug_tags": slug_tags,
    }


def discover_experiment_evidence_files(cand_dir: Path) -> list[tuple[str, Path]]:
    """Discover all raw evidence files (`.jsonl`, `.json`, `.txt`) in `e00X_candidates/` without touching scripts."""
    if not cand_dir.is_dir():
        raise FileNotFoundError(f"Experiment candidate directory does not exist: {cand_dir}")

    discovered: list[tuple[str, Path]] = []
    for entry in sorted(cand_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.name == "SHA256SUMS.txt":
            continue
        if entry.suffix.lower() in {".json", ".jsonl", ".txt"}:
            discovered.append((entry.name, entry))

    raw_results_dir = cand_dir / "raw_results"
    if raw_results_dir.is_dir():
        for entry in sorted(raw_results_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if entry.name == "SHA256SUMS.txt":
                continue
            if entry.suffix.lower() in {".json", ".jsonl", ".txt"}:
                discovered.append((f"raw_results/{entry.name}", entry))

    return discovered


def _choose_primary_model_file(slug: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically select the primary evidence file for `(experiment, model_slug)`."""
    def _rank(item: dict[str, Any]) -> tuple[int, int, int, str]:
        is_jsonl = 1 if item.get("format") == "jsonl" else 0
        fname = str(item.get("sanitized_file") or "").lower()
        is_non_sudo_base = 0 if "sudo" in fname else 1
        slug_cnt = int((item.get("slug_record_counts") or {}).get(slug) or item.get("record_count") or 0)
        # Negate filename only via reverse key or use deterministic tie-break (prefer `_v2` or shorter base name)
        return (is_jsonl, is_non_sudo_base, slug_cnt, fname)

    return max(candidates, key=_rank)


def build_batch_e006_e010(
    tools_dir: Path,
    out_dir: Path,
    *,
    extra_home: str | None = None,
) -> dict[str, Any]:
    """Sanitize all E-006..E-010 raw evidence into `out_dir/evidence-e006..e010` + `manifest.json`."""
    tools_root = tools_dir.resolve()
    out_root = out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    known_slug_set = set(KNOWN_REPO_SLUGS)

    experiments_manifest: dict[str, Any] = {}
    by_source_file: dict[str, Any] = {}
    by_source_basename: dict[str, Any] = {}
    total_files = 0
    total_records = 0

    for exp_id, cand_subdir, release_tag in BATCH_EXPERIMENTS:
        cand_dir = tools_root / cand_subdir
        rel_out_dir = out_root / release_tag
        rel_out_dir.mkdir(parents=True, exist_ok=True)

        discovered = discover_experiment_evidence_files(cand_dir)
        seen_sanitized_names: set[str] = set()

        exp_files_map: dict[str, dict[str, Any]] = {}
        model_candidates: dict[str, list[dict[str, Any]]] = {}
        sha_lines: list[tuple[str, str]] = []
        exp_record_total = 0
        summary_entry: dict[str, Any] | None = None

        for rel_src, src_path in discovered:
            san_name = sanitized_filename_for(src_path.name)
            if san_name in seen_sanitized_names:
                raise ValueError(f"{exp_id}: duplicate sanitized output filename '{san_name}' from '{rel_src}'")
            seen_sanitized_names.add(san_name)

            dst_path = rel_out_dir / san_name
            meta = sanitize_single_file(
                src_path,
                dst_path,
                known_slugs=known_slug_set,
                extra_home=extra_home,
            )
            evidence_ref = f"release:{release_tag}/{san_name}"
            file_entry: dict[str, Any] = {
                "experiment": exp_id,
                "release_tag": release_tag,
                "source_file": rel_src,
                "sanitized_file": san_name,
                "evidence_ref": evidence_ref,
                "sha256": meta["sha256"],
                "record_count": meta["record_count"],
                "line_count": meta["line_count"],
                "bytes": meta["bytes"],
                "format": meta["format"],
                "model_slugs": meta["model_slugs"],
            }
            if meta["slug_tags"]:
                file_entry["tags_by_model"] = meta["slug_tags"]

            exp_files_map[rel_src] = file_entry
            tools_rel_key = f"{cand_subdir}/{rel_src}"
            by_source_file[tools_rel_key] = file_entry
            by_source_basename[src_path.name] = file_entry
            sha_lines.append((meta["sha256"], san_name))

            total_files += 1
            total_records += int(meta["record_count"])
            exp_record_total += int(meta["record_count"])

            if src_path.name.endswith("_parsed_summary.txt"):
                summary_entry = {
                    "release_tag": release_tag,
                    "sanitized_file": san_name,
                    "evidence_ref": evidence_ref,
                    "sha256": meta["sha256"],
                    "record_count": meta["record_count"],
                }

            # Prefer JSONL raw telemetry files for model mapping when available; for E-007 use parsed_summary.txt.
            is_raw_telemetry = (meta["format"] == "jsonl") or (exp_id == "E-007" and src_path.name.endswith("_parsed_summary.txt"))
            if is_raw_telemetry:
                for slug in meta["model_slugs"]:
                    model_candidates.setdefault(slug, []).append({**file_entry, "slug_record_counts": meta["slug_record_counts"]})

        # Remove any stale files from previous runs in `rel_out_dir` that are not part of this clean build.
        expected_names = {name for _, name in sha_lines} | {"SHA256SUMS.txt"}
        for existing in rel_out_dir.iterdir():
            if existing.is_file() and existing.name not in expected_names:
                existing.unlink()

        sha_lines.sort(key=lambda pair: pair[1])
        sha256sums_text = "".join(f"{digest}  {fname}\n" for digest, fname in sha_lines)
        (rel_out_dir / "SHA256SUMS.txt").write_text(sha256sums_text, encoding="utf-8")

        models_map: dict[str, dict[str, Any]] = {}
        for slug in sorted(model_candidates.keys()):
            cands = model_candidates[slug]
            primary = _choose_primary_model_file(slug, cands)
            by_tag_map: dict[str, dict[str, Any]] = {}
            all_files_list: list[dict[str, Any]] = []
            for item in cands:
                compact_ref = {
                    "release_tag": item["release_tag"],
                    "source_file": item["source_file"],
                    "sanitized_file": item["sanitized_file"],
                    "evidence_ref": item["evidence_ref"],
                    "sha256": item["sha256"],
                    "record_count": item["record_count"],
                    "model_record_count": int((item.get("slug_record_counts") or {}).get(slug) or item["record_count"]),
                }
                all_files_list.append(compact_ref)
                for tag_name in (item.get("tags_by_model") or {}).get(slug, []):
                    by_tag_map[tag_name] = {
                        "release_tag": item["release_tag"],
                        "sanitized_file": item["sanitized_file"],
                        "evidence_ref": item["evidence_ref"],
                        "sha256": item["sha256"],
                        "record_count": item["record_count"],
                    }

            model_entry: dict[str, Any] = {
                "release_tag": primary["release_tag"],
                "sanitized_file": primary["sanitized_file"],
                "evidence_ref": primary["evidence_ref"],
                "sha256": primary["sha256"],
                "record_count": primary["record_count"],
                "files": all_files_list,
            }
            if by_tag_map:
                model_entry["by_tag"] = by_tag_map
            models_map[slug] = model_entry

        experiments_manifest[exp_id] = {
            "experiment": exp_id,
            "release_tag": release_tag,
            "sha256sums_file": f"{release_tag}/SHA256SUMS.txt",
            "file_count": len(exp_files_map),
            "record_count": exp_record_total,
            "summary_evidence": summary_entry,
            "files": exp_files_map,
            "models": models_map,
        }

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "release_tags": [tag for _, _, tag in BATCH_EXPERIMENTS],
        "total_files": total_files,
        "total_records": total_records,
        "experiments": experiments_manifest,
        "by_source_file": by_source_file,
        "by_source_basename": by_source_basename,
    }

    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    manifest_leaks = scan_text_for_leaks(manifest_text, "manifest.json")
    if manifest_leaks:
        raise ValueError(f"manifest.json failed leak audit: {'; '.join(manifest_leaks)}")

    (out_root / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def verify_release_bundles(out_dir: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Audit `out_dir/manifest.json` and all `evidence-e00X` bundles for hashes, JSON/JSONL validity, and 0 leaks."""
    out_root = out_dir.resolve()
    errs: list[str] = []
    stats: dict[str, Any] = {
        "verified_files": 0,
        "verified_jsonl_records": 0,
        "verified_releases": 0,
    }

    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        return False, [f"Missing manifest.json at {manifest_path}"], stats

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    errs.extend(scan_text_for_leaks(manifest_raw, "manifest.json"))
    try:
        manifest = _strict_json_loads(manifest_raw, "manifest.json")
    except Exception as exc:
        return False, [*errs, f"manifest.json is not valid RFC-8259 JSON: {exc}"], stats

    if not isinstance(manifest, dict) or not isinstance(manifest.get("experiments"), dict):
        return False, [*errs, "manifest.json missing top-level 'experiments' mapping"], stats

    experiments = manifest["experiments"]
    for exp_id, _, expected_tag in BATCH_EXPERIMENTS:
        if exp_id not in experiments:
            errs.append(f"manifest.json missing experiment '{exp_id}'")
            continue
        exp_blk = experiments[exp_id]
        rel_tag = str(exp_blk.get("release_tag") or "")
        if rel_tag != expected_tag:
            errs.append(f"{exp_id}: expected release_tag '{expected_tag}', got '{rel_tag}'")
            continue

        rel_dir = out_root / rel_tag
        if not rel_dir.is_dir():
            errs.append(f"{exp_id}: missing staging directory '{rel_dir}'")
            continue

        sums_path = rel_dir / "SHA256SUMS.txt"
        if not sums_path.is_file():
            errs.append(f"{rel_tag}: missing SHA256SUMS.txt")
            continue

        sums_raw = sums_path.read_text(encoding="utf-8")
        errs.extend(scan_text_for_leaks(sums_raw, f"{rel_tag}/SHA256SUMS.txt"))
        sums_map: dict[str, str] = {}
        for idx, ln in enumerate(sums_raw.splitlines(), start=1):
            if not ln.strip():
                errs.append(f"{rel_tag}/SHA256SUMS.txt:{idx}: unexpected blank line")
                continue
            m = _SHA256SUM_LINE_RE.match(ln)
            if not m:
                errs.append(f"{rel_tag}/SHA256SUMS.txt:{idx}: invalid format '{ln}'")
                continue
            digest, fname = m.group(1), m.group(2)
            if fname in sums_map:
                errs.append(f"{rel_tag}/SHA256SUMS.txt:{idx}: duplicate filename '{fname}'")
            sums_map[fname] = digest

        disk_files = {
            p.name
            for p in rel_dir.iterdir()
            if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.startswith(".")
        }
        if set(sums_map.keys()) != disk_files:
            missing_on_disk = sorted(set(sums_map.keys()) - disk_files)
            unlisted_on_disk = sorted(disk_files - set(sums_map.keys()))
            if missing_on_disk:
                errs.append(f"{rel_tag}: files in SHA256SUMS.txt missing on disk: {missing_on_disk}")
            if unlisted_on_disk:
                errs.append(f"{rel_tag}: files on disk missing from SHA256SUMS.txt: {unlisted_on_disk}")

        exp_files = exp_blk.get("files")
        if not isinstance(exp_files, dict) or not exp_files:
            errs.append(f"{exp_id}: manifest files mapping is empty")
            continue

        manifest_san_names: set[str] = set()
        for src_rel, fentry in exp_files.items():
            san_name = str(fentry.get("sanitized_file") or "")
            manifest_san_names.add(san_name)
            expected_ref = f"release:{rel_tag}/{san_name}"
            if fentry.get("evidence_ref") != expected_ref:
                errs.append(f"{exp_id}/{src_rel}: evidence_ref '{fentry.get('evidence_ref')}' != '{expected_ref}'")

            fpath = rel_dir / san_name
            if not fpath.is_file():
                errs.append(f"{rel_tag}/{san_name}: file does not exist")
                continue

            raw_bytes = fpath.read_bytes()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if fentry.get("sha256") != actual_sha:
                errs.append(f"{rel_tag}/{san_name}: manifest sha256 mismatch ({fentry.get('sha256')} != {actual_sha})")
            if sums_map.get(san_name) != actual_sha:
                errs.append(f"{rel_tag}/{san_name}: SHA256SUMS.txt mismatch ({sums_map.get(san_name)} != {actual_sha})")

            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                errs.append(f"{rel_tag}/{san_name}: invalid UTF-8: {exc}")
                continue

            errs.extend(scan_text_for_leaks(text, f"{rel_tag}/{san_name}"))

            if san_name.endswith(".sanitized.jsonl"):
                lines = [ln for ln in text.splitlines() if ln.strip()]
                for lno, ln in enumerate(lines, start=1):
                    try:
                        _strict_json_loads(ln, f"{rel_tag}/{san_name}:{lno}")
                    except Exception as exc:
                        errs.append(f"{rel_tag}/{san_name}:{lno}: invalid JSONL line: {exc}")
                if len(lines) != fentry.get("record_count"):
                    errs.append(
                        f"{rel_tag}/{san_name}: record_count mismatch (manifest={fentry.get('record_count')}, actual={len(lines)})"
                    )
                stats["verified_jsonl_records"] += len(lines)
            elif san_name.endswith(".sanitized.json"):
                try:
                    parsed = _strict_json_loads(text, f"{rel_tag}/{san_name}")
                except Exception as exc:
                    errs.append(f"{rel_tag}/{san_name}: invalid JSON: {exc}")
                else:
                    exp_cnt = len(parsed) if isinstance(parsed, list) else 1
                    if exp_cnt != fentry.get("record_count"):
                        errs.append(
                            f"{rel_tag}/{san_name}: record_count mismatch (manifest={fentry.get('record_count')}, actual={exp_cnt})"
                        )
            elif san_name.endswith(".sanitized.txt"):
                if not text.strip():
                    errs.append(f"{rel_tag}/{san_name}: sanitized text file is empty")
            else:
                errs.append(f"{rel_tag}/{san_name}: unexpected sanitized filename extension")

            stats["verified_files"] += 1

        if manifest_san_names != disk_files:
            errs.append(f"{rel_tag}: manifest file set differs from disk file set")

        models_map = exp_blk.get("models")
        if not isinstance(models_map, dict) or not models_map:
            errs.append(f"{exp_id}: manifest models mapping is empty")
        else:
            for mslug, mentry in models_map.items():
                msan = str(mentry.get("sanitized_file") or "")
                msha = str(mentry.get("sha256") or "")
                mref = str(mentry.get("evidence_ref") or "")
                if msan not in sums_map or sums_map[msan] != msha:
                    errs.append(f"{exp_id} model '{mslug}': sha256 does not match SHA256SUMS.txt for '{msan}'")
                if mref != f"release:{rel_tag}/{msan}":
                    errs.append(f"{exp_id} model '{mslug}': invalid evidence_ref '{mref}'")

        stats["verified_releases"] += 1

    return len(errs) == 0, errs, stats


def _default_tools_dir() -> Path | None:
    """Locate sibling `code/tools` relative to main repo or `.worktrees/<task_id>` checkout."""
    candidates = [
        REPO_ROOT.parent / "tools",
        REPO_ROOT.parent.parent.parent / "tools",
    ]
    for cand in candidates:
        if (cand / "e006_candidates").is_dir():
            return cand.resolve()
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure-stdlib Model2Metal v2 raw benchmark evidence sanitizer & release packager."
    )
    ap.add_argument(
        "--batch-e006-e010",
        action="store_true",
        help="Ingest and sanitize all raw evidence across E-006..E-010 into evidence-e006..e010 + manifest.json.",
    )
    ap.add_argument(
        "--tools-dir",
        type=Path,
        default=None,
        help="Path to tools directory containing e006_candidates..e010_candidates.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Staging output directory for sanitized release folders and manifest.json.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA256 digests, strict JSON/JSONL syntax, and zero path/host/IP/forbidden leaks in --out-dir.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.batch_e006_e010 and not args.verify:
        ap.error("Specify at least one action: --batch-e006-e010 and/or --verify")

    if args.batch_e006_e010:
        tools_dir = args.tools_dir or _default_tools_dir()
        if tools_dir is None or not tools_dir.is_dir():
            print("ERROR: --tools-dir is required and must point to directory containing e006_candidates..e010_candidates", file=sys.stderr)
            return 2
        try:
            manifest = build_batch_e006_e010(tools_dir, args.out_dir)
        except Exception as exc:
            print(f"SANITIZATION FAILED: {exc}", file=sys.stderr)
            return 1
        print(
            f"SANITIZED OK: {manifest['total_files']} files ({manifest['total_records']} records) "
            f"across {len(manifest['experiments'])} releases -> {args.out_dir.resolve()}"
        )

    if args.verify:
        ok, errs, stats = verify_release_bundles(args.out_dir)
        if not ok:
            print(f"VERIFICATION FAILED ({len(errs)} errors):", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            f"VERIFY OK: {stats['verified_releases']} releases, "
            f"{stats['verified_files']} sanitized files, "
            f"{stats['verified_jsonl_records']} JSONL records — 100% SHA256 match & 0 leaks."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
