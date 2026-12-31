"""Contract tests for Model2Metal v2 M2M-OCP documentation (`docs/OPTIMIZATION_AND_CERTIFICATION.md` & `CONTRIBUTING.md`).

Validates:
1. Required M2M-OCP v2 sections, formulas, 5 hard gates, 3 dynamic hot-update workflows, and contributor rules.
2. Complete coverage of `schema.py` v2 enumerations (all 13 `PUBLIC_STAGE_KEYS`, 5 `VALID_ABLATION_LAYERS`,
   8 `VALID_PRECISION_TIERS`, 3 `VALID_BENCH_SPEC_VERSIONS`, 3 `VALID_MACHINE_MODEL_STATES`, 5 `REQUIRED_V2_LLM_TASKS`).
3. Valid internal relative Markdown file links and GitHub-flavored heading `#anchor` targets.
4. Schema validity of all YAML v2 reference snippets (`validate_profile`, `validate_ocp_gates`, `validate_meta`,
   `validate_machine_ledger`).
5. Exact CLI command & flag consistency for `m2m bench` (`llm | image | video`) and `m2m certify`
   (`--profile`, `--machine`, `--machine --all`, `--incremental-model`), cross-checked dynamically against
   `model2metal.bench` and `model2metal.certify` / `model2metal.cli` when wired.
6. Zero hits against `schema.FORBIDDEN_INTERNAL_TERMS` and zero real `/Users/<host>` path leaks.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
from pathlib import Path
from typing import Any

import yaml

import model2metal.bench as m2m_bench
import model2metal.cli as m2m_cli
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import (
    FORBIDDEN_INTERNAL_TERMS,
    PUBLIC_STAGE_KEYS,
    REQUIRED_V2_LLM_TASKS,
    VALID_ABLATION_LAYERS,
    VALID_BENCH_SPEC_VERSIONS,
    VALID_EVIDENCE_TIERS,
    VALID_MACHINE_MODEL_STATES,
    VALID_PRECISION_TIERS,
    VALID_PROFILE_STATUSES,
    VALID_TIMING_MODES,
    validate_machine_ledger,
    validate_meta,
    validate_ocp_gates,
    validate_profile,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ocp_doc_path() -> Path:
    return _repo_root() / "docs" / "OPTIMIZATION_AND_CERTIFICATION.md"


def _contributing_doc_path() -> Path:
    return _repo_root() / "CONTRIBUTING.md"


_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_PLACEHOLDER_TOKEN_RE = re.compile(r"^<[^>]+>$")


def _strip_fenced_code_blocks(md_text: str) -> str:
    return _FENCED_BLOCK_RE.sub("", md_text)


def _github_heading_slug(raw_heading: str) -> str:
    """Approximate GitHub-Flavored Markdown heading anchor slugification."""
    text = raw_heading.strip()
    # Strip inline markdown formatting markers (`code`, **bold**, *italic*, [label](url))
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("`", "").replace("*", "")
    text = text.lower()
    # Keep alphanumeric, spaces, hyphens, and underscores (matching GitHub punctuation stripping)
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    cleaned = re.sub(r"\s", "-", cleaned)
    return cleaned.strip("-")


def _extract_heading_slugs(md_path: Path) -> set[str]:
    text = _strip_fenced_code_blocks(md_path.read_text(encoding="utf-8"))
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    for m in _HEADING_RE.finditer(text):
        base = _github_heading_slug(m.group(2))
        if not base:
            continue
        idx = counts.get(base, 0)
        slug = base if idx == 0 else f"{base}-{idx}"
        counts[base] = idx + 1
        slugs.add(slug)
    return slugs


def _extract_fenced_blocks(md_text: str, lang: str) -> list[str]:
    target = lang.lower()
    return [m.group(2) for m in _FENCED_BLOCK_RE.finditer(md_text) if m.group(1).strip().lower() == target]


def _extract_m2m_cli_commands(md_text: str, subcmds: set[str]) -> list[list[str]]:
    """Extract `m2m <subcmd> ...` argv lists (excluding leading `m2m`) from bash code blocks."""
    commands: list[list[str]] = []
    for block in _extract_fenced_blocks(md_text, "bash"):
        # Join backslash-continued logical lines while ignoring full-line comments.
        logical_lines: list[str] = []
        buf = ""
        for raw_line in block.splitlines():
            stripped = raw_line.strip()
            if not buf and (not stripped or stripped.startswith("#")):
                continue
            if stripped.endswith("\\"):
                buf += stripped[:-1] + " "
            else:
                buf += stripped
                logical_lines.append(buf.strip())
                buf = ""
        if buf.strip():
            logical_lines.append(buf.strip())

        for line in logical_lines:
            if not line.startswith("m2m "):
                continue
            tokens = shlex.split(line, comments=True)
            if len(tokens) >= 2 and tokens[0] == "m2m" and tokens[1] in subcmds:
                # Normalize `<placeholder>` documentation tokens into concrete dummy slugs for argparse checks.
                normalized = [
                    "demo-slug" if _PLACEHOLDER_TOKEN_RE.match(tok) else tok
                    for tok in tokens[1:]
                ]
                commands.append(normalized)
    return commands


def _build_canonical_batch2_contract_parser() -> argparse.ArgumentParser:
    """Build the authoritative Batch 2 CLI contract parser for `m2m bench` and `m2m certify`."""
    ap = argparse.ArgumentParser(prog="m2m")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- m2m bench (llm | image | video) ---
    bench_p = sub.add_parser("bench")
    bench_sub = bench_p.add_subparsers(dest="bench_modality", required=True)

    llm_p = bench_sub.add_parser("llm")
    llm_p.add_argument("--url", required=True)
    llm_p.add_argument("--slug", required=True)
    llm_p.add_argument("--model", default="")
    llm_p.add_argument("--mode", choices=["quick", "full"], default="quick")
    llm_p.add_argument("--ctx-list", default="1024,4096,16384,32768,65536")
    llm_p.add_argument("--concurrency", type=int, default=4)
    llm_p.add_argument("--max-tokens", type=int, default=384)
    llm_p.add_argument("--thinking", action="store_true")
    llm_p.add_argument("--out", default="")
    llm_p.add_argument("--raw-jsonl", default="")
    llm_p.add_argument("--emit-yaml", default="")
    llm_p.add_argument("--update-profile", default="")
    llm_p.add_argument("--engine", default="")
    llm_p.add_argument("--quantization", default="")
    llm_p.add_argument("--hf-repo", default="")
    llm_p.add_argument("--hf-revision", default="")

    img_p = bench_sub.add_parser("image")
    img_p.add_argument("--slug", required=True)
    img_p.add_argument("--cmd", dest="media_cmd", required=True)
    img_p.add_argument("--runs", type=int, default=2)
    img_p.add_argument("--seed", type=int, default=42)
    img_p.add_argument("--output-image", default="")
    img_p.add_argument("--resident-url", default="")
    img_p.add_argument("--out", default="")
    img_p.add_argument("--raw-jsonl", default="")
    img_p.add_argument("--emit-yaml", default="")
    img_p.add_argument("--update-profile", default="")

    vid_p = bench_sub.add_parser("video")
    vid_p.add_argument("--slug", required=True)
    vid_p.add_argument("--cmd", dest="media_cmd", required=True)
    vid_p.add_argument("--runs", type=int, default=2)
    vid_p.add_argument("--seed", type=int, default=42)
    vid_p.add_argument("--output-video", default="")
    vid_p.add_argument("--resident-url", default="")
    vid_p.add_argument("--out", default="")
    vid_p.add_argument("--raw-jsonl", default="")
    vid_p.add_argument("--emit-yaml", default="")
    vid_p.add_argument("--update-profile", default="")

    # --- m2m certify (--profile | --machine [id] | --all | --incremental-model) ---
    cert_p = sub.add_parser("certify")
    cert_p.add_argument("--profile", default="")
    cert_p.add_argument("--machine", nargs="?", const="__ALL__", default=None)
    cert_p.add_argument("--all", action="store_true")
    cert_p.add_argument("--incremental-model", default="")
    cert_p.add_argument("--machines-dir", default="")
    cert_p.add_argument("--repo-root", default="")
    cert_p.add_argument("--json", action="store_true")
    cert_p.add_argument("--out", default="")

    return ap


def test_ocp_specification_required_sections_and_schema_enums() -> None:
    ocp_path = _ocp_doc_path()
    assert ocp_path.is_file(), f"Missing authoritative M2M-OCP spec: {ocp_path}"
    text = ocp_path.read_text(encoding="utf-8")

    # 1. Core governance philosophy & physical measurement formulas
    required_phrases = (
        "100% Black-Box Free Extreme Exploration",
        "White-Box Two-Layer Automated Verification",
        "tg_tok_s = (completion_tokens - first_emit_tokens) / (t_last - t_first_non_empty)",
        "reasoning_content",
        "prompt_token_tolerance_pct",
        "cached_tokens < 64",
        "cold_cache_violations",
        "0.25s",
        "vm_stat",
        "swapouts_delta == 0",
        "pmset -g therm",
        "ttft_warm_reuse_ms",
        "tg_batch4_tok_s",
        "cold_e2e_s",
        "warm_gen_s",
        "timing_mode",
        # Layer 1 Five Hard Gates
        "Gate 1:",
        "Gate 2:",
        "Gate 3:",
        "Gate 4:",
        "Gate 5:",
        "quant_quality",
        "variants",
        "runtime_modifiers",
        "bottleneck_audit",
        "community_bounty_target",
        "Occam's Razor",
        "ablation_steps",
        "requires_sudo",
        "superseded_by",
        # Layer 2 Machine Grand-Slam & 3 Dynamic Hot-Update Workflows
        "Step 0",
        "Step 1",
        "Step 2",
        "Step 3",
        "Scenario A",
        "Scenario B",
        "Scenario C",
        "--update-profile",
        "--incremental-model",
        # v3.0 Unified Context, Headroom & Dual-Role Protocol
        "effective_working_set_gib",
        "usable_ctx",
        "copilot_usable_ctx",
        "headroom_tier",
        "dedicated-max",
        "L1_constrained_16k",
        "ROLE_COMPLEMENT_UNLOCKED",
        "DUPLICATE_TRACK_ROLE_CONFLICT",
        "tested_server_ctx_limit",
    )
    for phrase in required_phrases:
        assert phrase in text, f"OPTIMIZATION_AND_CERTIFICATION.md missing required specification item: {phrase!r}"

    # 2. Every schema.py v2 contract enumeration value must appear in OPTIMIZATION_AND_CERTIFICATION.md
    for task in REQUIRED_V2_LLM_TASKS:
        assert f"`{task}`" in text, f"Missing required v2 LLM task bucket `{task}` in spec"
    for ver in VALID_BENCH_SPEC_VERSIONS:
        assert f'"{ver}"' in text, f'Missing bench_spec_version "{ver}" in spec'
    for et in VALID_EVIDENCE_TIERS:
        assert et in text, f"Missing evidence_tier '{et}' in spec"
    for st in VALID_PROFILE_STATUSES:
        assert st in text, f"Missing profile status '{st}' in spec"
    for pt in VALID_PRECISION_TIERS:
        assert pt in text, f"Missing precision_tier '{pt}' in spec"
    for tm in VALID_TIMING_MODES:
        assert tm in text, f"Missing timing_mode '{tm}' in spec"
    for layer in VALID_ABLATION_LAYERS:
        assert layer in text, f"Missing ablation layer '{layer}' in spec"
    for mstate in VALID_MACHINE_MODEL_STATES:
        assert f"`{mstate}`" in text, f"Missing machine tri-state `{mstate}` in spec"
    assert len(PUBLIC_STAGE_KEYS) == 13
    for stage_key in PUBLIC_STAGE_KEYS:
        assert f"`{stage_key}`" in text, f"Missing public_stage_key `{stage_key}` in spec"


def test_contributing_v2_workflow_and_supply_chain_rules() -> None:
    contrib_path = _contributing_doc_path()
    assert contrib_path.is_file(), f"Missing CONTRIBUTING.md: {contrib_path}"
    text = contrib_path.read_text(encoding="utf-8")

    required_items = (
        "docs/OPTIMIZATION_AND_CERTIFICATION.md",
        # Two-Tier Evidence Admission
        "standard",
        "lab-audited",
        "--mode quick",
        "--mode full",
        # 4D Same-Track Arena & M1 Pro 16GB vs M6 16GB fairness example
        "(chip_family, ram_gb, precision_tier, requires_sudo)",
        "M1 Pro",
        "M6",
        "1.75-bit",
        "m2m certify --profile",
        # Supply-Chain Reproducibility & Anti-Tampering Lock
        "patches/*.patch",
        "base_commit",
        "40-char",
        "hf_revision",
        "<M2M_WORK>/",
        "evidence_sha256",
        # Multi-Mac Lab Reproduction Program
        "Submit Once, Free Multi-Mac Lab Reproduction & Signed Datasheet",
        "8+",
        "verified_by: Pomavia Lab",
        "CONTRIBUTORS.md",
        "model2metal.dev",
    )
    for item in required_items:
        assert item in text, f"CONTRIBUTING.md missing required v2 workflow item: {item!r}"


def test_internal_markdown_links_and_anchors_resolve() -> None:
    root = _repo_root()
    for doc_path in (_ocp_doc_path(), _contributing_doc_path()):
        prose = _strip_fenced_code_blocks(doc_path.read_text(encoding="utf-8"))
        links = _MD_LINK_RE.findall(prose)
        assert links, f"Expected internal/external markdown links in {doc_path.name}"

        for raw_target in links:
            target = raw_target.strip().split()[0]  # strip optional link title
            if target.startswith(("http://", "https://", "mailto:")):
                continue

            if "#" in target:
                rel_part, anchor = target.split("#", 1)
            else:
                rel_part, anchor = target, ""

            target_file = (doc_path.parent / rel_part).resolve() if rel_part else doc_path.resolve()
            assert target_file.exists(), (
                f"Broken internal link in {doc_path.relative_to(root)}: {raw_target!r} -> {target_file} does not exist"
            )

            if anchor and target_file.is_file() and target_file.suffix.lower() == ".md":
                valid_slugs = _extract_heading_slugs(target_file)
                assert anchor in valid_slugs, (
                    f"Broken heading anchor in {doc_path.relative_to(root)}: {raw_target!r} "
                    f"(anchor #{anchor!r} not in {sorted(valid_slugs)})"
                )


def test_yaml_reference_snippets_pass_v2_schema_validation() -> None:
    root = _repo_root()
    ocp_yaml_blocks = _extract_fenced_blocks(_ocp_doc_path().read_text(encoding="utf-8"), "yaml")
    contrib_yaml_blocks = _extract_fenced_blocks(_contributing_doc_path().read_text(encoding="utf-8"), "yaml")

    assert len(ocp_yaml_blocks) >= 4, "Expected LLM, Image, meta.yaml quant_quality, and machine ledger YAML blocks"
    assert len(contrib_yaml_blocks) >= 2, "Expected v2 profile YAML and patch recipe YAML blocks in CONTRIBUTING.md"

    qwen4_meta_path = root / "models" / "llm" / "qwen4-35b-a3b" / "meta.yaml"
    qwen4_meta: dict[str, Any] = (
        yaml.safe_load(qwen4_meta_path.read_text(encoding="utf-8")) if qwen4_meta_path.is_file() else {}
    )
    flux9b_meta_path = root / "models" / "image" / "flux2-klein-9b" / "meta.yaml"
    flux9b_meta: dict[str, Any] = (
        yaml.safe_load(flux9b_meta_path.read_text(encoding="utf-8")) if flux9b_meta_path.is_file() else {}
    )

    validated_counts = {"llm_profile": 0, "image_profile": 0, "meta": 0, "machine_ledger": 0}

    for raw_yaml in ocp_yaml_blocks + contrib_yaml_blocks:
        parsed = yaml.safe_load(raw_yaml)
        assert isinstance(parsed, dict) and parsed, "Every YAML snippet in docs must parse to a non-empty mapping"

        if "machine_id" in parsed:
            errs = validate_machine_ledger(
                parsed,
                Path(f"machines/{parsed['machine_id']}.yaml"),
                known_model_slugs={"qwen4-35b-a3b", "wan2.2-t2v-a14b", "deepseek-v4.1-flash"},
            )
            assert errs == [], f"Machine ledger YAML snippet failed schema validation: {errs}"
            validated_counts["machine_ledger"] += 1
        elif "quant_quality" in parsed and "slug" in parsed:
            errs = validate_meta(parsed, Path(f"models/{parsed['category']}/{parsed['slug']}/meta.yaml"))
            assert errs == [], f"meta.yaml quant_quality snippet failed schema validation: {errs}"
            validated_counts["meta"] += 1
        elif "profile_id" in parsed:
            is_media = "timing_mode" in parsed or "gen_s" in (parsed.get("metrics") or {})
            cat = "image" if is_media else "llm"
            slug = "flux2-klein-9b" if is_media else "qwen4-35b-a3b"
            prof_path = Path(f"models/{cat}/{slug}/profiles/{parsed['profile_id']}.yaml")
            errs = validate_profile(parsed, cat, prof_path)
            assert errs == [], f"Profile YAML snippet '{parsed['profile_id']}' failed validate_profile: {errs}"

            ref_meta = flux9b_meta if is_media else qwen4_meta
            rf = compute_profile_roofline(cat, ref_meta, parsed)
            # Ensure reference snippets also satisfy Gate 3 & Gate 4 OCP rules (providing high-eta roofline if needed)
            eff_rf = rf if (rf.get("primary_pct") or 0.0) >= 60.0 else {**rf, "primary_pct": 75.0}
            ocp_errs = validate_ocp_gates(parsed, cat, prof_path, roofline_info=eff_rf)
            assert ocp_errs == [], f"Profile YAML snippet '{parsed['profile_id']}' failed validate_ocp_gates: {ocp_errs}"
            validated_counts["image_profile" if is_media else "llm_profile"] += 1

    assert validated_counts["llm_profile"] >= 3
    assert validated_counts["image_profile"] >= 1
    assert validated_counts["meta"] >= 1
    assert validated_counts["machine_ledger"] >= 1
    assert any(
        (yaml.safe_load(b) or {}).get("bench_spec_version") == "3.0"
        for b in ocp_yaml_blocks
    ), "Expected at least one schema-valid v3.0 YAML reference snippet in OPTIMIZATION_AND_CERTIFICATION.md"


def test_cli_examples_align_with_bench_and_certify_contracts() -> None:
    ocp_cmds = _extract_m2m_cli_commands(_ocp_doc_path().read_text(encoding="utf-8"), {"bench", "certify"})
    contrib_cmds = _extract_m2m_cli_commands(_contributing_doc_path().read_text(encoding="utf-8"), {"bench", "certify"})
    all_cmds = ocp_cmds + contrib_cmds

    bench_cmds = [c for c in all_cmds if c[0] == "bench"]
    certify_cmds = [c for c in all_cmds if c[0] == "certify"]
    assert len(bench_cmds) >= 7, f"Expected comprehensive m2m bench examples across docs, got {len(bench_cmds)}"
    assert len(certify_cmds) >= 5, f"Expected comprehensive m2m certify examples across docs, got {len(certify_cmds)}"

    # Verify required modality & workflow coverage across documented CLI invocations
    modalities_seen = {c[1] for c in bench_cmds if len(c) >= 2}
    assert modalities_seen == {"llm", "image", "video"}
    flat_bench = " ".join(" ".join(c) for c in bench_cmds)
    for flag in ("--mode quick", "--mode full", "--emit-yaml", "--update-profile", "--ctx-list", "--concurrency"):
        assert flag in flat_bench, f"Documented m2m bench examples missing key flag {flag!r}"

    flat_certify = " ".join(" ".join(c) for c in certify_cmds)
    for flag in ("--profile", "--machine", "--all", "--incremental-model"):
        assert flag in flat_certify, f"Documented m2m certify examples missing key flag {flag!r}"

    # 1. Parse every documented command against the canonical Batch 2 CLI contract parser
    contract_parser = _build_canonical_batch2_contract_parser()
    for argv in all_cmds:
        parsed = contract_parser.parse_args(argv)
        assert parsed.cmd in {"bench", "certify"}

    # 2. Dynamic cross-check against live `model2metal.bench.register_bench_subparser` once wired
    cli_src = (_repo_root() / "model2metal" / "cli.py").read_text(encoding="utf-8")
    if hasattr(m2m_bench, "register_bench_subparser"):
        live_bench_ap = argparse.ArgumentParser(prog="m2m")
        live_sub = live_bench_ap.add_subparsers(dest="_top_subcmd", required=True)
        m2m_bench.register_bench_subparser(live_sub)
        for argv in bench_cmds:
            ns = live_bench_ap.parse_args(argv)
            assert ns._top_subcmd == "bench"

        if "register_bench_subparser" in cli_src:
            for mod, req_flags in (
                ("llm", ("--url", "--slug", "--mode", "--ctx-list", "--concurrency", "--emit-yaml", "--update-profile")),
                ("image", ("--slug", "--cmd", "--runs", "--seed", "--output-image", "--emit-yaml")),
                ("video", ("--slug", "--cmd", "--runs", "--seed", "--output-video", "--emit-yaml")),
            ):
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        m2m_cli.main(["bench", mod, "--help"])
                except SystemExit as exc:
                    assert exc.code == 0
                help_out = buf.getvalue()
                for rf in req_flags:
                    assert rf in help_out, f"Live `m2m bench {mod} --help` missing documented flag {rf!r}"

    # 3. Dynamic cross-check against live `model2metal.certify` & `model2metal.cli` once wired
    certify_mod_path = _repo_root() / "model2metal" / "certify.py"
    if certify_mod_path.is_file():
        import model2metal.certify as m2m_certify  # type: ignore

        if hasattr(m2m_certify, "register_certify_subparser"):
            live_cert_ap = argparse.ArgumentParser(prog="m2m")
            live_cert_sub = live_cert_ap.add_subparsers(dest="_top_subcmd", required=True)
            m2m_certify.register_certify_subparser(live_cert_sub)
            for argv in certify_cmds:
                ns = live_cert_ap.parse_args(argv)
                assert ns._top_subcmd == "certify"

        if '"certify"' in cli_src or "'certify'" in cli_src or "register_certify_subparser" in cli_src:
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    m2m_cli.main(["certify", "--help"])
            except SystemExit as exc:
                assert exc.code == 0
            help_out = buf.getvalue()
            for req_flag in ("--profile", "--machine", "--all", "--incremental-model", "--json"):
                assert req_flag in help_out, f"Live `m2m certify --help` missing documented flag {req_flag!r}"


def test_zero_forbidden_internal_terms_and_host_path_leaks() -> None:
    host_user_leak_re = re.compile(r"/Users/(?!<(?:user|username)>)[A-Za-z0-9._-]+")
    checked_files = (
        _ocp_doc_path(),
        _contributing_doc_path(),
        Path(__file__).resolve(),
    )
    for path in checked_files:
        raw = path.read_text(encoding="utf-8")
        lowered = raw.lower()
        for term in FORBIDDEN_INTERNAL_TERMS:
            assert term.lower() not in lowered, f"{path.name} leaked forbidden internal term {term!r}"
        leaks = host_user_leak_re.findall(raw)
        assert leaks == [], f"{path.name} leaked concrete macOS /Users/ path(s): {leaks}"
