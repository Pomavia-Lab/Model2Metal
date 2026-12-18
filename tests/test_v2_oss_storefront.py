"""Regression tests for Model2Metal v2 OSS Storefront (`README.md`, `README.zh-CN.md`) and 18 Model 4-Section Datasheets."""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_leaderboard as bl  # type: ignore  # noqa: E402
from model2metal.registry import find_repo_root, load_registry  # noqa: E402
from model2metal.roofline import compute_profile_roofline  # noqa: E402
from model2metal.schema import (  # noqa: E402
    FORBIDDEN_INTERNAL_TERMS,
    extract_headline_perf,
)

_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_HTML_ASSET_RE = re.compile(r'\b(?:src|srcset)="([^"]+)"')
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_TOP_H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_HOST_USER_LEAK_RE = re.compile(r"/Users/(?!<(?:user|username)>)[A-Za-z0-9._-]+")


def _strip_fences(md_text: str) -> str:
    return _FENCED_BLOCK_RE.sub("", md_text)


def _github_heading_slug(raw_heading: str) -> str:
    text = raw_heading.strip()
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("`", "").replace("*", "")
    text = text.lower()
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    cleaned = re.sub(r"\s", "-", cleaned)
    return cleaned.strip("-")


def _extract_heading_slugs(md_path: Path) -> set[str]:
    text = _strip_fences(md_path.read_text(encoding="utf-8"))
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


def _assert_valid_svg_file(svg_path: Path) -> None:
    assert svg_path.is_file(), f"Missing canonical SVG datasheet on disk: {svg_path}"
    raw_bytes = svg_path.read_bytes()
    assert 0 < len(raw_bytes) < 30720, f"SVG {svg_path} must be >0 and <30 KB, got {len(raw_bytes)} bytes"
    root = ET.fromstring(raw_bytes.decode("utf-8"))
    assert root.tag.endswith("svg"), f"Expected root <svg> element in {svg_path}, got {root.tag!r}"


def test_top_level_readmes_hero_charts_recruitment_card_and_sync_parity() -> None:
    repo = find_repo_root(REPO_ROOT)
    records = load_registry(repo, include_superseded=False)

    rm_en_path = repo / "README.md"
    rm_zh_path = repo / "README.zh-CN.md"
    assert rm_en_path.is_file() and rm_zh_path.is_file()

    en_txt = rm_en_path.read_text(encoding="utf-8")
    zh_txt = rm_zh_path.read_text(encoding="utf-8")

    # 1. Adaptive vector charts follow the task links and verified sample results
    hero_svgs = (
        "docs/charts/hero-attribution-waterfall-dark.svg",
        "docs/charts/hero-attribution-waterfall-light.svg",
        "docs/charts/hero-silicon-scaling-dark.svg",
        "docs/charts/hero-silicon-scaling-light.svg",
    )
    for rel_svg in hero_svgs:
        _assert_valid_svg_file(repo / rel_svg)

    for name, txt in (("README.md", en_txt), ("README.zh-CN.md", zh_txt)):
        whats_new_idx = txt.index("<!-- M2M:WHATS_NEW:START -->")
        assert txt.index("/mcp/") < whats_new_idx < txt.index("<picture>")
        assert txt.count("issues/new?template=") == 4
        assert "Watch" in txt and "Releases" in txt and "Star" in txt
        assert txt.index("docs/QUICKSTART") < txt.index("<picture>")
        engineering = txt[whats_new_idx:]
        assert engineering.count("<picture>") >= 2, f"{name}: expected 2 <picture> datasheets in technical details"
        assert '(prefers-color-scheme: dark)' in engineering
        assert '(prefers-color-scheme: light)' in engineering
        for rel_svg in hero_svgs:
            assert rel_svg in engineering, f"{name}: missing technical hero SVG {rel_svg}"
        assert "CONTRIBUTING.md" in engineering
        assert "docs/OPTIMIZATION_AND_CERTIFICATION.md" in engineering

    # 2. Prominent Geek Recruitment Card headlines in EN & ZH-CN
    assert (
        "**Have a Faster Metal/GGUF/MLX Recipe? Submit Once → Free 8-Mac Bare-Metal Lab Reproduction & Signed Datasheet**"
        in en_txt
    )
    assert (
        "**有更快的 Metal / GGUF / MLX 调优配方？一次提交 → Pomavia Lab 免费 8+ 档真机裸金属复现与永久署名工程图卡**"
        in zh_txt
    )

    # 3. Auto-sync anchor integrity & structural alignment between EN and ZH-CN
    en_h2 = _TOP_H2_RE.findall(_strip_fences(en_txt))
    zh_h2 = _TOP_H2_RE.findall(_strip_fences(zh_txt))
    assert len(en_h2) == len(zh_h2) >= 8, f"Structural H2 mismatch between EN ({en_h2}) and ZH ({zh_h2})"

    for key in bl.README_SECTION_KEYS:
        assert en_txt.count(f"<!-- M2M:{key}:START -->") == 1
        assert en_txt.count(f"<!-- M2M:{key}:END -->") == 1
        assert zh_txt.count(f"<!-- M2M:{key}:START -->") == 1
        assert zh_txt.count(f"<!-- M2M:{key}:END -->") == 1

    assert bl.inject_readme_sections(en_txt, bl.build_readme_sections(records, "en"), "README.md") == en_txt
    assert bl.inject_readme_sections(zh_txt, bl.build_readme_sections(records, "zh"), "README.zh-CN.md") == zh_txt


def test_all_18_model_datasheets_four_section_structure_and_svg_embeds() -> None:
    repo = find_repo_root(REPO_ROOT)
    records = load_registry(repo, include_superseded=False)
    assert len(records) == 18

    expected_h2 = [
        "1. 30-Second Quickstart",
        "2. Apple Silicon Lab Telemetry Datasheets",
        "3. Cross-Silicon Unified Benchmark & Fidelity Matrix",
        "4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive",
    ]

    for rec in records:
        rm_path = rec.path / "README.md"
        assert rm_path.is_file(), f"Missing model datasheet: {rm_path}"
        txt = rm_path.read_text(encoding="utf-8")
        prose = _strip_fences(txt)

        # Strictly 4 top-level H2 sections in exact Battle-Report order
        h2_titles = _TOP_H2_RE.findall(prose)
        assert h2_titles == expected_h2, f"{rec.slug}: expected 4 standard H2 sections {expected_h2}, got {h2_titles}"

        # Section 1: Quickstart commands & hardware minimum summary
        sec1 = txt.split("## 1. 30-Second Quickstart", 1)[1].split("## 2. Apple Silicon Lab Telemetry Datasheets", 1)[0]
        assert "m2m quickstart" in sec1, f"{rec.slug}: Section 1 missing `m2m quickstart`"
        assert f"m2m deploy {rec.slug}" in sec1, f"{rec.slug}: Section 1 missing `m2m deploy {rec.slug}`"
        assert f"`{rec.min_ram_gb} GB`" in sec1, f"{rec.slug}: Section 1 missing min_ram_gb `{rec.min_ram_gb} GB`"

        # Section 2: Light/Dark <picture> embeds pointing to canonical docs/charts/<slug>/*.svg
        sec2 = txt.split("## 2. Apple Silicon Lab Telemetry Datasheets", 1)[1].split(
            "## 3. Cross-Silicon Unified Benchmark & Fidelity Matrix", 1
        )[0]
        assert sec2.count("<picture>") == 2, f"{rec.slug}: Section 2 must embed 2 <picture> charts"
        expected_rel_svgs = (
            f"../../../docs/charts/{rec.slug}/attribution-waterfall-dark.svg",
            f"../../../docs/charts/{rec.slug}/attribution-waterfall-light.svg",
            f"../../../docs/charts/{rec.slug}/pareto-and-context-dark.svg",
            f"../../../docs/charts/{rec.slug}/pareto-and-context-light.svg",
        )
        for rel_svg in expected_rel_svgs:
            assert rel_svg in sec2, f"{rec.slug}: Section 2 missing SVG path {rel_svg}"
            _assert_valid_svg_file((rm_path.parent / rel_svg).resolve())

        # Section 3: Auto-sync idempotency with build_leaderboard.py
        assert txt.count(bl.MODEL_MATRIX_START) == 1 and txt.count(bl.MODEL_MATRIX_END) == 1
        expected_txt = bl.inject_model_readme_matrix(
            txt,
            bl.render_model_datasheet_matrix(rec),
            rm_path.relative_to(repo).as_posix(),
        )
        assert txt == expected_txt, f"{rec.slug}: Section 3 matrix out of sync with live profiles/meta.yaml"

        # Section 4: Preserved historical micro-architecture mechanisms, patches & negative-result ablations
        sec4 = txt.split("## 4. Micro-Architecture Mechanisms, Patches & Negative-Result Ablation Archive", 1)[1].strip()
        assert len(sec4) >= 180, f"{rec.slug}: Section 4 research archive unexpectedly short ({len(sec4)} chars)"

    # Spot-check key historical research notes & negative ablations preserved in Section 4
    qwen4_s4 = (repo / "models/llm/qwen4-35b-a3b/README.md").read_text(encoding="utf-8").split(
        "## 4. Micro-Architecture Mechanisms", 1
    )[1]
    assert "Sparse QSA + GQA + Per-Layer Embeddings (PLE)" in qwen4_s4
    assert "12.823 GB" in qwen4_s4 and "E-001" in qwen4_s4 and "E-010" in qwen4_s4

    gemma_s4 = (repo / "models/llm/gemma-4-26b-a4b/README.md").read_text(encoding="utf-8").split(
        "## 4. Micro-Architecture Mechanisms", 1
    )[1]
    assert "omlx_kv_roll_fix.py" in gemma_s4 and "omlx_m1_tq_fix.py" in gemma_s4

    h3_s4 = (repo / "models/video/minimax-h3/README.md").read_text(encoding="utf-8").split(
        "## 4. Micro-Architecture Mechanisms", 1
    )[1]
    assert "model2metal.patches.minimax_h3_mps" in h3_s4 and "SolH3SwiGLU" in h3_s4 and "adaln_affine.safetensors" in h3_s4


def test_section3_benchmark_and_fidelity_matrix_accuracy_and_clean_quant_labels() -> None:
    repo = find_repo_root(REPO_ROOT)
    records = load_registry(repo, include_superseded=False)
    by_slug = {r.slug: r for r in records}

    # Verify clean quantization label extraction across all 245 active profiles (0 "—", 0 bare "GGUF")
    for rec in records:
        rm_txt = (rec.path / "README.md").read_text(encoding="utf-8")
        sec3 = rm_txt.split(bl.MODEL_MATRIX_START, 1)[1].split(bl.MODEL_MATRIX_END, 1)[0]

        for p in rec.profiles:
            cq = bl.clean_quant_label(str(p.get("quantization") or ""))
            assert cq not in ("", "—", "GGUF"), f"{rec.slug}/{p['profile_id']}: unclean quant label {cq!r}"
            assert f"`{cq}`" in sec3

            # Relative profile link & Roofline eta%
            pid = p["profile_id"]
            assert f"[`{pid}`](profiles/{pid}.yaml)" in sec3
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            assert f"`{float(rf['primary_pct']):.1f}%`" in sec3

            # Headline metric & bench_spec_version tag
            hp = extract_headline_perf(rec.category, p)
            if rec.category in ("llm", "vlm"):
                assert f"**{float(hp['value']):,.1f}**" in sec3
                assert f"`{hp['spec_badge']}`" in sec3
                if p["metrics"].get("ttft_4k_s") is not None:
                    assert f"`{float(p['metrics']['ttft_4k_s']):.2f}s`" in sec3
            else:
                decimals = 2 if rec.category == "image" else 1
                assert f"**{float(hp['value']):.{decimals}f}s**" in sec3
                assert f"v{hp['spec_version']}`" in sec3

        # Verify quant_quality fidelity table entries from meta.yaml
        qq = rec.meta.get("quant_quality") or {}
        variants = qq.get("variants") or {}
        if isinstance(variants, dict) and variants:
            assert "### 3.2 Quantization & Runtime Fidelity Matrix" in sec3
            for vid in variants:
                assert f"`{vid}`" in sec3
        mods = qq.get("runtime_modifiers") or {}
        if isinstance(mods, dict) and mods:
            for mid in mods:
                assert f"`{mid}`" in sec3

    # Specific regression checks for clean GGUF & MLX quantization labels
    q27_s3 = (by_slug["qwen3.8-27b"].path / "README.md").read_text(encoding="utf-8").split(bl.MODEL_MATRIX_START, 1)[1]
    assert "`GGUF Q8_0`" in q27_s3
    assert "`MLX oQ6 6-bit`" in q27_s3

    q36_s3 = (by_slug["qwen3.6-35b-a3b"].path / "README.md").read_text(encoding="utf-8").split(
        bl.MODEL_MATRIX_START, 1
    )[1]
    assert "`MLX 3-bit`" in q36_s3
    assert "`GGUF UD-Q4_K_XL`" in q36_s3


def test_zero_broken_links_pictures_or_forbidden_terms_across_all_storefront_docs() -> None:
    repo = find_repo_root(REPO_ROOT)
    forbidden_terms = (*FORBIDDEN_INTERNAL_TERMS, "闲鱼", "淘宝", "向日葵", "报销")

    storefront_docs = [
        repo / "README.md",
        repo / "README.zh-CN.md",
        *sorted(repo.glob("models/*/*/README.md")),
    ]
    assert len(storefront_docs) == 20  # 2 top-level READMEs + 18 model datasheets

    for doc_path in storefront_docs:
        raw = doc_path.read_text(encoding="utf-8")
        low = raw.lower()
        rel_doc = doc_path.relative_to(repo).as_posix()

        for term in forbidden_terms:
            assert term.lower() not in low, f"{rel_doc}: contains forbidden internal term {term!r}"

        leaks = _HOST_USER_LEAK_RE.findall(raw)
        assert leaks == [], f"{rel_doc}: leaked concrete macOS /Users/ path(s): {leaks}"

        # 1. Check all Markdown links (including raw non-stripped scan + heading anchors)
        for raw_target in _MD_LINK_RE.findall(raw):
            target = raw_target.strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            rel_part, anchor = target.split("#", 1) if "#" in target else (target, "")
            target_file = (doc_path.parent / rel_part).resolve() if rel_part else doc_path.resolve()
            assert target_file.exists(), f"Broken relative link in {rel_doc}: {raw_target!r} -> {target_file}"
            if anchor and target_file.is_file() and target_file.suffix.lower() == ".md":
                valid_slugs = _extract_heading_slugs(target_file)
                assert anchor in valid_slugs, f"Broken heading anchor #{anchor!r} in {rel_doc} -> {target_file.name}"

        # 2. Check all HTML <img src="..."> and <source srcset="..."> assets
        for asset_rel in _HTML_ASSET_RE.findall(_strip_fences(raw)):
            if asset_rel.startswith(("http://", "https://", "data:")):
                continue
            asset_file = (doc_path.parent / asset_rel).resolve()
            assert asset_file.is_file(), f"Broken HTML image/picture asset in {rel_doc}: {asset_rel!r} -> {asset_file}"
