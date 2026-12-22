"""Tests for GitHub-to-model2metal.dev outbound UTM attribution links and safety rules."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_leaderboard as bl  # type: ignore  # noqa: E402

_URL_RE = re.compile(r"https?://(?:www\.)?model2metal\.dev[^\s)\]>\"'`]*", re.IGNORECASE)
_UTM_VAL_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")

_MACHINE_PREFIXES = (
    "/quickstart.sh",
    "/api/",
    "/_auth/",
    "/_t/",
    "/llms",
    "/sitemap.xml",
    "/robots.txt",
)
_MACHINE_SUFFIXES = (
    ".sh",
    ".json",
    ".xml",
    ".txt",
    ".md",
    ".jpg",
    ".jpeg",
    ".png",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
)


def _is_machine_url(url: str) -> bool:
    path = (urlsplit(url).path or "/").lower()
    return any(path.startswith(p) for p in _MACHINE_PREFIXES) or path.endswith(_MACHINE_SUFFIXES)


def _extract_model2metal_urls(text: str) -> list[str]:
    urls: list[str] = []
    for raw in _URL_RE.findall(text):
        cleaned = raw.rstrip(".,;:")
        urls.append(cleaned)
    return urls


def test_with_utm_places_query_before_fragment_and_is_idempotent() -> None:
    assert (
        bl.with_utm("https://model2metal.dev/#picker", medium="readme_hero")
        == "https://model2metal.dev/?utm_source=github&utm_medium=readme_hero#picker"
    )
    assert (
        bl.with_utm("https://model2metal.dev/zh-cn/#picker", medium="readme_hero")
        == "https://model2metal.dev/zh-cn/?utm_source=github&utm_medium=readme_hero#picker"
    )
    assert (
        bl.with_utm("https://model2metal.dev", medium="leaderboard")
        == "https://model2metal.dev/?utm_source=github&utm_medium=leaderboard"
    )
    deep = bl.with_utm(
        "https://model2metal.dev/models/qwen4-35b-a3b/#result-abc123",
        medium="leaderboard",
    )
    assert deep == "https://model2metal.dev/models/qwen4-35b-a3b/?utm_source=github&utm_medium=leaderboard#result-abc123"
    assert bl.with_utm(deep, medium="leaderboard") == deep

    preserved = bl.with_utm("https://model2metal.dev/models/?cat=llm#top", medium="docs")
    assert preserved == "https://model2metal.dev/models/?cat=llm&utm_source=github&utm_medium=docs#top"


@pytest.mark.parametrize(
    "url",
    [
        "https://model2metal.dev/quickstart.sh",
        "https://model2metal.dev/api/registry.json",
        "https://model2metal.dev/api/v1/profiles",
        "https://model2metal.dev/_auth/cli",
        "https://model2metal.dev/_t/e",
        "https://model2metal.dev/llms.txt",
        "https://model2metal.dev/llms-full.txt",
        "https://model2metal.dev/sitemap.xml",
        "https://model2metal.dev/robots.txt",
        "https://model2metal.dev/og-banner.jpg",
        "https://model2metal.dev/assets/logo.png",
        "https://model2metal.dev/guides/foo.md",
        "https://github.com/Pomavia-Lab/Model2Metal",
        "https://pomavia.com",
    ],
)
def test_with_utm_never_tags_machine_asset_or_external_urls(url: str) -> None:
    assert bl.with_utm(url, medium="docs") == url


def test_with_utm_rejects_invalid_telemetry_values() -> None:
    with pytest.raises(ValueError):
        bl.with_utm("https://model2metal.dev/", medium="bad medium!")
    with pytest.raises(ValueError):
        bl.with_utm("https://model2metal.dev/", medium="docs", source="bad/source")


def test_docs_utm_coverage_medium_allowlist_and_query_before_fragment() -> None:
    doc_expected_mediums: dict[Path, set[str]] = {
        REPO_ROOT / "README.md": {"readme_hero", "readme_table", "readme_apply", "readme_guides"},
        REPO_ROOT / "README.zh-CN.md": {"readme_hero", "readme_table", "readme_apply", "readme_guides"},
        REPO_ROOT / "MATRIX.md": {"matrix"},
        REPO_ROOT / "LEADERBOARD.md": {"leaderboard"},
        REPO_ROOT / "CONTRIBUTORS.md": {"docs"},
        REPO_ROOT / "CONTRIBUTING.md": {"docs"},
        REPO_ROOT / "docs" / "QUICKSTART.md": {"docs"},
        REPO_ROOT / "docs" / "QUICKSTART.zh-CN.md": {"docs"},
    }
    model_readmes = sorted(REPO_ROOT.glob("models/*/*/README.md"))
    assert len(model_readmes) == 18
    for mr in model_readmes:
        doc_expected_mediums[mr] = {"model_readme"}

    total_checked = 0
    for path, allowed_mediums in doc_expected_mediums.items():
        assert path.is_file(), f"Missing doc: {path}"
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        urls = _extract_model2metal_urls(text)
        assert urls, f"Expected at least one model2metal.dev URL in {rel}"

        seen_mediums: set[str] = set()
        for url in urls:
            parts = urlsplit(url)
            qs = parse_qs(parts.query, keep_blank_values=True)

            # Fragment must NEVER contain utm params or a malformed '?utm_...' suffix.
            assert "utm_" not in parts.fragment, f"{rel}: UTM leaked into #fragment in {url!r}"
            assert "?" not in parts.fragment, f"{rel}: query leaked after #fragment in {url!r}"

            if _is_machine_url(url):
                assert not any(k.startswith("utm_") for k in qs), f"{rel}: machine URL must not have UTM: {url!r}"
                continue

            total_checked += 1
            assert qs.get("utm_source") == ["github"], f"{rel}: missing/wrong utm_source in {url!r}"
            meds = qs.get("utm_medium")
            assert meds and len(meds) == 1, f"{rel}: missing/duplicate utm_medium in {url!r}"
            med = meds[0]
            assert _UTM_VAL_RE.match(med), f"{rel}: utm_medium violates telemetry.ts regex: {med!r}"
            assert med in allowed_mediums, f"{rel}: unexpected utm_medium={med!r} in {url!r} (expected {allowed_mediums})"
            seen_mediums.add(med)

        # Every expected medium bucket for README/README.zh-CN must actually be exercised.
        assert seen_mediums == allowed_mediums, (
            f"{rel}: expected utm_medium buckets {sorted(allowed_mediums)}, observed {sorted(seen_mediums)}"
        )

    assert total_checked > 500


def test_readme_sections_use_expected_granular_utm_mediums() -> None:
    for fname, prefix in (("README.md", ""), ("README.zh-CN.md", "zh-cn/")):
        text = (REPO_ROOT / fname).read_text(encoding="utf-8")

        # Hero nav & website badge -> readme_hero (with query strictly before #picker)
        assert f"https://model2metal.dev/{prefix}?utm_source=github&utm_medium=readme_hero#picker" in text
        assert f"https://model2metal.dev/{prefix}models/?utm_source=github&utm_medium=readme_hero" in text
        assert f"https://model2metal.dev/{prefix}mac/?utm_source=github&utm_medium=readme_hero" in text
        assert f"https://model2metal.dev/{prefix}guides/?utm_source=github&utm_medium=readme_hero" in text
        assert f"https://model2metal.dev/{prefix}mcp/?utm_source=github&utm_medium=readme_hero" in text
        assert f"](https://model2metal.dev/{prefix}?utm_source=github&utm_medium=readme_hero)" in text

        # Apply section -> readme_apply
        assert f"https://model2metal.dev/{prefix}models/?utm_source=github&utm_medium=readme_apply" in text

        # Research & Guides auto-sync block -> readme_guides (index + 4 pillar guides)
        guides = text.split("<!-- M2M:GUIDES:START -->", 1)[1].split("<!-- M2M:GUIDES:END -->", 1)[0]
        guide_urls = _extract_model2metal_urls(guides)
        expected_guide_urls = [
            f"https://model2metal.dev/{prefix}guides/?utm_source=github&utm_medium=readme_guides",
            *(
                f"https://model2metal.dev/{prefix}guides/{slug}/?utm_source=github&utm_medium=readme_guides"
                for slug in (
                    "mac-local-llm-guide",
                    "mac-llm-engines-comparison",
                    "apple-silicon-llm-tuning",
                    "mac-m4-m4-pro-buying-guide",
                )
            ),
        ]
        assert guide_urls == expected_guide_urls
        for u in guide_urls:
            parts = urlsplit(u)
            assert parse_qs(parts.query).get("utm_source") == ["github"]
            assert parse_qs(parts.query).get("utm_medium") == ["readme_guides"]
            assert parts.fragment == ""

        # WHATS_NEW result table & HEADLINES footer -> readme_table
        whats_new = text.split("<!-- M2M:WHATS_NEW:START -->", 1)[1].split("<!-- M2M:WHATS_NEW:END -->", 1)[0]
        wn_urls = _extract_model2metal_urls(whats_new)
        assert len(wn_urls) >= 3
        for u in wn_urls:
            parts = urlsplit(u)
            assert parse_qs(parts.query).get("utm_medium") == ["readme_table"]
            assert parts.fragment.startswith("result-")

        headlines = text.split("<!-- M2M:HEADLINES:START -->", 1)[1].split("<!-- M2M:HEADLINES:END -->", 1)[0]
        hl_urls = _extract_model2metal_urls(headlines)
        assert hl_urls
        assert all(parse_qs(urlsplit(u).query).get("utm_medium") == ["readme_table"] for u in hl_urls)


def test_machine_endpoints_and_curl_commands_have_zero_utm_across_repo_docs_and_scripts() -> None:
    scan_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "MATRIX.md",
        REPO_ROOT / "LEADERBOARD.md",
        REPO_ROOT / "CONTRIBUTORS.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "scripts" / "quickstart.sh",
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
        *sorted(REPO_ROOT.glob("models/*/*/README.md")),
    ]
    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for url in _extract_model2metal_urls(text):
            parts = urlsplit(url)
            qs = parse_qs(parts.query, keep_blank_values=True)
            assert "utm_" not in parts.fragment, f"{rel}: malformed fragment UTM in {url!r}"
            if _is_machine_url(url):
                assert not any(k.startswith("utm_") for k in qs), f"{rel}: machine URL has UTM: {url!r}"
        for line in text.splitlines():
            if "curl " in line and "model2metal.dev" in line:
                assert "utm_" not in line, f"{rel}: curl command must not carry UTM: {line!r}"


def test_readme_guides_section_sync_stats_and_safety() -> None:
    from model2metal.registry import load_registry
    from model2metal.schema import FORBIDDEN_INTERNAL_TERMS

    records = load_registry(REPO_ROOT, include_superseded=False)
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    hw_count = len({(p["chip"], int(p["ram_gb"])) for r in records for p in r.profiles})

    assert "GUIDES" in bl.README_SECTION_KEYS

    for fname, lang in (("README.md", "en"), ("README.zh-CN.md", "zh")):
        sections = bl.build_readme_sections(records, lang)
        guides_md = sections["GUIDES"]
        assert str(hw_count) in guides_md
        assert str(total_models) in guides_md
        assert str(total_profiles) in guides_md

        low = guides_md.lower()
        for term in (*FORBIDDEN_INTERNAL_TERMS, "omlx-recipe", "profile_id", "launch_cmd", "--ctx-size"):
            assert term.lower() not in low, f"{fname} GUIDES block leaked restricted token {term!r}"

        readme_txt = (REPO_ROOT / fname).read_text(encoding="utf-8")
        rendered = bl.inject_readme_sections(readme_txt, sections, fname)
        assert rendered == readme_txt.replace("\r\n", "\n")

        tampered = readme_txt.replace("mac-local-llm-guide", "tampered-guide-slug")
        assert tampered != rendered
        assert bl.inject_readme_sections(tampered, sections, fname) == rendered

        missing = readme_txt.replace("<!-- M2M:GUIDES:START -->", "")
        with pytest.raises(ValueError, match="GUIDES"):
            bl.inject_readme_sections(missing, sections, fname)
