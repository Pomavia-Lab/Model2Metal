"""Comprehensive unit & boundary tests for `model2metal.charts` and `m2m charts` CLI."""
from __future__ import annotations

import ast
import re
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from model2metal.charts import (
    COLOR_M2M_OPT,
    COLOR_ROOFLINE,
    COLOR_SEAL,
    COLOR_STOCK,
    HERO_WATERFALL_PROFILE_ID,
    PUBLIC_STAGE_LABELS_EN,
    clean_quant_label,
    generate_repo_charts,
    render_attribution_waterfall_svg,
    render_pareto_and_context_svg,
    render_silicon_scaling_svg,
)
from model2metal.cli import main as cli_main
from model2metal.registry import find_repo_root, load_registry
from model2metal.schema import FORBIDDEN_INTERNAL_TERMS, PUBLIC_STAGE_KEYS

REPO_ROOT = find_repo_root()

FORBIDDEN_SITE_CLI_TERMS: tuple[str, ...] = (
    "sudo sysctl",
    "iogpu.wired_",
    "--max-context",
    "--kv-format",
    "--disable-ane",
    "--state-format",
    "kv_roll",
    "m2m deploy ",
    "quickstart.sh",
    "/tune.sh",
)


def _assert_valid_csp_safe_svg(svg_text: str, *, expected_viewbox: str = "0 0 1120 620") -> ET.Element:
    raw_bytes = svg_text.encode("utf-8")
    assert 500 < len(raw_bytes) < 30720, f"SVG size {len(raw_bytes)} out of (500, 30720) byte budget"
    low = svg_text.lower()
    assert "<script" not in low
    assert "@import" not in low
    assert "xlink:href" not in low
    # Zero external URLs allowed (only the standard W3C SVG XML namespace URI)
    stripped_ns = svg_text.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped_ns.lower()
    assert "https://" not in stripped_ns.lower()
    assert "tabular-nums" in svg_text
    assert "-apple-system" in svg_text and "'SF Mono'" in svg_text
    assert "ZERO SWAP · COLD CACHE" in svg_text
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == expected_viewbox
    return root


def test_pyproject_zero_heavy_core_deps_and_pure_stdlib_imports() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["dependencies"] == ["pyyaml>=6.0"]
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert "charts" in opt_deps
    assert any(dep.startswith("resvg-py>=") for dep in opt_deps["charts"])

    charts_src = (REPO_ROOT / "model2metal" / "charts.py").read_text(encoding="utf-8")
    tree = ast.parse(charts_src)
    stdlib_names = sys.stdlib_module_names
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib_names, f"Non-stdlib top-level import {alias.name!r} in charts.py"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level >= 1:
                continue  # internal model2metal relative import
            top = (node.module or "").split(".")[0]
            assert top in stdlib_names, f"Non-stdlib top-level from-import {node.module!r} in charts.py"


def test_public_stage_labels_cover_all_13_keys_cleanly() -> None:
    assert set(PUBLIC_STAGE_LABELS_EN.keys()) == set(PUBLIC_STAGE_KEYS)
    assert len(PUBLIC_STAGE_LABELS_EN) == 13
    for sk, label in PUBLIC_STAGE_LABELS_EN.items():
        assert label.strip()
        for bad in (*FORBIDDEN_SITE_CLI_TERMS, *FORBIDDEN_INTERNAL_TERMS):
            assert bad not in label, (sk, bad)


def test_clean_quant_label_across_all_active_profiles() -> None:
    records = load_registry(REPO_ROOT)
    assert len(records) >= 18
    for rec in records:
        for p in rec.profiles:
            ql = clean_quant_label(str(p.get("quantization") or ""))
            assert ql and ql not in ("—", "GGUF", "3bit"), (rec.slug, p["profile_id"], p.get("quantization"), ql)
            assert not any(ch in ql for ch in ("+", "(", ")", "--")), ql

    assert clean_quant_label("GGUF Q8_0 + DFlash2 (8-bit Near-Lossless)") == "GGUF Q8_0"
    assert clean_quant_label("GGUF UD-Q4_K_XL + incoai DFlash2") == "GGUF UD-Q4_K_XL"
    assert clean_quant_label("MLX oQ6 6-bit (FP16 scales)") == "MLX oQ6 6-bit"
    assert clean_quant_label("Unsloth UD-MLX-3bit + DFlash2") == "MLX 3-bit"
    assert clean_quant_label("MLX 4-bit + Q8 DFlash") == "MLX 4-bit"
    assert clean_quant_label("Draw Things i8x (8-bit S)") == "i8x"


def test_canonical_oss_docs_charts_inventory_and_themes() -> None:
    charts_dir = REPO_ROOT / "docs" / "charts"
    assert charts_dir.is_dir()

    hero_files = [
        charts_dir / "hero-attribution-waterfall-light.svg",
        charts_dir / "hero-attribution-waterfall-dark.svg",
        charts_dir / "hero-silicon-scaling-light.svg",
        charts_dir / "hero-silicon-scaling-dark.svg",
    ]
    for hf in hero_files:
        assert hf.is_file(), f"Missing canonical hero SVG: {hf}"
        txt = hf.read_text(encoding="utf-8")
        _assert_valid_csp_safe_svg(txt)

    # Verify Light vs Dark palette tokens and hero M1 Max 64GB breakthrough content
    hero_wf_light = (charts_dir / "hero-attribution-waterfall-light.svg").read_text(encoding="utf-8")
    hero_wf_dark = (charts_dir / "hero-attribution-waterfall-dark.svg").read_text(encoding="utf-8")
    assert "#F5F5F7" in hero_wf_light and "#FFFFFF" in hero_wf_light and "#D2D2D7" in hero_wf_light
    assert "#0B0B0D" in hero_wf_dark and "#161618" in hero_wf_dark and "#2C2C2E" in hero_wf_dark
    for tok in (COLOR_STOCK, COLOR_M2M_OPT, COLOR_ROOFLINE, COLOR_SEAL, HERO_WATERFALL_PROFILE_ID, "66.1 tok/s"):
        assert tok in hero_wf_light

    hero_sc_light = (charts_dir / "hero-silicon-scaling-light.svg").read_text(encoding="utf-8")
    for tier_lbl in ("M4 · 16 GB", "M6 · 16 GB", "M4 Pro · 24 GB", "M2 Max · 32 GB", "M4 Max · 36 GB", "M1 Max · 64 GB", "M5 Ultra · 256 GB"):
        assert tier_lbl in hero_sc_light, f"Missing Mac tier {tier_lbl} in hero silicon scaling SVG"

    records = load_registry(REPO_ROOT)
    assert len(records) == 18
    for rec in records:
        for stem in ("attribution-waterfall", "pareto-and-context"):
            for th in ("light", "dark"):
                p = charts_dir / rec.slug / f"{stem}-{th}.svg"
                assert p.is_file(), f"Missing canonical model SVG: {p}"
                svg = p.read_text(encoding="utf-8")
                _assert_valid_csp_safe_svg(svg)
                for term in (*FORBIDDEN_INTERNAL_TERMS, "/Users/"):
                    assert term not in svg, (p, term)


def test_site_audience_strict_desensitization_boundary_across_all_18_models() -> None:
    records = load_registry(REPO_ROOT)
    assert len(records) == 18
    categories_seen: set[str] = set()

    for rec in records:
        categories_seen.add(rec.category)
        pids = [str(p["profile_id"]) for p in rec.profiles if len(str(p.get("profile_id") or "")) >= 6]
        raw_summaries = [
            str(st.get("summary") or "").strip()
            for p in rec.profiles
            for st in (p.get("ablation_steps") or [])
            if isinstance(st, dict) and len(str(st.get("summary") or "").strip()) >= 16
        ]

        for th in ("light", "dark"):
            wf = render_attribution_waterfall_svg(REPO_ROOT, rec.slug, audience="site", theme=th, social=False)
            pr = render_pareto_and_context_svg(REPO_ROOT, rec.slug, audience="site", theme=th, social=False)
            sc = render_silicon_scaling_svg(REPO_ROOT, rec.slug, audience="site", theme=th, social=False)
            for kind_name, svg in (("waterfall", wf), ("pareto", pr), ("scaling", sc)):
                _assert_valid_csp_safe_svg(svg, expected_viewbox="0 0 1120 620")
                for bad in (*FORBIDDEN_SITE_CLI_TERMS, *FORBIDDEN_INTERNAL_TERMS, "/Users/"):
                    assert bad not in svg, f"{rec.slug} ({kind_name}, {th}) leaked {bad!r}"
                for pid in pids:
                    assert pid not in svg, f"{rec.slug} ({kind_name}, {th}) leaked profile_id {pid!r}"
                for summ in raw_summaries:
                    assert summ not in svg, f"{rec.slug} ({kind_name}, {th}) leaked raw ablation summary"

        # Social 1600x900 mode check
        soc = render_attribution_waterfall_svg(REPO_ROOT, rec.slug, audience="site", theme="dark", social=True)
        _assert_valid_csp_safe_svg(soc, expected_viewbox="0 0 1600 900")
        for bad in (*FORBIDDEN_SITE_CLI_TERMS, *FORBIDDEN_INTERNAL_TERMS):
            assert bad not in soc

    assert categories_seen == {"llm", "image", "video"}


def test_companion_profile_fallback_xml_escaping_and_cli_subcommand(tmp_path: Path) -> None:
    # 1. Explicit companion profile without ablation_steps synthesizes clean baselines waterfall
    records = {r.slug: r for r in load_registry(REPO_ROOT)}
    q4 = records["qwen4-35b-a3b"]
    companion = next(p for p in q4.profiles if not p.get("ablation_steps"))
    comp_svg = render_attribution_waterfall_svg(
        REPO_ROOT, "qwen4-35b-a3b", companion["profile_id"], audience="site", theme="light"
    )
    _assert_valid_csp_safe_svg(comp_svg)
    assert companion["profile_id"] not in comp_svg

    # 2. Invalid arguments raise clean ValueError
    with pytest.raises(ValueError):
        render_attribution_waterfall_svg(REPO_ROOT, "nonexistent-model-slug")
    with pytest.raises(ValueError):
        render_attribution_waterfall_svg(REPO_ROOT, "qwen4-35b-a3b", "nonexistent-profile")
    with pytest.raises(ValueError):
        render_pareto_and_context_svg(REPO_ROOT, "qwen4-35b-a3b", audience="invalid")
    with pytest.raises(ValueError):
        render_silicon_scaling_svg(REPO_ROOT, "qwen4-35b-a3b", theme="neon")

    # 3. CLI `m2m charts` subcommand single-model social + full site batch emission
    cli_out = tmp_path / "cli_charts"
    rc = cli_main([
        "charts",
        "--root", str(REPO_ROOT),
        "--slug", "flux2-klein-9b",
        "--kind", "all",
        "--audience", "site",
        "--theme", "both",
        "--social",
        "--out-dir", str(cli_out),
    ])
    assert rc == 0
    cli_svgs = sorted(cli_out.rglob("*.svg"))
    assert len(cli_svgs) == 6
    for p in cli_svgs:
        _assert_valid_csp_safe_svg(p.read_text(encoding="utf-8"), expected_viewbox="0 0 1600 900")

    site_batch_dir = tmp_path / "site_batch"
    written = generate_repo_charts(REPO_ROOT, out_dir=site_batch_dir, audience="site")
    assert len(written) == 2 + 18 * 5  # 2 hero scaling + 5 files per 18 models = 92 SVGs
    assert (site_batch_dir / "hero-scaling-light.svg").is_file()
    assert (site_batch_dir / "qwen3.8-27b-social.svg").is_file()

    # 4. Strict XML escaping when a synthetic repo contains `<>&"'` characters in model name
    synth_root = tmp_path / "synth_repo"
    mdir = synth_root / "models" / "llm" / "xml-escape-probe"
    (mdir / "profiles").mkdir(parents=True)
    (synth_root / "pyproject.toml").write_text('[project]\nname = "m2m-test"\n', encoding="utf-8")
    (mdir / "meta.yaml").write_text(
        'slug: xml-escape-probe\n'
        'name: \'Alpha <Beta> & "Gamma" LLM\'\n'
        'category: llm\n'
        'family: Probe\n'
        'source_repo: org/probe\n'
        'license: Apache-2.0\n'
        'min_ram_gb: 16\n'
        'summary: " XML & <tag> escape probe "\n',
        encoding="utf-8",
    )
    (mdir / "profiles" / "m4-16g-probe.yaml").write_text(
        'profile_id: m4-16g-probe\n'
        'chip: "Apple M4 <10c & ANE>"\n'
        'ram_gb: 16\n'
        'engine: "oMLX 0.8.6 <beta & fast>"\n'
        'quantization: "MLX 4-bit"\n'
        'mode: pure-ram\n'
        'recommended: true\n'
        'metrics:\n'
        '  pp_4k_tok_s: 320.0\n'
        '  tg_peak_tok_s: 55.0\n'
        '  peak_wired_gb: 11.2\n'
        'baseline:\n'
        '  tg_tok_s: 30.0\n'
        '  source: "Ollama & <default>"\n'
        'quality_check:\n'
        '  passed: true\n'
        '  summary: "3/3 ok"\n'
        'recipe:\n'
        '  launch_cmd: "omlx serve"\n',
        encoding="utf-8",
    )
    for aud in ("oss", "site"):
        esc_svg = render_attribution_waterfall_svg(synth_root, "xml-escape-probe", audience=aud, theme="light")
        _assert_valid_csp_safe_svg(esc_svg)
        assert "&lt;Beta&gt; &amp;" in esc_svg


def _audit_svg_2d_overlaps(svg_text: str, *, social: bool, check_panel_a: bool = False) -> list[str]:
    """Verify zero 2D `<text>`-vs-`<text>` or `<text>`-vs-`<circle>` overlaps and >=10px header-pill clearance."""
    root = ET.fromstring(svg_text)
    vb = [float(x) for x in root.attrib["viewBox"].split()]
    w_canvas, h_canvas = vb[2], vb[3]
    header_bottom = (24 + 118) if social else (16 + 88)
    s = 1.35 if social else 1.0
    mid_x = (28 if social else 20) + (w_canvas - 2 * (28 if social else 20)) // 2
    lp_left = (28 if social else 20) + int(round(62 * s))
    lp_right = mid_x - int(round(26 * s))
    lp_top = header_bottom + int(round(46 * s))
    lp_bottom = (h_canvas - (24 if social else 16) - (88 if social else 64)) - int(round(44 * s))

    texts: list[tuple[str, tuple[float, float, float, float]]] = []
    circles: list[tuple[float, float, float, tuple[float, float, float, float]]] = []
    header_pills: list[tuple[float, float, float, float]] = []

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "text":
            if "rotate" in el.attrib.get("transform", ""):
                continue
            txt = "".join(el.itertext())
            if not txt:
                continue
            x = float(el.attrib["x"])
            y = float(el.attrib["y"])
            fs = float(el.attrib["font-size"])
            anch = el.attrib.get("text-anchor", "start")
            factor = 0.62 if el.attrib.get("class", "m") == "m" else 0.56
            lw = len(txt) * factor * fs
            if anch == "start":
                x0, x1 = x, x + lw
            elif anch == "end":
                x0, x1 = x - lw, x
            else:
                x0, x1 = x - lw / 2.0, x + lw / 2.0
            y0 = y - 0.78 * fs
            y1 = y + 0.27 * fs
            texts.append((txt, (x0, y0, x1, y1)))
        elif tag == "circle":
            cx = float(el.attrib["cx"])
            cy = float(el.attrib["cy"])
            r = float(el.attrib["r"])
            circles.append((cx, cy, r, (cx - r, cy - r, cx + r, cy + r)))
        elif tag == "rect":
            ry = float(el.attrib.get("y", "0"))
            rh = float(el.attrib.get("height", "0"))
            rx_pos = float(el.attrib.get("x", "0"))
            rw = float(el.attrib.get("width", "0"))
            if ry > 20 and ry + rh < header_bottom and rx_pos > w_canvas * 0.4:
                header_pills.append((rx_pos, ry, rx_pos + rw, ry + rh))

    errs: list[str] = []
    for i, (t1, (ax0, ay0, ax1, ay1)) in enumerate(texts):
        if ax0 < 0 or ax1 > w_canvas or ay0 < 0 or ay1 > h_canvas:
            errs.append(f"out-of-canvas {t1!r}")
        for t2, (bx0, by0, bx1, by1) in texts[i + 1:]:
            if not (ax1 <= bx0 + 0.5 or ax0 >= bx1 - 0.5 or ay1 <= by0 + 0.5 or ay0 >= by1 - 0.5):
                errs.append(f"text-overlap {t1!r} vs {t2!r}")
        for cx, cy, r, (bx0, by0, bx1, by1) in circles:
            if not (ax1 <= bx0 + 0.3 or ax0 >= bx1 - 0.3 or ay1 <= by0 + 0.3 or ay0 >= by1 - 0.3):
                errs.append(f"text-circle-overlap {t1!r} vs ({cx},{cy},r={r})")
        if ay1 < header_bottom and ax0 < w_canvas * 0.25:
            for px0, py0, px1, py1 in header_pills:
                if not (ay1 <= py0 or ay0 >= py1) and ax1 > px0 - 10.0:
                    errs.append(f"header-pill-squeeze {t1!r} ax1={ax1:.1f} vs px0={px0:.1f}")
        # Panel A scatter labels must stay strictly inside Panel A frame on Pareto charts
        if check_panel_a and "(" in t1 and not t1.startswith("A ·") and lp_left - 2 <= ax0 and ax1 <= mid_x and lp_top <= ay1 and ay0 <= lp_bottom:
            if ax0 < lp_left + 1.0 or ax1 > lp_right - 1.0 or ay0 < lp_top + 1.0 or ay1 > lp_bottom - 1.0:
                errs.append(f"panel-a-escape {t1!r}")
    return errs


def test_zero_2d_text_and_circle_overlaps_across_all_models_and_audiences() -> None:
    records = load_registry(REPO_ROOT)
    assert len(records) == 18
    for rec in records:
        for aud in ("oss", "site"):
            for soc in (False, True):
                for kind_name, fn in (
                    ("waterfall", render_attribution_waterfall_svg),
                    ("pareto", render_pareto_and_context_svg),
                    ("scaling", render_silicon_scaling_svg),
                ):
                    svg = fn(REPO_ROOT, rec.slug, audience=aud, theme="light", social=soc)
                    errs = _audit_svg_2d_overlaps(svg, social=soc, check_panel_a=(kind_name == "pareto"))
                    assert not errs, f"{rec.slug} ({kind_name}, {aud}, social={soc}): {errs}"

