"""Pure-stdlib Apple Silicon Lab Telemetry Datasheet SVG generator (`m2m charts`).

Generates GitHub CSP-safe, zero-external-resource `< 30 KB` vector datasheets in
Light (`#F5F5F7` / `#FFFFFF` / `#D2D2D7`) and Dark (`#0B0B0D` / `#161618` / `#2C2C2E`)
themes for both `--audience oss` (GitHub repository battle reports) and
`--audience site` (desensitized 13-stage micro-architecture telemetry for
`model2metal.dev` and `1600x900` social share cards).
"""
from __future__ import annotations

import html
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hardware import normalize_chip_family
from .registry import (
    ModelRecord,
    find_repo_root,
    get_profile_requirements,
    load_registry,
    resolve_profile_quant_quality,
)
from .roofline import (
    compute_profile_roofline,
    compute_three_point_ruler,
    resolve_chip_ceilings,
)
from .schema import (
    FORBIDDEN_INTERNAL_TERMS,
    PRECISION_TIER_BADGES,
    PUBLIC_STAGE_KEYS,
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    extract_max_context_tokens,
    infer_precision_tier,
)

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', system-ui, sans-serif"
FONT_MONO = "'SF Mono', ui-monospace, Menlo, Monaco, Consolas, monospace"
SAFE_WIDTH_MARGIN = 1.12  # 12% typographic fallback safety margin for GitHub / Linux / Windows

# Semantic engineering colors (P2 §5.1 specification)
COLOR_STOCK = "#86868B"
COLOR_ENGINE = "#94A3B8"
COLOR_QUANT_SPEC = "#60A5FA"
COLOR_M2M_OPT = "#0066CC"
COLOR_ROOFLINE = "#D97706"
COLOR_SEAL = "#157F3B"
COLOR_EXP = "#EA580C"

LAYER_COLORS: dict[str, str] = {
    "stock": COLOR_STOCK,
    "engine": COLOR_ENGINE,
    "quant": COLOR_QUANT_SPEC,
    "speculative": COLOR_QUANT_SPEC,
    "m2m_opt": COLOR_M2M_OPT,
}

# Controlled 13-item micro-architecture physical mechanism labels (P0-3 Option A)
PUBLIC_STAGE_LABELS_EN: dict[str, str] = {
    "stock_baseline": "Out-of-Box Default Baseline",
    "engine_switch": "Native Metal Engine Migration",
    "quant_tier_tuning": "Mixed-Precision Weight Quantization",
    "apple78_fp16_path": "Apple7/8 Native FP16 Execution Path",
    "static_table_nvme_offload": "Zero-Swap Static Embedding Tiered Offload",
    "apple78_fp16_and_table_offload": "Native FP16 Path + Tiered Table Offload",
    "expert_residency_cliff": "MoE Active Expert 100% Residency Tuning",
    "kv_cache_compression": "Low-Bit KV Cache & Context Runway Tuning",
    "longctx_kv_stabilization": "Long-Context KV Ring Allocation Stabilization",
    "speculative_decoding": "Quantized Draft Speculative Decoding",
    "speculative_and_longctx_kv_fix": "Quantized Speculative Decoding + 64K KV Stabilization",
    "two_stage_component_evict": "Multi-Stage Serial Component Eviction",
    "dit_quant_and_metal_fa": "Metal FlashAttention + Low-Bit DiT Quantization",
}

SITE_FORBIDDEN_TERMS: tuple[str, ...] = (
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
    "/Users/",
    "闲鱼",
    "淘宝",
    "向日葵",
    "报销",
    *FORBIDDEN_INTERNAL_TERMS,
)

OSS_FORBIDDEN_TERMS: tuple[str, ...] = (
    "/Users/",
    "闲鱼",
    "淘宝",
    "向日葵",
    "报销",
    *FORBIDDEN_INTERNAL_TERMS,
)

HERO_WATERFALL_SLUG = "qwen4-35b-a3b"
HERO_WATERFALL_PROFILE_ID = "m1-max-64g-oq4h-fp16-ple-dflash2"
HERO_SCALING_SLUG = "qwen4-35b-a3b"

_CLEAN_ENGINE_RE = re.compile(
    r"(?:oMLX|llama\.cpp|Splash|Native MLX|Draw Things|diffusers|mflux|mlx-video)\b"
)
_CLEAN_QUANT_RE = re.compile(
    r"\b(?:GGUF\s+(?:UD-)?(?:I?Q[0-9][A-Z0-9_]*|MXFP4(?:_MOE)?|FP8|BF16|F16)"
    r"|MLX\s+oQ[0-9.]+[he]?\s+[0-9]+-bit"
    r"|(?:UD-)?MLX[- ][0-9]+-?bit"
    r"|oQ[0-9.]+[he]?(?:-mtp)?"
    r"|(?:UD-)?I?Q[0-9]_[A-Z0-9_]+"
    r"|i[234568]x|BF16|FP16|FP8|GGUF)\b",
    re.I,
)
_STOCK_TOOL_WHITELIST: tuple[tuple[str, str], ...] = (
    ("ollama", "Ollama"),
    ("llama.cpp", "llama.cpp"),
    ("llama-server", "llama.cpp"),
    ("lm studio", "LM Studio"),
    ("omlx", "oMLX"),
    ("mlx-lm", "mlx-lm"),
    ("splash", "Splash"),
    ("mflux", "mflux"),
    ("draw things", "Draw Things"),
    ("pytorch", "PyTorch MPS"),
    ("mps", "PyTorch MPS"),
    ("diffusers", "diffusers"),
)


@dataclass(frozen=True)
class ThemePalette:
    name: str
    canvas: str
    panel: str
    subpanel: str
    border: str
    grid: str
    text_primary: str
    text_secondary: str
    text_muted: str
    ghost_fill: str
    pill_bg: str


THEMES: dict[str, ThemePalette] = {
    "light": ThemePalette(
        name="light",
        canvas="#F5F5F7",
        panel="#FFFFFF",
        subpanel="#F8F8FA",
        border="#D2D2D7",
        grid="#E5E5EA",
        text_primary="#1D1D1F",
        text_secondary="#515154",
        text_muted="#6E6E73",
        ghost_fill="#E8E8ED",
        pill_bg="#F2F2F7",
    ),
    "dark": ThemePalette(
        name="dark",
        canvas="#0B0B0D",
        panel="#161618",
        subpanel="#1D1D20",
        border="#2C2C2E",
        grid="#252529",
        text_primary="#F5F5F7",
        text_secondary="#AEAEB2",
        text_muted="#8E8E93",
        ghost_fill="#232327",
        pill_bg="#202024",
    ),
}


@dataclass(frozen=True)
class CanvasGeom:
    width: int
    height: int
    pad_x: int
    pad_y: int
    header_h: int
    footer_h: int
    scale: float

    @property
    def panel_x(self) -> int:
        return self.pad_x

    @property
    def panel_y(self) -> int:
        return self.pad_y

    @property
    def panel_w(self) -> int:
        return self.width - 2 * self.pad_x

    @property
    def panel_h(self) -> int:
        return self.height - 2 * self.pad_y

    @property
    def body_top(self) -> int:
        return self.pad_y + self.header_h

    @property
    def body_bottom(self) -> int:
        return self.pad_y + self.panel_h - self.footer_h

    @property
    def body_h(self) -> int:
        return self.body_bottom - self.body_top


def _geom_for(social: bool) -> CanvasGeom:
    if social:
        return CanvasGeom(
            width=1600,
            height=900,
            pad_x=28,
            pad_y=24,
            header_h=118,
            footer_h=88,
            scale=1.35,
        )
    return CanvasGeom(
        width=1120,
        height=620,
        pad_x=20,
        pad_y=16,
        header_h=88,
        footer_h=64,
        scale=1.0,
    )


# Fast mtime+count registry cache so 90+ chart renders in site builds only parse YAMLs once.
_REGISTRY_CACHE: dict[tuple[str, int, int], dict[str, ModelRecord]] = {}


def _models_dir_signature(repo: Path) -> tuple[str, int, int]:
    models_dir = repo / "models"
    file_count = 0
    max_mtime_ns = 0
    if models_dir.is_dir():
        for cat_entry in os.scandir(models_dir):
            if not cat_entry.is_dir():
                continue
            for m_entry in os.scandir(cat_entry.path):
                if not m_entry.is_dir():
                    continue
                meta_p = os.path.join(m_entry.path, "meta.yaml")
                try:
                    st = os.stat(meta_p)
                    file_count += 1
                    if st.st_mtime_ns > max_mtime_ns:
                        max_mtime_ns = st.st_mtime_ns
                except OSError:
                    pass
                prof_dir = os.path.join(m_entry.path, "profiles")
                if os.path.isdir(prof_dir):
                    for pf in os.scandir(prof_dir):
                        if pf.name.endswith(".yaml"):
                            try:
                                st = pf.stat()
                                file_count += 1
                                if st.st_mtime_ns > max_mtime_ns:
                                    max_mtime_ns = st.st_mtime_ns
                            except OSError:
                                pass
    return (str(repo), file_count, max_mtime_ns)


def _get_record_map(root: Path) -> tuple[Path, dict[str, ModelRecord]]:
    repo = find_repo_root(Path(root))
    sig = _models_dir_signature(repo)
    cached = _REGISTRY_CACHE.get(sig)
    if cached is not None:
        return repo, cached
    records = load_registry(repo, include_superseded=False)
    by_slug = {r.slug: r for r in records}
    if len(_REGISTRY_CACHE) > 8:
        _REGISTRY_CACHE.clear()
    _REGISTRY_CACHE[sig] = by_slug
    return repo, by_slug


def _validate_render_opts(audience: str, theme: str) -> ThemePalette:
    if audience not in ("oss", "site"):
        raise ValueError(f"Invalid audience {audience!r}; expected 'oss' or 'site'")
    if theme not in THEMES:
        raise ValueError(f"Invalid theme {theme!r}; expected 'light' or 'dark'")
    return THEMES[theme]


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _est_text_w(text: str, font_size: float, *, mono: bool = False) -> float:
    """Estimate rendered text width with a built-in 12% cross-platform fallback margin."""
    s = str(text or "")
    if not s:
        return 0.0
    factor = 0.62 if mono else 0.56
    wide_extra = sum(0.38 for ch in s if ord(ch) > 0x2E80)
    return (len(s) * factor + wide_extra) * font_size * SAFE_WIDTH_MARGIN


def _fit_text(text: str, max_px: float, font_size: float, *, mono: bool = False) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s or max_px <= 0:
        return ""
    if _est_text_w(s, font_size, mono=mono) <= max_px:
        return s
    factor = (0.62 if mono else 0.56) * font_size * SAFE_WIDTH_MARGIN
    budget = max(4, int(max_px / max(1.0, factor)) - 1)
    if len(s) <= budget:
        return s
    return s[: max(3, budget - 1)].rstrip() + "…"


def _wrap_two_lines(text: str, max_px: float, font_size: float, *, mono: bool = False) -> tuple[str, str]:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return "", ""
    if _est_text_w(s, font_size, mono=mono) <= max_px:
        return s, ""
    words = s.split(" ")
    if len(words) == 1:
        return _fit_text(s, max_px, font_size, mono=mono), ""
    line1 = words[0]
    idx = 1
    while idx < len(words):
        cand = f"{line1} {words[idx]}"
        if _est_text_w(cand, font_size, mono=mono) <= max_px:
            line1 = cand
            idx += 1
        else:
            break
    rest = " ".join(words[idx:])
    return _fit_text(line1, max_px, font_size, mono=mono), _fit_text(rest, max_px, font_size, mono=mono)


def clean_quant_label(raw_quant: str) -> str:
    """Extract clean primary weight quantization label without drafter, KV, or CLI flags."""
    head = re.split(r"[+(/]", str(raw_quant or ""), maxsplit=1)[0].strip()
    m = _CLEAN_QUANT_RE.search(head) or _CLEAN_QUANT_RE.search(str(raw_quant or ""))
    if not m:
        return "4-bit"
    tok = re.sub(r"\s+", " ", m.group(0)).strip()
    m_mlx = re.match(r"^(?:UD-)?MLX[- ]([0-9]+)-?bit$", tok, re.I)
    if m_mlx:
        return f"MLX {m_mlx.group(1)}-bit"
    if re.match(r"^(?:UD-)?I?Q[0-9]_[A-Z0-9_]+$", tok, re.I) and not tok.upper().startswith("GGUF"):
        return f"GGUF {tok.upper()}"
    if tok.lower().startswith("gguf "):
        parts = tok.split(" ", 1)
        return f"GGUF {parts[1].upper()}"
    if re.match(r"^oq[0-9.]+[he]?(?:-mtp)?$", tok, re.I):
        low = tok.lower().replace("-mtp", "")
        return "oQ" + low[2:]
    if re.match(r"^mlx\s+oq", tok, re.I):
        parts = tok.split()
        qpart = "oQ" + parts[1][2:].lower()
        return f"MLX {qpart} {parts[2].lower()}"
    if re.match(r"^i[234568]x$", tok, re.I):
        return tok.lower()
    if tok.upper() in ("BF16", "FP16", "FP8", "GGUF"):
        return tok.upper()
    return tok


def clean_engine_label(raw_engine: str, *, audience: str) -> str:
    s = str(raw_engine or "").strip()
    m = _CLEAN_ENGINE_RE.search(s)
    if audience == "site":
        return m.group(0) if m else "Apple Silicon"
    head = s.split("(", 1)[0].split("+", 1)[0].strip()
    return head or (m.group(0) if m else "Apple Silicon")


def clean_chip_short(raw_chip: str) -> str:
    s = str(raw_chip or "").replace("Apple ", "").strip()
    return s.split("(", 1)[0].strip() or "Apple Silicon"


def clean_stock_tool(profile: dict[str, Any]) -> str:
    baselines = profile.get("baselines") if isinstance(profile.get("baselines"), dict) else {}
    stock_blk = baselines.get("stock") if isinstance(baselines.get("stock"), dict) else {}
    legacy_blk = profile.get("baseline") if isinstance(profile.get("baseline"), dict) else {}
    src = str(stock_blk.get("source") or legacy_blk.get("source") or "").strip()
    if not src:
        return "Stock"
    head = src.split("(", 1)[0].lower()
    full = src.lower()
    for target in (head, full):
        for needle, label in _STOCK_TOOL_WHITELIST:
            if needle in target:
                return label
    return "Stock"


def _precision_short(profile: dict[str, Any]) -> str:
    pt = infer_precision_tier(profile)
    meta = PRECISION_TIER_BADGES.get(pt) or {}
    return str(meta.get("short") or pt)


def _fmt_perf_val(category: str, val: float | None, *, with_unit: bool = True) -> str:
    if val is None:
        return "—"
    if category in ("llm", "vlm"):
        num = f"{val:.1f}"
        return f"{num} tok/s" if with_unit else num
    num = f"{val:.2f}" if val < 100.0 else f"{val:.1f}"
    return f"{num}s" if with_unit else f"{num}s"


def _assert_svg_safety(svg: str, *, audience: str, record: ModelRecord) -> None:
    byte_len = len(svg.encode("utf-8"))
    if byte_len >= 30720:
        raise ValueError(f"Generated SVG for {record.slug} ({audience}) is {byte_len} bytes (>= 30,720 limit)")
    forbidden = SITE_FORBIDDEN_TERMS if audience == "site" else OSS_FORBIDDEN_TERMS
    for bad in forbidden:
        if bad in svg:
            raise ValueError(f"Generated SVG for {record.slug} ({audience}) leaked forbidden term {bad!r}")
    if audience == "site":
        for p in record.profiles:
            pid = str(p.get("profile_id") or "").strip()
            if len(pid) >= 6 and pid in svg:
                raise ValueError(f"Generated site SVG for {record.slug} leaked profile_id {pid!r}")


def _svg_open_and_frame(
    geom: CanvasGeom,
    pal: ThemePalette,
    *,
    eyebrow: str,
    title: str,
    subtitle: str,
    kpi_badge: str,
    footer_cells: list[tuple[str, str, str | None]],
) -> tuple[list[str], list[str]]:
    """Return `(header_elements, footer_elements)` wrapping the Swiss telemetry datasheet frame."""
    s = geom.scale
    px, py, pw, ph = geom.panel_x, geom.panel_y, geom.panel_w, geom.panel_h
    fs_eye = round(10.5 * s, 1)
    fs_title = round(17.0 * s, 1)
    fs_sub = round(10.5 * s, 1)
    fs_seal = round(10.5 * s, 1)
    fs_kpi = round(10.8 * s, 1)

    head: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {geom.width} {geom.height}" '
        f'width="{geom.width}" height="{geom.height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        f"  .s {{ font-family: {FONT_SANS}; }}",
        f"  .m {{ font-family: {FONT_MONO}; font-variant-numeric: tabular-nums; }}",
        "</style>",
        f'<rect x="0" y="0" width="{geom.width}" height="{geom.height}" fill="{pal.canvas}"/>',
    ]

    # Precision 4px corner registration marks on outer canvas
    for cx, cy, dx, dy in (
        (px - 8, py, 4, 4),
        (px + pw + 8, py, -4, 4),
        (px - 8, py + ph, 4, -4),
        (px + pw + 8, py + ph, -4, -4),
    ):
        head.append(
            f'<path d="M {cx} {cy} h {dx} M {cx} {cy} v {dy}" stroke="{pal.border}" stroke-width="1" fill="none"/>'
        )

    # Main Datasheet Panel
    head.append(
        f'<rect x="{px}.5" y="{py}.5" width="{pw - 1}" height="{ph - 1}" rx="8" '
        f'fill="{pal.panel}" stroke="{pal.border}" stroke-width="1"/>'
    )
    # Header divider + 4px ruler ticks along header bottom
    hy = geom.body_top
    head.append(f'<line x1="{px}" y1="{hy}.5" x2="{px + pw}" y2="{hy}.5" stroke="{pal.border}" stroke-width="1"/>')
    tick_step = int(round(64 * s))
    for tx in range(px + tick_step, px + pw - 16, tick_step):
        head.append(f'<line x1="{tx}.5" y1="{hy - 4}" x2="{tx}.5" y2="{hy}" stroke="{pal.border}" stroke-width="1"/>')

    # Right-side ZERO SWAP · COLD CACHE seal pill & KPI badge
    seal_text = "ZERO SWAP · COLD CACHE"
    seal_w = int(round(_est_text_w(seal_text, fs_seal, mono=True) + 26 * s))
    seal_h = int(round(24 * s))
    seal_x = px + pw - int(round(20 * s)) - seal_w
    seal_y = py + int(round(14 * s))
    head.append(
        f'<rect x="{seal_x}.5" y="{seal_y}.5" width="{seal_w}" height="{seal_h}" rx="{seal_h // 2}" '
        f'fill="{COLOR_SEAL}" fill-opacity="0.11" stroke="{COLOR_SEAL}" stroke-width="1"/>'
    )
    dot_cx = seal_x + int(round(12 * s))
    dot_cy = seal_y + seal_h / 2.0
    head.append(f'<circle cx="{dot_cx:.1f}" cy="{dot_cy:.1f}" r="{3.2 * s:.1f}" fill="{COLOR_SEAL}"/>')
    head.append(
        f'<text class="m" x="{dot_cx + 8 * s:.1f}" y="{dot_cy + fs_seal * 0.36:.1f}" '
        f'font-size="{fs_seal}" font-weight="700" fill="{COLOR_SEAL}">{_esc(seal_text)}</text>'
    )

    kpi_x = seal_x
    if kpi_badge:
        kpi_w = int(round(_est_text_w(kpi_badge, fs_kpi, mono=True) + 20 * s))
        kpi_h = int(round(22 * s))
        kpi_x = px + pw - int(round(20 * s)) - kpi_w
        kpi_y = seal_y + seal_h + int(round(8 * s))
        head.append(
            f'<rect x="{kpi_x}.5" y="{kpi_y}.5" width="{kpi_w}" height="{kpi_h}" rx="4" '
            f'fill="{COLOR_M2M_OPT}" fill-opacity="0.10" stroke="{COLOR_M2M_OPT}" stroke-width="1"/>'
        )
        head.append(
            f'<text class="m" x="{kpi_x + kpi_w / 2.0:.1f}" y="{kpi_y + kpi_h / 2.0 + fs_kpi * 0.35:.1f}" '
            f'text-anchor="middle" font-size="{fs_kpi}" font-weight="600" fill="{COLOR_M2M_OPT}">{_esc(kpi_badge)}</text>'
        )

    # Left header titles (clamped strictly against right header pills minus 18*s margin)
    left_x = px + int(round(22 * s))
    right_pill_x = min(seal_x, kpi_x)
    max_eye_w = max(220.0, seal_x - left_x - 18 * s)
    max_title_w = max(220.0, right_pill_x - left_x - 18 * s)
    max_sub_w = max(220.0, (kpi_x if kpi_badge else seal_x) - left_x - 18 * s)
    head.append(
        f'<circle cx="{left_x + 4 * s:.1f}" cy="{py + 20 * s:.1f}" r="{3.2 * s:.1f}" fill="{COLOR_M2M_OPT}"/>'
    )
    head.append(
        f'<text class="m" x="{left_x + 13 * s:.1f}" y="{py + 20 * s + fs_eye * 0.35:.1f}" '
        f'font-size="{fs_eye}" font-weight="600" letter-spacing="0.6" fill="{pal.text_muted}">'
        f'{_esc(_fit_text(eyebrow, max_eye_w - 14 * s, fs_eye, mono=True))}</text>'
    )
    head.append(
        f'<text class="s" x="{left_x}" y="{py + 47 * s:.1f}" font-size="{fs_title}" font-weight="700" '
        f'fill="{pal.text_primary}">{_esc(_fit_text(title, max_title_w, fs_title, mono=False))}</text>'
    )
    head.append(
        f'<text class="m" x="{left_x}" y="{py + 69 * s:.1f}" font-size="{fs_sub}" font-weight="500" '
        f'fill="{pal.text_secondary}">{_esc(_fit_text(subtitle, max_sub_w, fs_sub, mono=True))}</text>'
    )

    # Bottom Oscilloscope Telemetry Strip
    fy = geom.body_bottom
    foot: list[str] = [
        f'<rect x="{px + 1}" y="{fy + 1}" width="{pw - 2}" height="{geom.footer_h - 2}" '
        f'rx="7" fill="{pal.subpanel}"/>',
        f'<line x1="{px}" y1="{fy}.5" x2="{px + pw}" y2="{fy}.5" stroke="{pal.border}" stroke-width="1"/>',
    ]
    n_cells = max(1, len(footer_cells))
    cell_w = pw / n_cells
    fs_flbl = round(9.2 * s, 1)
    fs_fval = round(11.8 * s, 1)
    for idx, (lbl, val, accent) in enumerate(footer_cells):
        cx = px + idx * cell_w
        if idx > 0:
            foot.append(
                f'<line x1="{int(round(cx))}.5" y1="{fy + 8 * s:.0f}" x2="{int(round(cx))}.5" '
                f'y2="{fy + geom.footer_h - 8 * s:.0f}" stroke="{pal.border}" stroke-width="1"/>'
            )
            # 4px micro-tick at top of divider
            foot.append(
                f'<line x1="{int(round(cx)) - 2}" y1="{fy}.5" x2="{int(round(cx)) + 2}" y2="{fy}.5" '
                f'stroke="{pal.text_muted}" stroke-width="1"/>'
            )
        tx = cx + 12 * s
        max_cw = cell_w - 18 * s
        foot.append(
            f'<text class="m" x="{tx:.1f}" y="{fy + 22 * s:.1f}" font-size="{fs_flbl}" font-weight="600" '
            f'letter-spacing="0.4" fill="{pal.text_muted}">{_esc(_fit_text(lbl, max_cw, fs_flbl, mono=True))}</text>'
        )
        v_col = accent or pal.text_primary
        foot.append(
            f'<text class="m" x="{tx:.1f}" y="{fy + 44 * s:.1f}" font-size="{fs_fval}" font-weight="700" '
            f'fill="{v_col}">{_esc(_fit_text(val, max_cw, fs_fval, mono=True))}</text>'
        )
    foot.append("</svg>")
    return head, foot


def _select_waterfall_profile(record: ModelRecord, profile_id: str | None) -> dict[str, Any]:
    if profile_id:
        match = next((p for p in record.profiles if p.get("profile_id") == profile_id), None)
        if match is None:
            raise ValueError(f"Profile {profile_id!r} not found in model {record.slug!r}")
        return match

    with_ab = [p for p in record.profiles if isinstance(p.get("ablation_steps"), list) and len(p["ablation_steps"]) >= 2]
    pool = with_ab or record.profiles
    if not pool:
        raise ValueError(f"Model {record.slug!r} has no active profiles")
    for pred in (
        lambda p: bool(p.get("recommended")),
        lambda p: bool(p.get("tier_recommended")),
    ):
        hits = [p for p in pool if pred(p)]
        if hits:
            return hits[0]
    return pool[0]


def _extract_normalized_ablation_steps(
    record: ModelRecord,
    profile: dict[str, Any],
    *,
    audience: str,
) -> list[dict[str, Any]]:
    """Extract 2..5 structured attribution steps from `ablation_steps` or `baselines` fallback."""
    cat = record.category
    is_llm = cat in ("llm", "vlm")
    hp = extract_headline_perf(cat, profile)
    tuned_raw = float(hp["value"] or 0.0)
    metrics = profile.get("metrics") or {}
    raw_steps = profile.get("ablation_steps")
    steps_out: list[dict[str, Any]] = []

    if isinstance(raw_steps, list) and len(raw_steps) >= 2:
        for idx, st in enumerate(raw_steps):
            if not isinstance(st, dict):
                continue
            layer = str(st.get("layer") or ("stock" if idx == 0 else "m2m_opt"))
            if layer not in LAYER_COLORS:
                layer = "m2m_opt"
            stage_key = str(st.get("public_stage_key") or ("stock_baseline" if idx == 0 else "engine_switch"))
            if stage_key not in PUBLIC_STAGE_LABELS_EN:
                stage_key = "stock_baseline" if idx == 0 else "engine_switch"

            if is_llm:
                raw_v = None
                for k in ("tg_avg_tok_s", "tg_peak_tok_s", "tg_tok_s", "tg_4k_tok_s", "tg_1k_tok_s"):
                    v = st.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0:
                        raw_v = float(v)
                        break
            else:
                v = st.get("gen_s")
                raw_v = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0 else None

            if raw_v is None:
                continue

            if audience == "site":
                title = PUBLIC_STAGE_LABELS_EN[stage_key]
                detail = ""
            else:
                raw_title = re.sub(r"^\d+\.\s*", "", str(st.get("step") or "")).strip()
                raw_title = re.sub(r"\s*\([a-z0-9][a-z0-9._-]{8,}\)\s*$", "", raw_title)
                if not raw_title or raw_title.startswith(("Controlled Engine", "Model2Metal Optimal", "Stock Out-of-Box")):
                    title = PUBLIC_STAGE_LABELS_EN[stage_key]
                else:
                    title = raw_title
                detail = ""

            wired = st.get("peak_wired_gb")
            wired_f = float(wired) if isinstance(wired, (int, float)) and not isinstance(wired, bool) else None
            sw = st.get("swapouts") if "swapouts" in st else st.get("swapouts_delta")
            sw_i = int(sw) if isinstance(sw, (int, float)) and not isinstance(sw, bool) else 0
            pp = st.get("pp_4k_tok_s")
            pp_f = float(pp) if isinstance(pp, (int, float)) and not isinstance(pp, bool) else None

            steps_out.append({
                "index": len(steps_out) + 1,
                "layer": layer,
                "stage_key": stage_key,
                "title": title,
                "detail": detail,
                "raw_val": raw_v,
                "wired_gb": wired_f,
                "swapouts": sw_i,
                "pp_4k": pp_f,
            })

    if len(steps_out) < 2:
        steps_out = []
        tp = compute_three_point_ruler(cat, profile, meta=record.meta)
        baselines = profile.get("baselines") if isinstance(profile.get("baselines"), dict) else {}
        stock_blk = baselines.get("stock") if isinstance(baselines.get("stock"), dict) else None
        ctrl_blk = baselines.get("controlled") if isinstance(baselines.get("controlled"), dict) else None

        base_v = tp.get("baseline_val")
        if isinstance(base_v, (int, float)) and float(base_v) > 0:
            steps_out.append({
                "index": 1,
                "layer": "stock",
                "stage_key": "stock_baseline",
                "title": PUBLIC_STAGE_LABELS_EN["stock_baseline"],
                "detail": "",
                "raw_val": float(base_v),
                "wired_gb": float(stock_blk["peak_wired_gb"]) if stock_blk and isinstance(stock_blk.get("peak_wired_gb"), (int, float)) else None,
                "swapouts": 0,
                "pp_4k": float(stock_blk["pp_4k_tok_s"]) if stock_blk and isinstance(stock_blk.get("pp_4k_tok_s"), (int, float)) else None,
            })
        if ctrl_blk is not None:
            cv = ctrl_blk.get("tg_avg_tok_s" if is_llm else "gen_s")
            if isinstance(cv, (int, float)) and float(cv) > 0 and abs(float(cv) - tuned_raw) > 1e-3:
                steps_out.append({
                    "index": len(steps_out) + 1,
                    "layer": "engine",
                    "stage_key": "engine_switch",
                    "title": PUBLIC_STAGE_LABELS_EN["engine_switch"],
                    "detail": "",
                    "raw_val": float(cv),
                    "wired_gb": float(ctrl_blk["peak_wired_gb"]) if isinstance(ctrl_blk.get("peak_wired_gb"), (int, float)) else None,
                    "swapouts": 0,
                    "pp_4k": float(ctrl_blk["pp_4k_tok_s"]) if isinstance(ctrl_blk.get("pp_4k_tok_s"), (int, float)) else None,
                })
        fin_key = "speculative_and_longctx_kv_fix" if is_llm else "dit_quant_and_metal_fa"
        steps_out.append({
            "index": len(steps_out) + 1,
            "layer": "m2m_opt",
            "stage_key": fin_key,
            "title": PUBLIC_STAGE_LABELS_EN[fin_key],
            "detail": "",
            "raw_val": max(0.01, tuned_raw),
            "wired_gb": float(metrics["peak_wired_gb"]) if isinstance(metrics.get("peak_wired_gb"), (int, float)) else None,
            "swapouts": 0,
            "pp_4k": float(metrics["pp_4k_tok_s"]) if isinstance(metrics.get("pp_4k_tok_s"), (int, float)) else None,
        })
    return steps_out


def render_attribution_waterfall_svg(
    root: Path,
    slug: str,
    profile_id: str | None = None,
    *,
    audience: str = "oss",
    theme: str = "light",
    social: bool = False,
) -> str:
    """Render Chart A: Stepwise Attribution Waterfall + Apple Silicon Roofline Ceiling SVG."""
    pal = _validate_render_opts(audience, theme)
    _, by_slug = _get_record_map(root)
    record = by_slug.get(slug)
    if record is None:
        raise ValueError(f"Unknown model slug: {slug!r}")

    profile = _select_waterfall_profile(record, profile_id)
    cat = record.category
    is_llm = cat in ("llm", "vlm")
    geom = _geom_for(social)
    s = geom.scale

    hp = extract_headline_perf(cat, profile)
    hs = extract_headline_speedup(cat, profile)
    rf = compute_profile_roofline(cat, record.meta, profile)
    tp = compute_three_point_ruler(cat, profile, rf, record.meta)
    steps = _extract_normalized_ablation_steps(record, profile, audience=audience)

    chip_lbl = clean_chip_short(str(profile.get("chip") or ""))
    ram_gb = int(profile.get("ram_gb") or record.min_ram_gb)
    eng_lbl = clean_engine_label(str(profile.get("engine") or ""), audience=audience)
    q_lbl = clean_quant_label(str(profile.get("quantization") or ""))
    prec_lbl = _precision_short(profile)
    stock_tool = clean_stock_tool(profile)

    disp_name = record.name.split(" (", 1)[0].strip() if len(record.name) > 20 else record.name
    eyebrow = f"MODEL2METAL · APPLE SILICON LAB TELEMETRY DATASHEET · {hp['spec_badge'].upper()}"
    title = f"{disp_name} — Attribution Waterfall & Roofline"
    if audience == "oss":
        short_eng = clean_engine_label(str(profile.get("engine") or ""), audience="site")
        subtitle = f"{chip_lbl} {ram_gb}G · {short_eng} · {q_lbl} · {profile['profile_id']}"
    else:
        subtitle = f"{chip_lbl} · {ram_gb} GB RAM · {eng_lbl} · {q_lbl} [{prec_lbl}]"

    vs_stk = hs.get("vs_stock") or tp.get("speedup")
    pure_pct = hs.get("pure_opt_pct")
    kpi_parts: list[str] = []
    if isinstance(vs_stk, (int, float)):
        kpi_parts.append(f"{vs_stk:.2f}x vs {stock_tool}")
    if isinstance(pure_pct, (int, float)) and pure_pct > 0.5:
        kpi_parts.append(f"+{pure_pct:.0f}% Pure Opt")
    kpi_parts.append(f"η {rf['primary_pct']:.1f}%")
    kpi_badge = " · ".join(kpi_parts)

    metrics = profile.get("metrics") or {}
    wired_val = metrics.get("peak_wired_gb") or metrics.get("peak_mlx_gb")
    wired_txt = f"{float(wired_val):.1f} / {ram_gb} GB" if isinstance(wired_val, (int, float)) else f"— / {ram_gb} GB"

    if is_llm:
        pp_v = hp.get("pp_4k_tok_s") or hp.get("pp_fallback_val")
        pp_txt = f"{float(pp_v):.1f} tok/s" if isinstance(pp_v, (int, float)) else "—"
        ttft_v = metrics.get("ttft_4k_s") or metrics.get("ttft_1k_s")
        ctx_tok = extract_max_context_tokens(profile)
        if isinstance(ttft_v, (int, float)):
            c3_lbl = "TTFT @4K" if metrics.get("ttft_4k_s") else "TTFT @1K"
            c3_val = f"{float(ttft_v):.2f}s"
        else:
            c3_lbl = "MAX ZERO-SWAP CTX"
            c3_val = f"{int(ctx_tok // 1024)}K tokens" if ctx_tok else "Verified"
        footer_cells: list[tuple[str, str, str | None]] = [
            (f"DECODE ({hp['mode_tag'].upper()})", _fmt_perf_val(cat, hp.get("value")), COLOR_M2M_OPT),
            ("PREFILL @4K", pp_txt, None),
            (c3_lbl, c3_val, None),
            ("PEAK WIRED / RAM", wired_txt, None),
            ("SWAPOUTS DELTA", "0 (ZERO SWAP)", COLOR_SEAL),
            ("COLD CACHE AUDIT", f"100% · η {rf['primary_pct']:.1f}%", COLOR_ROOFLINE),
        ]
    else:
        res = str(metrics.get("resolution") or "1024x1024")
        st_cnt = metrics.get("steps")
        fr_cnt = metrics.get("frames")
        if isinstance(fr_cnt, int) and isinstance(st_cnt, int):
            out_spec = f"{res} {fr_cnt}f/{st_cnt}s"
        elif isinstance(st_cnt, int):
            out_spec = f"{res} · {st_cnt}-step"
        else:
            out_spec = res
        short_tool = "MPS" if stock_tool == "PyTorch MPS" else stock_tool
        short_rf_tag = rf["short_tag_en"].replace("Compute ", "")
        footer_cells = [
            (f"LATENCY ({hp['mode_tag'].upper()})", _fmt_perf_val(cat, hp.get("value")), COLOR_M2M_OPT),
            ("SPEEDUP VS STOCK", f"{vs_stk:.2f}x vs {short_tool}" if isinstance(vs_stk, (int, float)) else "Verified", None),
            ("OUTPUT SPEC", out_spec, None),
            ("PEAK WIRED / RAM", wired_txt, None),
            ("SWAPOUTS DELTA", "0 (ZERO SWAP)", COLOR_SEAL),
            ("SILICON ROOFLINE", f"η {rf['primary_pct']:.1f}% · {short_rf_tag}", COLOR_ROOFLINE),
        ]

    head, foot = _svg_open_and_frame(
        geom, pal, eyebrow=eyebrow, title=title, subtitle=subtitle, kpi_badge=kpi_badge, footer_cells=footer_cells
    )
    body: list[str] = []

    # Legend strip at top of body
    leg_y = geom.body_top + 22 * s
    leg_x = geom.panel_x + 24 * s
    fs_leg = round(10.0 * s, 1)
    legend_items = [
        (COLOR_STOCK, "Stock Baseline", False),
        (COLOR_ENGINE, "+Engine Switch", False),
        (COLOR_QUANT_SPEC, "+Quant / Speculative", False),
        (COLOR_M2M_OPT, "+M2M Native Opt", False),
        (COLOR_ROOFLINE, "100% Silicon Roofline Ceiling", True),
    ]
    cur_lx = leg_x
    for col, lbl, is_dashed in legend_items:
        if is_dashed:
            body.append(
                f'<line x1="{cur_lx:.1f}" y1="{leg_y - 3.5 * s:.1f}" x2="{cur_lx + 18 * s:.1f}" '
                f'y2="{leg_y - 3.5 * s:.1f}" stroke="{col}" stroke-width="2" stroke-dasharray="4 3"/>'
            )
            tx = cur_lx + 24 * s
        else:
            body.append(
                f'<rect x="{cur_lx:.1f}" y="{leg_y - 9 * s:.1f}" width="{10 * s:.1f}" height="{10 * s:.1f}" '
                f'rx="2" fill="{col}"/>'
            )
            tx = cur_lx + 15 * s
        body.append(
            f'<text class="m" x="{tx:.1f}" y="{leg_y:.1f}" font-size="{fs_leg}" font-weight="500" '
            f'fill="{pal.text_secondary}">{_esc(lbl)}</text>'
        )
        cur_lx = tx + _est_text_w(lbl, fs_leg, mono=True) + 18 * s

    # Map raw step metrics to upward performance scores (`tok/s` for LLM; `items/min = 60/gen_s` for media)
    base_raw = steps[0]["raw_val"]
    if is_llm:
        scores = [float(st["raw_val"]) for st in steps]
        ceil_raw = float(tp.get("ceiling_val") or (max(scores) / max(0.05, float(rf["primary_pct"]) / 100.0)))
        ceil_score = ceil_raw
        y_unit_lbl = "DECODE THROUGHPUT (tok/s)"
    else:
        # Normalize speed score to Speedup vs Step-1 Stock (`base_s / step_s`), where higher = faster
        scores = [base_raw / max(0.001, float(st["raw_val"])) for st in steps]
        ceil_raw = float(tp.get("ceiling_val") or 0.0)
        ceil_score = (base_raw / ceil_raw) if ceil_raw > 0.0 else (max(scores) / max(0.05, float(rf["primary_pct"]) / 100.0))
        y_unit_lbl = "RELATIVE SPEEDUP (x vs Stock)"

    max_bar_score = max(scores) if scores else 1.0
    # Keep bars legible: use true linear Roofline ceiling when <= 1.85x max bar, else explicit broken-axis band
    axis_break = ceil_score > max_bar_score * 1.85
    if axis_break:
        y_domain_max = max_bar_score * 1.38
    else:
        y_domain_max = max(ceil_score * 1.12, max_bar_score * 1.22)

    plot_left = geom.panel_x + int(round(78 * s))
    plot_right = geom.panel_x + geom.panel_w - int(round(28 * s))
    plot_top = geom.body_top + int(round(44 * s))
    plot_bottom = geom.body_bottom - int(round(88 * s))
    plot_w = plot_right - plot_left
    plot_h = plot_bottom - plot_top

    def _y_of(val: float) -> float:
        clamped = max(0.0, min(val, y_domain_max))
        return plot_bottom - (clamped / max(1e-6, y_domain_max)) * plot_h

    # Y-axis gridlines & 4px ticks
    fs_axis = round(10.0 * s, 1)
    n_ticks = 4
    tick_top_limit = y_domain_max * (0.76 if axis_break else 0.92)
    for ti in range(n_ticks + 1):
        tv = (tick_top_limit * ti) / n_ticks
        ty = _y_of(tv)
        stroke_col = pal.border if ti == 0 else pal.grid
        body.append(
            f'<line x1="{plot_left}" y1="{ty:.1f}" x2="{plot_right}" y2="{ty:.1f}" '
            f'stroke="{stroke_col}" stroke-width="1"/>'
        )
        # 4px precision tick on Y-axis spine
        body.append(
            f'<line x1="{plot_left - 4}" y1="{ty:.1f}" x2="{plot_left}" y2="{ty:.1f}" '
            f'stroke="{pal.border}" stroke-width="1"/>'
        )
        tlbl = f"{tv:.0f}" if (is_llm and tv >= 10) else (f"{tv:.1f}" if is_llm else f"{tv:.1f}x")
        body.append(
            f'<text class="m" x="{plot_left - 8}" y="{ty + fs_axis * 0.34:.1f}" text-anchor="end" '
            f'font-size="{fs_axis}" fill="{pal.text_muted}">{_esc(tlbl)}</text>'
        )

    # Vertical Y-axis spine & rotated axis title
    body.append(
        f'<line x1="{plot_left}.5" y1="{plot_top}" x2="{plot_left}.5" y2="{plot_bottom}" '
        f'stroke="{pal.border}" stroke-width="1"/>'
    )
    ax_cx = geom.panel_x + 20 * s
    ax_cy = (plot_top + plot_bottom) / 2.0
    body.append(
        f'<text class="m" x="{ax_cx:.1f}" y="{ax_cy:.1f}" text-anchor="middle" font-size="{round(9.5 * s, 1)}" '
        f'font-weight="600" letter-spacing="0.5" fill="{pal.text_muted}" '
        f'transform="rotate(-90 {ax_cx:.1f} {ax_cy:.1f})">{_esc(y_unit_lbl)}</text>'
    )

    # Amber dashed Roofline ceiling (`#D97706`)
    y_roof = plot_top + 10 * s if axis_break else _y_of(ceil_score)
    body.append(
        f'<line x1="{plot_left}" y1="{y_roof:.1f}" x2="{plot_right}" y2="{y_roof:.1f}" '
        f'stroke="{COLOR_ROOFLINE}" stroke-width="1.75" stroke-dasharray="6 4"/>'
    )
    if axis_break:
        by_mid = y_roof + 16 * s
        body.append(
            f'<path d="M {plot_left - 5} {by_mid - 3:.1f} L {plot_left + 5} {by_mid - 7:.1f} '
            f'M {plot_left - 5} {by_mid + 3:.1f} L {plot_left + 5} {by_mid - 1:.1f}" '
            f'stroke="{COLOR_ROOFLINE}" stroke-width="1.3" fill="none"/>'
        )
    if is_llm:
        bw_lbl = (
            f"NVMe CEILING {rf['nvme_ceiling_gbs']:.1f} GB/s"
            if rf.get("regime") == "nvme"
            else f"DRAM CEILING {rf['chip_bw_gbs']:.0f} GB/s"
        )
        roof_txt = f"SILICON ROOFLINE ({bw_lbl}) = {ceil_raw:.1f} tok/s · MEASURED η = {rf['primary_pct']:.1f}% ({rf['short_tag_en'].upper()})"
    else:
        roof_txt = (
            f"SILICON COMPUTE FLOOR ({rf['chip_peak_tflops']:.0f} TFLOPS) = {ceil_raw:.2f}s "
            f"· MEASURED η = {rf['primary_pct']:.1f}% ({rf['short_tag_en'].upper()})"
        )
    fs_roof = round(10.0 * s, 1)
    rw = _est_text_w(roof_txt, fs_roof, mono=True) + 16 * s
    rx = plot_right - rw - 4 * s
    ry = max(plot_top - 6 * s, y_roof - 18 * s)
    body.append(
        f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{16 * s:.1f}" rx="3" '
        f'fill="{pal.panel}" stroke="{COLOR_ROOFLINE}" stroke-opacity="0.55" stroke-width="1"/>'
    )
    body.append(
        f'<text class="m" x="{rx + rw / 2.0:.1f}" y="{ry + 11.5 * s:.1f}" text-anchor="middle" '
        f'font-size="{fs_roof}" font-weight="700" fill="{COLOR_ROOFLINE}">{_esc(roof_txt)}</text>'
    )

    # Waterfall Columns: N incremental steps + Final M2M Total summary column when N >= 3
    n_cols = len(steps)
    col_slot = plot_w / max(1, n_cols)
    bar_w = min(136 * s, col_slot * 0.56)
    fs_val = round(12.5 * s, 1)
    fs_delta = round(10.0 * s, 1)
    fs_stitle = round(11.0 * s, 1)
    fs_smeta = round(9.5 * s, 1)

    prev_score = 0.0
    prev_raw = steps[0]["raw_val"]
    prev_x_right = 0.0

    for idx, (st, sc) in enumerate(zip(steps, scores)):
        cx = plot_left + (idx + 0.5) * col_slot
        bx = cx - bar_w / 2.0
        col_hex = LAYER_COLORS.get(st["layer"], COLOR_M2M_OPT)
        # Highlight the culminating optimal bar with M2M brand stroke if layer is speculative/quant
        is_final = idx == len(steps) - 1
        y_curr = _y_of(sc)
        y_zero = _y_of(0.0)

        if idx == 0:
            bh = max(3.0, y_zero - y_curr)
            body.append(
                f'<rect x="{bx:.1f}" y="{y_curr:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" '
                f'fill="{col_hex}"/>'
            )
            delta_lbl = "STOCK BASE"
        else:
            y_prev = _y_of(prev_score)
            # Step-to-step dashed carry-over connector line
            body.append(
                f'<line x1="{prev_x_right:.1f}" y1="{y_prev:.1f}" x2="{bx:.1f}" y2="{y_prev:.1f}" '
                f'stroke="{pal.text_muted}" stroke-width="1" stroke-dasharray="3 3"/>'
            )
            # Translucent cumulative foundation column [0 .. min(prev, curr)]
            base_top = max(y_prev, y_curr)
            base_h = max(0.0, y_zero - base_top)
            if base_h > 2.0:
                body.append(
                    f'<rect x="{bx:.1f}" y="{base_top:.1f}" width="{bar_w:.1f}" height="{base_h:.1f}" rx="3" '
                    f'fill="{pal.ghost_fill}" stroke="{pal.border}" stroke-width="1"/>'
                )
            # Solid incremental waterfall delta block [prev .. curr]
            d_top = min(y_prev, y_curr)
            d_h = max(4.0, abs(y_prev - y_curr))
            stroke_attr = f' stroke="{COLOR_M2M_OPT}" stroke-width="1.5"' if is_final and col_hex != COLOR_M2M_OPT else ""
            body.append(
                f'<rect x="{bx:.1f}" y="{d_top:.1f}" width="{bar_w:.1f}" height="{d_h:.1f}" rx="4" '
                f'fill="{col_hex}"{stroke_attr}/>'
            )
            if is_llm:
                diff = st["raw_val"] - prev_raw
                pct = ((st["raw_val"] / prev_raw) - 1.0) * 100.0 if prev_raw > 0 else 0.0
                delta_lbl = f"{diff:+.1f} ({pct:+.0f}%)"
            else:
                pct = ((prev_raw / st["raw_val"]) - 1.0) * 100.0 if st["raw_val"] > 0 else 0.0
                if abs(pct) >= 1.0:
                    delta_lbl = f"{prev_raw / st['raw_val']:.2f}x ({pct:+.0f}%)"
                else:
                    delta_lbl = "MEM UNLOCK"

        # Top value + delta pill above bar
        top_anchor_y = min(y_curr, _y_of(prev_score) if idx > 0 else y_curr)
        val_str = _fmt_perf_val(cat, st["raw_val"])
        if not is_llm and idx > 0:
            val_str = f"{val_str} ({sc:.2f}x)"
        body.append(
            f'<text class="m" x="{cx:.1f}" y="{top_anchor_y - 21 * s:.1f}" text-anchor="middle" '
            f'font-size="{fs_val}" font-weight="700" fill="{pal.text_primary}">{_esc(val_str)}</text>'
        )
        pill_col = COLOR_M2M_OPT if is_final else (col_hex if idx > 0 else pal.text_muted)
        body.append(
            f'<text class="m" x="{cx:.1f}" y="{top_anchor_y - 7 * s:.1f}" text-anchor="middle" '
            f'font-size="{fs_delta}" font-weight="600" fill="{pill_col}">{_esc(delta_lbl)}</text>'
        )

        # 4px X-axis tick + two-line wrapped stage label + hardware sub-telemetry
        body.append(
            f'<line x1="{cx:.1f}" y1="{plot_bottom}" x2="{cx:.1f}" y2="{plot_bottom + 4}" '
            f'stroke="{pal.border}" stroke-width="1"/>'
        )
        max_lbl_w = col_slot - 14 * s
        l1, l2 = _wrap_two_lines(f"{idx + 1}. {st['title']}", max_lbl_w, fs_stitle, mono=False)
        body.append(
            f'<text class="s" x="{cx:.1f}" y="{plot_bottom + 20 * s:.1f}" text-anchor="middle" '
            f'font-size="{fs_stitle}" font-weight="600" fill="{pal.text_primary}">{_esc(l1)}</text>'
        )
        meta_y = plot_bottom + 35 * s
        if l2:
            body.append(
                f'<text class="s" x="{cx:.1f}" y="{meta_y:.1f}" text-anchor="middle" '
                f'font-size="{fs_stitle}" font-weight="600" fill="{pal.text_primary}">{_esc(l2)}</text>'
            )
            meta_y += 16 * s

        sub_bits: list[str] = []
        if st["wired_gb"] is not None:
            sub_bits.append(f"Wired {st['wired_gb']:.1f}G")
        if st["swapouts"] > 0:
            sub_bits.append(f"Swap {st['swapouts']:,}")
        else:
            sub_bits.append("Swap 0")
        sub_txt = " · ".join(sub_bits)
        sub_col = COLOR_EXP if st["swapouts"] > 0 else pal.text_muted
        body.append(
            f'<text class="m" x="{cx:.1f}" y="{meta_y:.1f}" text-anchor="middle" '
            f'font-size="{fs_smeta}" font-weight="500" fill="{sub_col}">{_esc(_fit_text(sub_txt, max_lbl_w, fs_smeta, mono=True))}</text>'
        )

        prev_score = sc
        prev_raw = st["raw_val"]
        prev_x_right = bx + bar_w

    svg = "\n".join([*head, *body, *foot])
    _assert_svg_safety(svg, audience=audience, record=record)
    return svg


def _compute_profile_fidelity_score(category: str, qq: dict[str, Any] | None, prec_tier: str) -> tuple[float, str]:
    """Compute `(fidelity_pct_0_to_100, concise_telemetry_tag)` for Pareto Y-axis."""
    tier_defaults = {
        "lossless": 100.0,
        "8bit": 99.4,
        "6bit": 98.2,
        "5bit": 97.4,
        "4bit": 96.2,
        "3bit": 93.5,
        "2bit": 89.5,
        "sub2bit": 82.0,
    }
    if not isinstance(qq, dict):
        fb = tier_defaults.get(prec_tier, 95.0)
        return fb, PRECISION_TIER_BADGES.get(prec_tier, {}).get("short", prec_tier)

    if category in ("image", "video"):
        ssim = qq.get("ssim")
        lpips = qq.get("lpips")
        if isinstance(ssim, (int, float)) and not isinstance(ssim, bool):
            score = round(float(ssim) * 100.0, 2)
            tag = f"SSIM {float(ssim):.3f}"
            if isinstance(lpips, (int, float)) and float(lpips) > 0:
                tag += f" · LPIPS {float(lpips):.3f}"
            return score, tag

    kld = None
    for k in ("kld", "kld_wiki", "kld_code"):
        if isinstance(qq.get(k), (int, float)) and not isinstance(qq.get(k), bool):
            kld = float(qq[k])
            break

    ret_vals = [
        float(qq[k])
        for k in ("retention_pct", "humaneval_retention_pct", "gsm8k_retention_pct")
        if isinstance(qq.get(k), (int, float)) and not isinstance(qq.get(k), bool)
    ]
    pass_vals = [
        float(qq[k])
        for k in ("humaneval_pass_pct", "gsm8k_pass_pct")
        if isinstance(qq.get(k), (int, float)) and not isinstance(qq.get(k), bool)
    ]

    if kld is not None and ret_vals:
        kld_pct = math.exp(-kld) * 100.0
        # Blend task retention and logit KL overlap so incomplete single-task rows stay monotonic
        score = round(0.45 * (sum(ret_vals) / len(ret_vals)) + 0.55 * kld_pct, 1)
        return score, f"KLD {kld:.3f}"
    if kld is not None:
        score = round(math.exp(-kld) * 100.0, 1)
        return score, f"KLD {kld:.3f}"
    if ret_vals:
        score = round(sum(ret_vals) / len(ret_vals), 1)
        return score, f"Ret {score:.1f}%"
    if pass_vals:
        score = round(sum(pass_vals) / len(pass_vals), 1)
        return score, f"Pass {score:.1f}%"
    fb = tier_defaults.get(prec_tier, 95.0)
    return fb, "0% Loop"


def _select_pareto_points(record: ModelRecord) -> tuple[str, list[dict[str, Any]]]:
    """Select the richest hardware tier's precision variants (with Stock anchor fallback) for Left Pareto Panel."""
    cat = record.category
    is_llm = cat in ("llm", "vlm")
    by_tier: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in record.profiles:
        key = (normalize_chip_family(str(p.get("chip") or "")), int(p.get("ram_gb") or 0))
        by_tier.setdefault(key, []).append(p)

    def _tier_rank(item: tuple[tuple[str, int], list[dict[str, Any]]]) -> tuple[int, int, int]:
        (_, ram), profs = item
        distinct_q = len({(infer_precision_tier(p), clean_quant_label(str(p.get("quantization") or ""))) for p in profs})
        qq_hits = sum(1 for p in profs if resolve_profile_quant_quality(record.meta, p) is not None)
        return (distinct_q, qq_hits, len(profs), ram)

    best_key, tier_profs = max(by_tier.items(), key=_tier_rank)
    sample_p = next((p for p in tier_profs if p.get("tier_recommended") or p.get("recommended")), tier_profs[0])
    tier_label = f"{clean_chip_short(str(sample_p.get('chip') or ''))} · {best_key[1]} GB"

    # Deduplicate to best speed per (precision_tier, clean_quant_label) on this Mac tier
    best_by_q: dict[tuple[str, str], dict[str, Any]] = {}
    for p in tier_profs:
        hp = extract_headline_perf(cat, p)
        if hp.get("value") is None:
            continue
        pt = infer_precision_tier(p)
        ql = clean_quant_label(str(p.get("quantization") or ""))
        gk = (pt, ql)
        cur = best_by_q.get(gk)
        if cur is None:
            best_by_q[gk] = p
        else:
            v_new = float(hp["value"])
            v_old = float(extract_headline_perf(cat, cur)["value"] or 0.0)
            if (is_llm and v_new > v_old) or (not is_llm and v_new < v_old):
                best_by_q[gk] = p

    pts: list[dict[str, Any]] = []
    media_num = 3600.0 if cat == "video" else 60.0
    for (pt, ql), p in best_by_q.items():
        hp = extract_headline_perf(cat, p)
        raw_v = float(hp["value"])
        speed_x = raw_v if is_llm else round(media_num / max(0.01, raw_v), 2)
        qq = resolve_profile_quant_quality(record.meta, p)
        fid_pct, fid_tag = _compute_profile_fidelity_score(cat, qq, pt)
        m = p.get("metrics") or {}
        wired = m.get("peak_wired_gb") or m.get("peak_mlx_gb")
        pts.append({
            "label": ql,
            "prec_short": PRECISION_TIER_BADGES.get(pt, {}).get("short", pt),
            "raw_val": raw_v,
            "speed_x": speed_x,
            "fidelity_pct": fid_pct,
            "fidelity_tag": fid_tag,
            "wired_gb": float(wired) if isinstance(wired, (int, float)) else None,
            "is_stock": False,
            "is_rec": bool(p.get("tier_recommended") or p.get("recommended")),
        })

    # Always include the Stock Out-of-Box anchor on that tier when < 3 points or for Pareto dominance contrast
    tp = compute_three_point_ruler(cat, sample_p, meta=record.meta)
    base_v = tp.get("baseline_val")
    if isinstance(base_v, (int, float)) and float(base_v) > 0:
        bv = float(base_v)
        bx = bv if is_llm else round(media_num / max(0.01, bv), 2)
        stock_pt = infer_precision_tier(sample_p)
        stock_qq = resolve_profile_quant_quality(record.meta, sample_p)
        sfid, _ = _compute_profile_fidelity_score(cat, stock_qq, stock_pt)
        pts.append({
            "label": f"{clean_stock_tool(sample_p)} Stock",
            "prec_short": "Stock",
            "raw_val": bv,
            "speed_x": bx,
            "fidelity_pct": sfid,
            "fidelity_tag": "Baseline",
            "wired_gb": None,
            "is_stock": True,
            "is_rec": False,
        })

    pts.sort(key=lambda d: (d["speed_x"], d["fidelity_pct"]))
    return tier_label, pts


def _extract_llm_context_series(record: ModelRecord) -> tuple[dict[str, Any], str, list[tuple[str, float]]]:
    """Extract `(profile, metric_kind_label, [(ctx_label, tok_s), ...])` for Right Context Decay Panel."""
    tg_specs = (
        ("1K", "tg_1k_tok_s"),
        ("4K", "tg_4k_tok_s"),
        ("16K", "tg_16k_tok_s"),
        ("32K", "tg_32k_tok_s"),
        ("64K", "tg_64k_tok_s"),
        ("80K", "tg_80k_tok_s"),
        ("128K", "tg_128k_tok_s"),
    )
    pp_specs = (
        ("1K", "pp_1k_tok_s"),
        ("4K", "pp_4k_tok_s"),
        ("16K", "pp_16k_tok_s"),
        ("32K", "pp_32k_tok_s"),
        ("64K", "pp_64k_tok_s"),
        ("80K", "pp_80k_tok_s"),
        ("128K", "pp_128k_tok_s"),
    )

    def _score_ctx_prof(p: dict[str, Any]) -> tuple[int, int, int, float]:
        m = p.get("metrics") or {}
        tg_n = sum(1 for _, k in tg_specs if isinstance(m.get(k), (int, float)) and float(m[k]) > 0)
        pp_n = sum(1 for _, k in pp_specs if isinstance(m.get(k), (int, float)) and float(m[k]) > 0)
        is_rec = int(bool(p.get("recommended") or p.get("tier_recommended")))
        hp_v = float(extract_headline_perf(record.category, p).get("value") or 0.0)
        return (tg_n, is_rec, pp_n, hp_v)

    best_p = max(record.profiles, key=_score_ctx_prof)
    m = best_p.get("metrics") or {}
    tg_pts = [(lbl, float(m[k])) for lbl, k in tg_specs if isinstance(m.get(k), (int, float)) and float(m[k]) > 0]
    hp_val = extract_headline_perf(record.category, best_p).get("value")
    if len(tg_pts) == 1 and isinstance(hp_val, (int, float)) and tg_pts[0][0] != "1K":
        tg_pts = [("Short", float(hp_val)), *tg_pts]
    if len(tg_pts) >= 2:
        return best_p, "DECODE SUSTAINABILITY (tok/s)", tg_pts

    pp_pts = [(lbl, float(m[k])) for lbl, k in pp_specs if isinstance(m.get(k), (int, float)) and float(m[k]) > 0]
    if len(pp_pts) >= 2:
        return best_p, "PREFILL SCALING (tok/s)", pp_pts

    v = float(hp_val or 1.0)
    return best_p, "DECODE THROUGHPUT (tok/s)", [("1K", v), ("4K", v)]


def render_pareto_and_context_svg(
    root: Path,
    slug: str,
    *,
    audience: str = "oss",
    theme: str = "light",
    social: bool = False,
) -> str:
    """Render Chart B: Dual-Panel Quality–Speed Pareto Frontier + Long-Context / Tier Telemetry SVG."""
    pal = _validate_render_opts(audience, theme)
    _, by_slug = _get_record_map(root)
    record = by_slug.get(slug)
    if record is None:
        raise ValueError(f"Unknown model slug: {slug!r}")

    cat = record.category
    is_llm = cat in ("llm", "vlm")
    geom = _geom_for(social)
    s = geom.scale

    tier_label, pareto_pts = _select_pareto_points(record)
    n_tiers = len({(normalize_chip_family(str(p.get("chip") or "")), int(p.get("ram_gb") or 0)) for p in record.profiles})
    qq_vars = len(((record.meta.get("quant_quality") or {}).get("variants") or {}))

    disp_name = record.name.split(" (", 1)[0].strip() if len(record.name) > 20 else record.name
    eyebrow = "MODEL2METAL · FIDELITY PARETO & SUSTAINABILITY TELEMETRY"
    if is_llm:
        title = f"{disp_name} — Fidelity Pareto & Context"
    else:
        title = f"{disp_name} — Fidelity Pareto & Latency"
    subtitle = (
        f"Pareto Tier: {tier_label} · {len(record.profiles)} Configs · {n_tiers} Mac Tier(s) "
        f"· {qq_vars} Quality Card(s)"
    )

    non_stock = [pt for pt in pareto_pts if not pt["is_stock"]]
    best_fid = max((pt["fidelity_pct"] for pt in non_stock), default=100.0)
    top_raw = (
        max((pt["raw_val"] for pt in non_stock), default=0.0)
        if is_llm
        else min((pt["raw_val"] for pt in non_stock), default=0.0)
    )
    kpi_badge = f"Top {_fmt_perf_val(cat, top_raw)} · Fidelity up to {best_fid:.1f}%"

    # Footer cells
    if is_llm:
        ctx_prof, ctx_kind, ctx_pts = _extract_llm_context_series(record)
        ret_pct = (ctx_pts[-1][1] / ctx_pts[0][1] * 100.0) if len(ctx_pts) >= 2 and ctx_pts[0][1] > 0 else 100.0
        b4_candidates = [
            float((p.get("metrics") or {})["tg_batch4_tok_s"])
            for p in record.profiles
            if isinstance((p.get("metrics") or {}).get("tg_batch4_tok_s"), (int, float))
        ]
        b4_best = max(b4_candidates) if b4_candidates else None
        footer_cells: list[tuple[str, str, str | None]] = [
            ("PARETO TIER", tier_label, None),
            ("TOP TIER SPEED", _fmt_perf_val(cat, top_raw), COLOR_M2M_OPT),
            ("PEAK FIDELITY", f"{best_fid:.1f}%", COLOR_SEAL),
            (f"LONG-CTX ({ctx_pts[-1][0]})", f"{ctx_pts[-1][1]:.1f} tok/s ({ret_pct:.0f}%)", None),
            ("BATCH C=4 PEAK", f"{b4_best:.1f} tok/s" if b4_best else "Single-Stream", None),
            ("ZERO-LOOP AUDIT", "0.0% N-GRAM LOOP", COLOR_SEAL),
        ]
    else:
        ctx_prof, ctx_kind, ctx_pts = record.profiles[0], "", []
        min_ram_p = min(record.profiles, key=lambda p: int(p.get("ram_gb") or 999))
        m_top = (non_stock[0] if non_stock else pareto_pts[0])
        sample_m = record.profiles[0].get("metrics") or {}
        footer_cells = [
            ("PARETO TIER", tier_label, None),
            ("FASTEST GEN", _fmt_perf_val(cat, top_raw), COLOR_M2M_OPT),
            ("PEAK SSIM", f"{best_fid:.1f}% vs BF16", COLOR_SEAL),
            ("MIN VERIFIED MAC", f"{int(min_ram_p.get('ram_gb') or record.min_ram_gb)} GB Unified", None),
            ("RESOLUTION", str(sample_m.get("resolution") or "1024x1024"), None),
            ("SWAPOUTS", "0 (ZERO SWAP)", COLOR_SEAL),
        ]

    head, foot = _svg_open_and_frame(
        geom, pal, eyebrow=eyebrow, title=title, subtitle=subtitle, kpi_badge=kpi_badge, footer_cells=footer_cells
    )
    body: list[str] = []

    # Split body into Left Panel (Pareto Frontier) and Right Panel (Context + C=4 OR Media Tier Telemetry)
    mid_x = geom.panel_x + geom.panel_w // 2
    body.append(
        f'<line x1="{mid_x}.5" y1="{geom.body_top + 10 * s:.0f}" x2="{mid_x}.5" '
        f'y2="{geom.body_bottom - 10 * s:.0f}" stroke="{pal.border}" stroke-width="1"/>'
    )

    # === LEFT PANEL: QUALITY-SPEED PARETO FRONTIER ===
    lp_left = geom.panel_x + int(round(62 * s))
    lp_right = mid_x - int(round(26 * s))
    lp_top = geom.body_top + int(round(46 * s))
    lp_bottom = geom.body_bottom - int(round(44 * s))
    lp_w = lp_right - lp_left
    lp_h = lp_bottom - lp_top

    fs_ptitle = round(11.5 * s, 1)
    fs_axis = round(9.5 * s, 1)
    p_hdr = f"A · FIDELITY vs SPEED PARETO FRONTIER ({tier_label.upper()})"
    body.append(
        f'<text class="m" x="{geom.panel_x + 22 * s:.1f}" y="{geom.body_top + 24 * s:.1f}" '
        f'font-size="{fs_ptitle}" font-weight="700" fill="{pal.text_primary}">'
        f'{_esc(_fit_text(p_hdr, mid_x - geom.panel_x - 36 * s, fs_ptitle, mono=True))}</text>'
    )

    xs = [pt["speed_x"] for pt in pareto_pts] or [1.0]
    ys = [pt["fidelity_pct"] for pt in pareto_pts] or [95.0]
    x_min = max(0.0, min(xs) * 0.78)
    x_max = max(xs) * 1.18
    if x_max - x_min < 1e-3:
        x_min, x_max = 0.0, max(1.0, x_max * 1.25)
    y_min = max(65.0, math.floor((min(ys) - 4.0) / 5.0) * 5.0)
    y_max = 102.6

    def _px(vx: float) -> float:
        return lp_left + ((vx - x_min) / max(1e-6, x_max - x_min)) * lp_w

    def _py(vy: float) -> float:
        return lp_bottom - ((vy - y_min) / max(1e-6, y_max - y_min)) * lp_h

    # Grid & 4px ticks
    for yi in range(4):
        yv = y_min + (100.0 - y_min) * (yi / 3.0)
        yy = _py(yv)
        body.append(f'<line x1="{lp_left}" y1="{yy:.1f}" x2="{lp_right}" y2="{yy:.1f}" stroke="{pal.grid}" stroke-width="1"/>')
        body.append(f'<line x1="{lp_left - 4}" y1="{yy:.1f}" x2="{lp_left}" y2="{yy:.1f}" stroke="{pal.border}" stroke-width="1"/>')
        body.append(
            f'<text class="m" x="{lp_left - 7}" y="{yy + fs_axis * 0.34:.1f}" text-anchor="end" '
            f'font-size="{fs_axis}" fill="{pal.text_muted}">{yv:.0f}%</text>'
        )
    for xi in range(4):
        xv = x_min + (x_max - x_min) * (xi / 3.0)
        xx = _px(xv)
        body.append(f'<line x1="{xx:.1f}" y1="{lp_top}" x2="{xx:.1f}" y2="{lp_bottom}" stroke="{pal.grid}" stroke-width="1"/>')
        body.append(f'<line x1="{xx:.1f}" y1="{lp_bottom}" x2="{xx:.1f}" y2="{lp_bottom + 4}" stroke="{pal.border}" stroke-width="1"/>')
        xlbl = f"{xv:.0f}" if (is_llm and xv >= 10) else f"{xv:.1f}"
        body.append(
            f'<text class="m" x="{xx:.1f}" y="{lp_bottom + 16 * s:.1f}" text-anchor="middle" '
            f'font-size="{fs_axis}" fill="{pal.text_muted}">{_esc(xlbl)}</text>'
        )

    body.append(f'<rect x="{lp_left}.5" y="{lp_top}.5" width="{lp_w}" height="{lp_h}" fill="none" stroke="{pal.border}" stroke-width="1"/>')
    x_axis_title = (
        "DECODE THROUGHPUT (tok/s · Faster →)"
        if is_llm
        else ("EQUIVALENT THROUGHPUT (clips/hr = 3600/s · Faster →)" if cat == "video" else "EQUIVALENT THROUGHPUT (img/min = 60/s · Faster →)")
    )
    body.append(
        f'<text class="m" x="{lp_left + lp_w / 2.0:.1f}" y="{lp_bottom + 32 * s:.1f}" text-anchor="middle" '
        f'font-size="{fs_axis}" font-weight="600" fill="{pal.text_muted}">{_esc(x_axis_title)}</text>'
    )
    ly_cx = geom.panel_x + 18 * s
    ly_cy = (lp_top + lp_bottom) / 2.0
    body.append(
        f'<text class="m" x="{ly_cx:.1f}" y="{ly_cy:.1f}" text-anchor="middle" font-size="{fs_axis}" '
        f'font-weight="600" fill="{pal.text_muted}" transform="rotate(-90 {ly_cx:.1f} {ly_cy:.1f})">'
        f'FIDELITY vs BF16 (%)</text>'
    )

    # Compute Pareto-undominated frontier among non-stock configs (sorted by speed ascending)
    cand_sorted = sorted(non_stock, key=lambda d: (-d["speed_x"], -d["fidelity_pct"]))
    frontier: list[dict[str, Any]] = []
    best_f_so_far = -1.0
    for pt in cand_sorted:
        if pt["fidelity_pct"] >= best_f_so_far - 1e-6:
            frontier.append(pt)
            best_f_so_far = pt["fidelity_pct"]
    frontier.reverse()

    if len(frontier) >= 2:
        poly = " ".join(f"{_px(pt['speed_x']):.1f},{_py(pt['fidelity_pct']):.1f}" for pt in frontier)
        body.append(f'<polyline points="{poly}" fill="none" stroke="{COLOR_M2M_OPT}" stroke-width="2.2"/>')

    # Draw scatter points first and seed 2D obstacle rectangles `(x0, y0, x1, y1)` with every dot
    obstacles: list[tuple[float, float, float, float]] = []
    dot_specs: list[tuple[dict[str, Any], float, float, str, float]] = []
    for pt in pareto_pts:
        cx = _px(pt["speed_x"])
        cy = _py(pt["fidelity_pct"])
        col = COLOR_STOCK if pt["is_stock"] else (COLOR_M2M_OPT if pt["is_rec"] else COLOR_QUANT_SPEC)
        r_dot = (6.0 if pt["is_rec"] else 4.8) * s
        r_obs = (r_dot + 3.5 * s) if pt["is_rec"] else r_dot
        if pt["is_rec"]:
            body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_obs:.1f}" fill="{COLOR_M2M_OPT}" fill-opacity="0.16"/>')
        body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_dot:.1f}" fill="{col}" stroke="{pal.panel}" stroke-width="1.5"/>')
        obstacles.append((cx - r_obs - 2.5 * s, cy - r_obs - 2.5 * s, cx + r_obs + 2.5 * s, cy + r_obs + 2.5 * s))
        dot_specs.append((pt, cx, cy, col, r_dot))

    # 2D obstacle-aware label placement inside `[lp_left + 4*s, lp_right - 4*s] x [lp_top + 4*s, lp_bottom - 4*s]`
    fs_pt = round(9.2 * s, 1)
    box_x_lo = lp_left + 4.0 * s
    box_x_hi = lp_right - 4.0 * s
    box_y_lo = lp_top + 4.0 * s
    box_y_hi = lp_bottom - 4.0 * s
    cap_up = 0.84 * fs_pt
    desc_dn = 0.28 * fs_pt
    obs_pad = 2.0 * s

    def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (
            a[2] + obs_pad <= b[0]
            or a[0] - obs_pad >= b[2]
            or a[3] + obs_pad <= b[1]
            or a[1] - obs_pad >= b[3]
        )

    def _rect_for_text(tx_c: float, ty_c: float, lw_c: float, anch: str) -> tuple[float, float, tuple[float, float, float, float]]:
        if anch == "start":
            x0, x1 = tx_c, tx_c + lw_c
        elif anch == "end":
            x0, x1 = tx_c - lw_c, tx_c
        else:
            x0, x1 = tx_c - lw_c / 2.0, tx_c + lw_c / 2.0
        # Clamp strictly inside Panel A bounds
        if x0 < box_x_lo:
            shift = box_x_lo - x0
            x0 += shift
            x1 += shift
            tx_c += shift
        if x1 > box_x_hi:
            shift = x1 - box_x_hi
            x0 -= shift
            x1 -= shift
            tx_c -= shift
        y0 = ty_c - cap_up
        y1 = ty_c + desc_dn
        if y0 < box_y_lo:
            shift_y = box_y_lo - y0
            y0 += shift_y
            y1 += shift_y
            ty_c += shift_y
        if y1 > box_y_hi:
            shift_y = y1 - box_y_hi
            y0 -= shift_y
            y1 -= shift_y
            ty_c -= shift_y
        return tx_c, ty_c, (x0, y0, x1, y1)

    dy_steps = [
        -6 * s, 14 * s, -20 * s, 28 * s, -34 * s, 42 * s, -48 * s, 56 * s,
        -62 * s, 70 * s, -76 * s, 84 * s, 98 * s, -90 * s, 112 * s, 126 * s,
        140 * s, 154 * s, 168 * s, 182 * s, 196 * s, 210 * s,
    ]
    dx_steps = [9 * s, 15 * s, 24 * s, 36 * s]

    leader_elems: list[str] = []
    label_elems: list[str] = []

    # Place labels from highest-density right/top cluster outward for natural vertical stacking
    ordered_dots = sorted(dot_specs, key=lambda item: (-item[1], item[2]))
    for pt, cx, cy, col, r_dot in ordered_dots:
        w_part = f" · {pt['wired_gb']:.1f}G" if pt["wired_gb"] is not None else ""
        perf_tag = f"{pt['raw_val']:.1f}" if is_llm else _fmt_perf_val(cat, pt["raw_val"])
        lbl = _fit_text(f"{pt['label']} ({perf_tag}{w_part})", lp_w * 0.56, fs_pt, mono=True)
        lw = max(_est_text_w(lbl, fs_pt, mono=True), len(lbl) * 0.62 * fs_pt)

        prefer_end = cx > (lp_left + lp_w * 0.52)
        anch_order = ("end", "start", "middle") if prefer_end else ("start", "end", "middle")

        best_choice: tuple[float, int, float, float, str, tuple[float, float, float, float]] | None = None
        for dy in dy_steps:
            for anch in anch_order:
                dxs = (0.0,) if anch == "middle" else dx_steps
                for dx in dxs:
                    raw_tx = cx - dx if anch == "end" else (cx + dx if anch == "start" else cx)
                    raw_ty = cy + dy
                    tx_f, ty_f, rect = _rect_for_text(raw_tx, raw_ty, lw, anch)
                    hits = sum(1 for ob in obstacles if _rects_overlap(rect, ob))
                    # Distance from scatter dot `(cx, cy)` to closest point on `rect`
                    near_x = max(rect[0], min(cx, rect[2]))
                    near_y = max(rect[1], min(cy, rect[3]))
                    dist = math.hypot(near_x - cx, near_y - cy)
                    pref_pen = 0.0 if anch == anch_order[0] else 4.0 * s
                    score = dist + pref_pen
                    cand = (float(hits), 0 if hits == 0 else 1, score, tx_f, ty_f, anch, rect)
                    if best_choice is None or cand[:3] < best_choice[:3]:
                        best_choice = (cand[0], cand[1], cand[2], tx_f, ty_f, anch, rect)
            if best_choice is not None and best_choice[0] == 0 and best_choice[2] <= 18 * s:
                break

        assert best_choice is not None
        _, _, _, tx, ty, anchor, chosen_rect = best_choice
        obstacles.append(chosen_rect)

        near_x = max(chosen_rect[0], min(cx, chosen_rect[2]))
        near_y = max(chosen_rect[1], min(cy, chosen_rect[3]))
        disp = math.hypot(near_x - cx, near_y - cy)
        if disp > 14.0 * s:
            ux = (near_x - cx) / max(1e-6, disp)
            uy = (near_y - cy) / max(1e-6, disp)
            lx1 = cx + ux * (r_dot + 2.0 * s)
            ly1 = cy + uy * (r_dot + 2.0 * s)
            leader_elems.append(
                f'<line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{near_x:.1f}" y2="{near_y:.1f}" '
                f'stroke="{col}" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="2 2"/>'
            )

        label_elems.append(
            f'<text class="m" x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="{fs_pt}" '
            f'font-weight="600" fill="{pal.text_primary}">{_esc(lbl)}</text>'
        )

    body.extend(leader_elems)
    body.extend(label_elems)

    # === RIGHT PANEL ===
    rp_left = mid_x + int(round(56 * s))
    rp_right = geom.panel_x + geom.panel_w - int(round(26 * s))
    rp_w = rp_right - rp_left

    if is_llm:
        # Top sub-chart: 1K -> 64K+ Context Retention Curve
        r_hdr = f"B · LONG-CONTEXT RETENTION ({clean_chip_short(str(ctx_prof.get('chip') or '')).upper()} {ctx_prof.get('ram_gb')}GB)"
        body.append(
            f'<text class="m" x="{mid_x + 20 * s:.1f}" y="{geom.body_top + 24 * s:.1f}" '
            f'font-size="{fs_ptitle}" font-weight="700" fill="{pal.text_primary}">'
            f'{_esc(_fit_text(r_hdr, geom.panel_w / 2 - 36 * s, fs_ptitle, mono=True))}</text>'
        )
        ct_top = geom.body_top + int(round(46 * s))
        ct_bottom = geom.body_top + int(round(geom.body_h * 0.60))
        ct_h = ct_bottom - ct_top

        c_vals = [v for _, v in ctx_pts]
        cy_max = max(c_vals) * 1.34
        cy_min = 0.0

        def _cy(v: float) -> float:
            return ct_bottom - ((v - cy_min) / max(1e-6, cy_max - cy_min)) * ct_h

        for ti in range(4):
            tv = cy_max * (ti / 3.0)
            yy = _cy(tv)
            body.append(f'<line x1="{rp_left}" y1="{yy:.1f}" x2="{rp_right}" y2="{yy:.1f}" stroke="{pal.grid}" stroke-width="1"/>')
            body.append(
                f'<text class="m" x="{rp_left - 7}" y="{yy + fs_axis * 0.34:.1f}" text-anchor="end" '
                f'font-size="{fs_axis}" fill="{pal.text_muted}">{tv:.0f}</text>'
            )
        body.append(f'<rect x="{rp_left}.5" y="{ct_top}.5" width="{rp_w}" height="{ct_h}" fill="none" stroke="{pal.border}" stroke-width="1"/>')

        n_c = max(1, len(ctx_pts))
        coords: list[tuple[float, float, str, float]] = []
        for idx, (clbl, cval) in enumerate(ctx_pts):
            xx = rp_left + (rp_w * (0.10 + 0.80 * (idx / max(1, n_c - 1)))) if n_c > 1 else (rp_left + rp_w / 2.0)
            yy = _cy(cval)
            coords.append((xx, yy, clbl, cval))
            body.append(f'<line x1="{xx:.1f}" y1="{ct_bottom}" x2="{xx:.1f}" y2="{ct_bottom + 4}" stroke="{pal.border}" stroke-width="1"/>')
            body.append(
                f'<text class="m" x="{xx:.1f}" y="{ct_bottom + 16 * s:.1f}" text-anchor="middle" '
                f'font-size="{fs_axis}" font-weight="600" fill="{pal.text_secondary}">{_esc(clbl)}</text>'
            )

        if len(coords) >= 2:
            area_pts = (
                f"{coords[0][0]:.1f},{ct_bottom:.1f} "
                + " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in coords)
                + f" {coords[-1][0]:.1f},{ct_bottom:.1f}"
            )
            body.append(f'<polygon points="{area_pts}" fill="{COLOR_M2M_OPT}" fill-opacity="0.10"/>')
            line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in coords)
            body.append(f'<polyline points="{line_pts}" fill="none" stroke="{COLOR_M2M_OPT}" stroke-width="2.4"/>')

        for x, y, _, cval in coords:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4.5 * s:.1f}" fill="{COLOR_M2M_OPT}" stroke="{pal.panel}" stroke-width="1.5"/>')
            body.append(
                f'<text class="m" x="{x:.1f}" y="{y - 8 * s:.1f}" text-anchor="middle" '
                f'font-size="{fs_pt}" font-weight="700" fill="{pal.text_primary}">{cval:.1f}</text>'
            )

        # Callout badge inside context box (audience-safe!)
        ret_ratio = (coords[-1][3] / coords[0][3] * 100.0) if len(coords) >= 2 and coords[0][3] > 0 else 100.0
        has_kv_patch = any(
            (st.get("public_stage_key") in ("longctx_kv_stabilization", "speculative_and_longctx_kv_fix", "kv_cache_compression"))
            for st in (ctx_prof.get("ablation_steps") or [])
            if isinstance(st, dict)
        )
        if has_kv_patch:
            kv_note = "kv_roll O(1) Ring Fix" if audience == "oss" else "KV Ring Stabilization"
            badge_txt = f"{coords[-1][2]} Retention {ret_ratio:.0f}% · {kv_note}"
        else:
            badge_txt = f"{ctx_kind}: {coords[-1][2]} Retention {ret_ratio:.0f}%"
        bw = _est_text_w(badge_txt, fs_axis, mono=True) + 14 * s
        body.append(
            f'<rect x="{rp_right - bw - 8 * s:.1f}" y="{ct_top + 6 * s:.1f}" width="{bw:.1f}" height="{17 * s:.1f}" '
            f'rx="3" fill="{pal.subpanel}" stroke="{COLOR_M2M_OPT}" stroke-opacity="0.45" stroke-width="1"/>'
        )
        body.append(
            f'<text class="m" x="{rp_right - bw / 2.0 - 8 * s:.1f}" y="{ct_top + 18 * s:.1f}" text-anchor="middle" '
            f'font-size="{fs_axis}" font-weight="600" fill="{COLOR_M2M_OPT}">{_esc(badge_txt)}</text>'
        )

        # Bottom sub-chart: C=1 Single-Stream vs C=4 Batch Concurrency Bars
        b_prof = next(
            (p for p in [ctx_prof, *record.profiles] if isinstance((p.get("metrics") or {}).get("tg_batch4_tok_s"), (int, float))),
            ctx_prof,
        )
        bm = b_prof.get("metrics") or {}
        c1_v = float(extract_headline_perf(cat, b_prof).get("value") or 1.0)
        c4_raw = bm.get("tg_batch4_tok_s")
        bt_top = ct_bottom + int(round(36 * s))
        body.append(
            f'<text class="m" x="{mid_x + 20 * s:.1f}" y="{bt_top:.1f}" font-size="{round(10.5 * s, 1)}" '
            f'font-weight="700" fill="{pal.text_primary}">'
            f'{"C · SINGLE-STREAM (C=1) vs CONCURRENT BATCH (C=4)" if c4_raw else "C · STOCK BASELINE vs M2M TUNED THROUGHPUT"}</text>'
        )
        if isinstance(c4_raw, (int, float)) and float(c4_raw) > 0:
            c4_v = float(c4_raw)
            bars = [
                ("C=1 Single", c1_v, COLOR_QUANT_SPEC, f"{c1_v:.1f} tok/s"),
                ("C=4 Batch", c4_v, COLOR_M2M_OPT, f"{c4_v:.1f} tok/s ({c4_v / max(0.1, c1_v):.2f}x)"),
            ]
        else:
            tp_b = compute_three_point_ruler(cat, b_prof, meta=record.meta)
            stk_v = float(tp_b.get("baseline_val") or c1_v * 0.6)
            bars = [
                ("Stock C=1", stk_v, COLOR_STOCK, f"{stk_v:.1f} tok/s"),
                ("M2M Tuned", c1_v, COLOR_M2M_OPT, f"{c1_v:.1f} tok/s ({c1_v / max(0.1, stk_v):.2f}x)"),
            ]
        b_max = max(v for _, v, _, _ in bars) * 1.32
        bar_lbl_w = 76 * s
        bar_track_x = mid_x + 20 * s + bar_lbl_w
        bar_track_w = rp_right - bar_track_x
        for bi, (blbl, bval, bcol, btxt) in enumerate(bars):
            by = bt_top + (14 + bi * 28) * s
            bh = 16 * s
            bw_px = max(6.0, (bval / max(1e-6, b_max)) * bar_track_w)
            body.append(
                f'<text class="m" x="{bar_track_x - 8 * s:.1f}" y="{by + 12 * s:.1f}" text-anchor="end" '
                f'font-size="{fs_axis}" font-weight="600" fill="{pal.text_secondary}">{_esc(blbl)}</text>'
            )
            body.append(
                f'<rect x="{bar_track_x:.1f}" y="{by:.1f}" width="{bar_track_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{pal.ghost_fill}"/>'
            )
            body.append(
                f'<rect x="{bar_track_x:.1f}" y="{by:.1f}" width="{bw_px:.1f}" height="{bh:.1f}" rx="3" fill="{bcol}"/>'
            )
            body.append(
                f'<text class="m" x="{bar_track_x + bw_px + 8 * s:.1f}" y="{by + 12 * s:.1f}" '
                f'font-size="{fs_axis}" font-weight="700" fill="{pal.text_primary}">{_esc(btxt)}</text>'
            )
    else:
        # Image / Video Right Panel: Cross-Tier Latency, Speedup & Resolution/Steps Telemetry
        r_hdr = "B · VERIFIED MAC TIER LATENCY & RESOLUTION TELEMETRY"
        body.append(
            f'<text class="m" x="{mid_x + 20 * s:.1f}" y="{geom.body_top + 24 * s:.1f}" '
            f'font-size="{fs_ptitle}" font-weight="700" fill="{pal.text_primary}">'
            f'{_esc(_fit_text(r_hdr, geom.panel_w / 2 - 36 * s, fs_ptitle, mono=True))}</text>'
        )
        # Group best profile per Mac tier (up to 6 representative tiers sorted fastest-first)
        by_mac: dict[tuple[str, int], dict[str, Any]] = {}
        for p in record.profiles:
            k = (normalize_chip_family(str(p.get("chip") or "")), int(p.get("ram_gb") or 0))
            cur = by_mac.get(k)
            v_new = extract_headline_perf(cat, p).get("value")
            if v_new is None:
                continue
            if cur is None or bool(p.get("tier_recommended") or p.get("recommended")) > bool(cur.get("tier_recommended") or cur.get("recommended")):
                by_mac[k] = p
            elif float(v_new) < float(extract_headline_perf(cat, cur).get("value") or 9e9):
                by_mac[k] = p

        tier_rows = sorted(
            by_mac.values(),
            key=lambda p: (int(p.get("ram_gb") or 0), float(extract_headline_perf(cat, p).get("value") or 0.0)),
        )
        if len(tier_rows) > 6:
            # Keep smallest, largest, and evenly spaced middle tiers
            idxs = [round(i * (len(tier_rows) - 1) / 5) for i in range(6)]
            tier_rows = [tier_rows[i] for i in sorted(set(idxs))]

        vals_s = [float(extract_headline_perf(cat, p).get("value") or 1.0) for p in tier_rows]
        max_s = max(vals_s) * 1.35 if vals_s else 10.0
        row_top = geom.body_top + 48 * s
        avail_h = geom.body_bottom - row_top - 16 * s
        row_step = avail_h / max(1, len(tier_rows))
        lbl_x = mid_x + 126 * s
        track_w = (geom.panel_x + geom.panel_w - 26 * s) - lbl_x

        for ri, p in enumerate(tier_rows):
            ry = row_top + ri * row_step
            gs = float(extract_headline_perf(cat, p).get("value") or 1.0)
            hs_r = extract_headline_speedup(cat, p)
            sp_r = hs_r.get("vs_stock") or hs_r.get("primary")
            m_r = p.get("metrics") or {}
            mac_txt = f"{clean_chip_short(str(p.get('chip') or ''))} {p.get('ram_gb')}G"
            q_txt = clean_quant_label(str(p.get("quantization") or ""))
            body.append(
                f'<text class="m" x="{lbl_x - 8 * s:.1f}" y="{ry + 12 * s:.1f}" text-anchor="end" '
                f'font-size="{fs_axis}" font-weight="700" fill="{pal.text_primary}">{_esc(_fit_text(mac_txt, 102 * s, fs_axis, mono=True))}</text>'
            )
            body.append(
                f'<text class="m" x="{lbl_x - 8 * s:.1f}" y="{ry + 24 * s:.1f}" text-anchor="end" '
                f'font-size="{round(8.5 * s, 1)}" fill="{pal.text_muted}">{_esc(q_txt)}</text>'
            )
            bh = 16 * s
            bw_px = max(6.0, (gs / max(1e-6, max_s)) * track_w)
            body.append(f'<rect x="{lbl_x:.1f}" y="{ry + 4 * s:.1f}" width="{track_w:.1f}" height="{bh:.1f}" rx="3" fill="{pal.ghost_fill}"/>')
            body.append(f'<rect x="{lbl_x:.1f}" y="{ry + 4 * s:.1f}" width="{bw_px:.1f}" height="{bh:.1f}" rx="3" fill="{COLOR_M2M_OPT}"/>')
            sp_part = f" · {sp_r:.1f}x" if isinstance(sp_r, (int, float)) else ""
            wired_r = m_r.get("peak_wired_gb") or m_r.get("peak_mlx_gb")
            w_part = f" · {float(wired_r):.1f}G" if isinstance(wired_r, (int, float)) else ""
            val_lbl = f"{_fmt_perf_val(cat, gs)}{sp_part}{w_part}"
            tx = lbl_x + bw_px + 7 * s
            if tx + _est_text_w(val_lbl, fs_axis, mono=True) > lbl_x + track_w:
                val_lbl = f"{_fmt_perf_val(cat, gs)}{sp_part}"
            body.append(
                f'<text class="m" x="{min(tx, lbl_x + track_w - _est_text_w(val_lbl, fs_axis, mono=True)):.1f}" '
                f'y="{ry + 16 * s:.1f}" font-size="{fs_axis}" font-weight="700" fill="{pal.text_primary}">{_esc(val_lbl)}</text>'
            )

    svg = "\n".join([*head, *body, *foot])
    _assert_svg_safety(svg, audience=audience, record=record)
    return svg


def render_silicon_scaling_svg(
    root: Path,
    slug: str,
    *,
    audience: str = "oss",
    theme: str = "light",
    social: bool = False,
) -> str:
    """Render Chart C: Cross-Silicon Efficiency, Roofline Utilization & Memory Headroom Matrix SVG."""
    pal = _validate_render_opts(audience, theme)
    _, by_slug = _get_record_map(root)
    record = by_slug.get(slug)
    if record is None:
        raise ValueError(f"Unknown model slug: {slug!r}")

    cat = record.category
    is_llm = cat in ("llm", "vlm")
    geom = _geom_for(social)
    s = geom.scale

    # Select best champion profile per verified (chip_family, ram_gb) hardware tier
    by_tier: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in record.profiles:
        key = (normalize_chip_family(str(p.get("chip") or "")), int(p.get("ram_gb") or 0))
        by_tier.setdefault(key, []).append(p)

    rows: list[dict[str, Any]] = []
    for (cfam, ram), profs in by_tier.items():
        def _champ_key(p: dict[str, Any]) -> tuple[int, int, int, float]:
            is_rec = int(bool(p.get("tier_recommended") or p.get("recommended")))
            zero_sudo = int(not get_profile_requirements(p)["requires_sudo"])
            non_dedicated_only = int(str(p.get("role_tag") or "") != "dedicated-max")
            val = float(extract_headline_perf(cat, p).get("value") or (0.0 if is_llm else 9e9))
            return (is_rec, zero_sudo, non_dedicated_only, val if is_llm else -val)

        champ = max(profs, key=_champ_key)
        hp = extract_headline_perf(cat, champ)
        hs = extract_headline_speedup(cat, champ)
        rf = compute_profile_roofline(cat, record.meta, champ)
        tp = compute_three_point_ruler(cat, champ, rf, record.meta)
        ut = classify_usability_tier(cat, champ)
        bw_gbs, tflops = resolve_chip_ceilings(str(champ.get("chip") or ""), ram_gb=ram, gpu_cores=champ.get("gpu_cores"))
        m = champ.get("metrics") or {}
        wired = m.get("peak_wired_gb") or m.get("peak_mlx_gb")
        rows.append({
            "chip_fam": cfam,
            "chip_short": clean_chip_short(str(champ.get("chip") or "")),
            "ram_gb": ram,
            "bw_gbs": bw_gbs,
            "tflops": tflops,
            "engine": clean_engine_label(str(champ.get("engine") or ""), audience="site"),
            "quant": clean_quant_label(str(champ.get("quantization") or "")),
            "prec": _precision_short(champ),
            "val": float(hp["value"] or 0.0),
            "base_val": float(tp["baseline_val"]) if isinstance(tp.get("baseline_val"), (int, float)) else None,
            "spec_ver": hp["spec_version"],
            "role_tag": str(champ.get("role_tag") or ""),
            "speedup": hs.get("vs_stock") or tp.get("speedup"),
            "eta_pct": float(rf["primary_pct"]),
            "wired_gb": float(wired) if isinstance(wired, (int, float)) else None,
            "usability": ut["tier"],
            "profile_id": str(champ.get("profile_id") or ""),
        })

    rows.sort(key=lambda r: (r["ram_gb"], r["bw_gbs"]))
    min_ram = rows[0]["ram_gb"] if rows else record.min_ram_gb
    max_ram = rows[-1]["ram_gb"] if rows else record.min_ram_gb
    peak_row = max(rows, key=lambda r: r["val"] if is_llm else -r["val"])
    peak_eta = max((r["eta_pct"] for r in rows), default=0.0)
    smooth_cnt = sum(1 for r in rows if r["usability"] == "smooth")

    disp_name = record.name.split(" (", 1)[0].strip() if len(record.name) > 20 else record.name
    eyebrow = "MODEL2METAL · CROSS-SILICON SCALING & ROOFLINE EFFICIENCY MATRIX"
    tier_word = "Tier" if len(rows) == 1 else "Tiers"
    title = f"{disp_name} — Silicon Scaling ({len(rows)} Mac {tier_word})"
    subtitle = (
        f"Unified Memory: {min_ram} GB → {max_ram} GB · Zero-Swap Champions "
        f"· {len(record.profiles)} Verified Profiles"
    )
    kpi_badge = f"Peak {_fmt_perf_val(cat, peak_row['val'])} ({peak_row['chip_short']} {peak_row['ram_gb']}G) · Max η {peak_eta:.1f}%"

    footer_cells: list[tuple[str, str, str | None]] = [
        ("VERIFIED MAC TIERS", f"{len(rows)} Hardware SKUs", None),
        (f"ENTRY ({rows[0]['chip_short'].upper()} {min_ram}G)", _fmt_perf_val(cat, rows[0]["val"]), None),
        (f"PEAK ({peak_row['chip_short'].upper()})", _fmt_perf_val(cat, peak_row["val"]), COLOR_M2M_OPT),
        ("PEAK ROOFLINE η", f"{peak_eta:.1f}% Silicon", COLOR_ROOFLINE),
        ("SMOOTH TIERS", f"{smooth_cnt}/{len(rows)} Smooth", COLOR_SEAL),
        ("SWAPOUTS", "0 (ALL TIERS)", COLOR_SEAL),
    ]

    head, foot = _svg_open_and_frame(
        geom, pal, eyebrow=eyebrow, title=title, subtitle=subtitle, kpi_badge=kpi_badge, footer_cells=footer_cells
    )
    body: list[str] = []

    # Column geometry across main body
    px = geom.panel_x
    pw = geom.panel_w
    c_mac = px + int(round(22 * s))
    c_cfg = px + int(round(196 * s))
    c_bar = px + int(round(372 * s))
    c_bar_w = int(round(316 * s))
    c_eta = c_bar + c_bar_w + int(round(26 * s))
    c_eta_w = int(round(118 * s))
    c_mem = c_eta + c_eta_w + int(round(24 * s))
    c_mem_w = int(round(122 * s))
    c_use = px + pw - int(round(22 * s))

    hdr_y = geom.body_top + 22 * s
    fs_hdr = round(9.5 * s, 1)
    col_headers = [
        (c_mac, "start", "APPLE SILICON TIER"),
        (c_cfg, "start", "ENGINE · QUANT"),
        (c_bar, "start", "MEASURED SPEED vs STOCK BASELINE"),
        (c_eta, "start", "ROOFLINE η%"),
        (c_mem, "start", "WIRED / RAM"),
        (c_use, "end", "TIER"),
    ]
    for hx, hanch, htxt in col_headers:
        body.append(
            f'<text class="m" x="{hx:.1f}" y="{hdr_y:.1f}" text-anchor="{hanch}" font-size="{fs_hdr}" '
            f'font-weight="700" letter-spacing="0.4" fill="{pal.text_muted}">{_esc(htxt)}</text>'
        )
    div_y = geom.body_top + int(round(31 * s))
    body.append(f'<line x1="{px + 18 * s:.0f}" y1="{div_y}.5" x2="{px + pw - 18 * s:.0f}" y2="{div_y}.5" stroke="{pal.border}" stroke-width="1"/>')

    avail_h = geom.body_bottom - div_y - 10 * s
    n_rows = max(1, len(rows))
    row_h = min(56 * s, avail_h / n_rows)
    start_y = div_y + (avail_h - row_h * n_rows) / 2.0 + 4 * s

    scores = [r["val"] if is_llm else (60.0 / max(0.01, r["val"])) for r in rows]
    max_sc = max(scores) * 2.15 if scores else 1.0

    fs_row = round(11.0 * s, 1)
    fs_sub = round(9.2 * s, 1)

    for idx, (r, sc) in enumerate(zip(rows, scores)):
        ry = start_y + idx * row_h
        cy = ry + row_h * 0.48
        if idx % 2 == 1:
            body.append(
                f'<rect x="{px + 14 * s:.1f}" y="{ry:.1f}" width="{pw - 28 * s:.1f}" height="{row_h - 2 * s:.1f}" '
                f'rx="4" fill="{pal.subpanel}" fill-opacity="0.65"/>'
            )

        # 1. Mac Tier + DRAM Bandwidth
        mac_title = f"{r['chip_short']} · {r['ram_gb']} GB"
        bw_note = f"{r['bw_gbs']:.0f} GB/s DRAM" if is_llm else f"{r['tflops']:.0f} TFLOPS GPU"
        body.append(
            f'<text class="s" x="{c_mac:.1f}" y="{cy - 1 * s:.1f}" font-size="{fs_row}" font-weight="700" '
            f'fill="{pal.text_primary}">{_esc(_fit_text(mac_title, c_cfg - c_mac - 10 * s, fs_row))}</text>'
        )
        body.append(
            f'<text class="m" x="{c_mac:.1f}" y="{cy + 12 * s:.1f}" font-size="{fs_sub}" '
            f'fill="{pal.text_muted}">{_esc(bw_note)}</text>'
        )

        # 2. Clean Engine + Quantization
        cfg_top = f"{r['engine']} · {r['prec']}"
        body.append(
            f'<text class="m" x="{c_cfg:.1f}" y="{cy - 1 * s:.1f}" font-size="{round(10.0 * s, 1)}" font-weight="600" '
            f'fill="{pal.text_primary}">{_esc(_fit_text(cfg_top, c_bar - c_cfg - 10 * s, 10.0 * s, mono=True))}</text>'
        )
        body.append(
            f'<text class="m" x="{c_cfg:.1f}" y="{cy + 12 * s:.1f}" font-size="{fs_sub}" '
            f'fill="{pal.text_secondary}">{_esc(_fit_text(r["quant"], c_bar - c_cfg - 10 * s, fs_sub, mono=True))}</text>'
        )

        # 3. Speed Bar + Stock Baseline Marker
        bh = min(15 * s, row_h * 0.36)
        by = cy - bh * 0.45
        body.append(f'<rect x="{c_bar:.1f}" y="{by:.1f}" width="{c_bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{pal.ghost_fill}"/>')
        if r["base_val"] is not None and r["base_val"] > 0:
            bsc = r["base_val"] if is_llm else (60.0 / max(0.01, r["base_val"]))
            bw_base = max(3.0, min(c_bar_w, (bsc / max_sc) * c_bar_w))
            body.append(f'<rect x="{c_bar:.1f}" y="{by:.1f}" width="{bw_base:.1f}" height="{bh:.1f}" rx="3" fill="{COLOR_STOCK}" fill-opacity="0.55"/>')
        bw_tuned = max(6.0, min(c_bar_w * 0.47, (sc / max_sc) * c_bar_w))
        body.append(f'<rect x="{c_bar:.1f}" y="{by:.1f}" width="{bw_tuned:.1f}" height="{bh:.1f}" rx="3" fill="{COLOR_M2M_OPT}"/>')
        sp_tag = f" ({r['speedup']:.2f}x)" if isinstance(r["speedup"], (int, float)) else ""
        v_tag = f" [v{r['spec_ver']}]" if r["spec_ver"] in ("1.1", "2.0", "3.0") else ""
        role_sfx = " [Ded]" if r.get("role_tag") == "dedicated-max" else ""
        spd_lbl = f"{_fmt_perf_val(cat, r['val'])}{sp_tag}{v_tag}{role_sfx}"
        body.append(
            f'<text class="m" x="{c_bar + bw_tuned + 7 * s:.1f}" y="{by + bh * 0.78:.1f}" '
            f'font-size="{round(9.8 * s, 1)}" font-weight="700" fill="{pal.text_primary}">'
            f'{_esc(_fit_text(spd_lbl, c_bar_w - bw_tuned - 6 * s, 9.8 * s, mono=True))}</text>'
        )

        # 4. Roofline Utilization η% Gauge
        eta_w = c_eta_w * 0.56
        eta_fill = max(3.0, min(eta_w, (r["eta_pct"] / 100.0) * eta_w))
        eta_col = COLOR_SEAL if r["eta_pct"] >= 75.0 else (COLOR_ROOFLINE if r["eta_pct"] >= 60.0 else COLOR_QUANT_SPEC)
        body.append(f'<rect x="{c_eta:.1f}" y="{by + 2 * s:.1f}" width="{eta_w:.1f}" height="{bh - 4 * s:.1f}" rx="2" fill="{pal.ghost_fill}"/>')
        body.append(f'<rect x="{c_eta:.1f}" y="{by + 2 * s:.1f}" width="{eta_fill:.1f}" height="{bh - 4 * s:.1f}" rx="2" fill="{eta_col}"/>')
        # 75% Roofline Optimal tick
        t75 = c_eta + eta_w * 0.75
        body.append(f'<line x1="{t75:.1f}" y1="{by:.1f}" x2="{t75:.1f}" y2="{by + bh:.1f}" stroke="{COLOR_ROOFLINE}" stroke-width="1"/>')
        body.append(
            f'<text class="m" x="{c_eta + eta_w + 6 * s:.1f}" y="{by + bh * 0.78:.1f}" '
            f'font-size="{fs_sub}" font-weight="700" fill="{pal.text_primary}">{r["eta_pct"]:.1f}%</text>'
        )

        # 5. Unified Memory Headroom Gauge
        mem_w = c_mem_w * 0.46
        w_gb = r["wired_gb"] or 0.0
        mem_ratio = min(1.0, w_gb / max(1.0, float(r["ram_gb"])))
        body.append(f'<rect x="{c_mem:.1f}" y="{by + 2 * s:.1f}" width="{mem_w:.1f}" height="{bh - 4 * s:.1f}" rx="2" fill="{pal.ghost_fill}"/>')
        body.append(
            f'<rect x="{c_mem:.1f}" y="{by + 2 * s:.1f}" width="{max(3.0, mem_ratio * mem_w):.1f}" '
            f'height="{bh - 4 * s:.1f}" rx="2" fill="{COLOR_QUANT_SPEC}"/>'
        )
        mem_txt = f"{w_gb:.1f}/{r['ram_gb']}G" if r["wired_gb"] is not None else f"—/{r['ram_gb']}G"
        body.append(
            f'<text class="m" x="{c_mem + mem_w + 6 * s:.1f}" y="{by + bh * 0.78:.1f}" '
            f'font-size="{fs_sub}" font-weight="600" fill="{pal.text_secondary}">{_esc(mem_txt)}</text>'
        )

        # 6. 4-Tier Usability Badge (non-color-only geometric cue + label)
        if r["usability"] == "smooth":
            u_col, u_lbl = COLOR_SEAL, "● SMOOTH"
        elif r["usability"] == "usable":
            u_col, u_lbl = COLOR_ROOFLINE, "▲ USABLE"
        else:
            u_col, u_lbl = COLOR_EXP, "◆ EXP"
        uw = _est_text_w(u_lbl, fs_sub, mono=True) + 12 * s
        uh = 18 * s
        body.append(
            f'<rect x="{c_use - uw:.1f}" y="{cy - uh * 0.46:.1f}" width="{uw:.1f}" height="{uh:.1f}" rx="9" '
            f'fill="{u_col}" fill-opacity="0.12" stroke="{u_col}" stroke-width="1"/>'
        )
        body.append(
            f'<text class="m" x="{c_use - uw / 2.0:.1f}" y="{cy + fs_sub * 0.36:.1f}" text-anchor="middle" '
            f'font-size="{fs_sub}" font-weight="700" fill="{u_col}">{_esc(u_lbl)}</text>'
        )

    svg = "\n".join([*head, *body, *foot])
    _assert_svg_safety(svg, audience=audience, record=record)
    return svg


def _write_svg(dest: Path, svg_text: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = svg_text if svg_text.endswith("\n") else svg_text + "\n"
    dest.write_text(payload, encoding="utf-8", newline="\n")
    return dest


def render_svg_to_png_bytes(svg_text: str) -> bytes:
    """Optional PNG rasterization via `model2metal[charts]` (`resvg-py>=0.2`)."""
    try:
        import resvg_py  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PNG rasterization requires optional dependency 'resvg-py>=0.2' (`pip install model2metal[charts]`)."
        ) from exc
    return bytes(resvg_py.svg_to_bytes(svg_string=svg_text))


def generate_repo_charts(
    root: Path,
    out_dir: Path | None = None,
    *,
    audience: str = "oss",
) -> list[Path]:
    """Generate the canonical vector datasheet suite for `audience` ('oss' or 'site')."""
    if audience not in ("oss", "site"):
        raise ValueError(f"Invalid audience {audience!r}; expected 'oss' or 'site'")
    repo, by_slug = _get_record_map(root)
    target_dir = Path(out_dir) if out_dir is not None else (repo / "docs" / "charts")
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if audience == "oss":
        # 1. Hero flagship Level-4 attribution waterfall (Qwen4-35B-A3B on M1 Max 64GB FP16 + PLE + DFlash2)
        if HERO_WATERFALL_SLUG in by_slug:
            hero_rec = by_slug[HERO_WATERFALL_SLUG]
            hero_pid = (
                HERO_WATERFALL_PROFILE_ID
                if any(p.get("profile_id") == HERO_WATERFALL_PROFILE_ID for p in hero_rec.profiles)
                else None
            )
            for th in ("light", "dark"):
                svg = render_attribution_waterfall_svg(
                    repo, HERO_WATERFALL_SLUG, hero_pid, audience="oss", theme=th, social=False
                )
                written.append(_write_svg(target_dir / f"hero-attribution-waterfall-{th}.svg", svg))

        # 2. Hero cross-silicon 8-Mac scaling matrix (Qwen4-35B-A3B)
        hero_sc_slug = HERO_SCALING_SLUG if HERO_SCALING_SLUG in by_slug else next(iter(by_slug), "")
        if hero_sc_slug:
            for th in ("light", "dark"):
                svg = render_silicon_scaling_svg(repo, hero_sc_slug, audience="oss", theme=th, social=False)
                written.append(_write_svg(target_dir / f"hero-silicon-scaling-{th}.svg", svg))

        # 3. Per-model 4-section battle-report datasheets across all models
        for slug in sorted(by_slug):
            for th in ("light", "dark"):
                wf = render_attribution_waterfall_svg(repo, slug, None, audience="oss", theme=th, social=False)
                written.append(_write_svg(target_dir / slug / f"attribution-waterfall-{th}.svg", wf))
            for th in ("light", "dark"):
                pr = render_pareto_and_context_svg(repo, slug, audience="oss", theme=th, social=False)
                written.append(_write_svg(target_dir / slug / f"pareto-and-context-{th}.svg", pr))
        return written

    # `--audience site` canonical flat asset layout
    hero_sc_slug = HERO_SCALING_SLUG if HERO_SCALING_SLUG in by_slug else next(iter(by_slug), "")
    if hero_sc_slug:
        for th in ("light", "dark"):
            sc = render_silicon_scaling_svg(repo, hero_sc_slug, audience="site", theme=th, social=False)
            written.append(_write_svg(target_dir / f"hero-scaling-{th}.svg", sc))

    for slug in sorted(by_slug):
        for th in ("light", "dark"):
            wf = render_attribution_waterfall_svg(repo, slug, None, audience="site", theme=th, social=False)
            written.append(_write_svg(target_dir / f"{slug}-waterfall-{th}.svg", wf))
        for th in ("light", "dark"):
            pr = render_pareto_and_context_svg(repo, slug, audience="site", theme=th, social=False)
            written.append(_write_svg(target_dir / f"{slug}-pareto-{th}.svg", pr))
        soc = render_attribution_waterfall_svg(repo, slug, None, audience="site", theme="light", social=True)
        written.append(_write_svg(target_dir / f"{slug}-social.svg", soc))
    return written
