"""Apple Silicon hardware detection and safe unified-memory tuning formulas."""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

from .recipe_api import child_env


# Canonical Apple Silicon chip families, ordered longest-phrase first so
# "M5 Ultra" never matches base "M5" and "M4 Pro" never matches base "M4".
CANONICAL_CHIP_FAMILIES: tuple[tuple[str, str], ...] = (
    ("m5 ultra", "m5-ultra"),
    ("m3 ultra", "m3-ultra"),
    ("m2 ultra", "m2-ultra"),
    ("m1 ultra", "m1-ultra"),
    ("m5 max", "m5-max"),
    ("m4 max", "m4-max"),
    ("m3 max", "m3-max"),
    ("m2 max", "m2-max"),
    ("m1 max", "m1-max"),
    ("m5 pro", "m5-pro"),
    ("m4 pro", "m4-pro"),
    ("m3 pro", "m3-pro"),
    ("m2 pro", "m2-pro"),
    ("m1 pro", "m1-pro"),
    ("m6", "m6"),
    ("m5", "m5"),
    ("m4", "m4"),
    ("m3", "m3"),
    ("m2", "m2"),
    ("m1", "m1"),
)

# Verified safe (wired_limit_mb, wired_lwm_mb) pairs by RAM tier in GB.
WIRED_TABLE_MB: dict[int, tuple[int, int]] = {
    16: (12288, 10240),
    24: (20480, 18432),
    32: (27648, 25600),
    36: (30720, 28672),
    48: (41984, 38912),
    64: (57344, 53248),
    96: (88064, 83968),
    128: (118784, 114688),
    192: (182272, 176128),
    256: (249036, 240844),  # M5 Ultra 256 GB verified production limit
    512: (501760, 491520),
}


def normalize_chip_family(chip_str: str) -> str:
    """Normalize any Apple Silicon chip string to its canonical family ID.

    Examples:
        "Apple M4 Pro (16-core GPU)" -> "m4-pro"
        "m5-ultra" -> "m5-ultra"
        "Apple M4" -> "m4"
        "x86_64" -> ""
    """
    if not chip_str:
        return ""
    cleaned = re.sub(r"[-_]+", " ", chip_str.strip().lower())
    for phrase, fam_id in CANONICAL_CHIP_FAMILIES:
        if re.search(rf"\b{re.escape(phrase)}\b", cleaned):
            return fam_id
    return ""


@dataclass
class HostHardware:
    os_name: str
    arch: str
    chip: str
    ram_gb: int
    macos_version: str
    wired_limit_mb: Optional[int]
    wired_lwm_mb: Optional[int]
    free_disk_gb: float
    gpu_cores: Optional[int] = None

    @property
    def is_apple_silicon(self) -> bool:
        return self.os_name == "Darwin" and self.arch == "arm64"

    @property
    def chip_family(self) -> str:
        return normalize_chip_family(self.chip)


def _sysctl(key: str) -> Optional[str]:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL, text=True, env=child_env()).strip()
        return out or None
    except Exception:
        return None


def _detect_gpu_cores() -> Optional[int]:
    """Lightweight Apple Silicon GPU core count probe via ioreg (fails silently)."""
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-k", "gpu-core-count"],
            env=child_env(),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


def recommend_wired_limits_mb(ram_gb: int) -> tuple[int, int]:
    """Return recommended (iogpu.wired_limit_mb, iogpu.wired_lwm_mb) for a RAM tier."""
    if ram_gb in WIRED_TABLE_MB:
        return WIRED_TABLE_MB[ram_gb]
    # Conservative fallback: reserve max(4 GiB, 6% RAM) for macOS kernel
    reserve_gb = max(4.0, round(ram_gb * 0.06))
    limit_mb = int((ram_gb - reserve_gb) * 1024)
    lwm_mb = max(4096, limit_mb - int(min(8, max(2, ram_gb * 0.03)) * 1024))
    return limit_mb, lwm_mb


def detect_hardware() -> HostHardware:
    os_name = platform.system()
    arch = platform.machine()
    free_gb = round(shutil.disk_usage("/").free / (1024 ** 3), 1)
    if os_name != "Darwin":
        return HostHardware(
            os_name=os_name,
            arch=arch,
            chip=platform.processor() or arch,
            ram_gb=0,
            macos_version="N/A",
            wired_limit_mb=None,
            wired_lwm_mb=None,
            free_disk_gb=free_gb,
            gpu_cores=None,
        )

    chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    mem_raw = _sysctl("hw.memsize")
    ram_gb = int(round(int(mem_raw) / (1024 ** 3))) if mem_raw and mem_raw.isdigit() else 0
    macos = platform.mac_ver()[0] or "unknown"
    wlim = _sysctl("iogpu.wired_limit_mb")
    wlwm = _sysctl("iogpu.wired_lwm_mb")
    gpu_cores = _detect_gpu_cores() if arch == "arm64" else None
    return HostHardware(
        os_name=os_name,
        arch=arch,
        chip=chip,
        ram_gb=ram_gb,
        macos_version=macos,
        wired_limit_mb=int(wlim) if wlim and wlim.isdigit() else None,
        wired_lwm_mb=int(wlwm) if wlwm and wlwm.isdigit() else None,
        free_disk_gb=free_gb,
        gpu_cores=gpu_cores,
    )
