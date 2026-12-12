"""Apple Silicon hardware detection and safe unified-memory tuning formulas."""
from __future__ import annotations

import ctypes
import ctypes.util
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
    16: (13824, 11776),  # E-007 16 GB verified optional sudo companion ceiling (13.5 GiB)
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


def parse_version_tuple(version_str: str) -> Optional[tuple[int, ...]]:
    """Parse a dot-separated macOS version string (e.g. '26.4', '15.3.1') into an int tuple."""
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(version_str or ""))
    if not m:
        return None
    parts = [int(m.group(1)), int(m.group(2) or 0)]
    if m.group(3) is not None:
        parts.append(int(m.group(3)))
    return tuple(parts)


def is_macos_at_least(actual: str, minimum: str) -> Optional[bool]:
    """Return True if actual macOS version >= minimum, False if older, None if either is unparseable."""
    a = parse_version_tuple(actual)
    b = parse_version_tuple(minimum)
    if a is None or b is None:
        return None
    max_len = max(len(a), len(b))
    a_pad = a + (0,) * (max_len - len(a))
    b_pad = b + (0,) * (max_len - len(b))
    return a_pad >= b_pad


def chip_generation(chip_str: str) -> Optional[int]:
    """Extract numeric Apple Silicon generation (e.g. 'm4-pro' -> 4, 'Apple M6' -> 6)."""
    fam = normalize_chip_family(chip_str) or str(chip_str or "").strip().lower()
    m = re.search(r"\bm(\d+)\b", fam)
    return int(m.group(1)) if m else None


def is_chip_at_least(chip_str: str, min_chip: str) -> Optional[bool]:
    """Return True if chip generation >= min_chip generation, False if older, None if unknown."""
    if not min_chip:
        return True
    actual_gen = chip_generation(chip_str)
    min_gen = chip_generation(min_chip)
    if actual_gen is None or min_gen is None:
        return None
    return actual_gen >= min_gen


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
    metal_working_set_mb: Optional[int] = None

    @property
    def is_apple_silicon(self) -> bool:
        return self.os_name == "Darwin" and self.arch == "arm64"

    @property
    def chip_family(self) -> str:
        return normalize_chip_family(self.chip)

    @property
    def chip_gen(self) -> Optional[int]:
        return chip_generation(self.chip)


def _sysctl(key: str) -> Optional[str]:
    try:
        exe = shutil.which("sysctl") or "/usr/sbin/sysctl"
        out = subprocess.check_output([exe, "-n", key], stderr=subprocess.DEVNULL, text=True, env=child_env()).strip()
        return out or None
    except Exception:
        return None


def _detect_gpu_cores() -> Optional[int]:
    """Lightweight Apple Silicon GPU core count probe via ioreg (fails silently)."""
    try:
        exe = shutil.which("ioreg") or "/usr/sbin/ioreg"
        out = subprocess.check_output(
            [exe, "-r", "-d", "1", "-k", "gpu-core-count"],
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


def _detect_metal_working_set_mb() -> Optional[int]:
    """Query MTLCreateSystemDefaultDevice().recommendedMaxWorkingSetSize in MiB without dependencies."""
    if platform.system() != "Darwin":
        return None
    try:
        objc_lib = ctypes.util.find_library("objc")
        if not objc_lib:
            return None
        objc = ctypes.cdll.LoadLibrary(objc_lib)
        metal = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_msgSend.restype = ctypes.c_uint64
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return None
        sel = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
        val = int(objc.objc_msgSend(dev, sel))
        if val > 0:
            return val // (1024 * 1024)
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
            metal_working_set_mb=None,
        )

    chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    mem_raw = _sysctl("hw.memsize")
    ram_gb = int(round(int(mem_raw) / (1024 ** 3))) if mem_raw and mem_raw.isdigit() else 0
    macos = platform.mac_ver()[0] or "unknown"
    wlim = _sysctl("iogpu.wired_limit_mb")
    wlwm = _sysctl("iogpu.wired_lwm_mb")
    gpu_cores = _detect_gpu_cores() if arch == "arm64" else None
    metal_ws_mb = _detect_metal_working_set_mb() if arch == "arm64" else None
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
        metal_working_set_mb=metal_ws_mb,
    )
