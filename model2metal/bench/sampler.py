"""Zero-dependency macOS `vm_stat` zero-swap, XNU `proc_pid_rusage` footprint, and `pmset -g therm` sampler."""
from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import struct
import subprocess
import threading
import time
from typing import Any, Callable

from ..schema import OS_WIRED_BASE_GIB, interpolate_memory_budget_gib

_THERMAL_RANK: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "unknown": 3,
}
_VALID_KNOWN_THERMAL_STATES = frozenset({"nominal", "fair", "serious"})

# Verified macOS arm64 <sys/resource.h> rusage_info_v4 / v6 layout (SDK-checked)
RUSAGE_INFO_V4 = 4
RUSAGE_INFO_V6 = 6
_RUSAGE_V4_SIZE = 296
_RUSAGE_V6_SIZE = 464
_OFF_RI_WIRED_SIZE = 56
_OFF_RI_RESIDENT_SIZE = 64
_OFF_RI_PHYS_FOOTPRINT = 72
_OFF_RI_DISKIO_BYTESREAD = 144
_OFF_RI_LIFETIME_MAX_PHYS_FOOTPRINT = 240
_OFF_RI_INTERVAL_MAX_PHYS_FOOTPRINT = 280
_OFF_RI_LIFETIME_MAX_NEURAL_FOOTPRINT = 376

_LIBSYSTEM_LOCK = threading.Lock()
_LIBSYSTEM_LOADED = False
_LIBSYSTEM: Any = None


def _get_darwin_libsystem() -> Any:
    """Lazy-load `/usr/lib/libSystem.B.dylib` on macOS (returns None elsewhere)."""
    global _LIBSYSTEM_LOADED, _LIBSYSTEM
    if _LIBSYSTEM_LOADED:
        return _LIBSYSTEM
    with _LIBSYSTEM_LOCK:
        if _LIBSYSTEM_LOADED:
            return _LIBSYSTEM
        if platform.system() == "Darwin":
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.proc_pid_rusage.restype = ctypes.c_int
                if hasattr(lib, "proc_reset_footprint_interval"):
                    lib.proc_reset_footprint_interval.argtypes = [ctypes.c_int]
                    lib.proc_reset_footprint_interval.restype = ctypes.c_int
                if hasattr(lib, "proc_listchildpids"):
                    lib.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
                    lib.proc_listchildpids.restype = ctypes.c_int
                if hasattr(lib, "waitid"):
                    lib.waitid.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
                    lib.waitid.restype = ctypes.c_int
                _LIBSYSTEM = lib
            except Exception:
                _LIBSYSTEM = None
        _LIBSYSTEM_LOADED = True
        return _LIBSYSTEM


def _invalid_rusage(pid: int, error: str) -> dict[str, Any]:
    return {
        "valid": False,
        "error": error,
        "pid": int(pid),
        "flavor": None,
        "ri_wired_size": None,
        "ri_resident_size": None,
        "ri_phys_footprint": None,
        "ri_diskio_bytesread": None,
        "ri_lifetime_max_phys_footprint": None,
        "ri_interval_max_phys_footprint": None,
        "ri_lifetime_max_neural_footprint": None,
    }


def read_pid_rusage_v6(pid: int) -> dict[str, Any]:
    """Read XNU kernel `rusage_info_v6` (fallback `v4`) for `pid` via pure-stdlib ctypes.

    Returns exact byte-level `ri_phys_footprint`, `ri_interval_max_phys_footprint`,
    `ri_lifetime_max_phys_footprint`, and `ri_diskio_bytesread`. Never fabricates zeros on failure.
    """
    try:
        pid_int = int(pid)
    except Exception:
        return _invalid_rusage(-1, f"invalid pid: {pid!r}")
    if pid_int <= 0:
        return _invalid_rusage(pid_int, f"non-positive pid: {pid_int}")

    lib = _get_darwin_libsystem()
    if lib is None:
        return _invalid_rusage(pid_int, "Darwin libSystem.B.dylib unavailable")

    for flavor, buf_size in ((RUSAGE_INFO_V6, _RUSAGE_V6_SIZE), (RUSAGE_INFO_V4, _RUSAGE_V4_SIZE)):
        buf = ctypes.create_string_buffer(buf_size)
        try:
            rc = int(lib.proc_pid_rusage(pid_int, flavor, ctypes.byref(buf)))
        except Exception as exc:
            return _invalid_rusage(pid_int, f"proc_pid_rusage raised: {exc}")
        if rc == 0:
            raw = buf.raw
            wired_size, resident_size, phys_footprint = struct.unpack_from("<QQQ", raw, _OFF_RI_WIRED_SIZE)
            (diskio_bytesread,) = struct.unpack_from("<Q", raw, _OFF_RI_DISKIO_BYTESREAD)
            (lifetime_max,) = struct.unpack_from("<Q", raw, _OFF_RI_LIFETIME_MAX_PHYS_FOOTPRINT)
            (interval_max,) = struct.unpack_from("<Q", raw, _OFF_RI_INTERVAL_MAX_PHYS_FOOTPRINT)
            neural_max: int | None = None
            if flavor == RUSAGE_INFO_V6 and buf_size >= _OFF_RI_LIFETIME_MAX_NEURAL_FOOTPRINT + 8:
                (neural_max,) = struct.unpack_from("<Q", raw, _OFF_RI_LIFETIME_MAX_NEURAL_FOOTPRINT)
            return {
                "valid": True,
                "error": None,
                "pid": pid_int,
                "flavor": flavor,
                "ri_wired_size": int(wired_size),
                "ri_resident_size": int(resident_size),
                "ri_phys_footprint": int(phys_footprint),
                "ri_diskio_bytesread": int(diskio_bytesread),
                "ri_lifetime_max_phys_footprint": int(lifetime_max),
                "ri_interval_max_phys_footprint": int(interval_max),
                "ri_lifetime_max_neural_footprint": int(neural_max) if neural_max is not None else None,
            }
    return _invalid_rusage(pid_int, f"proc_pid_rusage failed for pid={pid_int}")


def reset_pid_footprint_interval(pid: int) -> bool:
    """Reset XNU `ri_interval_max_phys_footprint` watermark for `pid` (prevents cross-stage peak contamination)."""
    try:
        pid_int = int(pid)
    except Exception:
        return False
    if pid_int <= 0:
        return False
    lib = _get_darwin_libsystem()
    if lib is None or not hasattr(lib, "proc_reset_footprint_interval"):
        return False
    try:
        return int(lib.proc_reset_footprint_interval(pid_int)) == 0
    except Exception:
        return False


def list_process_tree_pids(root_pid: int) -> list[int]:
    """Return `[root_pid]` and all live descendant PIDs (fast Darwin `proc_listchildpids`, fallback `ps`)."""
    try:
        root = int(root_pid)
    except Exception:
        return []
    if root <= 0:
        return []

    lib = _get_darwin_libsystem()
    if lib is not None and hasattr(lib, "proc_listchildpids"):
        try:
            visited: list[int] = [root]
            seen: set[int] = {root}
            queue: list[int] = [root]
            while queue:
                cur = queue.pop(0)
                cap = 64
                while cap <= 4096:
                    arr = (ctypes.c_int32 * cap)()
                    # Note: Darwin proc_listchildpids returns the COUNT of PIDs written (NOT byte size).
                    count = int(lib.proc_listchildpids(cur, ctypes.byref(arr), ctypes.sizeof(arr)))
                    if count <= 0:
                        break
                    if count >= cap and cap < 4096:
                        cap *= 2
                        continue
                    for idx in range(min(count, cap)):
                        cpid = int(arr[idx])
                        if cpid > 0 and cpid not in seen:
                            seen.add(cpid)
                            visited.append(cpid)
                            queue.append(cpid)
                    break
            return visited
        except Exception:
            pass

    # Portable fallback via `ps`
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        ).stdout
        kids: dict[int, list[int]] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    p, pp = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                kids.setdefault(pp, []).append(p)
        visited = []
        seen = set()
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            visited.append(cur)
            stack.extend(kids.get(cur, []))
        return visited
    except Exception:
        return [root]


def wait_pid_without_reaping(pid: int, timeout_s: float) -> bool | None:
    """Wait until child `pid` exits while leaving it in zombie state (`WNOWAIT`) so final `proc_pid_rusage` succeeds.

    Returns:
        `True` if child exited within `timeout_s` (still un-reaped in zombie state),
        `False` if timed out,
        `None` if Darwin `waitid` is unavailable (caller should fall back to standard `proc.wait`).
    """
    lib = _get_darwin_libsystem()
    if lib is None or not hasattr(lib, "waitid"):
        return None
    # Verified Darwin <sys/wait.h> constants: P_PID=1, WNOHANG=1, WEXITED=4, WNOWAIT=32
    p_pid = 1
    flags = 1 | 4 | 32
    siginfo = ctypes.create_string_buffer(256)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        # Clear si_pid field (offset 12 in Darwin siginfo_t: si_signo=0, si_errno=4, si_code=8, si_pid=12)
        siginfo.raw = b"\x00" * 256
        rc = int(lib.waitid(p_pid, ctypes.c_uint32(int(pid)), ctypes.byref(siginfo), flags))
        if rc != 0:
            return None
        (si_pid,) = struct.unpack_from("<i", siginfo.raw, 12)
        if si_pid == int(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _invalid_vm_stat(error: str, **partial: Any) -> dict[str, Any]:
    return {
        "valid": False,
        "error": error,
        "page_size": partial.get("page_size"),
        "wired_pages": partial.get("wired_pages"),
        "wired_bytes": partial.get("wired_bytes"),
        "wired_gb": partial.get("wired_gb"),
        "swapins": partial.get("swapins"),
        "swapouts": partial.get("swapouts"),
        "pageouts": partial.get("pageouts"),
        "compressed_pages": partial.get("compressed_pages"),
        "compressed_bytes": partial.get("compressed_bytes"),
    }


def parse_vm_stat(output: str | None) -> dict[str, Any]:
    """Parse macOS `vm_stat` output into page size, wired bytes/GB, swapins/swapouts, pageouts, and compressor bytes.

    Empty output or missing required counters (`page size`, `Pages wired down`, `Swapouts`)
    explicitly returns `valid=False` with `None` counters rather than fabricating zeros.
    """
    raw = (output or "").strip() if isinstance(output, str) else ""
    if not raw:
        return _invalid_vm_stat("empty vm_stat output")

    m_page = re.search(r"page size of (\d+)", raw)
    page_size = int(m_page.group(1)) if m_page else None

    def _grab(pattern: str) -> int | None:
        m = re.search(pattern, raw)
        return int(m.group(1)) if m else None

    wired_pages = _grab(r"Pages wired down:\s+(\d+)")
    swapins = _grab(r"Swapins:\s+(\d+)")
    swapouts = _grab(r"Swapouts:\s+(\d+)")
    pageouts = _grab(r"Pageouts:\s+(\d+)")
    compressed_pages = _grab(r"Pages occupied by compressor:\s+(\d+)")

    missing: list[str] = []
    if page_size is None or page_size <= 0:
        missing.append("page_size")
    if wired_pages is None:
        missing.append("Pages wired down")
    if swapouts is None:
        missing.append("Swapouts")

    wired_bytes = (wired_pages * page_size) if (wired_pages is not None and page_size and page_size > 0) else None
    wired_gb = (wired_bytes / 1e9) if wired_bytes is not None else None
    compressed_bytes = (
        compressed_pages * page_size
        if (compressed_pages is not None and page_size and page_size > 0)
        else None
    )

    if missing:
        return _invalid_vm_stat(
            f"missing required vm_stat field(s): {', '.join(missing)}",
            page_size=page_size,
            wired_pages=wired_pages,
            wired_bytes=wired_bytes,
            wired_gb=wired_gb,
            swapins=swapins,
            swapouts=swapouts,
            pageouts=pageouts,
            compressed_pages=compressed_pages,
            compressed_bytes=compressed_bytes,
        )

    return {
        "valid": True,
        "error": None,
        "page_size": page_size,
        "wired_pages": wired_pages,
        "wired_bytes": wired_bytes,
        "wired_gb": wired_gb,
        "swapins": swapins,
        "swapouts": swapouts,
        "pageouts": pageouts,
        "compressed_pages": compressed_pages,
        "compressed_bytes": compressed_bytes,
    }


def read_vm_stat(runner: Callable[[list[str]], str] | None = None) -> dict[str, Any]:
    """Execute `vm_stat` (or injectable `runner`) and return parsed memory & swap counters."""
    try:
        if runner is not None:
            out = runner(["vm_stat"])
            if not isinstance(out, str):
                return _invalid_vm_stat(f"vm_stat runner returned non-string: {type(out).__name__}")
            return parse_vm_stat(out)
        proc = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()[:160]
            return _invalid_vm_stat(f"vm_stat exited with code {proc.returncode}: {err_detail}")
        return parse_vm_stat(proc.stdout)
    except Exception as exc:
        return _invalid_vm_stat(f"vm_stat invocation failed: {exc}")


def vm_wired_gb() -> float:
    """Return instantaneous macOS system Wired Memory in GB (`1e9` decimal bytes)."""
    stat = read_vm_stat()
    if not stat.get("valid") or stat.get("wired_gb") is None:
        raise RuntimeError(f"vm_stat unavailable: {stat.get('error') or 'invalid output'}")
    return float(stat["wired_gb"])


def capture_idle_base_wired_bytes(vm_stat_fn: Callable[[], dict[str, Any]] | None = None) -> int | None:
    """Capture pre-launch host idle Wired Memory in exact bytes (returns None if vm_stat is invalid)."""
    try:
        stat = (vm_stat_fn or read_vm_stat)()
    except Exception:
        return None
    ok, _err, _wgb, wbytes, _sw, _po, _cb = _validate_vm_sample(stat)
    return int(wbytes) if (ok and wbytes is not None) else None


def process_tree_rss_gb(root_pid: int) -> float:
    """Return aggregated RSS in GB (`1e9` decimal bytes) across `root_pid` and all descendant processes."""
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,rss="],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        ).stdout
        kids: dict[int, list[int]] = {}
        rss: dict[int, int] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 3:
                pid, ppid, r = int(parts[0]), int(parts[1]), int(parts[2])
                kids.setdefault(ppid, []).append(pid)
                rss[pid] = r
        total = 0
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            total += rss.get(cur, 0)
            stack.extend(kids.get(cur, []))
        return total * 1024 / 1e9
    except Exception:
        return 0.0


def _invalid_thermal_state(error: str, raw_excerpt: str = "") -> dict[str, Any]:
    return {
        "valid": False,
        "error": error,
        "thermal_state": "unknown",
        "cpu_speed_limit": None,
        "throttled": None,
        "raw_excerpt": raw_excerpt,
    }


def parse_pmset_therm(output: str | None) -> dict[str, Any]:
    """Classify zero-sudo `pmset -g therm` output into `nominal | fair | serious | unknown` and `CPU_Speed_Limit`.

    Empty or unrecognized output explicitly returns `valid=False` and `thermal_state="unknown"`
    rather than fabricating `"nominal"`.
    """
    raw = (output or "").strip() if isinstance(output, str) else ""
    if not raw:
        return _invalid_thermal_state("empty pmset -g therm output")

    excerpt = " | ".join(ln.strip() for ln in raw.splitlines() if ln.strip())[:240]
    m_speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", raw, flags=re.IGNORECASE)
    low = raw.lower()

    has_recognized_marker = bool(
        m_speed
        or any(
            tok in low
            for tok in (
                "cpu_scheduler_limit",
                "cpu_available_cpus",
                "thermal warning",
                "performance warning",
                "thermal_level",
                "thermal_warning_level",
                "serious",
                "critical",
                "crisis",
                "fair",
                "moderate",
                "heavy",
                "sleeping",
                "trapping",
            )
        )
    )
    if not has_recognized_marker:
        return _invalid_thermal_state("unrecognized pmset -g therm output", raw_excerpt=excerpt)

    cpu_speed_limit = int(m_speed.group(1)) if m_speed else None

    # Strip benign "no thermal warning" / "no performance warning" clauses before keyword scan.
    stripped = re.sub(r"no\s+(?:thermal|performance)\s+warning[^\n]*", "", low)

    state = "nominal"
    if (cpu_speed_limit is not None and cpu_speed_limit < 75) or any(
        tok in stripped for tok in ("serious", "critical", "crisis", "heavy", "sleeping", "trapping")
    ):
        state = "serious"
    elif (cpu_speed_limit is not None and cpu_speed_limit < 98) or any(
        tok in stripped for tok in ("fair", "moderate", "thermal warning level", "performance warning level")
    ):
        # Double-check numeric thermal/performance level if formatted like `Thermal_Level = 0`
        m_lvl = re.search(r"(?:thermal|performance)[_ ]warning[_ ]level\s*[=:]\s*(\d+)", stripped)
        if m_lvl and int(m_lvl.group(1)) == 0 and (cpu_speed_limit is None or cpu_speed_limit >= 98):
            state = "nominal"
        else:
            state = "fair"

    return {
        "valid": True,
        "error": None,
        "thermal_state": state,
        "cpu_speed_limit": cpu_speed_limit if cpu_speed_limit is not None else (100 if state == "nominal" else None),
        "throttled": state != "nominal",
        "raw_excerpt": excerpt,
    }


def read_thermal_state(runner: Callable[[list[str]], str] | None = None) -> dict[str, Any]:
    """Query zero-sudo `pmset -g therm` (or injectable `runner`) and return normalized thermal telemetry."""
    try:
        if runner is not None:
            out = runner(["pmset", "-g", "therm"])
            if not isinstance(out, str):
                return _invalid_thermal_state(f"pmset runner returned non-string: {type(out).__name__}")
            return parse_pmset_therm(out)
        proc = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        if proc.returncode != 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()[:160]
            return _invalid_thermal_state(f"pmset -g therm exited with code {proc.returncode}: {err_detail}")
        return parse_pmset_therm(proc.stdout)
    except Exception as exc:
        return _invalid_thermal_state(f"pmset -g therm invocation failed: {exc}")


def maybe_cooldown_if_throttled(
    *,
    max_wait_s: float = 15.0,
    poll_interval_s: float = 1.0,
    therm_fn: Callable[[], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Pause between benchmark stages when passive-cooled MacBooks report `fair` or `serious` thermal throttling."""
    probe = therm_fn or read_thermal_state
    initial = probe()
    init_state = str(initial.get("thermal_state") or "unknown").strip().lower()
    if init_state not in ("fair", "serious") or max_wait_s <= 0.0:
        return {
            "initial_state": init_state,
            "final_state": init_state,
            "waited_s": 0.0,
        }

    waited = 0.0
    step = max(0.05, min(poll_interval_s, max_wait_s))
    curr = initial
    curr_state = init_state
    while waited < max_wait_s and curr_state in ("fair", "serious"):
        sleep_fn(step)
        waited = round(waited + step, 3)
        curr = probe()
        curr_state = str(curr.get("thermal_state") or "unknown").strip().lower()

    return {
        "initial_state": init_state,
        "final_state": curr_state,
        "waited_s": waited,
    }


def worse_thermal_state(state_a: str, state_b: str) -> str:
    """Return whichever thermal state (`nominal | fair | serious | unknown`) represents greater stress/invalidity."""
    norm_a = str(state_a or "unknown").strip().lower()
    norm_b = str(state_b or "unknown").strip().lower()
    if norm_a not in _THERMAL_RANK:
        norm_a = "unknown"
    if norm_b not in _THERMAL_RANK:
        norm_b = "unknown"
    return norm_b if _THERMAL_RANK[norm_b] > _THERMAL_RANK[norm_a] else norm_a


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_nonneg_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def _validate_vm_sample(
    vm: Any,
) -> tuple[bool, str | None, float | None, int | None, int | None, int | None, int | None]:
    """Validate `vm_stat` dict -> `(ok, err, wired_gb, wired_bytes, swapouts, pageouts, compressed_bytes)`."""
    if not isinstance(vm, dict):
        return False, f"vm_stat sample is not a mapping: {type(vm).__name__}", None, None, None, None, None
    if vm.get("valid") is False:
        return False, str(vm.get("error") or "vm_stat sample marked invalid"), None, None, None, None, None
    wired = vm.get("wired_gb")
    sw = vm.get("swapouts")
    po = vm.get("pageouts")
    if not _is_nonneg_finite(wired):
        return False, f"vm_stat sample missing valid wired_gb ({wired!r})", None, None, None, None, None
    if not _is_nonneg_int(sw):
        return False, f"vm_stat sample missing valid swapouts ({sw!r})", None, None, None, None, None
    wired_f = float(wired)
    wb = vm.get("wired_bytes")
    wired_bytes = int(wb) if _is_nonneg_int(wb) else int(round(wired_f * 1e9))
    po_int = int(po) if _is_nonneg_int(po) else None
    cb = vm.get("compressed_bytes")
    if _is_nonneg_int(cb):
        comp_bytes: int | None = int(cb)
    elif _is_nonneg_int(vm.get("compressed_pages")) and _is_nonneg_int(vm.get("page_size")) and int(vm["page_size"]) > 0:
        comp_bytes = int(vm["compressed_pages"]) * int(vm["page_size"])
    else:
        comp_bytes = None
    return True, None, wired_f, wired_bytes, int(sw), po_int, comp_bytes


def _validate_therm_sample(therm: Any) -> tuple[bool, str | None, str, int | None]:
    if not isinstance(therm, dict):
        return False, f"thermal sample is not a mapping: {type(therm).__name__}", "unknown", None
    if therm.get("valid") is False:
        return False, str(therm.get("error") or "thermal sample marked invalid"), "unknown", None
    state = str(therm.get("thermal_state") or "").strip().lower()
    if state not in _VALID_KNOWN_THERMAL_STATES:
        return False, f"invalid thermal_state ({therm.get('thermal_state')!r})", "unknown", None
    lim = therm.get("cpu_speed_limit")
    lim_int = int(lim) if _is_nonneg_int(lim) else None
    return True, None, state, lim_int


class WiredMemorySampler:
    """Background context manager tracking `vm_stat` Wired GB/bytes, `swapouts_delta`, compressor delta,
    `pmset` thermals, and 50ms XNU `proc_pid_rusage(RUSAGE_INFO_V6)` process-tree peak footprint & disk reads.
    """

    def __init__(
        self,
        pid: int | None = None,
        interval_s: float = 0.25,
        *,
        vm_stat_fn: Callable[[], dict[str, Any]] | None = None,
        rss_fn: Callable[[int], float] | None = None,
        therm_fn: Callable[[], dict[str, Any]] | None = None,
        rusage_fn: Callable[[int], dict[str, Any]] | None = None,
        tree_pids_fn: Callable[[int], list[int]] | None = None,
        reset_interval_fn: Callable[[int], bool] | None = None,
        rusage_interval_s: float = 0.05,
        reset_interval_on_enter: bool = True,
        idle_base_wired_bytes: int | None = None,
        ram_gb: int | None = None,
    ):
        self.pid = int(pid) if (pid is not None and int(pid) > 0) else os.getpid()
        self._explicit_pid = pid is not None and int(pid) > 0
        self._rusage_attached = bool(self._explicit_pid or rusage_fn is not None)
        self.interval_s = max(0.02, float(interval_s))
        self.rusage_interval_s = max(0.01, min(self.interval_s, float(rusage_interval_s)))
        self._reset_interval_on_enter = bool(reset_interval_on_enter)
        self.idle_base_wired_bytes: int | None = (
            int(idle_base_wired_bytes) if _is_nonneg_int(idle_base_wired_bytes) else None
        )
        self.ram_gb: int | None = (
            int(ram_gb) if (_is_nonneg_int(ram_gb) and int(ram_gb) > 0) else None
        )
        self._vm_stat_fn = vm_stat_fn or read_vm_stat
        self._rss_fn = rss_fn or process_tree_rss_gb
        self._therm_fn = therm_fn or read_thermal_state
        self._rusage_fn = rusage_fn or read_pid_rusage_v6
        self._tree_pids_fn = tree_pids_fn or list_process_tree_pids
        self._reset_interval_fn = reset_interval_fn or reset_pid_footprint_interval

        self._errors: list[str] = []
        self.failed_vm_samples: int = 0
        self.failed_thermal_samples: int = 0
        self.samples_count: int = 0
        self.rusage_samples_count: int = 0
        self.peak_rss_gb: float = 0.0

        # XNU rusage_info_v6 kernel peak footprint & diskio accumulators (exact integer bytes)
        self.rusage_valid: bool = False
        self.tree_peak_phys_footprint_bytes: int | None = None
        self.max_pid_interval_footprint_bytes: int | None = None
        self.max_pid_lifetime_footprint_bytes: int | None = None
        self.peak_true_footprint_bytes: int | None = None
        self._diskio_base_by_pid: dict[int, int] = {}
        self._diskio_max_by_pid: dict[int, int] = {}
        self._t_start_monotonic: float = time.perf_counter()
        self._t_end_monotonic: float | None = None

        try:
            init_vm = self._vm_stat_fn()
        except Exception as exc:
            init_vm = _invalid_vm_stat(f"initial vm_stat raised: {exc}")
        vm_ok, vm_err, wired_gb, wired_bytes, sw, po, comp_bytes = _validate_vm_sample(init_vm)

        if vm_ok:
            self.vm_stat_valid: bool = True
            self.base_wired_gb: float | None = wired_gb
            self.peak_wired_gb: float | None = wired_gb
            self.base_wired_bytes: int | None = wired_bytes
            self.peak_wired_bytes: int | None = wired_bytes
            self.start_compressed_bytes: int | None = comp_bytes
            self.peak_compressed_bytes: int | None = comp_bytes
            self.end_compressed_bytes: int | None = comp_bytes
            self.start_swapouts: int | None = sw
            self.end_swapouts: int | None = sw
            self._last_swapouts: int | None = sw
            self.swapouts_delta: int | None = 0
            self.start_pageouts: int | None = po
            self.end_pageouts: int | None = po
            self._last_pageouts: int | None = po
            self.pageouts_delta: int | None = 0 if po is not None else None
        else:
            self.vm_stat_valid = False
            self.failed_vm_samples += 1
            self._errors.append(vm_err or "initial vm_stat invalid")
            self.base_wired_gb = None
            self.peak_wired_gb = None
            self.base_wired_bytes = None
            self.peak_wired_bytes = None
            self.start_compressed_bytes = None
            self.peak_compressed_bytes = None
            self.end_compressed_bytes = None
            self.start_swapouts = None
            self.end_swapouts = None
            self._last_swapouts = None
            self.swapouts_delta = None
            self.start_pageouts = None
            self.end_pageouts = None
            self._last_pageouts = None
            self.pageouts_delta = None

        try:
            init_therm = self._therm_fn()
        except Exception as exc:
            init_therm = _invalid_thermal_state(f"initial pmset raised: {exc}")
        th_ok, th_err, t_state, t_lim = _validate_therm_sample(init_therm)
        if th_ok:
            self.thermal_valid: bool = True
            self.thermal_state: str = t_state
            self.min_cpu_speed_limit: int | None = t_lim
        else:
            self.thermal_valid = False
            self.failed_thermal_samples += 1
            self._errors.append(th_err or "initial thermal telemetry invalid")
            self.thermal_state = "unknown"
            self.min_cpu_speed_limit = None

        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _record_error_locked(self, msg: str) -> None:
        if msg and msg not in self._errors and len(self._errors) < 20:
            self._errors.append(msg)

    def attach_pid(self, pid: int, *, is_new_process: bool = True) -> None:
        """Bind or retarget kernel `rusage_info_v6` & RSS tracking to a newly spawned child process."""
        pid_int = int(pid)
        if pid_int <= 0:
            return
        with self._lock:
            was_unattached = not self._explicit_pid
            self.pid = pid_int
            self._explicit_pid = True
            self._rusage_attached = True
            if was_unattached:
                # Discard any pre-attach harness-PID rusage readings so caller process never taints child peaks.
                self.rusage_valid = False
                self.rusage_samples_count = 0
                self.tree_peak_phys_footprint_bytes = None
                self.max_pid_interval_footprint_bytes = None
                self.max_pid_lifetime_footprint_bytes = None
                self.peak_true_footprint_bytes = None
                self._diskio_base_by_pid.clear()
                self._diskio_max_by_pid.clear()
            if is_new_process:
                # Newly spawned child starts from zero baseline diskio so all bytes it reads are accounted.
                self._diskio_base_by_pid.setdefault(pid_int, 0)
        self.sample_rusage_once(is_baseline=not is_new_process)

    def sample_rusage_once(self, *, is_baseline: bool = False) -> None:
        """Sample XNU `rusage_info_v6` across the entire target process tree and update exact byte peaks."""
        with self._lock:
            if not self._rusage_attached:
                return
            root_pid = self.pid
        if root_pid <= 0:
            return
        try:
            pids = list(self._tree_pids_fn(root_pid))
        except Exception:
            pids = [root_pid]
        if not pids:
            pids = [root_pid]

        cur_tree_fp = 0
        any_valid = False
        step_interval_max = 0
        step_lifetime_max = 0
        readings: list[tuple[int, int, int, int, int]] = []

        for p in pids:
            try:
                ru = self._rusage_fn(p)
            except Exception:
                continue
            if not isinstance(ru, dict) or ru.get("valid") is not True:
                continue
            fp = ru.get("ri_phys_footprint")
            imax = ru.get("ri_interval_max_phys_footprint")
            lmax = ru.get("ri_lifetime_max_phys_footprint")
            dr = ru.get("ri_diskio_bytesread")
            if not _is_nonneg_int(fp):
                continue
            any_valid = True
            fp_i = int(fp)
            imax_i = int(imax) if _is_nonneg_int(imax) else fp_i
            lmax_i = int(lmax) if _is_nonneg_int(lmax) else imax_i
            dr_i = int(dr) if _is_nonneg_int(dr) else 0
            cur_tree_fp += fp_i
            step_interval_max = max(step_interval_max, imax_i)
            step_lifetime_max = max(step_lifetime_max, lmax_i)
            readings.append((p, fp_i, imax_i, lmax_i, dr_i))

        if not any_valid:
            return

        with self._lock:
            self.rusage_valid = True
            self.rusage_samples_count += 1
            self.tree_peak_phys_footprint_bytes = (
                cur_tree_fp
                if self.tree_peak_phys_footprint_bytes is None
                else max(self.tree_peak_phys_footprint_bytes, cur_tree_fp)
            )
            self.max_pid_interval_footprint_bytes = (
                step_interval_max
                if self.max_pid_interval_footprint_bytes is None
                else max(self.max_pid_interval_footprint_bytes, step_interval_max)
            )
            self.max_pid_lifetime_footprint_bytes = (
                step_lifetime_max
                if self.max_pid_lifetime_footprint_bytes is None
                else max(self.max_pid_lifetime_footprint_bytes, step_lifetime_max)
            )
            self.peak_true_footprint_bytes = max(
                self.tree_peak_phys_footprint_bytes,
                self.max_pid_interval_footprint_bytes,
            )
            for p, _fp, _im, _lm, dr_i in readings:
                if p not in self._diskio_base_by_pid:
                    self._diskio_base_by_pid[p] = dr_i if is_baseline else 0
                prev_m = self._diskio_max_by_pid.get(p, 0)
                if dr_i > prev_m:
                    self._diskio_max_by_pid[p] = dr_i

    def _sample_once(self, *, check_thermal: bool = False) -> None:
        try:
            vm = self._vm_stat_fn()
        except Exception as exc:
            vm = _invalid_vm_stat(f"vm_stat raised: {exc}")
        with self._lock:
            rss_pid = self.pid
        try:
            rss = float(self._rss_fn(rss_pid))
        except Exception:
            rss = 0.0
        therm: Any = None
        if check_thermal:
            try:
                therm = self._therm_fn()
            except Exception as exc:
                therm = _invalid_thermal_state(f"pmset raised: {exc}")

        vm_ok, vm_err, wired_gb, wired_bytes, cur_sw, cur_po, comp_bytes = _validate_vm_sample(vm)
        th_res = _validate_therm_sample(therm) if check_thermal else None

        with self._lock:
            self.samples_count += 1
            self.peak_rss_gb = max(self.peak_rss_gb, rss)
            if not vm_ok:
                self.vm_stat_valid = False
                self.failed_vm_samples += 1
                self.swapouts_delta = None
                self.pageouts_delta = None
                self._record_error_locked(vm_err or "vm_stat sample invalid")
            else:
                assert wired_gb is not None and wired_bytes is not None and cur_sw is not None
                self.peak_wired_gb = wired_gb if self.peak_wired_gb is None else max(self.peak_wired_gb, wired_gb)
                self.peak_wired_bytes = (
                    wired_bytes if self.peak_wired_bytes is None else max(self.peak_wired_bytes, wired_bytes)
                )
                if comp_bytes is not None:
                    if self.start_compressed_bytes is None:
                        self.start_compressed_bytes = comp_bytes
                    self.peak_compressed_bytes = (
                        comp_bytes
                        if self.peak_compressed_bytes is None
                        else max(self.peak_compressed_bytes, comp_bytes)
                    )
                    self.end_compressed_bytes = comp_bytes
                if self._last_swapouts is not None and cur_sw < self._last_swapouts:
                    self.vm_stat_valid = False
                    self.swapouts_delta = None
                    self.pageouts_delta = None
                    self._record_error_locked(
                        f"vm_stat swapouts counter regressed: {self._last_swapouts} -> {cur_sw}"
                    )
                else:
                    self._last_swapouts = cur_sw
                    if self.vm_stat_valid and self.start_swapouts is not None:
                        self.end_swapouts = cur_sw
                        self.swapouts_delta = self.end_swapouts - self.start_swapouts

                if cur_po is not None:
                    if self._last_pageouts is not None and cur_po < self._last_pageouts:
                        self.vm_stat_valid = False
                        self.swapouts_delta = None
                        self.pageouts_delta = None
                        self._record_error_locked(
                            f"vm_stat pageouts counter regressed: {self._last_pageouts} -> {cur_po}"
                        )
                    else:
                        self._last_pageouts = cur_po
                        if self.vm_stat_valid and self.start_pageouts is not None:
                            self.end_pageouts = cur_po
                            self.pageouts_delta = self.end_pageouts - self.start_pageouts

            if th_res is not None:
                th_ok, th_err, t_state, t_lim = th_res
                if not th_ok:
                    self.thermal_valid = False
                    self.failed_thermal_samples += 1
                    self.thermal_state = "unknown"
                    self._record_error_locked(th_err or "thermal sample invalid")
                else:
                    if self.thermal_valid:
                        self.thermal_state = worse_thermal_state(self.thermal_state, t_state)
                    if t_lim is not None:
                        self.min_cpu_speed_limit = (
                            t_lim if self.min_cpu_speed_limit is None else min(self.min_cpu_speed_limit, t_lim)
                        )

    def _loop(self) -> None:
        vm_tick = 0
        last_vm = time.perf_counter()
        while not self._stop:
            now = time.perf_counter()
            self.sample_rusage_once(is_baseline=False)
            if (now - last_vm) >= (self.interval_s - 1e-4):
                self._sample_once(check_thermal=(vm_tick % 4 == 0))
                vm_tick += 1
                last_vm = now
            time.sleep(self.rusage_interval_s)

    def reset_peak(self) -> None:
        try:
            vm = self._vm_stat_fn()
        except Exception as exc:
            vm = _invalid_vm_stat(f"reset_peak vm_stat raised: {exc}")
        try:
            therm = self._therm_fn()
        except Exception as exc:
            therm = _invalid_thermal_state(f"reset_peak pmset raised: {exc}")
        with self._lock:
            cur_pid = self.pid
        try:
            rss = float(self._rss_fn(cur_pid))
        except Exception:
            rss = 0.0

        try:
            for p in self._tree_pids_fn(cur_pid):
                self._reset_interval_fn(p)
        except Exception:
            pass

        vm_ok, vm_err, wired_gb, wired_bytes, sw, po, comp_bytes = _validate_vm_sample(vm)
        th_ok, th_err, t_state, t_lim = _validate_therm_sample(therm)

        with self._lock:
            self._errors.clear()
            self.failed_vm_samples = 0
            self.failed_thermal_samples = 0
            self.peak_rss_gb = rss
            self.rusage_valid = False
            self.rusage_samples_count = 0
            self.tree_peak_phys_footprint_bytes = None
            self.max_pid_interval_footprint_bytes = None
            self.max_pid_lifetime_footprint_bytes = None
            self.peak_true_footprint_bytes = None
            self._diskio_base_by_pid.clear()
            self._diskio_max_by_pid.clear()
            self._t_start_monotonic = time.perf_counter()
            self._t_end_monotonic = None
            if vm_ok:
                self.vm_stat_valid = True
                self.base_wired_gb = wired_gb
                self.peak_wired_gb = wired_gb
                self.base_wired_bytes = wired_bytes
                self.peak_wired_bytes = wired_bytes
                self.start_compressed_bytes = comp_bytes
                self.peak_compressed_bytes = comp_bytes
                self.end_compressed_bytes = comp_bytes
                self.start_swapouts = sw
                self.end_swapouts = sw
                self._last_swapouts = sw
                self.swapouts_delta = 0
                self.start_pageouts = po
                self.end_pageouts = po
                self._last_pageouts = po
                self.pageouts_delta = 0 if po is not None else None
            else:
                self.vm_stat_valid = False
                self.failed_vm_samples = 1
                self._record_error_locked(vm_err or "reset_peak vm_stat invalid")
                self.base_wired_gb = None
                self.peak_wired_gb = None
                self.base_wired_bytes = None
                self.peak_wired_bytes = None
                self.start_compressed_bytes = None
                self.peak_compressed_bytes = None
                self.end_compressed_bytes = None
                self.start_swapouts = None
                self.end_swapouts = None
                self._last_swapouts = None
                self.swapouts_delta = None
                self.start_pageouts = None
                self.end_pageouts = None
                self._last_pageouts = None
                self.pageouts_delta = None

            if th_ok:
                self.thermal_valid = True
                self.thermal_state = t_state
                self.min_cpu_speed_limit = t_lim
            else:
                self.thermal_valid = False
                self.failed_thermal_samples = 1
                self._record_error_locked(th_err or "reset_peak thermal invalid")
                self.thermal_state = "unknown"
                self.min_cpu_speed_limit = None
        self.sample_rusage_once(is_baseline=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            vm_ok = bool(self.vm_stat_valid and self.start_swapouts is not None and self.swapouts_delta is not None)
            th_ok = bool(self.thermal_valid and self.thermal_state in _VALID_KNOWN_THERMAL_STATES)

            compressor_delta_mb: float | None = None
            if vm_ok and self.start_compressed_bytes is not None and self.peak_compressed_bytes is not None:
                delta_c = max(0, self.peak_compressed_bytes - self.start_compressed_bytes)
                compressor_delta_mb = round(delta_c / (1024 * 1024), 2)

            peak_fp_gib: float | None = (
                round(self.peak_true_footprint_bytes / (1024 ** 3), 4)
                if self.peak_true_footprint_bytes is not None
                else None
            )

            idle_wired_bytes = self.idle_base_wired_bytes
            idle_wired_gb: float | None = (
                round(idle_wired_bytes / 1e9, 2) if idle_wired_bytes is not None else None
            )
            net_delta_wired_gib: float | None = None
            if vm_ok and idle_wired_bytes is not None and self.peak_wired_bytes is not None:
                net_delta_wired_gib = round(
                    max(0.0, (float(self.peak_wired_bytes) - float(idle_wired_bytes)) / (1024 ** 3)),
                    4,
                )

            ws_parts: list[float] = []
            if peak_fp_gib is not None:
                ws_parts.append(float(peak_fp_gib))
            if net_delta_wired_gib is not None:
                ws_parts.append(max(0.0, float(net_delta_wired_gib)))
            elif vm_ok and self.peak_wired_bytes is not None:
                os_base = interpolate_memory_budget_gib(
                    OS_WIRED_BASE_GIB,
                    self.ram_gb if (self.ram_gb is not None and self.ram_gb > 0) else 24,
                )
                ws_parts.append(max(0.1, (float(self.peak_wired_bytes) / (1024 ** 3)) - os_base))
            effective_working_set_gib: float | None = round(max(ws_parts), 4) if ws_parts else None

            diskio_delta: int | None = None
            gen_disk_read_mb_s: float | None = None
            if self.rusage_valid:
                diskio_delta = sum(
                    max(0, self._diskio_max_by_pid.get(p, 0) - self._diskio_base_by_pid.get(p, 0))
                    for p in self._diskio_max_by_pid
                )
                end_t = self._t_end_monotonic if self._t_end_monotonic is not None else time.perf_counter()
                elapsed_s = max(1e-3, end_t - self._t_start_monotonic)
                gen_disk_read_mb_s = round((diskio_delta / (1024 * 1024)) / elapsed_s, 2)

            return {
                "valid": bool(vm_ok and th_ok),
                "vm_stat_valid": vm_ok,
                "thermal_valid": th_ok,
                "errors": list(self._errors),
                "base_wired_gb": round(self.base_wired_gb, 2) if self.base_wired_gb is not None else None,
                "peak_wired_gb": round(self.peak_wired_gb, 2) if self.peak_wired_gb is not None else None,
                "base_wired_bytes": self.base_wired_bytes if vm_ok else None,
                "peak_wired_bytes": self.peak_wired_bytes if vm_ok else None,
                "idle_base_wired_bytes": idle_wired_bytes,
                "idle_base_wired_gb": idle_wired_gb,
                "net_delta_wired_gib": net_delta_wired_gib,
                "effective_working_set_gib": effective_working_set_gib,
                "ram_gb": self.ram_gb,
                "compressor_delta_mb": compressor_delta_mb,
                "peak_rss_gb": round(self.peak_rss_gb, 2),
                "target_pid": self.pid,
                "rusage_valid": self.rusage_valid,
                "rusage_samples_count": self.rusage_samples_count,
                "tree_peak_phys_footprint_bytes": self.tree_peak_phys_footprint_bytes,
                "max_pid_interval_footprint_bytes": self.max_pid_interval_footprint_bytes,
                "max_pid_lifetime_footprint_bytes": self.max_pid_lifetime_footprint_bytes,
                "peak_true_footprint_bytes": self.peak_true_footprint_bytes,
                "peak_true_footprint_gib": peak_fp_gib,
                "diskio_bytesread_delta": diskio_delta,
                "gen_disk_read_mb_s": gen_disk_read_mb_s,
                "start_swapouts": self.start_swapouts,
                "end_swapouts": self.end_swapouts,
                "swapouts_delta": self.swapouts_delta if vm_ok else None,
                "pageouts_delta": self.pageouts_delta if vm_ok else None,
                "thermal_state": self.thermal_state if th_ok else "unknown",
                "min_cpu_speed_limit": self.min_cpu_speed_limit,
                "samples_count": self.samples_count,
                "failed_vm_samples": self.failed_vm_samples,
                "failed_thermal_samples": self.failed_thermal_samples,
                "interval_s": self.interval_s,
                "rusage_interval_s": self.rusage_interval_s,
            }

    def __enter__(self) -> "WiredMemorySampler":
        self._t_start_monotonic = time.perf_counter()
        self._t_end_monotonic = None
        if self._reset_interval_on_enter and self._explicit_pid:
            try:
                for p in self._tree_pids_fn(self.pid):
                    self._reset_interval_fn(p)
            except Exception:
                pass
        self._sample_once(check_thermal=True)
        self.sample_rusage_once(is_baseline=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self._t_end_monotonic = time.perf_counter()
        self.sample_rusage_once(is_baseline=False)
        self._sample_once(check_thermal=True)
