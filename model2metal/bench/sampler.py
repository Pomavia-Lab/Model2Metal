"""Zero-dependency macOS 0.25s `vm_stat` zero-swap, process-tree RSS, and zero-sudo `pmset -g therm` sampler."""
from __future__ import annotations

import math
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable

_THERMAL_RANK: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "unknown": 3,
}
_VALID_KNOWN_THERMAL_STATES = frozenset({"nominal", "fair", "serious"})


def _invalid_vm_stat(error: str, **partial: Any) -> dict[str, Any]:
    return {
        "valid": False,
        "error": error,
        "page_size": partial.get("page_size"),
        "wired_pages": partial.get("wired_pages"),
        "wired_gb": partial.get("wired_gb"),
        "swapins": partial.get("swapins"),
        "swapouts": partial.get("swapouts"),
        "pageouts": partial.get("pageouts"),
        "compressed_pages": partial.get("compressed_pages"),
    }


def parse_vm_stat(output: str | None) -> dict[str, Any]:
    """Parse macOS `vm_stat` output into page size, wired GB, swapins/swapouts, and pageouts.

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

    wired_gb = (wired_pages * page_size / 1e9) if (wired_pages is not None and page_size and page_size > 0) else None

    if missing:
        return _invalid_vm_stat(
            f"missing required vm_stat field(s): {', '.join(missing)}",
            page_size=page_size,
            wired_pages=wired_pages,
            wired_gb=wired_gb,
            swapins=swapins,
            swapouts=swapouts,
            pageouts=pageouts,
            compressed_pages=compressed_pages,
        )

    return {
        "valid": True,
        "error": None,
        "page_size": page_size,
        "wired_pages": wired_pages,
        "wired_gb": wired_gb,
        "swapins": swapins,
        "swapouts": swapouts,
        "pageouts": pageouts,
        "compressed_pages": compressed_pages,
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


def _validate_vm_sample(vm: Any) -> tuple[bool, str | None, float | None, int | None, int | None]:
    if not isinstance(vm, dict):
        return False, f"vm_stat sample is not a mapping: {type(vm).__name__}", None, None, None
    if vm.get("valid") is False:
        return False, str(vm.get("error") or "vm_stat sample marked invalid"), None, None, None
    wired = vm.get("wired_gb")
    sw = vm.get("swapouts")
    po = vm.get("pageouts")
    if not _is_nonneg_finite(wired):
        return False, f"vm_stat sample missing valid wired_gb ({wired!r})", None, None, None
    if not _is_nonneg_int(sw):
        return False, f"vm_stat sample missing valid swapouts ({sw!r})", None, None, None
    po_int = int(po) if _is_nonneg_int(po) else None
    return True, None, float(wired), int(sw), po_int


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
    """Background 0.25s context manager tracking peak Wired GB, process-tree RSS, `swapouts_delta`, and `pmset` thermals."""

    def __init__(
        self,
        pid: int | None = None,
        interval_s: float = 0.25,
        *,
        vm_stat_fn: Callable[[], dict[str, Any]] | None = None,
        rss_fn: Callable[[int], float] | None = None,
        therm_fn: Callable[[], dict[str, Any]] | None = None,
    ):
        self.pid = pid or os.getpid()
        self.interval_s = max(0.02, float(interval_s))
        self._vm_stat_fn = vm_stat_fn or read_vm_stat
        self._rss_fn = rss_fn or process_tree_rss_gb
        self._therm_fn = therm_fn or read_thermal_state

        self._errors: list[str] = []
        self.failed_vm_samples: int = 0
        self.failed_thermal_samples: int = 0
        self.samples_count: int = 0
        self.peak_rss_gb: float = 0.0

        try:
            init_vm = self._vm_stat_fn()
        except Exception as exc:
            init_vm = _invalid_vm_stat(f"initial vm_stat raised: {exc}")
        vm_ok, vm_err, wired_gb, sw, po = _validate_vm_sample(init_vm)

        if vm_ok:
            self.vm_stat_valid: bool = True
            self.base_wired_gb: float | None = wired_gb
            self.peak_wired_gb: float | None = wired_gb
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

    def _sample_once(self, *, check_thermal: bool = False) -> None:
        try:
            vm = self._vm_stat_fn()
        except Exception as exc:
            vm = _invalid_vm_stat(f"vm_stat raised: {exc}")
        try:
            rss = float(self._rss_fn(self.pid))
        except Exception:
            rss = 0.0
        therm: Any = None
        if check_thermal:
            try:
                therm = self._therm_fn()
            except Exception as exc:
                therm = _invalid_thermal_state(f"pmset raised: {exc}")

        vm_ok, vm_err, wired_gb, cur_sw, cur_po = _validate_vm_sample(vm)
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
                assert wired_gb is not None and cur_sw is not None
                self.peak_wired_gb = wired_gb if self.peak_wired_gb is None else max(self.peak_wired_gb, wired_gb)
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
        tick = 0
        while not self._stop:
            self._sample_once(check_thermal=(tick % 4 == 0))
            tick += 1
            time.sleep(self.interval_s)

    def reset_peak(self) -> None:
        try:
            vm = self._vm_stat_fn()
        except Exception as exc:
            vm = _invalid_vm_stat(f"reset_peak vm_stat raised: {exc}")
        try:
            therm = self._therm_fn()
        except Exception as exc:
            therm = _invalid_thermal_state(f"reset_peak pmset raised: {exc}")
        try:
            rss = float(self._rss_fn(self.pid))
        except Exception:
            rss = 0.0

        vm_ok, vm_err, wired_gb, sw, po = _validate_vm_sample(vm)
        th_ok, th_err, t_state, t_lim = _validate_therm_sample(therm)

        with self._lock:
            self._errors.clear()
            self.failed_vm_samples = 0
            self.failed_thermal_samples = 0
            self.peak_rss_gb = rss
            if vm_ok:
                self.vm_stat_valid = True
                self.base_wired_gb = wired_gb
                self.peak_wired_gb = wired_gb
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

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            vm_ok = bool(self.vm_stat_valid and self.start_swapouts is not None and self.swapouts_delta is not None)
            th_ok = bool(self.thermal_valid and self.thermal_state in _VALID_KNOWN_THERMAL_STATES)
            return {
                "valid": bool(vm_ok and th_ok),
                "vm_stat_valid": vm_ok,
                "thermal_valid": th_ok,
                "errors": list(self._errors),
                "base_wired_gb": round(self.base_wired_gb, 2) if self.base_wired_gb is not None else None,
                "peak_wired_gb": round(self.peak_wired_gb, 2) if self.peak_wired_gb is not None else None,
                "peak_rss_gb": round(self.peak_rss_gb, 2),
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
            }

    def __enter__(self) -> "WiredMemorySampler":
        self._sample_once(check_thermal=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self._sample_once(check_thermal=True)
