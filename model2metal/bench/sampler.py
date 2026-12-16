"""Zero-dependency macOS 0.25s `vm_stat` zero-swap, process-tree RSS, and zero-sudo `pmset -g therm` sampler."""
from __future__ import annotations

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
}


def parse_vm_stat(output: str) -> dict[str, float | int]:
    """Parse macOS `vm_stat` output into page size, wired GB, swapins/swapouts, and pageouts."""
    if not output:
        return {
            "page_size": 16384,
            "wired_pages": 0,
            "wired_gb": 0.0,
            "swapins": 0,
            "swapouts": 0,
            "pageouts": 0,
            "compressed_pages": 0,
        }

    m_page = re.search(r"page size of (\d+)", output)
    page_size = int(m_page.group(1)) if m_page else 16384

    def _grab(pattern: str) -> int:
        m = re.search(pattern, output)
        return int(m.group(1)) if m else 0

    wired_pages = _grab(r"Pages wired down:\s+(\d+)")
    swapins = _grab(r"Swapins:\s+(\d+)")
    swapouts = _grab(r"Swapouts:\s+(\d+)")
    pageouts = _grab(r"Pageouts:\s+(\d+)")
    compressed_pages = _grab(r"Pages occupied by compressor:\s+(\d+)")
    wired_gb = wired_pages * page_size / 1e9

    return {
        "page_size": page_size,
        "wired_pages": wired_pages,
        "wired_gb": wired_gb,
        "swapins": swapins,
        "swapouts": swapouts,
        "pageouts": pageouts,
        "compressed_pages": compressed_pages,
    }


def read_vm_stat(runner: Callable[[list[str]], str] | None = None) -> dict[str, float | int]:
    """Execute `vm_stat` (or injectable `runner`) and return parsed memory & swap counters."""
    try:
        if runner is not None:
            out = runner(["vm_stat"])
        else:
            out = subprocess.run(
                ["vm_stat"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2.0,
            ).stdout
        return parse_vm_stat(out)
    except Exception:
        return parse_vm_stat("")


def vm_wired_gb() -> float:
    """Return instantaneous macOS system Wired Memory in GB (`1e9` decimal bytes)."""
    return float(read_vm_stat()["wired_gb"])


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


def parse_pmset_therm(output: str) -> dict[str, Any]:
    """Classify zero-sudo `pmset -g therm` output into `nominal | fair | serious` and `CPU_Speed_Limit`."""
    raw = (output or "").strip()
    if not raw:
        return {
            "thermal_state": "nominal",
            "cpu_speed_limit": 100,
            "throttled": False,
            "raw_excerpt": "",
        }

    m_speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", raw, flags=re.IGNORECASE)
    cpu_speed_limit = int(m_speed.group(1)) if m_speed else 100

    low = raw.lower()
    # Strip benign "no thermal warning" / "no performance warning" clauses before keyword scan.
    stripped = re.sub(r"no\s+(?:thermal|performance)\s+warning[^\n]*", "", low)

    state = "nominal"
    if cpu_speed_limit < 75 or any(
        tok in stripped for tok in ("serious", "critical", "crisis", "heavy", "sleeping", "trapping")
    ):
        state = "serious"
    elif cpu_speed_limit < 98 or any(
        tok in stripped for tok in ("fair", "moderate", "thermal warning level", "performance warning level")
    ):
        # Double-check numeric thermal/performance level if formatted like `Thermal_Level = 0`
        m_lvl = re.search(r"(?:thermal|performance)[_ ]warning[_ ]level\s*[=:]\s*(\d+)", stripped)
        if m_lvl and int(m_lvl.group(1)) == 0 and cpu_speed_limit >= 98:
            state = "nominal"
        else:
            state = "fair"

    return {
        "thermal_state": state,
        "cpu_speed_limit": cpu_speed_limit,
        "throttled": state != "nominal",
        "raw_excerpt": " | ".join(ln.strip() for ln in raw.splitlines() if ln.strip())[:240],
    }


def read_thermal_state(runner: Callable[[list[str]], str] | None = None) -> dict[str, Any]:
    """Query zero-sudo `pmset -g therm` (or injectable `runner`) and return normalized thermal telemetry."""
    try:
        if runner is not None:
            out = runner(["pmset", "-g", "therm"])
        else:
            out = subprocess.run(
                ["pmset", "-g", "therm"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2.0,
            ).stdout
        return parse_pmset_therm(out)
    except Exception:
        return parse_pmset_therm("")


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
    if initial.get("thermal_state") == "nominal" or max_wait_s <= 0.0:
        return {
            "initial_state": initial.get("thermal_state", "nominal"),
            "final_state": initial.get("thermal_state", "nominal"),
            "waited_s": 0.0,
        }

    waited = 0.0
    step = max(0.05, min(poll_interval_s, max_wait_s))
    curr = initial
    while waited < max_wait_s and curr.get("thermal_state") != "nominal":
        sleep_fn(step)
        waited = round(waited + step, 3)
        curr = probe()

    return {
        "initial_state": initial.get("thermal_state", "nominal"),
        "final_state": curr.get("thermal_state", "nominal"),
        "waited_s": waited,
    }


def worse_thermal_state(state_a: str, state_b: str) -> str:
    """Return whichever thermal state (`nominal | fair | serious`) represents greater thermal stress."""
    ra = _THERMAL_RANK.get(state_a, 0)
    rb = _THERMAL_RANK.get(state_b, 0)
    return state_b if rb > ra else (state_a if state_a in _THERMAL_RANK else "nominal")


class WiredMemorySampler:
    """Background 0.25s context manager tracking peak Wired GB, process-tree RSS, `swapouts_delta`, and `pmset` thermals."""

    def __init__(
        self,
        pid: int | None = None,
        interval_s: float = 0.25,
        *,
        vm_stat_fn: Callable[[], dict[str, float | int]] | None = None,
        rss_fn: Callable[[int], float] | None = None,
        therm_fn: Callable[[], dict[str, Any]] | None = None,
    ):
        self.pid = pid or os.getpid()
        self.interval_s = max(0.02, float(interval_s))
        self._vm_stat_fn = vm_stat_fn or read_vm_stat
        self._rss_fn = rss_fn or process_tree_rss_gb
        self._therm_fn = therm_fn or read_thermal_state

        init_vm = self._vm_stat_fn()
        init_therm = self._therm_fn()

        self.base_wired_gb: float = float(init_vm.get("wired_gb", 0.0))
        self.peak_wired_gb: float = self.base_wired_gb
        self.peak_rss_gb: float = 0.0
        self.start_swapouts: int = int(init_vm.get("swapouts", 0))
        self.end_swapouts: int = self.start_swapouts
        self.swapouts_delta: int = 0
        self.start_pageouts: int = int(init_vm.get("pageouts", 0))
        self.end_pageouts: int = self.start_pageouts
        self.pageouts_delta: int = 0
        self.thermal_state: str = str(init_therm.get("thermal_state", "nominal"))
        self.min_cpu_speed_limit: int = int(init_therm.get("cpu_speed_limit", 100))
        self.samples_count: int = 0

        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample_once(self, *, check_thermal: bool = False) -> None:
        vm = self._vm_stat_fn()
        rss = self._rss_fn(self.pid)
        therm = self._therm_fn() if check_thermal else None
        with self._lock:
            self.samples_count += 1
            self.peak_rss_gb = max(self.peak_rss_gb, float(rss))
            self.peak_wired_gb = max(self.peak_wired_gb, float(vm.get("wired_gb", 0.0)))
            cur_sw = int(vm.get("swapouts", self.end_swapouts))
            cur_po = int(vm.get("pageouts", self.end_pageouts))
            self.end_swapouts = max(self.end_swapouts, cur_sw)
            self.end_pageouts = max(self.end_pageouts, cur_po)
            self.swapouts_delta = max(0, self.end_swapouts - self.start_swapouts)
            self.pageouts_delta = max(0, self.end_pageouts - self.start_pageouts)
            if therm is not None:
                self.thermal_state = worse_thermal_state(
                    self.thermal_state,
                    str(therm.get("thermal_state", "nominal")),
                )
                self.min_cpu_speed_limit = min(
                    self.min_cpu_speed_limit,
                    int(therm.get("cpu_speed_limit", 100)),
                )

    def _loop(self) -> None:
        tick = 0
        while not self._stop:
            self._sample_once(check_thermal=(tick % 4 == 0))
            tick += 1
            time.sleep(self.interval_s)

    def reset_peak(self) -> None:
        vm = self._vm_stat_fn()
        therm = self._therm_fn()
        rss = self._rss_fn(self.pid)
        with self._lock:
            self.base_wired_gb = float(vm.get("wired_gb", 0.0))
            self.peak_wired_gb = self.base_wired_gb
            self.peak_rss_gb = float(rss)
            self.start_swapouts = int(vm.get("swapouts", 0))
            self.end_swapouts = self.start_swapouts
            self.swapouts_delta = 0
            self.start_pageouts = int(vm.get("pageouts", 0))
            self.end_pageouts = self.start_pageouts
            self.pageouts_delta = 0
            self.thermal_state = str(therm.get("thermal_state", "nominal"))
            self.min_cpu_speed_limit = int(therm.get("cpu_speed_limit", 100))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "base_wired_gb": round(self.base_wired_gb, 2),
                "peak_wired_gb": round(self.peak_wired_gb, 2),
                "peak_rss_gb": round(self.peak_rss_gb, 2),
                "start_swapouts": self.start_swapouts,
                "end_swapouts": self.end_swapouts,
                "swapouts_delta": self.swapouts_delta,
                "pageouts_delta": self.pageouts_delta,
                "thermal_state": self.thermal_state,
                "min_cpu_speed_limit": self.min_cpu_speed_limit,
                "samples_count": self.samples_count,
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
