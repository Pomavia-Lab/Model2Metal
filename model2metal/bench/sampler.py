"""Zero-dependency macOS Wired Memory & process-tree RSS peak sampler."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time


def vm_wired_gb() -> float:
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))
        wired = int(re.search(r"Pages wired down:\s+(\d+)", out).group(1))
        return wired * page / 1e9
    except Exception:
        return 0.0


def process_tree_rss_gb(root_pid: int) -> float:
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, check=False).stdout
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


class WiredMemorySampler:
    """Background context manager that records peak system Wired GB and process-tree RSS GB."""

    def __init__(self, pid: int | None = None, interval_s: float = 0.5):
        self.pid = pid or os.getpid()
        self.interval_s = interval_s
        self.base_wired_gb = vm_wired_gb()
        self.peak_wired_gb = self.base_wired_gb
        self.peak_rss_gb = 0.0
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop:
            self.peak_rss_gb = max(self.peak_rss_gb, process_tree_rss_gb(self.pid))
            self.peak_wired_gb = max(self.peak_wired_gb, vm_wired_gb())
            time.sleep(self.interval_s)

    def reset_peak(self) -> None:
        self.peak_wired_gb = vm_wired_gb()
        self.peak_rss_gb = process_tree_rss_gb(self.pid)

    def __enter__(self) -> "WiredMemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
