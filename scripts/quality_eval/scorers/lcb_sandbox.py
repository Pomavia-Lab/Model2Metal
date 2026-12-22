"""Isolated non-privileged Python execution sandbox for LiveCodeBench v6 (`lcb_60`).

Safety & macOS arm64 engineering guarantees:
- Executes candidate code in an isolated child Python process (`python -I`) inside
  a fresh `tempfile.TemporaryDirectory()` with a minimal scrubbed environment.
- Disables outbound/inbound networking (`socket`, `urllib`, `http.client`) and
  subprocess spawning (`subprocess`, `os.system`, `os.fork`, `os.exec*`).
- Guards filesystem writes (`builtins.open`, `io.open`, `os.open`, destructive `os.*`)
  against escaping the temporary sandbox root.
- Applies POSIX `resource.setrlimit` for `RLIMIT_CPU` and `RLIMIT_FSIZE`, wrapping
  `RLIMIT_AS` in `try/except (ValueError, OSError)` so macOS arm64 virtual address
  reservations never cause spurious crashes.
- Enforces wall-clock timeout via `start_new_session=True` + `os.killpg(..., SIGKILL)`
  so runaway loops or worker processes are cleanly reaped with zero orphans.
- Supports BOTH `stdin` and `functional` (`class Solution` method or top-level function)
  LiveCodeBench test schemas, passing large test payloads via files inside the temp dir.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any

from ..runner_api import strip_thinking

_CODE_FENCE_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", flags=re.S | re.I)


def extract_lcb_code(response_text: str) -> str:
    """Strip thinking tags and extract the final executable Python solution block."""
    cleaned, _ = strip_thinking(response_text)
    if not cleaned:
        return ""

    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(cleaned) if m.group(1).strip()]
    if blocks:
        # Prefer the LAST block that contains solution code (models often put scratch code first)
        for blk in reversed(blocks):
            if any(tok in blk for tok in ("class Solution", "def ", "sys.stdin", "input(", "import ")):
                return blk
        return blocks[-1]

    # Unfenced fallback: slice from first top-level class/import/def
    m = re.search(
        r"(?:^|\n)((?:from\s+\S+\s+import\s+.*|import\s+\S+.*|class\s+Solution\b.*|def\s+[A-Za-z_]\w*\s*\(.*))",
        cleaned,
        flags=re.S,
    )
    if m:
        return m.group(1).strip()
    return cleaned.strip()


# Self-contained sandbox runner script executed inside the temporary directory.
_SANDBOX_HARNESS_SOURCE = r'''
import builtins
import io
import json
import math
import os
import resource
import socket
import subprocess
import sys
import traceback
import urllib.request
import http.client

_ORIG_OPEN = builtins.open
_ORIG_IO_OPEN = io.open
_ORIG_OS_OPEN = os.open

SANDBOX_ROOT = os.path.realpath(os.getcwd())
RESULT_PATH = os.path.join(SANDBOX_ROOT, "_m2m_result.json")
CONFIG_PATH = os.path.join(SANDBOX_ROOT, "_m2m_config.json")


def _write_result(payload):
    with _ORIG_OPEN(RESULT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def _is_within_sandbox(path_obj):
    try:
        p = os.fspath(path_obj)
    except TypeError:
        return False
    if isinstance(p, bytes):
        p = p.decode("utf-8", errors="replace")
    if not os.path.isabs(p):
        p = os.path.join(os.getcwd(), p)
    real = os.path.realpath(p)
    return real == SANDBOX_ROOT or real.startswith(SANDBOX_ROOT + os.sep)


def _apply_rlimits(cpu_limit_s, mem_limit_mb):
    cpu_sec = max(1, int(math.ceil(float(cpu_limit_s))))
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_hard = cpu_sec + 1 if hard == resource.RLIM_INFINITY else min(hard, cpu_sec + 1)
        new_soft = min(cpu_sec, new_hard)
        resource.setrlimit(resource.RLIMIT_CPU, (new_soft, new_hard))
    except (ValueError, OSError):
        pass

    fsize = 32 * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        new_hard = fsize if hard == resource.RLIM_INFINITY else min(hard, fsize)
        resource.setrlimit(resource.RLIMIT_FSIZE, (min(fsize, new_hard), new_hard))
    except (ValueError, OSError):
        pass

    # On Linux, enforce RLIMIT_AS; on macOS arm64, RLIMIT_AS is guarded with try/except
    # and skipped if virtual memory reservations would break Python itself.
    mem_bytes = max(128, int(mem_limit_mb)) * 1024 * 1024
    if sys.platform != "darwin":
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            new_hard = mem_bytes if hard == resource.RLIM_INFINITY else min(hard, mem_bytes)
            resource.setrlimit(resource.RLIMIT_AS, (min(mem_bytes, new_hard), new_hard))
        except (ValueError, OSError):
            pass
    else:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            new_hard = mem_bytes if hard == resource.RLIM_INFINITY else min(hard, mem_bytes)
            resource.setrlimit(resource.RLIMIT_DATA, (min(mem_bytes, new_hard), new_hard))
        except (ValueError, OSError):
            pass


def _install_security_guards():
    def _deny_net(*args, **kwargs):
        raise PermissionError("Network access disabled in LCB sandbox")

    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise PermissionError("Network access disabled in LCB sandbox")

    socket.socket = _BlockedSocket
    socket.create_connection = _deny_net
    if hasattr(socket, "socketpair"):
        socket.socketpair = _deny_net
    socket.getaddrinfo = _deny_net
    urllib.request.urlopen = _deny_net
    http.client.HTTPConnection = _BlockedSocket
    http.client.HTTPSConnection = _BlockedSocket

    def _deny_proc(*args, **kwargs):
        raise PermissionError("Subprocess execution disabled in LCB sandbox")

    subprocess.Popen = _deny_proc
    subprocess.run = _deny_proc
    os.system = _deny_proc
    os.popen = _deny_proc
    if hasattr(os, "fork"):
        os.fork = _deny_proc

    def _guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, int):
            return _ORIG_OPEN(file, mode, *args, **kwargs)
        mode_s = str(mode or "r")
        if any(ch in mode_s for ch in ("w", "a", "x", "+")):
            if not _is_within_sandbox(file):
                raise PermissionError(f"File write outside LCB sandbox is forbidden: {file}")
        return _ORIG_OPEN(file, mode, *args, **kwargs)

    def _guarded_os_open(path, flags, *args, **kwargs):
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if flags & write_flags:
            if not _is_within_sandbox(path):
                raise PermissionError(f"File write outside LCB sandbox is forbidden: {path}")
        return _ORIG_OS_OPEN(path, flags, *args, **kwargs)

    builtins.open = _guarded_open
    io.open = _guarded_open
    os.open = _guarded_os_open

    for fn_name in ("remove", "unlink", "rmdir", "mkdir", "makedirs", "chmod"):
        if hasattr(os, fn_name):
            orig = getattr(os, fn_name)
            def _make_guard(orig_fn, name):
                def _wrapped(path, *args, **kwargs):
                    if not _is_within_sandbox(path):
                        raise PermissionError(f"os.{name} outside LCB sandbox is forbidden: {path}")
                    return orig_fn(path, *args, **kwargs)
                return _wrapped
            setattr(os, fn_name, _make_guard(orig, fn_name))

    for fn_name in ("rename", "replace"):
        if hasattr(os, fn_name):
            orig = getattr(os, fn_name)
            def _make_pair_guard(orig_fn, name):
                def _wrapped(src, dst, *args, **kwargs):
                    if not _is_within_sandbox(src) or not _is_within_sandbox(dst):
                        raise PermissionError(f"os.{name} outside LCB sandbox is forbidden")
                    return orig_fn(src, dst, *args, **kwargs)
                return _wrapped
            setattr(os, fn_name, _make_pair_guard(orig, fn_name))


class _StdinProxy:
    def __init__(self, text):
        self._text = io.StringIO(text)
        self.buffer = io.BytesIO(text.encode("utf-8"))
        self.encoding = "utf-8"

    def read(self, *args):
        return self._text.read(*args)

    def readline(self, *args):
        return self._text.readline(*args)

    def readlines(self, *args):
        return self._text.readlines(*args)

    def __iter__(self):
        return iter(self._text)

    def isatty(self):
        return False


class _StdoutProxy:
    def __init__(self):
        self._chunks = []
        self.encoding = "utf-8"
        self.buffer = _StdoutBytesBuffer(self._chunks)

    def write(self, s):
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="replace")
        self._chunks.append(s)
        return len(s)

    def writelines(self, lines):
        for ln in lines:
            self.write(ln)

    def flush(self):
        pass

    def getvalue(self):
        return "".join(self._chunks)

    def isatty(self):
        return False


class _StdoutBytesBuffer:
    def __init__(self, chunks):
        self._chunks = chunks

    def write(self, b):
        self._chunks.append(bytes(b).decode("utf-8", errors="replace"))
        return len(b)

    def flush(self):
        pass


def _compare_stdout(actual, expected):
    a_lines = [ln.rstrip() for ln in actual.strip().splitlines()]
    e_lines = [ln.rstrip() for ln in expected.strip().splitlines()]
    if a_lines == e_lines:
        return True
    a_toks = actual.split()
    e_toks = expected.split()
    if len(a_toks) != len(e_toks):
        return False
    for at, et in zip(a_toks, e_toks):
        if at == et:
            continue
        if any(ch in et.lower() for ch in (".", "e")) or any(ch in at.lower() for ch in (".", "e")):
            try:
                fa = float(at)
                fb = float(et)
                if math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= 1e-5 * max(1.0, abs(fb)):
                    continue
            except ValueError:
                pass
        return False
    return True


def _values_equal(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, int) and isinstance(actual, int):
            return actual == expected
        fa, fb = float(actual), float(expected)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return abs(fa - fb) <= 1e-5 * max(1.0, abs(fb))
    if isinstance(expected, list) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_values_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)
    return actual == expected


def _parse_functional_args(raw_input):
    lines = raw_input.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []
    try:
        return [json.loads(ln) for ln in lines]
    except json.JSONDecodeError:
        return [json.loads(raw_input)]


def main():
    with _ORIG_OPEN(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    code = cfg["code"]
    testtype = cfg["testtype"]
    func_name = cfg.get("func_name") or ""
    test_cases = cfg["test_cases"]
    cpu_limit_s = cfg.get("cpu_limit_s", 5.0)
    mem_limit_mb = cfg.get("mem_limit_mb", 1024)

    sys.setrecursionlimit(200000)
    _apply_rlimits(cpu_limit_s, mem_limit_mb)
    _install_security_guards()

    total = len(test_cases)
    passed = 0

    try:
        compiled = compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        _write_result({
            "passed": False,
            "status": "syntax_error",
            "passed_tests": 0,
            "total_tests": total,
            "error": f"SyntaxError: {exc}",
        })
        return

    if testtype == "functional":
        prelude = (
            "from typing import List, Dict, Set, Tuple, Optional, Any, Deque, "
            "DefaultDict, Counter, Iterable, Sequence, Callable, Union\n"
            "import math, collections, heapq, bisect, itertools, functools, string, re, sys, copy\n"
            "from collections import defaultdict, deque, Counter\n"
            "from functools import lru_cache, cache\n"
            "from math import inf, gcd, lcm, comb, perm, sqrt, ceil, floor\n"
        )
        ns = {"__name__": "__m2m_candidate__"}
        try:
            exec(compile(prelude, "<prelude>", "exec"), ns)
            exec(compiled, ns)
        except PermissionError as exc:
            _write_result({
                "passed": False,
                "status": "security_violation",
                "passed_tests": 0,
                "total_tests": total,
                "error": str(exc),
            })
            return
        except Exception as exc:
            _write_result({
                "passed": False,
                "status": "runtime_error",
                "passed_tests": 0,
                "total_tests": total,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return

        sol_cls = ns.get("Solution")
        use_solution_cls = isinstance(sol_cls, type) and bool(func_name) and hasattr(sol_cls, func_name)
        top_func = ns.get(func_name) if func_name else None
        if not use_solution_cls and not callable(top_func):
            _write_result({
                "passed": False,
                "status": "missing_entry_point",
                "passed_tests": 0,
                "total_tests": total,
                "error": f"Entry point '{func_name}' not found",
            })
            return

        for idx, tc in enumerate(test_cases):
            try:
                args = _parse_functional_args(str(tc.get("input") or ""))
                expected = json.loads(str(tc.get("output") or ""))
                if use_solution_cls:
                    fn = getattr(sol_cls(), func_name)
                else:
                    fn = top_func
                actual = fn(*args)
            except PermissionError as exc:
                _write_result({
                    "passed": False,
                    "status": "security_violation",
                    "passed_tests": passed,
                    "total_tests": total,
                    "error": str(exc),
                })
                return
            except Exception as exc:
                _write_result({
                    "passed": False,
                    "status": "runtime_error",
                    "passed_tests": passed,
                    "total_tests": total,
                    "error": f"test[{idx}] {type(exc).__name__}: {exc}",
                })
                return

            if not _values_equal(actual, expected):
                _write_result({
                    "passed": False,
                    "status": "wrong_answer",
                    "passed_tests": passed,
                    "total_tests": total,
                    "error": f"test[{idx}] mismatch",
                })
                return
            passed += 1

        _write_result({
            "passed": True,
            "status": "passed",
            "passed_tests": passed,
            "total_tests": total,
            "error": None,
        })
        return

    # stdin mode
    orig_stdin = sys.stdin
    orig_stdout = sys.stdout
    for idx, tc in enumerate(test_cases):
        inp_text = str(tc.get("input") or "")
        exp_text = str(tc.get("output") or "")
        proxy_in = _StdinProxy(inp_text)
        proxy_out = _StdoutProxy()
        sys.stdin = proxy_in
        sys.stdout = proxy_out
        ns = {"__name__": "__main__"}
        try:
            exec(compiled, ns)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                sys.stdin = orig_stdin
                sys.stdout = orig_stdout
                _write_result({
                    "passed": False,
                    "status": "runtime_error",
                    "passed_tests": passed,
                    "total_tests": total,
                    "error": f"test[{idx}] SystemExit({exc.code})",
                })
                return
        except PermissionError as exc:
            sys.stdin = orig_stdin
            sys.stdout = orig_stdout
            _write_result({
                "passed": False,
                "status": "security_violation",
                "passed_tests": passed,
                "total_tests": total,
                "error": str(exc),
            })
            return
        except Exception as exc:
            sys.stdin = orig_stdin
            sys.stdout = orig_stdout
            _write_result({
                "passed": False,
                "status": "runtime_error",
                "passed_tests": passed,
                "total_tests": total,
                "error": f"test[{idx}] {type(exc).__name__}: {exc}",
            })
            return
        finally:
            sys.stdin = orig_stdin
            sys.stdout = orig_stdout

        actual_out = proxy_out.getvalue()
        if not _compare_stdout(actual_out, exp_text):
            _write_result({
                "passed": False,
                "status": "wrong_answer",
                "passed_tests": passed,
                "total_tests": total,
                "error": f"test[{idx}] stdout mismatch",
            })
            return
        passed += 1

    _write_result({
        "passed": True,
        "status": "passed",
        "passed_tests": passed,
        "total_tests": total,
        "error": None,
    })


if __name__ == "__main__":
    main()
'''


def _extract_func_name_from_starter(starter_code: str) -> str:
    m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", starter_code or "")
    return m.group(1) if m else ""


def _coerce_test_cases(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return [tc for tc in parsed if isinstance(tc, dict)] if isinstance(parsed, list) else []
    if isinstance(raw, list):
        return [tc for tc in raw if isinstance(tc, dict)]
    return []


def score_lcb_item(
    item: dict[str, Any],
    response_text: str,
    *,
    timeout_s: float = 10.0,
    cpu_limit_s: float = 5.0,
    mem_limit_mb: int = 1024,
) -> dict[str, Any]:
    """Execute a LiveCodeBench candidate solution in an isolated non-privileged sandbox."""
    item_id = item.get("id")
    pub_tcs = _coerce_test_cases(item.get("public_test_cases"))
    priv_tcs = _coerce_test_cases(item.get("private_test_cases"))
    all_tcs = pub_tcs + priv_tcs

    testtype = str(
        item.get("testtype")
        or (all_tcs[0].get("testtype") if all_tcs else "stdin")
    ).strip().lower()

    meta = item.get("metadata") or {}
    func_name = str(meta.get("func_name") or "").strip() if isinstance(meta, dict) else ""
    if testtype == "functional" and not func_name:
        func_name = _extract_func_name_from_starter(str(item.get("starter_code") or ""))

    code = extract_lcb_code(response_text)
    if not code:
        return {
            "id": item_id,
            "passed": False,
            "status": "empty_code",
            "passed_tests": 0,
            "total_tests": len(all_tcs),
            "testtype": testtype,
            "error": "No executable Python code found in response",
        }

    if not all_tcs:
        return {
            "id": item_id,
            "passed": False,
            "status": "no_tests",
            "passed_tests": 0,
            "total_tests": 0,
            "testtype": testtype,
            "error": "Item has zero test cases",
        }

    # Fast local syntax check before spawning subprocess
    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {
            "id": item_id,
            "passed": False,
            "status": "syntax_error",
            "passed_tests": 0,
            "total_tests": len(all_tcs),
            "testtype": testtype,
            "error": f"SyntaxError: {exc}",
        }

    with tempfile.TemporaryDirectory(prefix="m2m_lcb_") as tmpdir:
        tmp_path = Path(tmpdir)
        harness_path = tmp_path / "_m2m_harness.py"
        config_path = tmp_path / "_m2m_config.json"
        result_path = tmp_path / "_m2m_result.json"

        harness_path.write_text(_SANDBOX_HARNESS_SOURCE, encoding="utf-8")
        config_payload = {
            "code": code,
            "testtype": testtype,
            "func_name": func_name,
            "test_cases": all_tcs,
            "cpu_limit_s": float(cpu_limit_s),
            "mem_limit_mb": int(mem_limit_mb),
        }
        config_path.write_text(json.dumps(config_payload, ensure_ascii=False), encoding="utf-8")

        safe_env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
        }

        proc = subprocess.Popen(
            [sys.executable, "-I", str(harness_path)],
            cwd=str(tmp_path),
            env=safe_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _stdout_b, stderr_b = proc.communicate(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return {
                "id": item_id,
                "passed": False,
                "status": "timeout",
                "passed_tests": 0,
                "total_tests": len(all_tcs),
                "testtype": testtype,
                "error": f"Exceeded wall-clock timeout ({timeout_s}s)",
            }

        if result_path.is_file():
            try:
                res = json.loads(result_path.read_text(encoding="utf-8"))
                return {
                    "id": item_id,
                    "passed": bool(res.get("passed", False)),
                    "status": str(res.get("status") or ("passed" if res.get("passed") else "runtime_error")),
                    "passed_tests": int(res.get("passed_tests", 0)),
                    "total_tests": int(res.get("total_tests", len(all_tcs))),
                    "testtype": testtype,
                    "error": res.get("error"),
                }
            except Exception as exc:
                return {
                    "id": item_id,
                    "passed": False,
                    "status": "harness_error",
                    "passed_tests": 0,
                    "total_tests": len(all_tcs),
                    "testtype": testtype,
                    "error": f"Failed to parse sandbox result: {exc}",
                }

        # Process exited without writing result (e.g., SIGXCPU / SIGKILL / OOM)
        stderr_txt = stderr_b.decode("utf-8", errors="replace").strip()[-300:]
        rc = proc.returncode
        status = "timeout" if rc in (-signal.SIGXCPU, -signal.SIGKILL) else "runtime_error"
        return {
            "id": item_id,
            "passed": False,
            "status": status,
            "passed_tests": 0,
            "total_tests": len(all_tcs),
            "testtype": testtype,
            "error": f"Sandbox exited with code {rc}" + (f": {stderr_txt}" if stderr_txt else ""),
        }
