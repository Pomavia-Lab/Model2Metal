#!/usr/bin/env python3
"""Backward-compatible wrapper forwarding to `model2metal.runners.dit_2stage`.

Kept at `scripts/m2m_dit_24gb.py` so existing repository profile recipes and
historical audit logs remain 100% reproducible while `pip install` / `uvx` users
can invoke `python3 -m model2metal.runners.dit_2stage` from any directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.runners.dit_2stage import (  # noqa: E402, F401
    main,
    run_flux2_2stage,
    run_qwen21_2stage,
    run_zimage_2stage,
)

if __name__ == "__main__":
    raise SystemExit(main())
