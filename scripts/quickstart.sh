#!/usr/bin/env bash
# Model2Metal Zero-Config macOS Apple Silicon Quickstart Bootstrap
# Usage:
#   bash scripts/quickstart.sh
#   bash scripts/quickstart.sh --cn
#
# Safe by design:
#   - Never asks for `sudo`
#   - Never modifies macOS system Python (uses `uvx` or isolated ~/.model2metal/venv)
#   - Never installs inference engines without your explicit confirmation
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "[Model2Metal] This quickstart targets Apple Silicon Macs (macOS arm64)."
  echo "Detected: $(uname -s) / $(uname -m)"
  exit 1
fi

REPO_GIT_URL="git+https://github.com/Pomavia-Lab/Model2Metal.git"
M2M_VENV="${HOME}/.model2metal/venv"

echo ""
echo "=============================================================="
echo "  ⚡ Model2Metal — Apple Silicon Interactive Quickstart"
echo "  Bare-Metal Verified by Pomavia Lab (https://model2metal.dev)"
echo "=============================================================="
echo ""

# When piped from `curl ... | bash`, reattach stdin to /dev/tty if available for interactive prompts
run_interactive() {
  if [ -t 0 ]; then
    "$@"
  elif [ -r /dev/tty ]; then
    "$@" < /dev/tty
  else
    "$@"
  fi
}

if command -v uvx >/dev/null 2>&1; then
  echo "[1/2] Launching via isolated uvx (zero global environment changes)..."
  run_interactive uvx --from "${REPO_GIT_URL}" m2m quickstart "$@"
  exit $?
fi

if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "[Error] Python 3.10+ or uv is needed. Install Homebrew (https://brew.sh) or uv (https://docs.astral.sh/uv/) first:"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

if [ ! -x "${M2M_VENV}/bin/m2m" ]; then
  echo "[1/2] Creating isolated virtual environment at ${M2M_VENV}..."
  mkdir -p "$(dirname "${M2M_VENV}")"
  python3 -m venv "${M2M_VENV}"
  "${M2M_VENV}/bin/python" -m pip install --quiet --upgrade pip
  "${M2M_VENV}/bin/python" -m pip install --quiet "${REPO_GIT_URL}"
else
  echo "[1/2] Using existing isolated environment at ${M2M_VENV}..."
fi

echo "[2/2] Starting Model2Metal Quickstart wizard..."
run_interactive "${M2M_VENV}/bin/m2m" quickstart "$@"
