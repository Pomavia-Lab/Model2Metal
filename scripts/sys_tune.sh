#!/usr/bin/env bash
# Model2Metal — Safe Apple Silicon system baseline tuner (Law #1).
# Dry-run by default: prints exact sysctl/pmset commands. Pass --apply to execute.
set -euo pipefail

APPLY=0
MODELS_DIR=""
OVERRIDE_RAM=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply)
      APPLY=1
      shift
      ;;
    --models-dir)
      MODELS_DIR="${2:?--models-dir requires a path}"
      shift 2
      ;;
    --ram)
      OVERRIDE_RAM="${2:?--ram requires GB integer}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--apply] [--ram <GB>] [--models-dir <path>]"
      echo "  --apply        Execute sudo sysctl / pmset tuning (default: dry-run print only)."
      echo "  --ram <GB>     Override detected unified memory size in GB."
      echo "  --models-dir   Create .metadata_never_index to block Spotlight weight indexing."
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -n "$OVERRIDE_RAM" ]]; then
  RAM_GB="$OVERRIDE_RAM"
elif [[ "$(uname -s)" == "Darwin" ]]; then
  MEM_BYTES="$(sysctl -n hw.memsize)"
  RAM_GB="$(( MEM_BYTES / 1073741824 ))"
else
  echo "Non-macOS host detected; pass --ram <GB> to preview recommended commands." >&2
  exit 2
fi

if   (( RAM_GB >= 512 )); then LIMIT_MB=501760; LWM_MB=491520
elif (( RAM_GB >= 256 )); then LIMIT_MB=249036; LWM_MB=240844
elif (( RAM_GB >= 192 )); then LIMIT_MB=182272; LWM_MB=176128
elif (( RAM_GB >= 128 )); then LIMIT_MB=118784; LWM_MB=114688
elif (( RAM_GB >= 96  )); then LIMIT_MB=88064;  LWM_MB=83968
elif (( RAM_GB >= 64  )); then LIMIT_MB=57344;  LWM_MB=53248
elif (( RAM_GB >= 48  )); then LIMIT_MB=41984;  LWM_MB=38912
elif (( RAM_GB >= 36  )); then LIMIT_MB=30720;  LWM_MB=28672
elif (( RAM_GB >= 32  )); then LIMIT_MB=27648;  LWM_MB=25600
elif (( RAM_GB >= 24  )); then LIMIT_MB=20480;  LWM_MB=18432
else                           LIMIT_MB=12288;  LWM_MB=10240
fi

echo "=== Model2Metal System Baseline (${RAM_GB} GB Unified Memory) ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Current iogpu.wired_limit_mb : $(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo unknown)"
  echo "Current iogpu.wired_lwm_mb   : $(sysctl -n iogpu.wired_lwm_mb 2>/dev/null || echo unknown)"
fi
echo "Recommended wired_limit_mb   : ${LIMIT_MB} MB"
echo "Recommended wired_lwm_mb     : ${LWM_MB} MB"
echo ""
echo "Commands:"
echo "  sudo sysctl iogpu.wired_limit_mb=${LIMIT_MB}"
echo "  sudo sysctl iogpu.wired_lwm_mb=${LWM_MB}"
echo "  sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0"
if [[ -n "$MODELS_DIR" ]]; then
  echo "  touch \"${MODELS_DIR}/.metadata_never_index\""
fi

if [[ "$APPLY" -eq 1 ]]; then
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Refusing --apply on non-macOS host." >&2
    exit 1
  fi
  echo ""
  echo "Applying Apple Silicon tuning..."
  sudo sysctl "iogpu.wired_limit_mb=${LIMIT_MB}"
  sudo sysctl "iogpu.wired_lwm_mb=${LWM_MB}"
  sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0
  if [[ -n "$MODELS_DIR" ]]; then
    mkdir -p "$MODELS_DIR"
    touch "${MODELS_DIR}/.metadata_never_index"
  fi
  echo "Done. Note: sysctl wired limits reset after reboot unless installed via LaunchDaemon."
else
  echo ""
  echo "(Dry-run only. Re-run with --apply on macOS to apply.)"
fi
