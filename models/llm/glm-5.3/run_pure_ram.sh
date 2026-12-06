#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?Usage: ./run_pure_ram.sh /path/to/GLM-5.3-UD-IQ2_M-00001-of-00006.gguf [mtp|std]}"
MODE="${2:-mtp}"
if [ "$MODE" = "std" ]; then
  exec llama-server -m "$MODEL" --host 127.0.0.1 --port 18080 -ngl 999 -fa on -lm mmap -b 8192 -ub 8192 -ctk f16 -ctv f16 -c 32768 --jinja
else
  exec llama-server -m "$MODEL" --host 127.0.0.1 --port 18080 -ngl 999 -fa on -lm mmap -b 8192 -ub 8192 -ctk f16 -ctv f16 -c 32768 --jinja --spec-type draft-mtp --spec-draft-n-max 4
fi
