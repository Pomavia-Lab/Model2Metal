#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?Usage: ./run.sh /path/to/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS-00001-of-00006.gguf [32k|80k]}"
CTX_MODE="${2:-32k}"
if [ "$CTX_MODE" = "80k" ]; then
  exec llama-server -m "$MODEL" --host 127.0.0.1 --port 18080 -ngl 999 -fa on -lm mmap -b 8192 -ub 4096 -ctk q4_0 -ctv q4_0 -c 81920 --jinja
else
  exec llama-server -m "$MODEL" --host 127.0.0.1 --port 18080 -ngl 999 -fa on -lm mmap -b 8192 -ub 8192 -ctk f16 -ctv f16 -c 32768 --jinja
fi
