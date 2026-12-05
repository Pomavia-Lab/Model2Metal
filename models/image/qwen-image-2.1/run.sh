#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?Usage: ./run.sh /path/to/Qwen-Image-2.1 [prompt]}"
PROMPT="${2:-A cozy Chinese tea house at dusk, warm lanterns, wooden sign reading Model2Metal, 35mm photo}"
exec mflux-generate-qwen-2.1 --model "$MODEL" -q 8 --steps 30 --width 1024 --height 1024 --seed 42 --prompt "$PROMPT" --output qwen_image_21.png
