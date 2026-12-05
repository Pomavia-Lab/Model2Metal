#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?Usage: ./run.sh /path/to/Z-Image-Turbo [prompt]}"
PROMPT="${2:-A cozy Chinese tea house at dusk, warm lanterns, wooden sign reading Model2Metal, 35mm photo}"
exec mflux-generate-z-image-turbo --model "$MODEL" -q 8 --steps 8 --width 1024 --height 1024 --seed 42 --prompt "$PROMPT" --output z_image_turbo.png
