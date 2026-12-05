#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:?Usage: ./run.sh /path/to/FLUX.2-klein-9B [prompt]}"
PROMPT="${2:-A cinematic rain-soaked cobblestone street at dusk, warm neon sign reading Model2Metal, 35mm photo}"
exec mflux-generate-flux2 --model "$MODEL" --base-model flux2-klein-9b -q 8 --steps 4 --width 1024 --height 1024 --seed 42 --prompt "$PROMPT" --output flux2_klein9b.png
