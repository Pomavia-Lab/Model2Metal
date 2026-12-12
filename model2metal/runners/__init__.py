"""Packaged Apple Silicon zero-swap inference runners for Model2Metal."""
from __future__ import annotations

# The model directories are the only source of truth. The wheel exposes importable copies.
SCRIPTS = {
    "models/image/flux2-klein-4b/run.py": "flux_klein",
    "models/image/minimax-h3-image/run.py": "h3_image",
    "models/image/minimax-h3-image/run_h3_offload_or_warm.py": "h3_offload",
    "models/image/qwen-image-2.1/run_warm.py": "qwen_image",
    "models/image/z-image-turbo/run_warm.py": "z_image",
    "models/video/minimax-h3/run.py": "h3_video",
    "models/video/wan2.2-t2v-a14b/run.py": "wan_diffusers",
    "models/video/wan2.2-t2v-a14b/run_mlx.py": "wan_mlx",
    "models/video/wan2.2-t2v-a14b/wan22_mlx_16gb.py": "wan_mlx_16gb",
    "models/video/wan2.2-t2v-a14b/wan22_mlx_24gb.py": "wan_mlx_24gb",
}
