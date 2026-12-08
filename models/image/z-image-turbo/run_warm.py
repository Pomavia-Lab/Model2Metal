#!/usr/bin/env python3
"""Resident warm Apple MLX runner for Z-Image-Turbo (eliminates cold CLI init & Metal JIT tax).

Matches Model2Metal's resident-warm methodology used by FLUX.2-klein and Qwen-Image-2.1:
separates one-time weight load & 1st-run Metal shader compilation from steady-state warm
generation latency (`gen_s`), with optional `float16` compute precision.
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.z_image.variants.z_image import ZImage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Local path to Z-Image-Turbo weights")
    ap.add_argument("-q", "--quantize", type=int, default=8, choices=[0, 4, 8], help="0=BF16, 4 or 8")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument(
        "--prompt",
        default="A cozy Chinese tea house at dusk, warm lanterns, wooden sign reading Model2Metal, 35mm photo",
    )
    ap.add_argument("--output", default="z_image_turbo_warm.png")
    args = ap.parse_args()

    q = None if args.quantize == 0 else args.quantize
    t0 = time.perf_counter()
    model = ZImage(quantize=q, model_path=args.model_path, model_config=ModelConfig.z_image_turbo())
    load_s = time.perf_counter() - t0

    def _gen(seed: int):
        img = model.generate_image(
            seed=seed,
            prompt=args.prompt,
            num_inference_steps=args.steps,
            width=args.width,
            height=args.height,
        )
        mx.eval()
        return img

    if args.warmup:
        _ = _gen(0)

    times: list[float] = []
    last_img = None
    for i in range(args.runs):
        mx.reset_peak_memory()
        tg0 = time.perf_counter()
        last_img = _gen(args.seed + i)
        times.append(time.perf_counter() - tg0)

    assert last_img is not None
    last_img.save(path=args.output)
    arr = np.asarray(last_img.image, dtype=np.float32)
    has_nan = bool(np.isnan(arr).any())
    std = float(arr.std())
    med_s = sorted(times)[len(times) // 2]
    print(
        f"Saved {args.output} | load={load_s:.2f}s | runs={[round(x, 2) for x in times]} "
        f"| med_gen={med_s:.2f}s | peak_mlx={mx.get_peak_memory() / 1024**3:.2f} GiB "
        f"| nan={has_nan} | std={std:.2f}"
    )


if __name__ == "__main__":
    main()
