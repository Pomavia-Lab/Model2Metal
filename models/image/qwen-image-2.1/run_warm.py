#!/usr/bin/env python3
"""Resident warm Apple MLX runner for Qwen-Image-2.1 & Qwen-Image-2.1-Turbo."""
import argparse
import time
import mlx.core as mx
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Local path to Qwen-Image-2.1 or Qwen-Image-2.1-Turbo")
    ap.add_argument("--base-model", default="qwen-image-2.1-turbo", choices=["qwen-image-2.1", "qwen-image-2.1-turbo"])
    ap.add_argument("-q", "--quantize", type=int, default=8, choices=[4, 8])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--step-cache-ratio", type=float, default=None)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--prompt", default="Photorealistic courtyard cafe with glowing sign 'Model2Metal Lab', 35mm film.")
    ap.add_argument("--output", default="qwen_image_out.png")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = ConfigResolution.resolve_restricted(
        args.base_model, "qwen-image-2.1", model_path=args.model_path,
        base_model=args.base_model, extra_keys=("qwen-image-2.1-turbo",),
    )
    qwen = QwenImage21(quantize=args.quantize, model_path=args.model_path, model_config=cfg)
    load_s = time.perf_counter() - t0

    if args.warmup:
        qwen.generate_image(
            seed=0, prompt=args.prompt, negative_prompt="", width=args.width, height=args.height,
            guidance=args.guidance, scheduler="linear", num_inference_steps=args.steps,
            step_cache_ratio=args.step_cache_ratio,
        )
        mx.eval()

    mx.reset_peak_memory()
    tg0 = time.perf_counter()
    img = qwen.generate_image(
        seed=args.seed, prompt=args.prompt, negative_prompt="", width=args.width, height=args.height,
        guidance=args.guidance, scheduler="linear", num_inference_steps=args.steps,
        step_cache_ratio=args.step_cache_ratio,
    )
    mx.eval()
    gen_s = time.perf_counter() - tg0
    img.save(path=args.output)
    print(f"Saved {args.output} | load={load_s:.2f}s | warm_gen={gen_s:.2f}s | peak_mlx={mx.get_peak_memory()/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
