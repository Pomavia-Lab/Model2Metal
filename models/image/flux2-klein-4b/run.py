#!/usr/bin/env python3
"""Resident warm Apple MLX runner for FLUX.2-klein-4B / 9B (separates cold JIT from warm gen_s)."""
import argparse
import time
import mlx.core as mx
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.flux2.variants import Flux2Klein


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Local path to FLUX.2-klein-4B or FLUX.2-klein-9B")
    ap.add_argument("--base-model", default="flux2-klein-4b", choices=["flux2-klein-4b", "flux2-klein-9b"])
    ap.add_argument("-q", "--quantize", type=int, default=8, choices=[4, 8])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", action="store_true", help="Run 1 warmup generation to compile Metal kernels")
    ap.add_argument("--prompt", default="Photorealistic twilight street of a courtyard cafe with warm glowing lanterns, 35mm film.")
    ap.add_argument("--output", default="flux2_klein_out.png")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = ConfigResolution.resolve_restricted(
        args.base_model, "flux2-klein-4b", model_path=args.model_path, extra_keys=("flux2-klein-9b",), base_model=args.base_model
    )
    model = Flux2Klein(model_config=cfg, quantize=args.quantize, model_path=args.model_path)
    load_s = time.perf_counter() - t0

    if args.warmup:
        model.generate_image(
            seed=0, prompt=args.prompt, width=args.width, height=args.height,
            guidance=1.0, num_inference_steps=args.steps, scheduler="flow_match_euler_discrete",
        )
        mx.eval()

    mx.reset_peak_memory()
    tg0 = time.perf_counter()
    img = model.generate_image(
        seed=args.seed, prompt=args.prompt, width=args.width, height=args.height,
        guidance=1.0, num_inference_steps=args.steps, scheduler="flow_match_euler_discrete",
    )
    mx.eval()
    gen_s = time.perf_counter() - tg0
    img.save(path=args.output)
    print(f"Saved {args.output} | load={load_s:.2f}s | warm_gen={gen_s:.2f}s | peak_mlx={mx.get_peak_memory()/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
