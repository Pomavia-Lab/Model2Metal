#!/usr/bin/env python3
"""Reproducible MiniMax H3-Image runner for Apple Silicon MPS."""
import argparse, os, time
import torch
from diffusers import ModularPipeline
from transformers import Qwen3VLForConditionalGeneration

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local path or repo ID for MiniMax-H3-Image")
    ap.add_argument("--prompt", default='A cozy Chinese tea house at dusk, warm lanterns, wooden sign reading "Model2Metal", 35mm film photo')
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--height", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="minimax_h3_image.png")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    pipe = ModularPipeline.from_pretrained(a.model)
    others = [n for n in pipe.component_names if n != "text_encoder"]
    pipe.load_components(names=others, dtype=torch.bfloat16)
    te = Qwen3VLForConditionalGeneration.from_pretrained(os.path.join(a.model, "text_encoder"), dtype=torch.bfloat16)
    pipe.update_components(text_encoder=te)
    pipe.to("mps")

    t0 = time.time()
    kw = dict(prompt=a.prompt, width=a.width, height=a.height, num_inference_steps=a.steps,
              guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(a.seed))
    if a.width * a.height <= 1024 * 1024:
        kw["min_generation_area"] = a.width * a.height
    out = pipe(**kw, output="images")
    torch.mps.synchronize()
    img = out[0] if isinstance(out, (list, tuple)) else out
    img.save(a.output)
    print(f"Saved {a.output} ({a.width}x{a.height}) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
