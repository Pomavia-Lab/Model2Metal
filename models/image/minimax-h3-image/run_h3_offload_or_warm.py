#!/usr/bin/env python3
"""MiniMax-H3-Image & MiniMax-H3 (pi-H3) Two-Stage Text-Encoder CPU Offload + Warm Runner.

Candidate helper staged from E-002 (M5 Ultra 256GB verified):
- Resident warm mode (256GB+): eliminates 1st-run MPSGraph compile overhead
  (MiniMax-H3-Image 2048x2048: 14.6s -> 13.18s; 1024x1024: 3.6s -> 3.38s).
- Two-stage TE CPU Offload mode (unlocks 128GB M-Max Macs): keeps the 62 GB
  Qwen3-VL text_encoder and 62 GB DiT transformer mutually exclusive on MPS via
  a `_execution_device` MPS override + idempotent forward pre-hooks, cutting
  Peak Wired RAM from 145.7-147.7 GB down to 82.9 GB (H3-Image 2048x2048) and
  88.4 GB (MiniMax-H3 pi-H3 2-step DWD 1344x768x124f).
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Any

try:
    from model2metal.patches.minimax_h3_mps import enable_two_stage_mps_offload
except ImportError:
    def enable_two_stage_mps_offload(pipe: Any, *, keep_vae_on_mps: bool = True) -> None:
        """Fallback mutual-exclusion MPS offload hooks when running standalone."""
        import torch

        pipe.__class__ = type(
            "_M2MMpsOffloadPipe",
            (pipe.__class__,),
            {"_execution_device": property(lambda self: torch.device("mps"))},
        )
        if getattr(pipe, "transformer", None) is not None:
            pipe.transformer.to("cpu")
        if getattr(pipe, "text_encoder", None) is not None:
            pipe.text_encoder.to("mps")
        if keep_vae_on_mps:
            for small_mod in ("vae", "audio_vae"):
                m = getattr(pipe, small_mod, None)
                if m is not None:
                    m.to("mps")
        gc.collect()
        torch.mps.empty_cache()

        def _pre_te(_mod, _inp):
            if next(pipe.transformer.parameters()).device.type == "mps":
                pipe.transformer.to("cpu")
                gc.collect()
                torch.mps.empty_cache()
            if next(pipe.text_encoder.parameters()).device.type != "mps":
                pipe.text_encoder.to("mps")

        def _pre_dit(mod, _inp):
            if next(pipe.text_encoder.parameters()).device.type == "mps":
                pipe.text_encoder.to("cpu")
                gc.collect()
                torch.mps.empty_cache()
            if next(mod.parameters()).device.type != "mps":
                mod.to("mps")

        pipe.text_encoder.register_forward_pre_hook(_pre_te)
        if hasattr(pipe.text_encoder, "model"):
            pipe.text_encoder.model.register_forward_pre_hook(_pre_te)
        pipe.transformer.register_forward_pre_hook(_pre_dit)


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniMax-H3-Image resident warm / 128GB TE-offload runner")
    ap.add_argument("--model", required=True, help="Local path to MiniMax-H3-Image")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--height", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--te-offload", action="store_true", help="Enable 2-stage TE CPU offload for 128GB Macs")
    ap.add_argument("--out", default="h3_image_out.png")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from diffusers import ModularPipeline
    from transformers import Qwen3VLForConditionalGeneration

    torch.set_grad_enabled(False)
    t0 = time.time()
    pipe = ModularPipeline.from_pretrained(args.model)
    others = [n for n in (getattr(pipe, "component_names", []) or []) if n != "text_encoder"]
    try:
        pipe.load_components(names=others, torch_dtype=torch.bfloat16)
    except TypeError:
        pipe.load_components(names=others, dtype=torch.bfloat16)
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        os.path.join(args.model, "text_encoder"), dtype=torch.bfloat16
    )
    pipe.update_components(text_encoder=te)

    if args.te_offload:
        enable_two_stage_mps_offload(pipe)
    else:
        pipe.to("mps")
    torch.mps.synchronize()
    print(f"Loaded in {time.time() - t0:.2f}s (te_offload={args.te_offload})", flush=True)

    t1 = time.time()
    out = pipe(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=1.0,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        output="images",
    )
    torch.mps.synchronize()
    gen_s = time.time() - t1
    img = out[0] if isinstance(out, (list, tuple)) else out
    img.save(args.out)
    print(f"Generated {args.width}x{args.height} in {gen_s:.2f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
