#!/usr/bin/env python3
"""Reproducible Wan2.2-T2V-A14B Apple Silicon MPS runner (uses model2metal.patches.wan22_mps)."""
import argparse, os, time
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from model2metal.patches.wan22_mps import (
    apply_wan22_first_block_cache,
    apply_wan22_lightx2v_4step,
    apply_wan22_taylorseer_cache,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local path to Wan-AI/Wan2.2-T2V-A14B-Diffusers")
    ap.add_argument("--lora-dir", default="", help="Local path to lightx2v/Wan2.2-Distill-Loras")
    ap.add_argument("--mode", choices=["lightning4", "fbcache", "taylorseer", "baseline"], default="lightning4")
    ap.add_argument("--vae-bf16", action="store_true", help="Use BF16 VAE (-10.6 to -17.9 GB RAM, lossless on M5)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="wan22_out.mp4")
    ap.add_argument("--prompt", default="Cinematic 35mm film shot of a quiet rain-soaked stone street at dusk with warm glowing lanterns, slow dolly-in.")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.bfloat16 if a.vae_bf16 else torch.float32)
    pipe = WanPipeline.from_pretrained(a.model, vae=vae, torch_dtype=torch.bfloat16)

    if a.mode == "lightning4":
        hi = os.path.join(a.lora_dir, "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors")
        lo = os.path.join(a.lora_dir, "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors")
        d_hi, d_lo = apply_wan22_lightx2v_4step(pipe, hi, lo, shift=5.0)
        print(f"Fused lightx2v dual LoRAs (d_hi={d_hi:.5f}, d_lo={d_lo:.5f})")

    pipe.to("mps")
    if a.mode == "fbcache":
        apply_wan22_first_block_cache(pipe, threshold=0.12)
    elif a.mode == "taylorseer":
        apply_wan22_taylorseer_cache(pipe, cache_interval=3, max_order=1, disable_cache_before_step=4)

    t0 = time.time()
    kw = dict(
        prompt=a.prompt, height=a.height, width=a.width, num_frames=a.frames,
        num_inference_steps=a.steps,
        guidance_scale=1.0 if a.mode == "lightning4" else 4.0,
        guidance_scale_2=1.0 if a.mode == "lightning4" else 3.0,
        generator=torch.Generator("cpu").manual_seed(a.seed),
    )
    if a.mode != "lightning4":
        kw["negative_prompt"] = "blurry, low quality, distorted, watermark, artifacts"
    out = pipe(**kw)
    torch.mps.synchronize()
    export_to_video(out.frames[0], a.output, fps=16)
    print(f"Saved {a.output} ({a.width}x{a.height} x {len(out.frames[0])}f) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
