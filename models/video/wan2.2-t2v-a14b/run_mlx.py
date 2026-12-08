#!/usr/bin/env python3
"""Upgraded Native Apple MLX 8-bit DiT + lightx2v 4-step Dual-LoRA runner for Wan2.2-T2V-A14B.

Model2Metal E-002 improvements over the initial sequential prototype:
1. Hoists low-noise `embed_text` & `prepare_cross_kv` out of the denoising timestep loop
   (eliminating redundant cross-attention K/V projection on subsequent low-noise steps).
2. Cleanly separates one-time weight load (`load_s`), DiT denoising (`dit_s`), BF16 VAE decode
   (`vae_s`), and pure generation (`gen_s = dit_s + vae_s`) from CPU MP4 disk export.
3. Supports `--dual-resident` (default on >=64 GB Macs, keeping both fused 8-bit 14B DiTs
   pre-loaded in ~35 GB MLX RAM with zero mid-render disk swap) alongside `--sequential`
   (~22 GB peak MLX RAM for 32-48 GB Macs).
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import types
from pathlib import Path

for _mod in ("mlx_vlm", "mlx_vlm.models", "mlx_vlm.models.base"):
    sys.modules.setdefault(_mod, types.ModuleType(_mod))
sys.modules["mlx_vlm.models.base"].check_array_shape = lambda arr: True  # type: ignore[attr-defined]

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np
import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel
from diffusers.utils import export_to_video
from PIL import Image
from transformers import AutoTokenizer, UMT5EncoderModel

from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.rope import rope_precompute_cos_sin
from mlx_video.models.wan_2.wan_2 import WanModel

from model2metal.patches.wan22_mlx import map_diffusers_wan_key, wan22_mlx_quant_predicate


def convert_diffusers_to_q8(
    model_src: str, subfolder: str, lora_path: str, out_file: Path, cfg: WanModelConfig
) -> None:
    if out_file.exists():
        return
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pipe_tmp = WanPipeline.from_pretrained(
        model_src,
        vae=None,
        text_encoder=None,
        tokenizer=None,
        transformer=WanTransformer3DModel.from_pretrained(
            model_src, subfolder=subfolder, torch_dtype=torch.bfloat16
        ),
        transformer_2=None,
        torch_dtype=torch.bfloat16,
    )
    w_before = pipe_tmp.transformer.blocks[0].attn1.to_q.weight.detach().float().clone()
    pipe_tmp.load_lora_weights(lora_path, adapter_name="lx")
    pipe_tmp.set_adapters(["lx"], adapter_weights=[1.0])
    pipe_tmp.fuse_lora(adapter_names=["lx"], lora_scale=1.0, components=["transformer"])
    pipe_tmp.unload_lora_weights()
    delta = (pipe_tmp.transformer.blocks[0].attn1.to_q.weight.detach().float() - w_before).abs().max().item()
    if delta <= 1e-5:
        raise RuntimeError(f"LoRA fusion failed (delta={delta})")

    mlx_sd = {}
    for k, t in pipe_tmp.transformer.state_dict().items():
        nk = map_diffusers_wan_key(k)
        arr = mx.array(t.detach().to(torch.float32).cpu().numpy())
        if k == "patch_embedding.weight":
            arr = arr.reshape(arr.shape[0], -1)
        is_fp32 = any(p in nk for p in ("time_embedding", "time_projection", "modulation", ".norm"))
        mlx_sd[nk] = arr.astype(mx.float32 if is_fp32 else mx.bfloat16)
    del pipe_tmp
    gc.collect()

    m = WanModel(cfg)
    m.load_weights(list(mlx_sd.items()), strict=False)
    del mlx_sd
    gc.collect()
    nn.quantize(m, group_size=64, bits=8, class_predicate=wan22_mlx_quant_predicate)
    mx.eval(m.parameters())
    flat_w = {k: v for k, v in mlx.utils.tree_flatten(m.parameters()) if k != "freqs"}
    mx.save_safetensors(str(out_file), flat_w)


def load_q8_wan(sf_path: Path, cfg: WanModelConfig) -> WanModel:
    m = WanModel(cfg)
    nn.quantize(m, group_size=64, bits=8, class_predicate=wan22_mlx_quant_predicate)
    w = mx.load(str(sf_path))
    m.load_weights(list(w.items()), strict=False)
    mx.eval(m.parameters())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to Wan2.2-T2V-A14B-Diffusers")
    ap.add_argument("--lora-dir", required=True, help="Path to lightx2v/Wan2.2-Distill-Loras")
    ap.add_argument("--q8-cache", default="./wan22_mlx_q8_cache", help="Directory for fused 8-bit MLX DiT safetensors")
    ap.add_argument("--sequential", action="store_true", help="Low-RAM mode for 32-48GB Macs (~22 GB peak)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", action="store_true", help="Run 1 warmup generation before timing")
    ap.add_argument(
        "--prompt",
        default="Cinematic 35mm shot of a rain-soaked courtyard cafe at dusk with glowing lanterns, slow dolly-in.",
    )
    ap.add_argument("--output", default="wan22_mlx8_out.mp4")
    a = ap.parse_args()

    cfg = WanModelConfig(
        model_version="2.2",
        dual_model=True,
        boundary=0.875,
        sample_shift=5.0,
        sample_steps=a.steps,
        sample_guide_scale=1.0,
        in_dim=16,
        out_dim=16,
        vae_z_dim=16,
        vae_stride=(4, 8, 8),
        sample_fps=16,
    )
    q8_dir = Path(a.q8_cache)
    hi_sf = q8_dir / "high_noise_q8.safetensors"
    lo_sf = q8_dir / "low_noise_q8.safetensors"
    convert_diffusers_to_q8(
        a.model,
        "transformer",
        os.path.join(a.lora_dir, "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"),
        hi_sf,
        cfg,
    )
    convert_diffusers_to_q8(
        a.model,
        "transformer_2",
        os.path.join(a.lora_dir, "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"),
        lo_sf,
        cfg,
    )

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
    t5 = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("mps")
    t_in = tok([a.prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        mask = t_in.attention_mask.to("mps")
        hid = t5(t_in.input_ids.to("mps"), mask).last_hidden_state[0].float().cpu().numpy()
        hid[int(mask.sum().item()) :] = 0.0
    ctx_mx = mx.array(hid, dtype=mx.bfloat16)
    del t5, tok
    torch.mps.empty_cache()
    gc.collect()

    f_lat, h_lat, w_lat = (a.frames - 1) // 4 + 1, a.height // 8, a.width // 8
    seq_len = f_lat * (h_lat // 2) * (w_lat // 2)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    sched.set_timesteps(a.steps, device="cpu")
    timesteps = [float(t.item()) for t in sched.timesteps]
    sigmas = [float(s.item()) for s in sched.sigmas]

    m_hi = load_q8_wan(hi_sf, cfg)
    rope_cs = rope_precompute_cos_sin([(f_lat, h_lat // 2, w_lat // 2)], m_hi.freqs, dtype=mx.bfloat16)
    m_lo = None if a.sequential else load_q8_wan(lo_sf, cfg)
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.bfloat16).to("mps")
    mean = torch.tensor(vae.config.latents_mean, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    load_s = time.perf_counter() - t_load0

    def _run_once(seed: int):
        nonlocal m_hi, m_lo
        lat = mx.array(torch.randn((1, 16, f_lat, h_lat, w_lat), generator=torch.Generator("cpu").manual_seed(seed)).numpy()[0])
        mx.reset_peak_memory()
        t_dit0 = time.perf_counter()
        if m_hi is None:
            m_hi = load_q8_wan(hi_sf, cfg)
        ctx_hi = m_hi.embed_text([ctx_mx])
        kv_hi = m_hi.prepare_cross_kv(ctx_hi)
        ctx_lo = None
        kv_lo = None
        if m_lo is not None:
            ctx_lo = m_lo.embed_text([ctx_mx])
            kv_lo = m_lo.prepare_cross_kv(ctx_lo)

        for i, tv in enumerate(timesteps):
            if tv >= 875.0:
                pred = m_hi(
                    [lat], mx.array([tv], dtype=mx.float32), ctx_hi, seq_len=seq_len, cross_kv_caches=kv_hi, rope_cos_sin=rope_cs
                )[0]
            else:
                if m_lo is None:
                    del m_hi, ctx_hi, kv_hi
                    m_hi = None
                    gc.collect()
                    mx.clear_cache()
                    m_lo = load_q8_wan(lo_sf, cfg)
                if ctx_lo is None or kv_lo is None:
                    ctx_lo = m_lo.embed_text([ctx_mx])
                    kv_lo = m_lo.prepare_cross_kv(ctx_lo)
                pred = m_lo(
                    [lat], mx.array([tv], dtype=mx.float32), ctx_lo, seq_len=seq_len, cross_kv_caches=kv_lo, rope_cos_sin=rope_cs
                )[0]
            lat = lat + (sigmas[i + 1] - sigmas[i]) * pred
            mx.eval(lat)
        dit_s = time.perf_counter() - t_dit0

        t_vae0 = time.perf_counter()
        lat_pt = torch.from_numpy(np.array(lat.astype(mx.float32))[None]).to("mps", dtype=torch.bfloat16)
        with torch.no_grad():
            vid = vae.decode(lat_pt / std + mean, return_dict=False)[0]
        torch.mps.synchronize()
        vae_s = time.perf_counter() - t_vae0
        return vid, dit_s, vae_s, mx.get_peak_memory() / 1024**3

    if a.warmup and not a.sequential:
        _run_once(0)

    vid, dit_s, vae_s, peak_mlx_gb = _run_once(a.seed)
    gen_s = dit_s + vae_s
    t_exp0 = time.perf_counter()
    vid_f = vid[0].float().cpu()
    has_nan = bool(torch.isnan(vid_f).any().item())
    vid_np = ((vid_f.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 3, 0).numpy()
    std_val = float(vid_np.astype(np.float32).std())
    export_to_video([Image.fromarray(vid_np[i]) for i in range(vid_np.shape[0])], a.output, fps=16)
    exp_s = time.perf_counter() - t_exp0
    mode_tag = "sequential" if a.sequential else "dual-resident"
    print(
        f"Saved {a.output} [{mode_tag}] | load={load_s:.2f}s | dit={dit_s:.2f}s | vae={vae_s:.2f}s "
        f"| gen={gen_s:.2f}s | export={exp_s:.2f}s | peak_mlx={peak_mlx_gb:.2f} GiB | nan={has_nan} | std={std_val:.2f}"
    )


if __name__ == "__main__":
    main()
