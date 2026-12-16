#!/usr/bin/env python3
"""Model2Metal 24GB 3-Stage Sequential Pre-Fused Dual-LoRA MLX Video Runner (4-bit / 6-bit) for Wan2.2-T2V-A14B.

Fits 832x480 x 81f (5.06s @ 16fps) cleanly inside 24GB Unified Memory with ZERO swap:
  Stage 1: UMT5-XXL text encode -> delete UMT5 & empty MPS cache
  Stage 2: Load pre-fused 4-bit/6-bit High-Noise 14B DiT (~7.8 / 11.2 GB) -> steps 0..1 -> delete & mx.clear_cache()
  Stage 3: Load pre-fused 4-bit/6-bit Low-Noise 14B DiT  (~7.8 / 11.2 GB) -> steps 2..3 -> delete & mx.clear_cache()
  Stage 4: Load BF16 tiled 3D Wan VAE -> decode latents -> verify nan=False, std, temporal motion_diff!
"""
import argparse, gc, json, os, sys, time, types
from pathlib import Path

for _mod in ("mlx_vlm", "mlx_vlm.models", "mlx_vlm.models.base"):
    sys.modules.setdefault(_mod, types.ModuleType(_mod))
sys.modules["mlx_vlm.models.base"].check_array_shape = lambda arr: True

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np
import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel
from transformers import AutoTokenizer, UMT5EncoderModel
from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.rope import rope_precompute_cos_sin
from mlx_video.models.wan_2.wan_2 import WanModel

def map_key(key: str) -> str:
    if key == "patch_embedding.weight": return "patch_embedding_proj.weight"
    if key == "patch_embedding.bias": return "patch_embedding_proj.bias"
    for a, b in [
        ("condition_embedder.text_embedder.linear_1.", "text_embedding_0."),
        ("condition_embedder.text_embedder.linear_2.", "text_embedding_1."),
        ("condition_embedder.time_embedder.linear_1.", "time_embedding_0."),
        ("condition_embedder.time_embedder.linear_2.", "time_embedding_1."),
        ("condition_embedder.time_proj.", "time_projection."),
        ("proj_out.", "head.head."),
    ]:
        if key.startswith(a): return key.replace(a, b)
    if key == "scale_shift_table": return "head.modulation"
    if key.startswith("blocks."):
        nk = key
        for a, b in [
            (".attn1.to_q.", ".self_attn.q."), (".attn1.to_k.", ".self_attn.k."),
            (".attn1.to_v.", ".self_attn.v."), (".attn1.to_out.0.", ".self_attn.o."),
            (".attn1.norm_q.", ".self_attn.norm_q."), (".attn1.norm_k.", ".self_attn.norm_k."),
            (".attn2.to_q.", ".cross_attn.q."), (".attn2.to_k.", ".cross_attn.k."),
            (".attn2.to_v.", ".cross_attn.v."), (".attn2.to_out.0.", ".cross_attn.o."),
            (".attn2.norm_q.", ".cross_attn.norm_q."), (".attn2.norm_k.", ".cross_attn.norm_k."),
            (".norm2.", ".norm3."), (".ffn.net.0.proj.", ".ffn.fc1."), (".ffn.net.2.", ".ffn.fc2."),
        ]:
            nk = nk.replace(a, b)
        if nk.endswith(".scale_shift_table"): nk = nk.replace(".scale_shift_table", ".modulation")
        return nk
    raise KeyError(key)

def quant_pred(path: str, module) -> bool:
    if not isinstance(module, nn.Linear): return False
    if any(p in path for p in ("time_embedding", "time_projection", "patch_embedding", "head", "text_embedding")):
        return False
    return True

def convert_one(model_src: str, subfolder: str, lora_path: str, out_file: Path, cfg: WanModelConfig, bits: int, compute_dtype=None):
    if out_file.exists(): return
    if compute_dtype is None:
        compute_dtype = mx.bfloat16
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # Load ONLY one transformer on CPU (low_cpu_mem_usage=True) to fuse LoRA cleanly inside 24GB RAM!
    tf = WanTransformer3DModel.from_pretrained(model_src, subfolder=subfolder, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    pipe_tmp = WanPipeline.from_pretrained(
        model_src, vae=None, text_encoder=None, tokenizer=None,
        transformer=tf, transformer_2=None, torch_dtype=torch.bfloat16,
    )
    w0 = pipe_tmp.transformer.blocks[0].attn1.to_q.weight.detach().float().clone()
    pipe_tmp.load_lora_weights(lora_path, adapter_name="lx")
    pipe_tmp.set_adapters(["lx"], adapter_weights=[1.0])
    pipe_tmp.fuse_lora(adapter_names=["lx"], lora_scale=1.0, components=["transformer"])
    pipe_tmp.unload_lora_weights()
    delta = (pipe_tmp.transformer.blocks[0].attn1.to_q.weight.detach().float() - w0).abs().max().item()
    assert delta > 1e-5, f"LoRA fuse failed delta={delta}"
    del w0

    # Quantize block-by-block directly on weights without holding full BF16 copy twice in RAM!
    sd = pipe_tmp.transformer.state_dict()
    mlx_sd = {}
    for k in list(sd.keys()):
        t = sd.pop(k)
        nk = map_key(k)
        arr = mx.array(t.detach().to(torch.float32).cpu().numpy())
        del t
        if k == "patch_embedding.weight": arr = arr.reshape(arr.shape[0], -1)
        is_fp32 = any(p in nk for p in ("time_embedding", "time_projection", "modulation", ".norm"))
        arr = arr.astype(mx.float32 if is_fp32 else compute_dtype)
        # Quantize Linear .weight tensors matching quant_pred immediately to save RAM!
        if nk.endswith(".weight") and arr.ndim == 2 and not any(p in nk for p in ("time_embedding", "time_projection", "patch_embedding", "head", "text_embedding", ".norm")):
            wq, sq, bq = mx.quantize(arr, group_size=64, bits=bits)
            mx.eval(wq, sq, bq)
            base = nk[:-7]
            mlx_sd[nk] = wq
            mlx_sd[base + ".scales"] = sq
            mlx_sd[base + ".biases"] = bq
        else:
            mx.eval(arr)
            mlx_sd[nk] = arr
    del pipe_tmp, tf, sd
    gc.collect()
    mx.save_safetensors(str(out_file), mlx_sd)
    del mlx_sd
    gc.collect(); mx.clear_cache()

def load_quant_wan(sf_path: Path, cfg: WanModelConfig, bits: int) -> WanModel:
    m = WanModel(cfg)
    nn.quantize(m, group_size=64, bits=bits, class_predicate=quant_pred)
    w = mx.load(str(sf_path))
    m.load_weights(list(w.items()), strict=False)
    del w
    mx.eval(m.parameters())
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[4, 6, 8])
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="DiT quantization scales & compute dtype (use 'fp16' on Apple M1/M2 [Apple7/Apple8] for -24%% to -26%% latency)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--convert-only", action="store_true")
    ap.add_argument("--output", help="Save the generated clip as an MP4. Omit for benchmark-only runs.")
    a = ap.parse_args()

    cfg = WanModelConfig(
        model_version="2.2", dual_model=True, boundary=0.875, sample_shift=5.0,
        sample_steps=a.steps, sample_guide_scale=1.0, in_dim=16, out_dim=16,
        vae_z_dim=16, vae_stride=(4, 8, 8), sample_fps=16,
    )
    compute_dtype = mx.float16 if a.dtype == "fp16" else mx.bfloat16
    dtype_suf = "_fp16" if a.dtype == "fp16" else ""
    cdir = Path(a.cache_dir)
    hi_sf = cdir / f"high_noise_q{a.bits}{dtype_suf}.safetensors"
    lo_sf = cdir / f"low_noise_q{a.bits}{dtype_suf}.safetensors"
    if a.output and not a.convert_only and not (hi_sf.is_file() and lo_sf.is_file()):
        # Release conversion memory before inference, just like the standalone benchmark.
        import subprocess
        print("[WAN] Preparing the quantized cache for the first launch…", flush=True)
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--convert-only"], check=True)
    if a.convert_only:
        t0 = time.perf_counter()
        convert_one(a.model, "transformer", os.path.join(a.lora_dir, "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"), hi_sf, cfg, a.bits, compute_dtype)
        convert_one(a.model, "transformer_2", os.path.join(a.lora_dir, "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"), lo_sf, cfg, a.bits, compute_dtype)
        print(f"CONVERT_OK bits={a.bits} dtype={a.dtype} hi={hi_sf.stat().st_size/1e9:.2f}GB lo={lo_sf.stat().st_size/1e9:.2f}GB elapsed={time.perf_counter()-t0:.1f}s")
        return

    # Pure cold 3-stage generation timing
    t_total0 = time.perf_counter()
    # Stage 1: UMT5-XXL text encode -> free!
    t_te0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model, subfolder="tokenizer")
    t5 = UMT5EncoderModel.from_pretrained(a.model, subfolder="text_encoder", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("mps")
    t_in = tok([a.prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        mask = t_in.attention_mask.to("mps")
        hid = t5(t_in.input_ids.to("mps"), mask).last_hidden_state[0].float().cpu().numpy()
        hid[int(mask.sum().item()):] = 0.0
    ctx_mx = mx.array(hid, dtype=compute_dtype)
    mx.eval(ctx_mx)
    del t5, tok, t_in, mask, hid
    torch.mps.empty_cache(); gc.collect()
    te_s = time.perf_counter() - t_te0
    print(f"[WAN] Stage 1 TE done in {te_s:.1f}s", flush=True)

    f_lat, h_lat, w_lat = (a.frames - 1) // 4 + 1, a.height // 8, a.width // 8
    seq_len = f_lat * (h_lat // 2) * (w_lat // 2)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    sched.set_timesteps(a.steps, device="cpu")
    timesteps = [float(t.item()) for t in sched.timesteps]
    sigmas = [float(s.item()) for s in sched.sigmas]
    lat = mx.array(torch.randn((1, 16, f_lat, h_lat, w_lat), generator=torch.Generator("cpu").manual_seed(a.seed)).numpy()[0], dtype=compute_dtype if a.dtype == "fp16" else mx.float32)

    mx.set_cache_limit(1 * 1024**3)
    mx.reset_peak_memory()
    # Stage 2: High-Noise 14B DiT
    t_dit0 = time.perf_counter()
    m_hi = load_quant_wan(hi_sf, cfg, a.bits)
    rope_cs = rope_precompute_cos_sin([(f_lat, h_lat // 2, w_lat // 2)], m_hi.freqs, dtype=compute_dtype)
    ctx_hi = m_hi.embed_text([ctx_mx])
    kv_hi = m_hi.prepare_cross_kv(ctx_hi)
    for i, tv in enumerate(timesteps):
        if tv >= 875.0:
            pred = m_hi([lat], mx.array([tv], dtype=mx.float32), ctx_hi, seq_len=seq_len, cross_kv_caches=kv_hi, rope_cos_sin=rope_cs)[0]
            if a.dtype == "fp16":
                lat = lat + mx.array(sigmas[i + 1] - sigmas[i], dtype=mx.float16) * pred.astype(mx.float16)
            else:
                lat = lat + (sigmas[i + 1] - sigmas[i]) * pred
            mx.eval(lat)
            print(f"[WAN] Stage 2 step {i} (t={tv:.0f}) elapsed={time.perf_counter()-t_dit0:.1f}s mlx={mx.get_active_memory()/1e9:.2f}GB", flush=True)
    del m_hi, ctx_hi, kv_hi
    gc.collect(); mx.clear_cache()

    # Stage 3: Low-Noise 14B DiT
    m_lo = load_quant_wan(lo_sf, cfg, a.bits)
    ctx_lo = m_lo.embed_text([ctx_mx])
    kv_lo = m_lo.prepare_cross_kv(ctx_lo)
    for i, tv in enumerate(timesteps):
        if tv < 875.0:
            pred = m_lo([lat], mx.array([tv], dtype=mx.float32), ctx_lo, seq_len=seq_len, cross_kv_caches=kv_lo, rope_cos_sin=rope_cs)[0]
            if a.dtype == "fp16":
                lat = lat + mx.array(sigmas[i + 1] - sigmas[i], dtype=mx.float16) * pred.astype(mx.float16)
            else:
                lat = lat + (sigmas[i + 1] - sigmas[i]) * pred
            mx.eval(lat)
            print(f"[WAN] Stage 3 step {i} (t={tv:.0f}) elapsed={time.perf_counter()-t_dit0:.1f}s mlx={mx.get_active_memory()/1e9:.2f}GB", flush=True)
    dit_s = time.perf_counter() - t_dit0
    peak_mlx_gb = round(mx.get_peak_memory() / 1024**3, 2)
    lat_np = np.array(lat.astype(mx.float32))[None]
    del m_lo, ctx_lo, kv_lo, ctx_mx, rope_cs, lat
    gc.collect(); mx.clear_cache()

    # Stage 4: BF16 Tiled 3D Wan VAE decode on MPS
    t_vae0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.bfloat16).to("mps")
    try: vae.enable_tiling()
    except Exception: pass
    mean = torch.tensor(vae.config.latents_mean, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    lat_pt = torch.from_numpy(lat_np).to("mps", dtype=torch.bfloat16)
    with torch.no_grad():
        vid = vae.decode(lat_pt / std + mean, return_dict=False)[0]
    torch.mps.synchronize()
    vae_s = time.perf_counter() - t_vae0
    print(f"[WAN] Stage 4 VAE done in {vae_s:.1f}s", flush=True)
    vid_f = vid[0].float().cpu()
    has_nan = bool(torch.isnan(vid_f).any().item())
    vid_np = ((vid_f.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 3, 0).numpy()
    if a.output:
        if has_nan:
            raise RuntimeError("Invalid video samples. Skipping MP4 export.")
        import imageio.v2 as imageio
        with imageio.get_writer(a.output, fps=16, codec="libx264") as writer:
            for frame in vid_np:
                writer.append_data(frame)
    std_val = round(float(vid_np.astype(np.float32).std()), 2)
    motion_diff = round(float(np.abs(vid_np[1:].astype(np.float32) - vid_np[:-1].astype(np.float32)).mean()), 3)
    gen_s = round(dit_s + vae_s, 2)
    total_s = round(time.perf_counter() - t_total0, 2)
    print("M2M_JSON:" + json.dumps({
        "load_s": round(te_s, 2), "dit_s": round(dit_s, 2), "vae_s": round(vae_s, 2),
        "gen_s": gen_s, "total_s": total_s, "peak_mlx_gb": peak_mlx_gb,
        "frames": int(vid_np.shape[0]), "size": f"{a.width}x{a.height}",
        "nan": has_nan, "std": std_val, "motion_diff": motion_diff,
    }))

if __name__ == "__main__":
    main()
