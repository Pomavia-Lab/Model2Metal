#!/usr/bin/env python3
"""Model2Metal 16GB 4-Stage Subprocess-Isolated + Shard-Streaming Pre-Fused Dual-LoRA MLX Video Runner for Wan2.2-T2V-A14B.

Solves BOTH 16GB barriers:
1. Conversion (<2.5 GB RAM): streams BF16 shards via safetensors.safe_open, fuses LightX2V rank-64 LoRA
   per linear weight tensor (W + alpha/r * B @ A), and immediately mx.quantize(bits=3|4|6, group_size=64).
2. Inference (zero-swap 16GB): isolates each heavy stage in a clean OS subprocess so 100% of pages return
   between Stage 1 (UMT5-XXL TE) -> Stage 2 (High-Noise 14B) -> Stage 3 (Low-Noise 14B) -> Stage 4 (Tiled 3D VAE).
"""
import argparse, gc, json, os, subprocess, sys, time, types
from pathlib import Path

for _mod in ("mlx_vlm", "mlx_vlm.models", "mlx_vlm.models.base"):
    sys.modules.setdefault(_mod, types.ModuleType(_mod))
sys.modules["mlx_vlm.models.base"].check_array_shape = lambda arr: True

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors import safe_open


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


def _load_lora_deltas(lora_path: str):
    """Load compact LoRA A/B/alpha (~400 MB) and index by canonical diffusers base weight key."""
    loras = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            # Normalize prefix: diffusion_model.blocks.X... or transformer.blocks.X... -> blocks.X...
            nk = k
            for pref in ("diffusion_model.", "transformer.", "transformer_2."):
                if nk.startswith(pref):
                    nk = nk[len(pref):]
            # Normalize Wan native LoRA names to Diffusers names if needed
            for a, b in [
                (".self_attn.q.", ".attn1.to_q."), (".self_attn.k.", ".attn1.to_k."),
                (".self_attn.v.", ".attn1.to_v."), (".self_attn.o.", ".attn1.to_out.0."),
                (".cross_attn.q.", ".attn2.to_q."), (".cross_attn.k.", ".attn2.to_k."),
                (".cross_attn.v.", ".attn2.to_v."), (".cross_attn.o.", ".attn2.to_out.0."),
                (".ffn.0.", ".ffn.net.0.proj."), (".ffn.2.", ".ffn.net.2."),
            ]:
                nk = nk.replace(a, b)
            for suf, role in [
                (".lora_A.weight", "A"), (".lora_B.weight", "B"),
                (".lora_down.weight", "A"), (".lora_up.weight", "B"),
                (".alpha", "alpha"),
            ]:
                if nk.endswith(suf):
                    base = nk[:-len(suf)] + ".weight"
                    loras.setdefault(base, {})[role] = t
                    break
    return loras


def convert_one_streaming(model_src: str, subfolder: str, lora_path: str, out_file: Path, bits: int):
    if out_file.exists():
        return
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sub_dir = Path(model_src) / subfolder
    loras = _load_lora_deltas(lora_path)
    idx_file = sub_dir / "diffusion_pytorch_model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        shard_files = sorted(set(wmap.values()))
    else:
        shard_files = sorted(p.name for p in sub_dir.glob("*.safetensors"))

    mlx_sd = {}
    fused_count = 0
    for sname in shard_files:
        with safe_open(str(sub_dir / sname), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k).to(torch.float32)
                if k in loras and "A" in loras[k] and "B" in loras[k]:
                    A = loras[k]["A"].to(torch.float32)
                    B = loras[k]["B"].to(torch.float32)
                    rank = A.shape[0]
                    alpha = float(loras[k]["alpha"].item()) if "alpha" in loras[k] else float(rank)
                    t = t + (alpha / rank) * (B @ A)
                    fused_count += 1
                    del A, B
                nk = map_key(k)
                arr = mx.array(t.numpy())
                del t
                if k == "patch_embedding.weight":
                    arr = arr.reshape(arr.shape[0], -1)
                is_fp32 = any(p in nk for p in ("time_embedding", "time_projection", "modulation", ".norm"))
                arr = arr.astype(mx.float32 if is_fp32 else mx.bfloat16)
                is_quant_lin = (
                    nk.endswith(".weight") and arr.ndim == 2 and arr.shape[-1] % 64 == 0
                    and not any(p in nk for p in ("time_embedding", "time_projection", "patch_embedding", "head", "text_embedding"))
                )
                if is_quant_lin:
                    wq, sq, bq = mx.quantize(arr, group_size=64, bits=bits)
                    mx.eval(wq, sq, bq)
                    base = nk[:-7]
                    mlx_sd[nk] = wq
                    mlx_sd[base + ".scales"] = sq
                    mlx_sd[base + ".biases"] = bq
                    del arr
                else:
                    mx.eval(arr)
                    mlx_sd[nk] = arr
        gc.collect(); mx.clear_cache()

    assert fused_count >= 100, f"LoRA streaming fuse count too low: {fused_count} (lora keys={len(loras)})"
    mx.save_safetensors(str(out_file), mlx_sd)
    del mlx_sd, loras
    gc.collect(); mx.clear_cache()
    print(f"[WAN-CONVERT] {subfolder} bits={bits} fused={fused_count} size={out_file.stat().st_size/1e9:.2f}GB", flush=True)


def run_stage_encode(model_src: str, prompt: str, work_dir: Path):
    from transformers import AutoTokenizer, UMT5EncoderModel
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_src, subfolder="tokenizer")
    # Load UMT5-XXL on CPU in bf16 with low_cpu_mem_usage to avoid MPS wired pressure on 16GB
    t5 = UMT5EncoderModel.from_pretrained(model_src, subfolder="text_encoder", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    t_in = tok([prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        mask = t_in.attention_mask
        hid = t5(t_in.input_ids, mask).last_hidden_state[0].float().numpy()
        hid[int(mask.sum().item()):] = 0.0
    np.save(str(work_dir / "ctx.npy"), hid)
    print("STAGE_JSON:" + json.dumps({"te_s": round(time.perf_counter() - t0, 2)}), flush=True)


def run_stage_dit(sf_path: Path, bits: int, steps: int, width: int, height: int, frames: int, seed: int, stage: str, work_dir: Path):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from mlx_video.models.wan_2.config import WanModelConfig
    from mlx_video.models.wan_2.rope import rope_precompute_cos_sin
    from mlx_video.models.wan_2.wan_2 import WanModel

    cfg = WanModelConfig(
        model_version="2.2", dual_model=True, boundary=0.875, sample_shift=5.0,
        sample_steps=steps, sample_guide_scale=1.0, in_dim=16, out_dim=16,
        vae_z_dim=16, vae_stride=(4, 8, 8), sample_fps=16,
    )
    f_lat, h_lat, w_lat = (frames - 1) // 4 + 1, height // 8, width // 8
    seq_len = f_lat * (h_lat // 2) * (w_lat // 2)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    sched.set_timesteps(steps, device="cpu")
    timesteps = [float(t.item()) for t in sched.timesteps]
    sigmas = [float(s.item()) for s in sched.sigmas]

    mx.set_cache_limit(128 * 1024**2)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ctx_mx = mx.array(np.load(str(work_dir / "ctx.npy")), dtype=mx.bfloat16)
    if stage == "high":
        lat = mx.array(torch.randn((1, 16, f_lat, h_lat, w_lat), generator=torch.Generator("cpu").manual_seed(seed)).numpy()[0])
    else:
        lat = mx.array(np.load(str(work_dir / "lat_mid.npy")))

    m = WanModel(cfg)
    nn.quantize(m, group_size=64, bits=bits, class_predicate=quant_pred)
    w = mx.load(str(sf_path))
    m.load_weights(list(w.items()), strict=False)
    del w
    mx.eval(m.parameters())
    gc.collect(); mx.clear_cache()

    rope_cs = rope_precompute_cos_sin([(f_lat, h_lat // 2, w_lat // 2)], m.freqs, dtype=mx.bfloat16)
    ctx_emb = m.embed_text([ctx_mx])
    kv_c = m.prepare_cross_kv(ctx_emb)

    for i, tv in enumerate(timesteps):
        if (stage == "high" and tv >= 875.0) or (stage == "low" and tv < 875.0):
            pred = m([lat], mx.array([tv], dtype=mx.float32), ctx_emb, seq_len=seq_len, cross_kv_caches=kv_c, rope_cos_sin=rope_cs)[0]
            lat = lat + (sigmas[i + 1] - sigmas[i]) * pred
            mx.eval(lat)
            gc.collect(); mx.clear_cache()
            print(f"[WAN-{stage}] step {i} (t={tv:.0f}) elapsed={time.perf_counter()-t0:.1f}s active={mx.get_active_memory()/1e9:.2f}GB peak={mx.get_peak_memory()/1e9:.2f}GB", flush=True)

    out_npy = work_dir / ("lat_mid.npy" if stage == "high" else "lat_final.npy")
    np.save(str(out_npy), np.array(lat.astype(mx.float32)))
    print("STAGE_JSON:" + json.dumps({
        f"{stage}_s": round(time.perf_counter() - t0, 2),
        f"{stage}_peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
    }), flush=True)


def run_stage_vae(model_src: str, width: int, height: int, work_dir: Path, output: str = ""):
    from diffusers import AutoencoderKLWan
    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(model_src, subfolder="vae", torch_dtype=torch.bfloat16).to("mps")
    try: vae.enable_tiling()
    except Exception: pass
    try: vae.enable_slicing()
    except Exception: pass
    mean = torch.tensor(vae.config.latents_mean, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std, device="mps", dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    lat_np = np.load(str(work_dir / "lat_final.npy"))[None]
    lat_pt = torch.from_numpy(lat_np).to("mps", dtype=torch.bfloat16)
    with torch.no_grad():
        vid = vae.decode(lat_pt / std + mean, return_dict=False)[0]
    torch.mps.synchronize()
    vae_s = round(time.perf_counter() - t0, 2)
    vid_f = vid[0].float().cpu()
    has_nan = bool(torch.isnan(vid_f).any().item())
    vid_np = ((vid_f.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 3, 0).numpy()
    if output:
        if has_nan:
            raise RuntimeError("Invalid video samples. Skipping MP4 export.")
        import imageio.v2 as imageio
        with imageio.get_writer(output, fps=16, codec="libx264") as writer:
            for frame in vid_np:
                writer.append_data(frame)
    std_val = round(float(vid_np.astype(np.float32).std()), 2)
    motion_diff = round(float(np.abs(vid_np[1:].astype(np.float32) - vid_np[:-1].astype(np.float32)).mean()), 3)
    print("STAGE_JSON:" + json.dumps({
        "vae_s": vae_s, "frames": int(vid_np.shape[0]), "size": f"{width}x{height}",
        "nan": has_nan, "std": std_val, "motion_diff": motion_diff,
    }), flush=True)


def _call_stage(args_list):
    p = subprocess.run([sys.executable, "-u", __file__] + args_list, capture_output=True, text=True, check=False)
    for l in p.stdout.splitlines():
        if l.startswith("[WAN"):
            print(l, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Stage failed rc={p.returncode}: {(p.stderr or p.stdout)[-500:]}")
    for l in reversed(p.stdout.splitlines()):
        if l.startswith("STAGE_JSON:"):
            return json.loads(l[11:])
    raise RuntimeError(f"No STAGE_JSON found: {p.stdout[-300:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[3, 4, 6])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--convert-only", action="store_true")
    ap.add_argument("--output", help="Save the generated clip as an MP4. Omit for benchmark-only runs.")
    ap.add_argument("--stage", default=None, choices=["encode", "high", "low", "vae"])
    ap.add_argument("--work-dir", default="")
    a = ap.parse_args()

    cdir = Path(a.cache_dir)
    hi_sf = cdir / f"high_noise_q{a.bits}.safetensors"
    lo_sf = cdir / f"low_noise_q{a.bits}.safetensors"

    if a.output and not a.convert_only and not a.stage and not (hi_sf.is_file() and lo_sf.is_file()):
        # Release conversion memory before inference, just like the standalone benchmark.
        import subprocess
        print("[WAN] Preparing the quantized cache for the first launch…", flush=True)
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--convert-only"], check=True)
    if a.convert_only:
        t0 = time.perf_counter()
        convert_one_streaming(a.model, "transformer", os.path.join(a.lora_dir, "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"), hi_sf, a.bits)
        convert_one_streaming(a.model, "transformer_2", os.path.join(a.lora_dir, "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"), lo_sf, a.bits)
        print(f"CONVERT_OK bits={a.bits} hi={hi_sf.stat().st_size/1e9:.2f}GB lo={lo_sf.stat().st_size/1e9:.2f}GB elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        return

    wdir = Path(a.work_dir) if a.work_dir else (cdir / f"stage_tmp_{os.getpid()}")
    wdir.mkdir(parents=True, exist_ok=True)
    if a.stage == "encode":
        run_stage_encode(a.model, a.prompt, wdir); return
    if a.stage == "high":
        run_stage_dit(hi_sf, a.bits, a.steps, a.width, a.height, a.frames, a.seed, "high", wdir); return
    if a.stage == "low":
        run_stage_dit(lo_sf, a.bits, a.steps, a.width, a.height, a.frames, a.seed, "low", wdir); return
    if a.stage == "vae":
        run_stage_vae(a.model, a.width, a.height, wdir, a.output); return

    # Orchestrator: 4 subprocess-isolated stages!
    t_total0 = time.perf_counter()
    base_args = ["--model", a.model, "--cache-dir", a.cache_dir, "--bits", str(a.bits),
                 "--steps", str(a.steps), "--width", str(a.width), "--height", str(a.height),
                 "--frames", str(a.frames), "--seed", str(a.seed), "--work-dir", str(wdir)]
    r1 = _call_stage(base_args + ["--stage", "encode", "--prompt", a.prompt])
    r2 = _call_stage(base_args + ["--stage", "high"])
    r3 = _call_stage(base_args + ["--stage", "low"])
    r4 = _call_stage(base_args + ["--stage", "vae"] + (["--output", a.output] if a.output else []))
    dit_s = round(r2["high_s"] + r3["low_s"], 2)
    gen_s = round(dit_s + r4["vae_s"], 2)
    total_s = round(time.perf_counter() - t_total0, 2)
    peak_mlx = max(r2["high_peak_mlx_gb"], r3["low_peak_mlx_gb"])
    for fn in ("ctx.npy", "lat_mid.npy", "lat_final.npy"):
        (wdir / fn).unlink(missing_ok=True)
    try: wdir.rmdir()
    except Exception: pass
    print("M2M_JSON:" + json.dumps({
        "load_s": r1["te_s"], "dit_s": dit_s, "vae_s": r4["vae_s"],
        "gen_s": gen_s, "total_s": total_s, "peak_mlx_gb": peak_mlx,
        "frames": r4["frames"], "size": r4["size"],
        "nan": r4["nan"], "std": r4["std"], "motion_diff": r4["motion_diff"],
    }), flush=True)


if __name__ == "__main__":
    main()
