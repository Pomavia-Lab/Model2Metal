#!/usr/bin/env python3
"""True 2-Stage Subprocess-Evict BF16 MPS Runner for MiniMax-H3-Image & MiniMax-H3 (pi-H3 1.5).

Eliminates the 124 GiB single-process unified-memory cliff of `.to("cpu")` TE offload on 96 GB Macs:
  - Stage 1 (isolated child process): loads Qwen3-VL-32B text_encoder directly onto MPS, computes
    `hidden_states[50]` (`prompt_embeds` + `text_token_tags`), persists ~0.5 MB `.pt`, then EXITS so
    XNU immediately reclaims 100% of the 62.15 GiB physical memory.
  - Stage 2 (isolated child process):
      * Image: streams `transformer_diffusers` (61.74 GiB) shard-by-shard onto MPS, denoises 6 steps,
        evicts DiT before loading 2.18 GiB `vae_diffusers` to decode 2048x2048 PNG.
      * Video: streams unpruned `MiniMax-H3/transformer` shards (66.28 GB) with **inline shard-wise
        Rank-8 AdaLN folding** via 95 KB `adaln_affine.safetensors` directly onto MPS (~37.5 GiB folded),
        attaches pi-H3 1.5 DWD adapter (3.55 GiB) + audio_vae (0.56 GiB), runs 16K-chunked SolH3SwiGLU,
        evicts DiT before RGBColorEncoder decode, and muxes 24fps MP4 + 32 kHz stereo AAC audio.
Also provides `--mode image-te-offload` for controlled single-process `.to("cpu")` swap ablation.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_torch216_jit_shim() -> None:
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *a, **k: (fn if fn is not None else (lambda f: f))


def _assign_param_or_buf(root: Any, dotted_name: str, tensor: Any) -> None:
    import torch

    mod = root
    parts = dotted_name.split(".")
    for part in parts[:-1]:
        mod = getattr(mod, part)
        if mod is None:
            raise AttributeError(f"Module {root.__class__.__name__} has None at {part} ({dotted_name})")
    leaf = parts[-1]
    if leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        mod._parameters[leaf] = (
            tensor if isinstance(tensor, torch.nn.Parameter) else torch.nn.Parameter(tensor, requires_grad=False)
        )


def _advise_dontneed(path: Path) -> None:
    """Hint XNU VM to place read-once safetensors shard pages at head of clean-eviction queue (zero-sudo)."""
    import mmap
    try:
        sz = path.stat().st_size
        if sz <= 0:
            return
        with path.open("rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                mm.madvise(mmap.MADV_DONTNEED)
    except Exception:
        pass


def _assert_no_meta(model: Any, label: str) -> None:
    meta_p = [n for n, p in model.named_parameters() if p.is_meta]
    meta_b = [n for n, b in model.named_buffers() if b.is_meta]
    if meta_p or meta_b:
        raise RuntimeError(f"{label} still has meta tensors: params={meta_p[:5]} bufs={meta_b[:5]}")


def _override_exec_device_mps(pipe: Any) -> None:
    import torch

    pipe.__class__ = type(
        "_M2MMpsExecPipe",
        (pipe.__class__,),
        {"_execution_device": property(lambda self: torch.device("mps"))},
    )


def _load_sharded_diffusers_to_mps(model_cls: Any, model_dir: str, subfolder: str, dtype: Any) -> Any:
    """Stream safetensors shards directly onto MPS with zero CPU weight duplication."""
    import accelerate
    import torch
    from safetensors import safe_open

    sub_path = Path(model_dir) / subfolder
    config = model_cls.load_config(model_dir, subfolder=subfolder, local_files_only=True)
    with accelerate.init_empty_weights():
        model = model_cls.from_config(config).eval()

    keep_fp32 = set(getattr(model_cls, "_keep_in_fp32_modules", None) or [])
    expected_keys = set(model.state_dict().keys())

    idx_file = sub_path / "diffusion_pytorch_model.safetensors.index.json"
    single_file = sub_path / "diffusion_pytorch_model.safetensors"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text("utf-8"))["weight_map"]
        shards: dict[str, list[str]] = {}
        for k, fn in wmap.items():
            shards.setdefault(fn, []).append(k)
    elif single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as sf:
            shards = {single_file.name: list(sf.keys())}
    else:
        raise FileNotFoundError(f"No safetensors found in {sub_path}")

    for shard_fn, keys in shards.items():
        with safe_open(str(sub_path / shard_fn), framework="pt", device="cpu") as sf:
            for k in keys:
                if k not in expected_keys:
                    continue
                t = sf.get_tensor(k)
                if t.is_floating_point():
                    is_fp32 = bool(keep_fp32 and any(part in keep_fp32 for part in k.split(".")))
                    t = t.to(device="mps", dtype=torch.float32 if is_fp32 else dtype)
                else:
                    t = t.to(device="mps")
                _assign_param_or_buf(model, k, t)
        _advise_dontneed(sub_path / shard_fn)
        gc.collect()

    model.to(device="mps")
    _assert_no_meta(model, f"{model_cls.__name__}({subfolder})")
    torch.mps.empty_cache()
    torch.mps.synchronize()
    return model


def _load_h3_video_folded_piflow_to_mps(
    model_dir: str,
    adapter_dir: str,
    adapter_sub: str,
    affine_path: str,
    dtype: Any,
) -> Any:
    """Stream unpruned MiniMax-H3/transformer shards onto MPS with inline Rank-8 AdaLN folding (66.3G -> 41G)."""
    import accelerate
    import torch
    import torch.nn.functional as F
    from diffusers.models import AutoModel
    from diffusers.models.embeddings import TimestepEmbedding, Timesteps
    from safetensors import safe_open
    from safetensors.torch import load_file

    from lakonlab.models.architectures.diffusers.minimax_h3 import _MiniMaxH3Transformer3DModelMod
    from lakonlab.ops import InplaceLoraLinear
    from model2metal.patches.minimax_h3_mps import fold_adaln_projection

    adapter_sub_dir = Path(adapter_dir) / adapter_sub
    adapter_cfg = AutoModel.load_config(adapter_dir, subfolder=adapter_sub, local_files_only=True)
    with accelerate.init_empty_weights():
        piflow = _MiniMaxH3Transformer3DModelMod.from_config(adapter_cfg).eval()

    expected_keys = set(piflow.state_dict().keys())

    # 1. Load 95 KB AdaLN affine subspace basis/mean
    aff = load_file(affine_path)
    basis_f = aff["adaln_basis"].float()  # (8, 2688)
    mean_f = aff["adaln_mean"].float()    # (2688,)

    # 2. Stream base transformer shards (one ~4.4 GB shard at a time), folding 26 GB AdaLN online
    tf_dir = Path(model_dir) / "transformer"
    idx_file = tf_dir / "diffusion_pytorch_model.safetensors.index.json"
    wmap: dict[str, str] = json.loads(idx_file.read_text("utf-8"))["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, fn in wmap.items():
        shards.setdefault(fn, []).append(k)

    fold_prefixes = {f"transformer_blocks.{i}.adaln_proj.linear" for i in range(piflow.config.num_layers)}
    fold_prefixes.add("norm_out.linear")
    fold_w_keys = {f"{p}.weight" for p in fold_prefixes}
    fold_b_keys = {f"{p}.bias" for p in fold_prefixes}
    te_keys = {
        "time_embedder.linear_1.weight",
        "time_embedder.linear_1.bias",
        "time_embedder.linear_2.weight",
        "time_embedder.linear_2.bias",
    }
    te_buf: dict[str, torch.Tensor] = {}

    for shard_fn, keys in shards.items():
        with safe_open(str(tf_dir / shard_fn), framework="pt", device="cpu") as sf:
            for k in keys:
                if k in te_keys:
                    te_buf[k] = sf.get_tensor(k).float()
                    continue
                if k in fold_b_keys:
                    # Handled together with its paired weight
                    continue
                if k in fold_w_keys:
                    prefix = k.removesuffix(".weight")
                    bk = prefix + ".bias"
                    w = sf.get_tensor(k)
                    if w.shape[1] == mean_f.shape[0]:
                        if wmap[bk] == shard_fn:
                            b = sf.get_tensor(bk)
                        else:
                            with safe_open(str(tf_dir / wmap[bk]), framework="pt", device="cpu") as sf_b:
                                b = sf_b.get_tensor(bk)
                        w_pruned, b_folded = fold_adaln_projection(w, b, basis_f, mean_f)
                        del w, b
                        _assign_param_or_buf(piflow, k, w_pruned.to(device="mps", dtype=dtype))
                        _assign_param_or_buf(piflow, bk, b_folded.to(device="mps", dtype=dtype))
                        del w_pruned, b_folded
                    else:
                        _assign_param_or_buf(piflow, k, w.to(device="mps", dtype=dtype))
                    continue

                if k not in expected_keys:
                    continue
                t = sf.get_tensor(k)
                t = t.to(device="mps", dtype=dtype if t.is_floating_point() else t.dtype)
                _assign_param_or_buf(piflow, k, t)
        _advise_dontneed(tf_dir / shard_fn)
        gc.collect()

    # 3. Materialize time_embedder.table + adaln_basis + adaln_mean
    cfg = piflow.config
    tp = Timesteps(num_channels=cfg.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
    te = TimestepEmbedding(
        in_channels=cfg.freq_dim,
        time_embed_dim=cfg.time_embed_hidden_dim,
        out_dim=cfg.time_embed_dim,
    )
    for n in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"):
        dict(te.named_parameters())[n].data.copy_(te_buf.pop("time_embedder." + n))
    with torch.no_grad():
        t_grid = torch.linspace(0.0, 1.0, cfg.time_table_size, dtype=torch.float32)
        x = F.silu(te(tp(t_grid).float()))
        table = (x - mean_f) @ basis_f.T  # (1025, 8)
    _assign_param_or_buf(piflow, "time_embedder.table", table.to(device="mps", dtype=dtype))
    _assign_param_or_buf(piflow, "adaln_basis", basis_f.to(device="mps", dtype=dtype))
    _assign_param_or_buf(piflow, "adaln_mean", mean_f.to(device="mps", dtype=dtype))
    del te, tp, t_grid, x, table, basis_f, mean_f, aff
    gc.collect()

    # 4. Load pi-H3 DWD adapter (overwrite weights + LoRA) directly onto MPS
    adapter_sf = adapter_sub_dir / "diffusion_pytorch_model.safetensors"
    lora_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(adapter_sf), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            t = t.to(device="mps", dtype=dtype if t.is_floating_point() else t.dtype)
            clean_k = k.removeprefix("transformer.")
            if "lora" in k:
                lora_sd[clean_k] = t
            elif clean_k in expected_keys:
                _assign_param_or_buf(piflow, clean_k, t)
    gc.collect()

    # Move non-persistent buffers (e.g. RoPE) to MPS
    piflow.to(device="mps")
    _assert_no_meta(piflow, "MiniMaxH3Transformer3DModelMod(folded)")

    if lora_sd:
        piflow.load_lora_adapter(lora_sd, prefix=None, adapter_name="transformer_piflow", low_cpu_mem_usage=True)
        InplaceLoraLinear.convert(piflow)
        del lora_sd
        gc.collect()

    _advise_dontneed(adapter_sf)
    torch.mps.empty_cache()
    torch.mps.synchronize()
    return piflow


def _run_stage1_te(model_dir: str, prompt: str, embeds_file: str, kind: str) -> None:
    """Bit-exact (max_abs_diff=0.0) streaming shard-to-MPS Stage 1 TE loader for layers 0..49 (hidden_states[50]).

    Avoids transformers 5.x `from_pretrained(device_map={'': 'mps'})` pageable CPU double-buffering
    (which spikes +60 GiB compressor & 700K+ swapouts in 96 GB RAM) and skips dead visual + layers 50..63 + lm_head
    that never contribute to text-only `hidden_states[50]` (-15.27 GiB RAM, cosine=1.000000, max_diff=0.0).
    """
    import accelerate
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen2TokenizerFast
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel, Qwen3VLTextRotaryEmbedding

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    te_dir = Path(model_dir) / "text_encoder"
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_dir, subfolder="tokenizer", local_files_only=True)

    cfg = AutoConfig.from_pretrained(str(te_dir), local_files_only=True)
    text_cfg = cfg.text_config
    text_cfg.num_hidden_layers = 50
    with accelerate.init_empty_weights():
        lm = Qwen3VLTextModel(text_cfg).eval()
    lm.rotary_emb = Qwen3VLTextRotaryEmbedding(text_cfg).to(torch.device("mps"))
    lm.norm = torch.nn.Identity()

    wmap: dict[str, str] = json.loads((te_dir / "model.safetensors.index.json").read_text("utf-8"))["weight_map"]
    shards: dict[str, list[tuple[str, str]]] = {}
    for k, fn in wmap.items():
        if k.startswith("model.language_model."):
            sub_k = k.removeprefix("model.language_model.")
            if sub_k == "embed_tokens.weight" or (sub_k.startswith("layers.") and int(sub_k.split(".")[1]) < 50):
                shards.setdefault(fn, []).append((k, sub_k))

    for fn, pairs in shards.items():
        with safe_open(str(te_dir / fn), framework="pt", device="cpu") as sf:
            for orig_k, sub_k in pairs:
                t = sf.get_tensor(orig_k).to(device="mps", dtype=torch.bfloat16)
                _assign_param_or_buf(lm, sub_k, t)
        _advise_dontneed(te_dir / fn)
        gc.collect()

    lm.to(device="mps")
    torch.mps.empty_cache()
    _assert_no_meta(lm, "Qwen3VLTextModel(layers 0..49)")
    torch.mps.synchronize()
    t_load = time.perf_counter() - t0

    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if kind == "image":
        token_ids = token_ids[:4096]

    t1 = time.perf_counter()
    input_ids = torch.tensor([token_ids], dtype=torch.long, device="mps")
    seq_len = input_ids.shape[1]
    pos_1d = torch.arange(seq_len, device="mps", dtype=torch.long).unsqueeze(0)
    pos_3d = pos_1d.unsqueeze(0).expand(3, 1, seq_len).contiguous()
    out = lm(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), position_ids=pos_3d, use_cache=False)
    embeds = out.last_hidden_state.to(dtype=torch.bfloat16)
    tags = torch.full((len(token_ids),), 1, dtype=torch.long)  # MINIMAX_H3_TEXT_TAG == 1 for both image & video
    torch.mps.synchronize()
    t_enc = time.perf_counter() - t1

    mps_alloc_gib = torch.mps.current_allocated_memory() / (1024 ** 3)
    mps_drv_gib = torch.mps.driver_allocated_memory() / (1024 ** 3)
    torch.save({"prompt_embeds": embeds.cpu(), "text_token_tags": tags.cpu()}, embeds_file)
    print(
        f"[STAGE1-TE-STREAM50:{kind}] load={t_load:.2f}s encode={t_enc:.2f}s tokens={len(token_ids)} "
        f"mps_alloc={mps_alloc_gib:.2f}GiB mps_drv={mps_drv_gib:.2f}GiB",
        flush=True,
    )


def _run_stage2_image(
    model_dir: str,
    embeds_file: str,
    width: int,
    height: int,
    seed: int,
    output: str,
) -> None:
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel, MiniMaxH3Scheduler
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.modular_pipelines.minimax_h3_image.decoders import MiniMaxH3ImageDecodeStep
    from diffusers.modular_pipelines.minimax_h3_image.modular_blocks_minimax_h3_image import (
        MiniMaxH3ImageCoreDenoiseStep,
    )
    from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks

    class _H3ImgDenoiseOnly(SequentialPipelineBlocks):
        model_name = "minimax-h3-image"
        block_classes = [MiniMaxH3ImageCoreDenoiseStep]
        block_names = ["denoise"]

    class _H3ImgDecodeOnly(SequentialPipelineBlocks):
        model_name = "minimax-h3-image"
        block_classes = [MiniMaxH3ImageDecodeStep]
        block_names = ["decode"]

    torch.set_grad_enabled(False)
    pack = torch.load(embeds_file, map_location="cpu", weights_only=True)
    prompt_embeds = pack["prompt_embeds"].to(device="mps", dtype=torch.bfloat16)
    text_token_tags = pack["text_token_tags"]

    t0 = time.perf_counter()
    transformer = _load_sharded_diffusers_to_mps(
        MiniMaxH3ImageTransformer2DModel, model_dir, "transformer_diffusers", torch.bfloat16
    )
    scheduler = MiniMaxH3Scheduler.from_pretrained(model_dir, subfolder="scheduler", local_files_only=True)
    denoise_pipe = _H3ImgDenoiseOnly().init_pipeline(model_dir)
    denoise_pipe.update_components(transformer=transformer, scheduler=scheduler)
    _override_exec_device_mps(denoise_pipe)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    min_area = 1024 if (width * height < 2048 * 2048) else 4194304
    gen = torch.Generator(device="cpu").manual_seed(seed)
    den_out = denoise_pipe(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        width=width,
        height=height,
        min_generation_area=min_area,
        generator=gen,
        output=["latents", "output_height", "output_width"],
    )
    torch.mps.synchronize()
    t_dit = time.perf_counter() - t1
    mps_dit_gib = torch.mps.driver_allocated_memory() / (1024 ** 3)

    latents_cpu = den_out["latents"].cpu()
    out_h = den_out["output_height"]
    out_w = den_out["output_width"]

    # Evict 61.74 GiB DiT BEFORE loading 2.18 GiB VAE so peak stays strictly bounded
    del den_out, denoise_pipe, transformer, prompt_embeds
    gc.collect()
    torch.mps.empty_cache()

    t2 = time.perf_counter()
    vae = _load_sharded_diffusers_to_mps(AutoencoderKLMiniMaxH3Image, model_dir, "vae_diffusers", torch.bfloat16)
    img_proc = VaeImageProcessor(vae_scale_factor=16, do_normalize=False)
    decode_pipe = _H3ImgDecodeOnly().init_pipeline(model_dir)
    decode_pipe.update_components(vae=vae, image_processor=img_proc)
    _override_exec_device_mps(decode_pipe)
    images = decode_pipe(
        latents=latents_cpu.to("mps"),
        output_height=out_h,
        output_width=out_w,
        output_type="pil",
        output="images",
    )
    torch.mps.synchronize()
    t_vae = time.perf_counter() - t2

    img = images[0] if isinstance(images, (list, tuple)) else images
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    print(
        f"[STAGE2-IMG] load_dit={t_load:.2f}s dit={t_dit:.2f}s vae={t_vae:.2f}s "
        f"mps_drv_dit={mps_dit_gib:.2f}GiB -> {output}",
        flush=True,
    )


def _run_stage2_video(
    model_dir: str,
    adapter_dir: str,
    adapter: str,
    affine_path: str,
    embeds_file: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int,
    output: str,
) -> None:
    import numpy as np
    import torch
    from PIL import Image

    _install_torch216_jit_shim()
    import diffusers  # noqa: F401
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks
    from diffusers.utils import export_to_video

    from model2metal.patches.minimax_h3_mps import install_lakonlab_macos_shim, patch_sol_h3_swiglu_for_mps

    install_lakonlab_macos_shim()
    from lakonlab.models.architectures import RGBColorEncoder
    from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
    from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3CoreDenoiseStepMod, MiniMaxH3DWDDecodeStep

    patch_sol_h3_swiglu_for_mps(chunk_tokens=16384)

    class _H3VidDWDStage2(SequentialPipelineBlocks):
        model_name = "minimax-h3"
        block_classes = [MiniMaxH3CoreDenoiseStepMod, MiniMaxH3DWDDecodeStep]
        block_names = ["denoise", "decode"]

    torch.set_grad_enabled(False)
    pack = torch.load(embeds_file, map_location="cpu", weights_only=True)
    prompt_embeds = pack["prompt_embeds"].to(device="mps", dtype=torch.bfloat16)
    text_token_tags = pack["text_token_tags"]

    t0 = time.perf_counter()
    aff = affine_path or os.path.join(adapter_dir, "adaln_affine.safetensors")
    piflow = _load_h3_video_folded_piflow_to_mps(model_dir, adapter_dir, adapter, aff, torch.bfloat16)
    audio_vae = _load_sharded_diffusers_to_mps(AutoencoderKLMiniMaxH3Audio, model_dir, "audio_vae", torch.bfloat16)
    pipe = _H3VidDWDStage2().init_pipeline(model_dir)
    pipe.update_components(
        transformer=piflow,
        audio_vae=audio_vae,
        scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=12.0, max_raw_t=1.0, final_step_size_scale=0.5),
        audio_scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=3.0, max_raw_t=1.0, final_step_size_scale=0.5),
    )
    _override_exec_device_mps(pipe)
    t_load = time.perf_counter() - t0
    mps_loaded_gib = torch.mps.driver_allocated_memory() / (1024 ** 3)

    t1 = time.perf_counter()
    gen = torch.Generator("cpu").manual_seed(seed)
    out = pipe(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=steps,
        generator=gen,
        output=["dwd_pixels", "audio", "sampling_rate"],
    )
    torch.mps.synchronize()
    t_dit = time.perf_counter() - t1
    mps_peak_gib = torch.mps.driver_allocated_memory() / (1024 ** 3)

    dwd_pixels_cpu = out["dwd_pixels"].cpu()
    audio_raw = out["audio"]
    au_t = audio_raw[0] if isinstance(audio_raw, (list, tuple)) else audio_raw
    au_np = np.squeeze(au_t.float().cpu().numpy() if hasattr(au_t, "cpu") else np.asarray(au_t, dtype=np.float32))
    sr = int(out.get("sampling_rate", 32000))

    # Evict ~41.5 GiB folded DiT + audio_vae BEFORE FP32 RGBColorEncoder pixel decode
    del out, pipe, piflow, audio_vae, prompt_embeds
    gc.collect()
    torch.mps.empty_cache()

    t2 = time.perf_counter()
    color_encoder = RGBColorEncoder(
        use_affine_norm=True, mean=(-0.03, -0.088, -0.188), std=(0.458, 0.448, 0.45)
    ).to("mps")
    vid_t = color_encoder.decode(dwd_pixels_cpu.to("mps", dtype=torch.float32)).add_(1).mul_(0.5).clamp_(0, 1)
    torch.mps.synchronize()
    arr = (vid_t[0].permute(1, 2, 3, 0).cpu().numpy() * 255).round().astype(np.uint8)
    del vid_t, dwd_pixels_cpu, color_encoder
    pil_frames = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    out_p = Path(output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    silent = str(out_p.with_name(out_p.stem + "_silent.mp4"))
    wav = str(out_p.with_name(out_p.stem + ".wav"))
    try:
        export_to_video(pil_frames, silent, fps=24)
        if au_np.ndim == 1:
            au_np = np.stack([au_np, au_np], 0)
        if au_np.shape[0] != 2 and au_np.shape[-1] == 2:
            au_np = au_np.T
        pcm = (np.clip(au_np, -1, 1).T * 32767).astype(np.int16)
        with wave.open(wav, "wb") as wf:
            wf.setnchannels(pcm.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        import imageio_ffmpeg

        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                silent,
                "-i",
                wav,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(out_p),
            ],
            check=True,
        )
    finally:
        for tmp_f in (silent, wav):
            if os.path.isfile(tmp_f):
                os.unlink(tmp_f)
    t_mux = time.perf_counter() - t2
    print(
        f"[STAGE2-VID] load_folded={t_load:.2f}s dit={t_dit:.2f}s decode_mux={t_mux:.2f}s "
        f"frames={len(pil_frames)} sr={sr}Hz mps_loaded={mps_loaded_gib:.2f}GiB mps_peak={mps_peak_gib:.2f}GiB -> {output}",
        flush=True,
    )


def _run_image_te_offload_ablation(model_dir: str, prompt: str, width: int, height: int, seed: int, output: str) -> None:
    """Controlled negative ablation: stock single-process `.to('cpu')` TE offload (62G TE + 62G DiT in 96GB RAM)."""
    import torch
    from diffusers import ModularPipeline
    from transformers import Qwen3VLForConditionalGeneration

    from model2metal.patches.minimax_h3_mps import enable_two_stage_mps_offload

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    pipe = ModularPipeline.from_pretrained(model_dir, local_files_only=True)
    others = [n for n in (getattr(pipe, "component_names", []) or []) if n != "text_encoder"]
    try:
        pipe.load_components(names=others, dtype=torch.bfloat16, local_files_only=True)
    except TypeError:
        pipe.load_components(names=others, torch_dtype=torch.bfloat16, local_files_only=True)
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        os.path.join(model_dir, "text_encoder"), dtype=torch.bfloat16, local_files_only=True
    )
    pipe.update_components(text_encoder=te)
    enable_two_stage_mps_offload(pipe)
    torch.mps.synchronize()
    t_load = time.perf_counter() - t0
    print(f"[ABLATION:TE-OFFLOAD] Loaded in {t_load:.2f}s", flush=True)

    t1 = time.perf_counter()
    min_area = 1024 if (width * height < 2048 * 2048) else 4194304
    out = pipe(
        prompt=prompt,
        width=width,
        height=height,
        min_generation_area=min_area,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        output="images",
    )
    torch.mps.synchronize()
    t_gen = time.perf_counter() - t1
    img = out[0] if isinstance(out, (list, tuple)) else out
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    print(f"[ABLATION:TE-OFFLOAD] Generated {width}x{height} in {t_gen:.2f}s (total {t_load+t_gen:.2f}s) -> {output}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["image-2stage", "video-2stage", "image-te-offload"], default="image-2stage")
    ap.add_argument("--internal-stage", choices=["", "te-image", "dit-image", "te-video", "dit-video"], default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--adapter", default="pi_h3_1_5_2step_dwd_adapter")
    ap.add_argument("--affine", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--height", type=int, default=2048)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embeds-file", default="")
    ap.add_argument("--output", default="out.png")
    args = ap.parse_args()

    if args.internal_stage == "te-image":
        _run_stage1_te(args.model, args.prompt, args.embeds_file, "image")
        return 0
    if args.internal_stage == "te-video":
        _run_stage1_te(args.model, args.prompt, args.embeds_file, "video")
        return 0
    if args.internal_stage == "dit-image":
        _run_stage2_image(args.model, args.embeds_file, args.width, args.height, args.seed, args.output)
        return 0
    if args.internal_stage == "dit-video":
        _run_stage2_video(
            args.model,
            args.adapter_dir,
            args.adapter,
            args.affine,
            args.embeds_file,
            args.width,
            args.height,
            args.frames,
            args.steps,
            args.seed,
            args.output,
        )
        return 0

    if args.mode == "image-te-offload":
        _run_image_te_offload_ablation(args.model, args.prompt, args.width, args.height, args.seed, args.output)
        return 0

    # Parent coordinator: run Stage 1 child -> wait + XNU reclaim -> Stage 2 child
    tmp_dir = Path(tempfile.gettempdir()) / "m2m_h3_2stage"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, emb_path = tempfile.mkstemp(prefix="h3_emb_", suffix=".pt", dir=str(tmp_dir))
    os.close(fd)

    t0 = time.perf_counter()
    try:
        st1 = "te-image" if args.mode == "image-2stage" else "te-video"
        cmd1 = [
            sys.executable,
            __file__,
            "--internal-stage",
            st1,
            "--model",
            args.model,
            "--prompt",
            args.prompt,
            "--embeds-file",
            emb_path,
        ]
        subprocess.run(cmd1, check=True)
        t1 = time.perf_counter()
        # Let XNU complete asynchronous reclamation of the exited 62.15 GiB child before spawning Stage 2
        time.sleep(2.0)

        if args.mode == "image-2stage":
            cmd2 = [
                sys.executable,
                __file__,
                "--internal-stage",
                "dit-image",
                "--model",
                args.model,
                "--embeds-file",
                emb_path,
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--seed",
                str(args.seed),
                "--output",
                args.output,
            ]
        else:
            cmd2 = [
                sys.executable,
                __file__,
                "--internal-stage",
                "dit-video",
                "--model",
                args.model,
                "--adapter-dir",
                args.adapter_dir,
                "--adapter",
                args.adapter,
                "--affine",
                args.affine,
                "--embeds-file",
                emb_path,
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--frames",
                str(args.frames),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--output",
                args.output,
            ]
        subprocess.run(cmd2, check=True)
        t2 = time.perf_counter()
        print(
            f"[2STAGE-E2E] mode={args.mode} stage1_te={t1 - t0:.2f}s stage2_dit={t2 - t1:.2f}s "
            f"total_cold_e2e={t2 - t0:.2f}s -> {args.output}",
            flush=True,
        )
    finally:
        if os.path.isfile(emb_path):
            os.unlink(emb_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
