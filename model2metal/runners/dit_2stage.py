#!/usr/bin/env python3
"""Model2Metal Tier-3/4 Zero-Swap 2-Stage Component-Staged + Prompt-Cached MLX DiT Runner for 24GB Macs.

Fixes mflux #832 (eager multi-component 34 GB BF16 load in Flux2Initializer & ZImageInitializer)
and missing multi-seed prompt_cache / Text-Encoder eviction in mflux Python API:
  Stage 1: Load & quantize ONLY text_encoder -> encode & cache prompt embeddings -> free text_encoder + mx.clear_cache()
  Stage 2: Load & quantize ONLY transformer + vae component-by-component -> monkey-patch encoder to return cached embeds
  Stage 3: Run cold + N-seed warm generation in 100% pure Metal RAM with ZERO swap!

Usage (works from any directory when `model2metal` is installed via pip/uvx):
  python3 -m model2metal.runners.dit_2stage --arch flux2-9b --model-dir ~/Models/flux2-klein-9b --quantize 4 --steps 4 --prompt '...' --out-png out.png
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional


def _require_mlx_mflux() -> tuple[Any, Any, dict[str, Any]]:
    try:
        import mlx.core as mx
        import numpy as np
        from mflux.callbacks.callback_registry import CallbackRegistry
        from mflux.models.common.compute_precision import ComputePrecision
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.resolution.config_resolution import ConfigResolution
        from mflux.models.common.tokenizer.tokenizer_loader import TokenizerLoader
        from mflux.models.common.vae.block_decoder import VAEBlockDecoder
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
    except ImportError as exc:
        raise RuntimeError(
            "Missing mflux/mlx dependencies for 2-stage DiT runner. "
            'Install them first: pip install "mflux==0.24.0" "mlx>=0.32.5" numpy'
        ) from exc
    return mx, np, {
        "CallbackRegistry": CallbackRegistry,
        "ComputePrecision": ComputePrecision,
        "ModelConfig": ModelConfig,
        "ConfigResolution": ConfigResolution,
        "TokenizerLoader": TokenizerLoader,
        "VAEBlockDecoder": VAEBlockDecoder,
        "WeightApplier": WeightApplier,
        "WeightLoader": WeightLoader,
    }


def _eval_tree(mx: Any, obj: Any) -> None:
    if isinstance(obj, mx.array):
        mx.eval(obj)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            _eval_tree(mx, x)
    elif isinstance(obj, dict):
        for x in obj.values():
            _eval_tree(mx, x)


def run_flux2_2stage(
    model_dir: str,
    base_model: str,
    quantize: Optional[int],
    prompt: str,
    steps: int,
    width: int,
    height: int,
    warm_runs: int,
    small_decoder: bool = False,
    out_png: Optional[str] = None,
    compute_precision: Optional[str] = None,
) -> dict[str, Any]:
    mx, np, deps = _require_mlx_mflux()
    from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
    from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

    root = Path(model_dir)
    cfg = deps["ConfigResolution"].resolve_restricted(
        base_model, base_model, model_path=model_dir, base_model=base_model
    )
    comps = {c.name: c for c in Flux2KleinWeightDefinition.get_components()}

    m = Flux2Klein.__new__(Flux2Klein)
    super(Flux2Klein, m).__init__()
    m.prompt_cache = {}
    m.model_config = cfg
    m.callbacks = deps["CallbackRegistry"]()
    m.tiling_config = None
    m.small_text_encoder = False
    m.small_decoder = small_decoder
    m.lora_paths = None
    m.lora_scales = None
    cp_dtype = deps["ComputePrecision"].dtype_for(compute_precision) if compute_precision else None
    m.compute_precision = deps["ComputePrecision"](cp_dtype)
    m.bits = quantize

    # Stage 1: Load ONLY text_encoder -> encode prompt -> evict TE!
    t0 = time.perf_counter()
    m.tokenizers = deps["TokenizerLoader"].load_all(
        definitions=Flux2KleinWeightDefinition.get_tokenizers(), model_path=model_dir
    )
    m.text_encoder = Qwen3TextEncoder(**cfg.text_encoder_overrides)
    w_te = deps["WeightLoader"].load_single_local(comps["text_encoder"], root)
    te_q = quantize if quantize is not None else 8
    deps["WeightApplier"].apply_and_quantize(
        weights=w_te,
        models={"text_encoder": m.text_encoder},
        quantize_arg=te_q,
        weight_definition=Flux2KleinWeightDefinition,
    )
    del w_te
    cached_embeds = m._encode_prompt_pair(prompt=prompt, negative_prompt=" ", guidance=1.0)
    _eval_tree(mx, cached_embeds)
    m.text_encoder = None
    m.tokenizers = {}
    gc.collect()
    mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    # Stage 2: Load ONLY transformer + VAE!
    t1 = time.perf_counter()
    mx.set_cache_limit(2 * 1024**3)
    m.transformer = Flux2Transformer(**cfg.transformer_overrides)
    w_tf = deps["WeightLoader"].load_single_local(comps["transformer"], root)
    m.bits = deps["WeightApplier"].apply_and_quantize(
        weights=w_tf,
        models={"transformer": m.transformer},
        quantize_arg=quantize,
        weight_definition=Flux2KleinWeightDefinition,
    )
    del w_tf
    if cp_dtype is not None and hasattr(m.transformer, "apply_compute_precision"):
        m.transformer.apply_compute_precision(m.compute_precision)
    mx.eval(m.transformer.parameters())
    gc.collect()
    mx.clear_cache()

    m.vae = Flux2VAE()
    m.vae.decode_mode = deps["VAEBlockDecoder"].LOW_MEMORY
    w_vae = deps["WeightLoader"].load_single_local(comps["vae"], root)
    deps["WeightApplier"].apply_and_quantize(
        weights=w_vae,
        models={"vae": m.vae},
        quantize_arg=quantize,
        weight_definition=Flux2KleinWeightDefinition,
    )
    del w_vae
    if small_decoder:
        from mflux.models.flux2.model.flux2_vae.small_decoder import Flux2SmallDecoderLoader
        m.vae = Flux2SmallDecoderLoader.with_small_decoder(m.vae, bits=m.bits)
    mx.eval(m.vae.parameters())
    gc.collect()
    mx.clear_cache()
    load_dit_s = round(time.perf_counter() - t1, 2)

    m._encode_prompt_pair = lambda prompt, negative_prompt=" ", guidance=1.0: cached_embeds

    # Stage 3: Cold + warm denoising loop with zero TE in RAM!
    tw0 = time.perf_counter()
    last = m.generate_image(seed=0, prompt=prompt, num_inference_steps=steps, width=width, height=height)
    mx.eval()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(seed=42 + i, prompt=prompt, num_inference_steps=steps, width=width, height=height)
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
    if out_png and last is not None:
        last.save(out_png)
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s,
        "load_s": load_dit_s,
        "cold_gen_s": cold_s,
        "runs_s": runs,
        "warm_gen_s": sorted(runs)[len(runs) // 2] if runs else cold_s,
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()),
        "std": round(float(arr.std()), 2),
        **({"out_png": str(out_png)} if out_png else {}),
    }


def run_zimage_2stage(
    model_dir: str,
    quantize: Optional[int],
    prompt: str,
    steps: int,
    width: int,
    height: int,
    warm_runs: int,
    out_png: Optional[str] = None,
    compute_precision: Optional[str] = None,
) -> dict[str, Any]:
    mx, np, deps = _require_mlx_mflux()
    from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
    from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
    from mflux.models.z_image.model.z_image_vae.vae import VAE
    from mflux.models.z_image.variants.z_image import ZImage
    from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition

    root = Path(model_dir)
    cfg = deps["ModelConfig"].z_image_turbo()
    comps = {c.name: c for c in ZImageWeightDefinition.get_components()}

    m = ZImage.__new__(ZImage)
    super(ZImage, m).__init__()
    m.model_config = cfg
    m.callbacks = deps["CallbackRegistry"]()
    m.tiling_config = None
    m.lora_paths = None
    m.lora_scales = None
    m.float32 = False
    cp_dtype = deps["ComputePrecision"].dtype_for(compute_precision) if compute_precision else None
    m.compute_precision = deps["ComputePrecision"](cp_dtype)
    m.bits = quantize

    t0 = time.perf_counter()
    m.tokenizers = deps["TokenizerLoader"].load_all(
        definitions=ZImageWeightDefinition.get_tokenizers(), model_path=model_dir
    )
    m.text_encoder = TextEncoder()
    w_te = deps["WeightLoader"].load_single_local(comps["text_encoder"], root)
    te_q = quantize if quantize is not None else 8
    deps["WeightApplier"].apply_and_quantize(
        weights=w_te,
        models={"text_encoder": m.text_encoder},
        quantize_arg=te_q,
        weight_definition=ZImageWeightDefinition,
    )
    del w_te
    cached_embeds = m._encode_prompts(prompt=prompt, negative_prompt=None, guidance=0.0)
    _eval_tree(mx, cached_embeds)
    m.text_encoder = None
    m.tokenizers = {}
    gc.collect()
    mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    mx.set_cache_limit(2 * 1024**3)
    m.transformer = ZImageTransformer()
    w_tf = deps["WeightLoader"].load_single_local(comps["transformer"], root)
    m.bits = deps["WeightApplier"].apply_and_quantize(
        weights=w_tf,
        models={"transformer": m.transformer},
        quantize_arg=quantize,
        weight_definition=ZImageWeightDefinition,
    )
    del w_tf
    m.transformer.set_float32(False)
    if cp_dtype is not None and hasattr(m.transformer, "apply_compute_precision"):
        m.transformer.apply_compute_precision(m.compute_precision)
    mx.eval(m.transformer.parameters())
    gc.collect()
    mx.clear_cache()

    m.vae = VAE()
    m.vae.decode_mode = deps["VAEBlockDecoder"].LOW_MEMORY
    w_vae = deps["WeightLoader"].load_single_local(comps["vae"], root)
    deps["WeightApplier"].apply_and_quantize(
        weights=w_vae,
        models={"vae": m.vae},
        quantize_arg=quantize,
        weight_definition=ZImageWeightDefinition,
    )
    del w_vae
    mx.eval(m.vae.parameters())
    gc.collect()
    mx.clear_cache()
    load_dit_s = round(time.perf_counter() - t1, 2)

    m._encode_prompts = lambda prompt, negative_prompt=None, guidance=0.0: cached_embeds

    tw0 = time.perf_counter()
    last = m.generate_image(seed=0, prompt=prompt, num_inference_steps=steps, width=width, height=height)
    mx.eval()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(seed=42 + i, prompt=prompt, num_inference_steps=steps, width=width, height=height)
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
    if out_png and last is not None:
        last.save(out_png)
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s,
        "load_s": load_dit_s,
        "cold_gen_s": cold_s,
        "runs_s": runs,
        "warm_gen_s": sorted(runs)[len(runs) // 2] if runs else cold_s,
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()),
        "std": round(float(arr.std()), 2),
        **({"out_png": str(out_png)} if out_png else {}),
    }


def run_qwen21_2stage(
    model_dir: str,
    quantize: Optional[int],
    prompt: str,
    steps: int,
    width: int,
    height: int,
    warm_runs: int,
    step_cache_ratio: Optional[float] = None,
    out_png: Optional[str] = None,
    compute_precision: Optional[str] = None,
) -> dict[str, Any]:
    mx, np, deps = _require_mlx_mflux()
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    # Qwen21Initializer already keeps components lazy (#832)!
    # Calling _encode_prompt first, then evicting m.text_encoder BEFORE transformer runs,
    # guarantees text_encoder & transformer NEVER coexist in RAM!
    t0 = time.perf_counter()
    mx.set_cache_limit(1 * 1024**3)
    cfg = deps["ConfigResolution"].resolve_restricted(
        "qwen-image-2.1-turbo",
        "qwen-image-2.1",
        model_path=model_dir,
        base_model="qwen-image-2.1-turbo",
        extra_keys=("qwen-image-2.1-turbo",),
    )
    cp_dtype = deps["ComputePrecision"].dtype_for(compute_precision) if compute_precision else None
    m = QwenImage21(quantize=quantize, model_path=model_dir, model_config=cfg, compute_precision=cp_dtype)
    try:
        from mflux.models.common.vae.tiling_config import TilingConfig
        m.tiling_config = TilingConfig()
    except Exception:
        pass
    cached_embeds = m._encode_prompt(prompt)
    _eval_tree(mx, cached_embeds)
    if hasattr(m, "qwen_vl_encoder"):
        m.qwen_vl_encoder = None
    if hasattr(m, "text_encoder"):
        m.text_encoder = None
    m.tokenizers = {}
    gc.collect()
    mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    m._encode_prompt = lambda p: cached_embeds

    tw0 = time.perf_counter()
    last = m.generate_image(
        seed=0,
        prompt=prompt,
        negative_prompt="",
        width=width,
        height=height,
        guidance=1.0,
        scheduler="linear",
        num_inference_steps=steps,
        step_cache_ratio=step_cache_ratio,
    )
    mx.eval()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(
            seed=42 + i,
            prompt=prompt,
            negative_prompt="",
            width=width,
            height=height,
            guidance=1.0,
            scheduler="linear",
            num_inference_steps=steps,
            step_cache_ratio=step_cache_ratio,
        )
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
    if out_png and last is not None:
        last.save(out_png)
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s,
        "load_s": 0.0,
        "cold_gen_s": cold_s,
        "runs_s": runs,
        "warm_gen_s": sorted(runs)[len(runs) // 2] if runs else cold_s,
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()),
        "std": round(float(arr.std()), 2),
        **({"out_png": str(out_png)} if out_png else {}),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m model2metal.runners.dit_2stage",
        description="Model2Metal 2-Stage Text-Encoder Eviction Zero-Swap MLX DiT Runner (24 GB+ Macs).",
    )
    ap.add_argument("--arch", required=True, choices=["flux2-4b", "flux2-9b", "z-image", "z-image-turbo", "qwen21"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--quantize", type=int, default=None)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--warm-runs", type=int, default=3)
    ap.add_argument("--small-decoder", action="store_true")
    ap.add_argument("--step-cache-ratio", type=float, default=None)
    ap.add_argument("--compute-precision", choices=["float16"], default=None, help="Inner attention/FFN compute precision (use 'float16' on Apple M1/M2 [Apple7/Apple8] for +15-35% speedup)")
    ap.add_argument("--out-png", default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    try:
        if a.arch == "flux2-4b":
            res = run_flux2_2stage(
                a.model_dir, "flux2-klein-4b", a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.small_decoder, a.out_png, a.compute_precision
            )
        elif a.arch == "flux2-9b":
            res = run_flux2_2stage(
                a.model_dir, "flux2-klein-9b", a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.small_decoder, a.out_png, a.compute_precision
            )
        elif a.arch in ("z-image", "z-image-turbo"):
            res = run_zimage_2stage(
                a.model_dir, a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.out_png, a.compute_precision
            )
        else:
            res = run_qwen21_2stage(
                a.model_dir, a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.step_cache_ratio, a.out_png, a.compute_precision
            )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("M2M_JSON:" + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
