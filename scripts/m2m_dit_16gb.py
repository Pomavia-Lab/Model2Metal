#!/usr/bin/env python3
"""Model2Metal 16GB Zero-Swap 2-Stage Component-Staged + Prompt-Cached + Tiled-VAE MLX DiT Runner.

Upgrades over m2m_dit_24gb.py for 16GB Apple Silicon (11.84 GiB default Metal limit):
1. Fixes QwenImage21 Text-Encoder leak: evicts BOTH m.qwen_vl_encoder AND m.text_encoder + tokenizers
   and sets m.tiling_config = TilingConfig() so 48GB Qwen-Image-2.1 drops from 18.6 GB -> <9.5 GB MLX!
2. Tightens MLX Metal buffer pool to mx.set_cache_limit(256 * 1024**2) + gc/clear_cache per seed.
3. Enforces VAEBlockDecoder.LOW_MEMORY on Flux2 / Z-Image so 9B & 6B DiTs run 100% zero-swap on 16GB.
"""
import argparse, gc, json, time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.tokenizer.tokenizer_loader import TokenizerLoader
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader


def _eval_tree(obj):
    if isinstance(obj, mx.array):
        mx.eval(obj)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            _eval_tree(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            _eval_tree(x)


def run_flux2_2stage(model_dir: str, base_model: str, quantize: int | None, prompt: str,
                     steps: int, width: int, height: int, warm_runs: int, small_decoder: bool = False):
    from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
    from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

    root = Path(model_dir)
    cfg = ConfigResolution.resolve_restricted(base_model, base_model, model_path=model_dir, base_model=base_model)
    comps = {c.name: c for c in Flux2KleinWeightDefinition.get_components()}

    m = Flux2Klein.__new__(Flux2Klein)
    super(Flux2Klein, m).__init__()
    m.prompt_cache = {}
    m.model_config = cfg
    m.callbacks = CallbackRegistry()
    m.tiling_config = TilingConfig()
    m.small_text_encoder = False
    m.small_decoder = small_decoder
    m.lora_paths = None
    m.lora_scales = None
    m.compute_precision = ComputePrecision(None)
    m.bits = quantize

    mx.set_cache_limit(256 * 1024**2)

    # Stage 1: Load ONLY text_encoder -> encode prompt -> evict TE!
    t0 = time.perf_counter()
    m.tokenizers = TokenizerLoader.load_all(definitions=Flux2KleinWeightDefinition.get_tokenizers(), model_path=model_dir)
    m.text_encoder = Qwen3TextEncoder(**cfg.text_encoder_overrides)
    w_te = WeightLoader.load_single_local(comps["text_encoder"], root)
    te_q = quantize if quantize is not None else 8
    WeightApplier.apply_and_quantize(
        weights=w_te, models={"text_encoder": m.text_encoder}, quantize_arg=te_q, weight_definition=Flux2KleinWeightDefinition
    )
    del w_te
    mx.eval(m.text_encoder.parameters())
    cached_embeds = m._encode_prompt_pair(prompt=prompt, negative_prompt=" ", guidance=1.0)
    _eval_tree(cached_embeds)
    m.text_encoder = None
    m.tokenizers = {}
    gc.collect()
    mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    # Stage 2: Load ONLY transformer + low-mem VAE!
    t1 = time.perf_counter()
    m.transformer = Flux2Transformer(**cfg.transformer_overrides)
    w_tf = WeightLoader.load_single_local(comps["transformer"], root)
    m.bits = WeightApplier.apply_and_quantize(
        weights=w_tf, models={"transformer": m.transformer}, quantize_arg=quantize, weight_definition=Flux2KleinWeightDefinition
    )
    del w_tf
    mx.eval(m.transformer.parameters())
    gc.collect()
    mx.clear_cache()

    m.vae = Flux2VAE()
    if hasattr(m.vae, "decode_mode"):
        m.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    w_vae = WeightLoader.load_single_local(comps["vae"], root)
    WeightApplier.apply_and_quantize(
        weights=w_vae, models={"vae": m.vae}, quantize_arg=quantize, weight_definition=Flux2KleinWeightDefinition
    )
    del w_vae
    mx.eval(m.vae.parameters())
    gc.collect()
    mx.clear_cache()
    load_dit_s = round(time.perf_counter() - t1, 2)

    m._encode_prompt_pair = lambda prompt, negative_prompt=" ", guidance=1.0: cached_embeds

    tw0 = time.perf_counter()
    _ = m.generate_image(seed=0, prompt=prompt, num_inference_steps=steps, width=width, height=height, guidance=1.0)
    mx.eval()
    gc.collect(); mx.clear_cache()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    last = None
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(seed=42 + i, prompt=prompt, num_inference_steps=steps, width=width, height=height, guidance=1.0)
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
        gc.collect(); mx.clear_cache()
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s, "load_s": load_dit_s, "cold_gen_s": cold_s,
        "runs_s": runs, "warm_gen_s": sorted(runs)[len(runs) // 2],
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()), "std": round(float(arr.std()), 2),
    }


def run_zimage_2stage(model_dir: str, quantize: int | None, prompt: str,
                      steps: int, width: int, height: int, warm_runs: int):
    from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
    from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
    from mflux.models.z_image.model.z_image_vae.vae import VAE
    from mflux.models.z_image.variants.z_image import ZImage
    from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition

    root = Path(model_dir)
    cfg = ModelConfig.z_image_turbo()
    comps = {c.name: c for c in ZImageWeightDefinition.get_components()}

    m = ZImage.__new__(ZImage)
    super(ZImage, m).__init__()
    m.model_config = cfg
    m.callbacks = CallbackRegistry()
    m.tiling_config = TilingConfig()
    m.lora_paths = None
    m.lora_scales = None
    m.float32 = False
    m.compute_precision = ComputePrecision(None)
    m.bits = quantize

    mx.set_cache_limit(256 * 1024**2)

    t0 = time.perf_counter()
    m.tokenizers = TokenizerLoader.load_all(definitions=ZImageWeightDefinition.get_tokenizers(), model_path=model_dir)
    m.text_encoder = TextEncoder()
    w_te = WeightLoader.load_single_local(comps["text_encoder"], root)
    te_q = quantize if quantize is not None else 8
    WeightApplier.apply_and_quantize(
        weights=w_te, models={"text_encoder": m.text_encoder}, quantize_arg=te_q, weight_definition=ZImageWeightDefinition
    )
    del w_te
    mx.eval(m.text_encoder.parameters())
    cached_embeds = m._encode_prompts(prompt=prompt, negative_prompt=None, guidance=0.0)
    _eval_tree(cached_embeds)
    m.text_encoder = None
    m.tokenizers = {}
    gc.collect(); mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    m.transformer = ZImageTransformer()
    w_tf = WeightLoader.load_single_local(comps["transformer"], root)
    m.bits = WeightApplier.apply_and_quantize(
        weights=w_tf, models={"transformer": m.transformer}, quantize_arg=quantize, weight_definition=ZImageWeightDefinition
    )
    del w_tf
    m.transformer.set_float32(False)
    mx.eval(m.transformer.parameters())
    gc.collect(); mx.clear_cache()

    m.vae = VAE()
    m.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    w_vae = WeightLoader.load_single_local(comps["vae"], root)
    WeightApplier.apply_and_quantize(
        weights=w_vae, models={"vae": m.vae}, quantize_arg=quantize, weight_definition=ZImageWeightDefinition
    )
    del w_vae
    mx.eval(m.vae.parameters())
    gc.collect(); mx.clear_cache()
    load_dit_s = round(time.perf_counter() - t1, 2)

    m._encode_prompts = lambda prompt, negative_prompt=None, guidance=0.0: cached_embeds

    tw0 = time.perf_counter()
    _ = m.generate_image(seed=0, prompt=prompt, num_inference_steps=steps, width=width, height=height)
    mx.eval()
    gc.collect(); mx.clear_cache()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    last = None
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(seed=42 + i, prompt=prompt, num_inference_steps=steps, width=width, height=height)
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
        gc.collect(); mx.clear_cache()
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s, "load_s": load_dit_s, "cold_gen_s": cold_s,
        "runs_s": runs, "warm_gen_s": sorted(runs)[len(runs) // 2],
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()), "std": round(float(arr.std()), 2),
    }


def run_qwen21_2stage(model_dir: str, quantize: int | None, prompt: str,
                      steps: int, width: int, height: int, warm_runs: int,
                      step_cache_ratio: float | None = None, out_png: str | None = None):
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    # Stage 1: Lazy-load QwenImage21 -> encode prompt -> EVICT qwen_vl_encoder + text_encoder!
    t0 = time.perf_counter()
    mx.set_cache_limit(256 * 1024**2)
    cfg = ConfigResolution.resolve_restricted(
        "qwen-image-2.1-turbo", "qwen-image-2.1", model_path=model_dir,
        base_model="qwen-image-2.1-turbo", extra_keys=("qwen-image-2.1-turbo",)
    )
    m = QwenImage21(quantize=quantize, model_path=model_dir, model_config=cfg)
    m.tiling_config = TilingConfig()
    cached_embeds = m._encode_prompt(prompt)
    _eval_tree(cached_embeds)
    # CRITICAL 16GB FIX: QwenImage21 stores its 7B VL encoder under m.qwen_vl_encoder!
    for attr in ("qwen_vl_encoder", "text_encoder", "image_encoder", "image_embedder"):
        if hasattr(m, attr):
            setattr(m, attr, None)
    m.tokenizers = {}
    gc.collect()
    mx.clear_cache()
    te_stage_s = round(time.perf_counter() - t0, 2)

    m._encode_prompt = lambda p: cached_embeds

    mx.reset_peak_memory()
    tw0 = time.perf_counter()
    _ = m.generate_image(
        seed=0, prompt=prompt, negative_prompt="", width=width, height=height,
        guidance=1.0, scheduler="linear", num_inference_steps=steps, step_cache_ratio=step_cache_ratio
    )
    mx.eval()
    gc.collect(); mx.clear_cache()
    cold_s = round(time.perf_counter() - tw0, 2)

    runs = []
    mx.reset_peak_memory()
    last = None
    for i in range(warm_runs):
        tg0 = time.perf_counter()
        last = m.generate_image(
            seed=42 + i, prompt=prompt, negative_prompt="", width=width, height=height,
            guidance=1.0, scheduler="linear", num_inference_steps=steps, step_cache_ratio=step_cache_ratio
        )
        mx.eval()
        runs.append(round(time.perf_counter() - tg0, 2))
        gc.collect(); mx.clear_cache()
    if out_png:
        last.save(out_png)
    arr = np.asarray(last.image, dtype=np.float32)
    return {
        "te_stage_s": te_stage_s, "load_s": 0.0, "cold_gen_s": cold_s,
        "runs_s": runs, "warm_gen_s": sorted(runs)[len(runs) // 2],
        "peak_mlx_gb": round(mx.get_peak_memory() / 1024**3, 2),
        "nan": bool(np.isnan(arr).any()), "std": round(float(arr.std()), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["flux2-4b", "flux2-9b", "z-image", "qwen21"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--quantize", type=int, default=None)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--warm-runs", type=int, default=2)
    ap.add_argument("--small-decoder", action="store_true")
    ap.add_argument("--step-cache-ratio", type=float, default=None)
    ap.add_argument("--out-png", default=None)
    a = ap.parse_args()
    if a.arch == "flux2-4b":
        res = run_flux2_2stage(a.model_dir, "flux2-klein-4b", a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.small_decoder)
    elif a.arch == "flux2-9b":
        res = run_flux2_2stage(a.model_dir, "flux2-klein-9b", a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.small_decoder)
    elif a.arch == "z-image":
        res = run_zimage_2stage(a.model_dir, a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs)
    else:
        res = run_qwen21_2stage(a.model_dir, a.quantize, a.prompt, a.steps, a.width, a.height, a.warm_runs, a.step_cache_ratio, a.out_png)
    print("M2M_JSON:" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
