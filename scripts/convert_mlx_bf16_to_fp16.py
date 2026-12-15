#!/usr/bin/env python3
"""Level-4 Apple7 (M1) Optimization: Cast bfloat16 tensors in an MLX safetensors checkpoint to float16.

Apple M1 family GPUs (`applegpu_g13*`, Apple7) lack native hardware BF16 ALU units, causing
4-bit `mx.quantized_matmul` with BF16 scales/activations to run 34-39% slower than native FP16.
This utility preserves quantized uint32 weight arrays bit-identically, casts bfloat16 scales,
biases, norms, and dense weights to float16 (clamped safely to [-65504, 65504]), and updates
`config.json` dtype fields to `float16`.

Note: On Qwen3.8-27B, keep the external DFlash2 drafter in BF16 (drafter residuals reach ~1.6e5)
and cast only the base 27B checkpoint.

Usage:
  python3 scripts/convert_mlx_bf16_to_fp16.py --src ~/Models/Qwen3.6-35B-A3B-4bit --dst ~/Models/Qwen3.6-35B-A3B-4bit-fp16
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time


def convert_dir(src: str, dst: str) -> dict:
    import mlx.core as mx

    t0 = time.perf_counter()
    os.makedirs(dst, exist_ok=True)
    for fname in os.listdir(src):
        sp = os.path.join(src, fname)
        dp = os.path.join(dst, fname)
        if fname.endswith(".safetensors"):
            continue
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)
        elif os.path.isdir(sp) and not fname.startswith("."):
            if os.path.exists(dp):
                shutil.rmtree(dp)
            shutil.copytree(sp, dp)

    cfg_path = os.path.join(dst, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        for key in ("dtype", "torch_dtype"):
            if cfg.get(key) == "bfloat16":
                cfg[key] = "float16"
        if isinstance(cfg.get("text_config"), dict):
            for key in ("dtype", "torch_dtype"):
                if cfg["text_config"].get(key) == "bfloat16":
                    cfg["text_config"][key] = "float16"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    cast_count = 0
    keep_count = 0
    overflow_tensors: list[tuple[str, float]] = []
    for sp in shards:
        dp = os.path.join(dst, os.path.basename(sp))
        weights, meta = mx.load(sp, return_metadata=True)
        out_w = {}
        for k, v in weights.items():
            if v.dtype == mx.bfloat16:
                f32 = v.astype(mx.float32)
                max_abs = float(mx.max(mx.abs(f32)).item())
                if max_abs > 65000.0:
                    overflow_tensors.append((k, round(max_abs, 1)))
                    f32 = mx.clip(f32, -65504.0, 65504.0)
                out_w[k] = f32.astype(mx.float16)
                cast_count += 1
            else:
                out_w[k] = v
                keep_count += 1
        mx.save_safetensors(dp, out_w, metadata=meta or {})
        del weights, out_w
        mx.clear_cache()

    dt = time.perf_counter() - t0
    summary = {
        "src": src,
        "dst": dst,
        "shards": len(shards),
        "cast_bf16_to_fp16": cast_count,
        "kept_as_is": keep_count,
        "overflow_clamped": overflow_tensors[:10],
        "duration_s": round(dt, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Cast MLX bfloat16 safetensors weights/scales to float16 for Apple M1 (Apple7).")
    ap.add_argument("--src", required=True, help="Source MLX model directory")
    ap.add_argument("--dst", required=True, help="Destination FP16 MLX model directory")
    args = ap.parse_args()
    convert_dir(args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
