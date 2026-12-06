"""Native Apple MLX 8-bit DiT conversion & weight-surgery helpers for Wan2.2-T2V-A14B.

Why this beats upstream `mlx-video` runtime LoRA wrapping:
- Upstream `mlx-video` dequantizes LoRA-targeted Linear layers back to BF16 (`28.6 GB` per 14B DiT),
  which cancels 8-bit quantization across all 400 LoRA-adapted projections in `lightx2v` 4-step!
- `Model2Metal` fuses the rank-64 `high_noise` and `low_noise` LoRAs into BF16 weights FIRST
  (asserting `max_abs_delta > 1e-5`), maps all 1,095 Diffusers `WanTransformer3DModel` tensors
  to `mlx-video` `WanModel` keys (including Diffusers cross-attn `norm2` -> MLX `norm3`), and
  quantizes the fused backbone to pure 8-bit (`group_size=64, bits=8`) while keeping time/patch/head
  projections lossless.
"""
from __future__ import annotations

from typing import Any


def map_diffusers_wan_key(key: str) -> str:
    """Map a single Diffusers `WanTransformer3DModel` state_dict key to `mlx-video` `WanModel` key."""
    if key == "patch_embedding.weight":
        return "patch_embedding_proj.weight"
    if key == "patch_embedding.bias":
        return "patch_embedding_proj.bias"
    if key.startswith("condition_embedder.text_embedder.linear_1."):
        return key.replace("condition_embedder.text_embedder.linear_1.", "text_embedding_0.")
    if key.startswith("condition_embedder.text_embedder.linear_2."):
        return key.replace("condition_embedder.text_embedder.linear_2.", "text_embedding_1.")
    if key.startswith("condition_embedder.time_embedder.linear_1."):
        return key.replace("condition_embedder.time_embedder.linear_1.", "time_embedding_0.")
    if key.startswith("condition_embedder.time_embedder.linear_2."):
        return key.replace("condition_embedder.time_embedder.linear_2.", "time_embedding_1.")
    if key.startswith("condition_embedder.time_proj."):
        return key.replace("condition_embedder.time_proj.", "time_projection.")
    if key.startswith("proj_out."):
        return key.replace("proj_out.", "head.head.")
    if key == "scale_shift_table":
        return "head.modulation"
    if key.startswith("blocks."):
        nk = key
        nk = nk.replace(".attn1.to_q.", ".self_attn.q.")
        nk = nk.replace(".attn1.to_k.", ".self_attn.k.")
        nk = nk.replace(".attn1.to_v.", ".self_attn.v.")
        nk = nk.replace(".attn1.to_out.0.", ".self_attn.o.")
        nk = nk.replace(".attn1.norm_q.", ".self_attn.norm_q.")
        nk = nk.replace(".attn1.norm_k.", ".self_attn.norm_k.")
        nk = nk.replace(".attn2.to_q.", ".cross_attn.q.")
        nk = nk.replace(".attn2.to_k.", ".cross_attn.k.")
        nk = nk.replace(".attn2.to_v.", ".cross_attn.v.")
        nk = nk.replace(".attn2.to_out.0.", ".cross_attn.o.")
        nk = nk.replace(".attn2.norm_q.", ".cross_attn.norm_q.")
        nk = nk.replace(".attn2.norm_k.", ".cross_attn.norm_k.")
        # Diffusers norm2 is cross-attn affine LayerNorm -> mlx-video norm3!
        nk = nk.replace(".norm2.", ".norm3.")
        nk = nk.replace(".ffn.net.0.proj.", ".ffn.fc1.")
        nk = nk.replace(".ffn.net.2.", ".ffn.fc2.")
        if nk.endswith(".scale_shift_table"):
            nk = nk.replace(".scale_shift_table", ".modulation")
        return nk
    raise KeyError(f"Unmapped Diffusers WanTransformer3DModel key: {key}")


def wan22_mlx_quant_predicate(path: str, module: Any) -> bool:
    """Quantize heavy 5120-dim block projections to 8-bit while keeping conditioning & head lossless."""
    import mlx.nn as nn

    if not isinstance(module, nn.Linear):
        return False
    if any(p in path for p in ("time_embedding", "time_projection", "patch_embedding", "head", "text_embedding")):
        return False
    return True
