"""Reusable Apple Silicon MPS/MLX optimization patches."""

from model2metal.patches.minimax_h3_mps import enable_two_stage_mps_offload
from model2metal.patches.omlx_kv_roll_fix import patch_omlx_kv_roll_reserve_room

__all__ = ["enable_two_stage_mps_offload", "patch_omlx_kv_roll_reserve_room"]

