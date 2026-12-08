"""Apple Silicon runtime patch for oMLX 0.8.6rc1 `kv_roll.reserve_append_room`.

Root cause discovered in Model2Metal E-002 (2026-12-08):
- `omlx/patches/mlx_lm_mtp/fused_batch.py` calls `reserve_append_room(row.prompt_cache)`
  on EVERY speculative verification cycle.
- In stock oMLX 0.8.6rc1 (`omlx/patches/kv_roll.py`), `reserve_append_room` never checks
  whether `keys.shape[2]` / `values.shape[2]` already covers `offset + step` (or `capacity`),
  unconditionally slicing and running `mx.concatenate([rows, spare], axis=2)` across every
  KVCache layer on every decode cycle.
- At 64K context on Gemma-4-26B-A4B, this redundant full-KV reallocation caused a -28%
  decode regression (122.3 -> 88.0 tok/s). Adding the O(1) capacity guard restores and
  surpasses 0.8.5 throughput (88.0 -> 151.0 tok/s, +71.6% vs stock 0.8.6rc1) with
  bit-identical mathematical output.
"""
from __future__ import annotations


def patch_omlx_kv_roll_reserve_room() -> bool:
    """Install the O(1) capacity guard on `omlx.patches.kv_roll.reserve_append_room`."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from omlx.patches import kv_roll
    from omlx.patches.mlx_lm_mtp import fused_batch

    if getattr(kv_roll.reserve_append_room, "_m2m_guarded", False):
        return False

    def _guarded_reserve_append_room(caches) -> None:
        for c in caches:
            if type(c) is not KVCache:
                _guarded_reserve_append_room(getattr(c, "caches", ()))
                continue
            length = c.offset
            needed = length + c.step
            keys = getattr(c, "keys", None)
            values = getattr(c, "values", None)
            if keys is None or values is None:
                continue
            if keys.shape[2] >= needed and values.shape[2] >= needed:
                continue
            capacity = kv_roll._ladder_capacity(needed, c.step)
            for name in ("keys", "values"):
                arr = getattr(c, name)
                if arr.shape[2] >= capacity:
                    continue
                rows = arr[..., :length, :]
                shape = (*rows.shape[:2], capacity - length, rows.shape[3])
                spare = mx.broadcast_to(mx.zeros((1, 1, 1, 1), rows.dtype), shape)
                setattr(c, name, mx.concatenate([rows, spare], axis=2))

    _guarded_reserve_append_room._m2m_guarded = True  # type: ignore[attr-defined]
    kv_roll.reserve_append_room = _guarded_reserve_append_room
    fused_batch.reserve_append_room = _guarded_reserve_append_room
    return True
