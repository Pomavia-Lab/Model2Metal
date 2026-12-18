"""Apple M1/M2 (Apple7 g13 & Apple8 g14) runtime patch for oMLX 0.8.6rc2 TurboQuant KV cache.

Root cause discovered in Model2Metal E-009 (M1 Max, 2026-12-14) and confirmed on Apple8 in E-010 (M2 Max, 2026-12-15):
- In stock `mlx_vlm/turboquant.py`, `_fused_mse_decode_kernel` launches the 1-pass Metal
  decode kernel with `threadgroup=(1024, 1, 1)` whenever `total_tokens <= 2048`.
- On Apple M1 (`applegpu_g13*`, Apple7) and M2 (`applegpu_g14*`, Apple8) GPUs with `head_dim >= 256`
  (e.g. Gemma-4-26B-A4B), register pressure caps `maxTotalThreadsPerThreadgroup` at 640, causing a
  100% Metal command buffer failure (`Thread group size (1024) > max (640)`) on <=2K TurboQuant requests.
- Routing `dim >= 256` on `g13`/`g14` GPUs to the existing 2-pass TurboQuant decode kernel resolves
  the crash completely with bit-accurate math (`Q=3/3`, zero swap) and unlocks +35% to +41.5%
  long-context decode on M1 Max 64GB (`TG@64K = 40.2`) and `TG@64K = 60.3 tok/s` on M2 Max 32GB.
"""
from __future__ import annotations


def patch_omlx_m1_turboquant(force: bool = False) -> bool:
    """Route dim>=256 TurboQuant 1-pass decode to the 2-pass kernel on Apple7 (g13) & Apple8 (g14) GPUs."""
    import mlx.core as mx

    dev_info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    arch = str(dev_info.get("architecture", "")).lower()
    if not force and not any(g in arch for g in ("g13", "g14")):
        return False

    import mlx_vlm.turboquant as _tq

    orig = getattr(_tq, "_fused_mse_decode_kernel", None)
    if orig is None or getattr(orig, "_m2m_m1_tq_patched", False):
        return False

    def _m1_safe_1pass(key_bits: int, val_bits: int, dim: int):
        if dim >= 256:
            return None
        return orig(key_bits, val_bits, dim)

    _m1_safe_1pass._m2m_m1_tq_patched = True  # type: ignore[attr-defined]
    _tq._fused_mse_decode_kernel = _m1_safe_1pass
    return True
