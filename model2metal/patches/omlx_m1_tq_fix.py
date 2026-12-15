"""Apple M1 (Apple7 / applegpu_g13*) runtime patch for oMLX 0.8.6rc2 TurboQuant KV cache.

Root cause discovered in Model2Metal E-009 (2026-12-14):
- In stock `mlx_vlm/turboquant.py`, `_fused_mse_decode_kernel` launches the 1-pass Metal
  decode kernel with `threadgroup=(1024, 1, 1)` whenever `total_tokens <= 2048`.
- On Apple M1 family GPUs (`applegpu_g13*`, Apple7) with `head_dim >= 256` (e.g. Gemma-4-26B-A4B),
  register pressure caps `maxTotalThreadsPerThreadgroup` at 640, causing a 100% Metal command
  buffer failure (`Thread group size (1024) > max (640)`) on all <=2K TurboQuant requests.
- Routing `dim >= 256` on `g13` GPUs to the existing 2-pass TurboQuant decode kernel resolves
  the crash completely with bit-accurate math (`Q=3/3`, zero swap) and unlocks +35% to +41.5%
  long-context decode throughput on M1 Max 64GB (`TG@32K = 49.4`, `TG@64K = 40.2 tok/s`).
"""
from __future__ import annotations


def patch_omlx_m1_turboquant(force: bool = False) -> bool:
    """Route dim>=256 TurboQuant 1-pass decode to the 2-pass kernel on Apple7 (g13) GPUs."""
    import mlx.core as mx

    dev_info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    arch = str(dev_info.get("architecture", "")).lower()
    if not force and "g13" not in arch:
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
