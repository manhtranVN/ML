"""Bộ điều khiển `v18_multiday_physics_mpc` (Multi-Day Cold-Soak + Synchronized MIN_DAMPER Pulse + Exact KKT + Regime-Aware Cooling, Pure NumPy)."""

from .policy import (
    DEFAULT_V18_PARAMS,
    V18_PARAM_BOUNDS,
    MultidayPhysicsMPCV18Policy,
)

__all__ = [
    "DEFAULT_V18_PARAMS",
    "V18_PARAM_BOUNDS",
    "MultidayPhysicsMPCV18Policy",
]
