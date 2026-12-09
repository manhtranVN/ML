"""Bộ điều khiển `v19_unified_physics_mpc` (M3 Revert + Cooling P-Sweep + Unified Cold-Heat & Chiller-ON Cool Pulse, Pure NumPy)."""

from .policy import (
    DEFAULT_V19_PARAMS,
    V19_PARAM_BOUNDS,
    UnifiedPhysicsMPCV19Policy,
)

__all__ = [
    "DEFAULT_V19_PARAMS",
    "V19_PARAM_BOUNDS",
    "UnifiedPhysicsMPCV19Policy",
]
