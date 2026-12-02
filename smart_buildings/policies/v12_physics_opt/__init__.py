"""Chính sách tối ưu vật lý `v12_physics_opt` trên nền `v10_energy_mpc` (`0.00964`)."""

from .policy import DEFAULT_V12_PARAMS, V12_PARAM_BOUNDS, PhysicsOptMPCV12Policy

__all__ = [
    "DEFAULT_V12_PARAMS",
    "V12_PARAM_BOUNDS",
    "PhysicsOptMPCV12Policy",
]
