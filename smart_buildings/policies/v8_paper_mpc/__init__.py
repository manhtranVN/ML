"""Gói điều khiển v8_paper_mpc — nâng cấp từ các bài báo MPC/System-ID trên nền v7_clean."""

from .constants import DEFAULT_V8_PARAMS, V8_PARAM_BOUNDS
from .policy import PaperEconomicMPCV8Policy

__all__ = [
    "PaperEconomicMPCV8Policy",
    "DEFAULT_V8_PARAMS",
    "V8_PARAM_BOUNDS",
]
