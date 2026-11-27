"""Hằng số vật lý, bảng giá/carbon và hàm tiện ích dùng chung cho bộ điều khiển v7_clean.

Trách nhiệm của module này:
- Cung cấp các hằng số vật lý của bộ mô phỏng VAV/AHU/HWS (tỷ trọng không khí, nhiệt dung, COP...).
- Cung cấp bảng giá điện theo giờ (TOU) và hệ số phát thải carbon để tối ưu kinh tế (Economic MPC).
- Định nghĩa tham số mặc định `DEFAULT_V7_PARAMS` và các hàm chuẩn hóa action `[-1, 1]`.
"""

import math
import re
from typing import Any, Mapping

# Hằng số vật lý khớp với bộ mô phỏng VAV / AHU / HWS
AIR_DENSITY = 1.2  # kg/m^3
AIR_HEAT_CAPACITY = 1006.0  # J/(kg*K)
AIR_CP_VOL = AIR_DENSITY * AIR_HEAT_CAPACITY  # 1207.2 W*s/(m^3*K)
DEFAULT_C_W_MAX = 561.0  # 0.108 * sqrt(20) / 3600 * 1000 * 4180 W/K

MIN_STATIC_PRESSURE_PA = 200.0
DESIGN_STATIC_PRESSURE_PA = 2000.0
ECON_K_PER_PA = 0.00322
MAX_RECIRCULATION = 0.7
MIN_DAMPER = 0.1
MAX_DISCHARGE_TEMP_K = 308.15
Q_NOISE_FLOOR_W = 50.0
CHILLER_COP = 3.5
FAN_EFF = 0.9

# Bảng giá điện theo giờ (cents/kWh) và hệ số carbon (gCO2/kWh) của cuộc thi
WEEKDAY_PRICE_CENTS_KWH: tuple[int, ...] = (
    16, 16, 16, 16, 16, 16,
    18, 18, 18, 18, 18, 18,
    20, 20, 20, 20, 20, 20, 20,
    16, 16, 16, 16, 16,
)
CARBON_ELEC_G_KWH: tuple[float, ...] = (
    88.2, 87.8, 87.9, 87.8, 88.0, 88.2,
    89.7, 94.0, 98.9, 100.8, 101.4, 101.8,
    102.6, 103.4, 104.1, 104.7, 102.1, 97.0, 93.6,
    92.5, 91.7, 90.7, 89.8, 89.0,
)
C_ELEC_PER_AHU = 80_000.0
C_GAS_PER_AHU = 205_000.0
GAS_PRICE_USD_PER_WH = 7.50 / 293.07107 / 1000.0
GAS_CARBON_KG_PER_WH = 53.12 / 293.07107 / 1000.0

# Tham số mặc định v7_clean: kế thừa độ ổn định của v5_physics (0.00981)
# kết hợp với nâng cấp Kalman-6 + tối ưu AHU 1D của v6 và sửa 4 lỗi hồi quy trên hidden test.
DEFAULT_V7_PARAMS: dict[str, float] = {
    "margin_lo_base": 0.02,
    "margin_hi_base": 0.02,
    "k_unc_margin": 0.04,
    "gamma_heat": 0.94,
    "gamma_cool": 0.94,
    "ki_zone": 0.08,
    "precond_heat_rate": 20.0,
    "precond_cool_rate": 18.0,
    "precond_max_lead_hr": 1.25,
    "precond_lag_hr": 0.17,
    "ig_pre_cool": 0.35,
    "ig_drift_jump": 0.35,
    "kkt_term_mult": 0.90,
    "hws_bump_v_thr": 0.65,
    "unocc_heat_guard": 30.0,
    "unocc_cool_guard": 22.0,
}

V7_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "margin_lo_base": (0.0, 0.25),
    "margin_hi_base": (0.0, 0.25),
    "k_unc_margin": (0.0, 0.35),
    "gamma_heat": (0.60, 1.00),
    "gamma_cool": (0.60, 1.00),
    "ki_zone": (0.0, 0.25),
    "precond_heat_rate": (6.0, 28.0),
    "precond_cool_rate": (6.0, 26.0),
    "precond_max_lead_hr": (0.50, 2.00),
    "precond_lag_hr": (0.08, 0.28),
    "ig_pre_cool": (0.0, 0.70),
    "ig_drift_jump": (0.0, 0.60),
    "kkt_term_mult": (0.0, 1.80),
    "hws_bump_v_thr": (0.35, 0.90),
    "unocc_heat_guard": (10.0, 38.0),
    "unocc_cool_guard": (6.0, 30.0),
}


def numeric_suffix(name: str) -> int:
    """Trích xuất hậu tố số ở cuối tên thiết bị (ví dụ 'AHU_2' -> 2) để sắp xếp đúng thứ tự."""
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else 0


def find_bounds(
    act_norm: Mapping[str, Any],
    substrings: tuple[str, ...],
    default: tuple[float, float],
) -> tuple[float, float]:
    """Tìm khoảng giá trị vật lý [min, max] của một kênh điều khiển trong metadata."""
    for substr in substrings:
        if substr in act_norm:
            entry = act_norm[substr]
            return (
                float(entry.get("min_native_value", default[0])),
                float(entry.get("max_native_value", default[1])),
            )
        for key, entry in act_norm.items():
            if substr in key:
                return (
                    float(entry.get("min_native_value", default[0])),
                    float(entry.get("max_native_value", default[1])),
                )
    return default


def normalize_to_action(value: float, lo: float, hi: float) -> float:
    """Ánh xạ giá trị vật lý `value` trong [lo, hi] về khoảng chuẩn hóa [-1.0, 1.0]."""
    span = hi - lo
    if span <= 1e-9:
        return 0.0
    norm = 2.0 * (value - lo) / span - 1.0
    return min(1.0, max(-1.0, float(norm)))


def fuel_weights(hour: float, n_ahu: int) -> tuple[float, float]:
    """Tính trọng số phạt trên mỗi Watt điện và gas tại giờ `hour` theo công thức reward cuộc thi."""
    h = int(hour) % 24
    k_ahu = max(n_ahu, 1)
    p_e = WEEKDAY_PRICE_CENTS_KWH[h] / 100.0 / 1000.0
    c_e = CARBON_ELEC_G_KWH[h] / 1.0e6
    mc = C_ELEC_PER_AHU * k_ahu * p_e + C_GAS_PER_AHU * k_ahu * GAS_PRICE_USD_PER_WH
    mb = C_ELEC_PER_AHU * k_ahu * c_e + C_GAS_PER_AHU * k_ahu * GAS_CARBON_KG_PER_WH
    w_elec = 0.2 * (p_e / max(mc, 1e-12)) + 0.2 * (c_e / max(mb, 1e-12))
    w_gas = 0.2 * (GAS_PRICE_USD_PER_WH / max(mc, 1e-12)) + 0.2 * (
        GAS_CARBON_KG_PER_WH / max(mb, 1e-12)
    )
    return w_elec, w_gas
