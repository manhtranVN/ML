"""Hằng số vật lý, bảng giá điện TOU (ngày thường/cuối tuần), phát thải carbon và tham số `v10_energy_mpc`.

Trách nhiệm của module này:
- Cung cấp hằng số vật lý của VAV/AHU/HWS và bình chứa Boiler từ simulator.
- Cung cấp bảng giá điện TOU theo giờ cho cả ngày thường & cuối tuần (`dow >= 5`)
  cùng hệ số phát thải carbon để hàm `fuel_weights(hour, n_ahu, dow)` phản ánh đúng chi phí biên thực.
- Định nghĩa `DEFAULT_V10_PARAMS` với các công tắc có thể bật/tắt độc lập từng cơ chế
  tiết kiệm năng lượng/carbon (Boiler Drain, Free Cooling, TOU Pre-cool, Idle Pulse, KKT Horizon).
"""

import math
import re
from typing import Any, Mapping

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

BOILER_TANK_CAP_JK = 6.27e6
BOILER_UA_WK = 7.3
PUMP_KV_MAX = 0.108
PUMP_EFF = 0.98

WEEKDAY_PRICE_CENTS_KWH: tuple[int, ...] = (
    16, 16, 16, 16, 16, 16,
    18, 18, 18, 18, 18, 18,
    20, 20, 20, 20, 20, 20, 20,
    16, 16, 16, 16, 16,
)
WEEKEND_PRICE_CENTS_KWH: tuple[int, ...] = (16,) * 24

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

DEFAULT_V10_PARAMS: dict[str, float] = {
    # Nền v8_paper_mpc giữ nguyên an toàn
    "margin_lo_base": 0.02,
    "margin_hi_base": 0.02,
    "k_unc_margin": 0.04,
    "gamma_heat": 0.94,
    "gamma_cool": 0.94,
    "ki_zone": 0.08,
    "huber_innov_clip": 1.20,
    "precond_heat_rate": 20.0,
    "precond_cool_rate": 18.0,
    "precond_max_lead_hr": 1.25,
    "precond_lag_hr": 0.17,
    "ig_pre_cool": 0.35,
    "ig_drift_jump": 0.35,
    "kkt_term_mult": 1.00,
    "hws_dp_floor": 0.03,
    "hws_harv_frac": 0.75,
    "hws_boiler_boost_v_thr": 0.50,
    "hws_ashp_boost_v_thr": 0.65,
    "unocc_heat_guard": 30.0,
    "unocc_cool_guard": 22.0,
    # [Cơ chế A] Boiler Demand-Matched Setpoint & Xả bình cuối ngày (Giữ lại — thắng -0.182% Check 2 Mean)
    "hws_drain_enable": 1.0,
    "hws_drain_horizon_hr": 1.00,
    "hws_boiler_v_target": 0.86,
    "hws_drain_reserve_frac": 1.10,
    # [Cơ chế B] Đã loại bỏ qua ablation (B1: 0.000%, B2: +0.065% -> trả B1 về v8 & tắt B2)
    "free_cool_shift_max_k": 0.60,
    "free_cool_oat_gap_k": 3.50,
    "tou_precool_max_k": 0.0,
    "tou_precool_start_hr": 10.50,
    # [Cơ chế C] Đã loại bỏ qua ablation (+0.051%, denver_7 +2.653% -> tắt)
    "pulse_max_k": 0.0,
    "pulse_idle_thr": 0.30,
    # [Cơ chế D] Giữ giá điện cuối tuần chính xác, hoàn nguyên cửa sổ KKT = 8.0 để không suy giảm atlanta_2
    "kkt_max_steps": 8.0,
}

V10_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "margin_lo_base": (0.0, 0.25),
    "margin_hi_base": (0.0, 0.25),
    "k_unc_margin": (0.0, 0.35),
    "gamma_heat": (0.60, 1.00),
    "gamma_cool": (0.60, 1.00),
    "ki_zone": (0.0, 0.25),
    "huber_innov_clip": (0.40, 3.00),
    "precond_heat_rate": (6.0, 28.0),
    "precond_cool_rate": (6.0, 26.0),
    "precond_max_lead_hr": (0.50, 2.00),
    "precond_lag_hr": (0.08, 0.28),
    "ig_pre_cool": (0.0, 0.70),
    "ig_drift_jump": (0.0, 0.60),
    "kkt_term_mult": (0.0, 1.80),
    "hws_dp_floor": (0.02, 0.30),
    "hws_harv_frac": (0.40, 1.00),
    "hws_boiler_boost_v_thr": (0.30, 0.80),
    "hws_ashp_boost_v_thr": (0.40, 0.90),
    "unocc_heat_guard": (10.0, 38.0),
    "unocc_cool_guard": (6.0, 30.0),
    "hws_drain_enable": (0.0, 1.0),
    "hws_drain_horizon_hr": (0.0, 2.0),
    "hws_boiler_v_target": (0.50, 0.96),
    "hws_drain_reserve_frac": (0.70, 1.80),
    "free_cool_shift_max_k": (0.0, 2.20),
    "free_cool_oat_gap_k": (1.50, 4.50),
    "tou_precool_max_k": (0.0, 2.20),
    "tou_precool_start_hr": (9.00, 11.75),
    "pulse_max_k": (0.0, 2.00),
    "pulse_idle_thr": (0.15, 0.70),
    "kkt_max_steps": (8.0, 24.0),
}


def numeric_suffix(name: str) -> int:
    """Trích xuất hậu tố số ở cuối tên thiết bị (ví dụ 'AHU_2' -> 2)."""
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


def fuel_weights(hour: float, n_ahu: int, dow: int = 0) -> tuple[float, float]:
    """Tính trọng số phạt trên mỗi Watt điện và gas tại `(hour, dow)` theo công thức reward."""
    h = int(hour) % 24
    k_ahu = max(n_ahu, 1)
    price_table = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
    p_e = price_table[h] / 100.0 / 1000.0
    c_e = CARBON_ELEC_G_KWH[h] / 1.0e6
    mc = C_ELEC_PER_AHU * k_ahu * p_e + C_GAS_PER_AHU * k_ahu * GAS_PRICE_USD_PER_WH
    mb = C_ELEC_PER_AHU * k_ahu * c_e + C_GAS_PER_AHU * k_ahu * GAS_CARBON_KG_PER_WH
    w_elec = 0.2 * (p_e / max(mc, 1e-12)) + 0.2 * (c_e / max(mb, 1e-12))
    w_gas = 0.2 * (GAS_PRICE_USD_PER_WH / max(mc, 1e-12)) + 0.2 * (
        GAS_CARBON_KG_PER_WH / max(mb, 1e-12)
    )
    return w_elec, w_gas
