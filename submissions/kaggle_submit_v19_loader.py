"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v19_unified_physics_mpc`.

TỰ ĐỘNG SINH từ `v10..v19` + trọng số ML/WM qua
`python submissions/build_v19_submit.py`. Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy < 12ms/step).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server


# ==============================================================================
# [1/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/constants.py
# ==============================================================================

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
    "precond_lag_hr": 0.08,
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
    "precond_lag_hr": (0.04, 0.28),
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


# ==============================================================================
# [2/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/schedule.py
# ==============================================================================

def cyclic_angle(sin_val: float, cos_val: float) -> float:
    """Tính góc pha trong đoạn [0, 2*pi) từ cặp giá trị (sin, cos)."""
    angle = math.atan2(sin_val, cos_val)
    return angle + 2.0 * math.pi if angle < 0.0 else angle


def decode_time(
    obs: np.ndarray,
    hod_sin_idx: int,
    hod_cos_idx: int,
    dow_sin_idx: int,
    dow_cos_idx: int,
) -> tuple[float, int]:
    """Giải mã `(hour, dow)` từ observation."""
    if hod_sin_idx >= 0 and hod_cos_idx >= 0:
        s, c = float(obs[hod_sin_idx]), float(obs[hod_cos_idx])
        hour = (
            24.0 * cyclic_angle(s, c) / (2.0 * math.pi)
            if math.isfinite(s) and math.isfinite(c)
            else 12.0
        )
    else:
        hour = 12.0

    if dow_sin_idx >= 0 and dow_cos_idx >= 0:
        s, c = float(obs[dow_sin_idx]), float(obs[dow_cos_idx])
        dow = (
            int(round(7.0 * cyclic_angle(s, c) / (2.0 * math.pi))) % 7
            if math.isfinite(s) and math.isfinite(c)
            else 0
        )
    else:
        dow = 0
    return hour, dow


class ScheduleTracker:
    """Theo dõi trạng thái có người theo ngày và chọn chế độ điều khiển."""

    def __init__(
        self,
        morning_start_hour: int,
        evening_start_hour: int,
        comfort_now_idx: int,
        comfort_soon_idx: int,
        num_occupants_idx: int,
    ) -> None:
        self.morning_start_hour = morning_start_hour
        self.evening_start_hour = evening_start_hour
        self.comfort_now_idx = comfort_now_idx
        self.comfort_soon_idx = comfort_soon_idx
        self.num_occupants_idx = num_occupants_idx

        self.min_occ_seen: float | None = None
        self.last_dow: int = -1
        self.last_hour: float = -1.0
        self.seen_occ_today: bool = False
        self.cm_steps_today: int = 0

    def detect_occupancy(
        self, obs: np.ndarray, hour: float, dow: int, n_total_zones: int
    ) -> tuple[bool, bool, bool]:
        """Trả về `(is_occupied, comfort_soon, comfort_mode_raw)`."""
        if self.comfort_now_idx >= 0 and math.isfinite(float(obs[self.comfort_now_idx])):
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            comfort_now = (dow < 5) and (self.morning_start_hour <= hour < self.evening_start_hour)

        if self.comfort_soon_idx >= 0 and math.isfinite(float(obs[self.comfort_soon_idx])):
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5
        else:
            comfort_soon = False

        if dow != self.last_dow or (self.last_hour >= 0.0 and hour < self.last_hour - 12.0):
            self.seen_occ_today = False
            self.cm_steps_today = 0
        self.last_dow = dow
        self.last_hour = hour

        has_occ = False
        if self.num_occupants_idx >= 0:
            occ_val = float(obs[self.num_occupants_idx])
            if math.isfinite(occ_val):
                if self.min_occ_seen is None or occ_val < self.min_occ_seen:
                    self.min_occ_seen = occ_val
                occ_zero = 0.0 if self.min_occ_seen is None else min(0.0, self.min_occ_seen)
                has_occ = occ_val > (occ_zero + 1e-4)

        if comfort_now and has_occ:
            self.seen_occ_today = True
        self.cm_steps_today = (self.cm_steps_today + 1) if comfort_now else 0

        if comfort_now and hour >= float(self.evening_start_hour) - (1.0 / 12.0) - 1e-3:
            return False, False, comfort_now
        if not comfort_now:
            return False, comfort_soon, comfort_now

        hol_steps = 3 if n_total_zones >= 25 else 4
        if not has_occ and not self.seen_occ_today and self.cm_steps_today >= hol_steps:
            return False, False, comfort_now

        if not has_occ and self.seen_occ_today and hour >= 13.0:
            return False, False, comfort_now

        return True, comfort_soon, comfort_now

    def select_regime(
        self,
        is_occupied: bool,
        comfort_soon: bool,
        hour: float,
        dow: int,
        all_t_hat: Sequence[float],
        comfort_lo: float,
        comfort_hi: float,
        params: Mapping[str, float],
    ) -> tuple[str, float]:
        """Xác định chế độ (`occupied`, `precond`, `unoccupied`) và thời gian dẫn trước `lead_hr`."""
        tts = float(self.morning_start_hour) - hour
        lag_hr = params["precond_lag_hr"]
        if is_occupied:
            return "occupied", 0.0
        if comfort_soon:
            return "precond", max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
        if dow < 5 and 1.0 < tts <= params["precond_max_lead_hr"]:
            req_heat_hr = max(
                (max(0.0, comfort_lo + 0.08 - th) / max(params["precond_heat_rate"], 0.5) for th in all_t_hat),
                default=0.0,
            )
            req_cool_hr = max(
                (max(0.0, th - (comfort_hi - 0.08)) / max(params["precond_cool_rate"], 0.5) for th in all_t_hat),
                default=0.0,
            )
            if max(req_heat_hr, req_cool_hr) > 1.0:
                return "precond", max(0.0, tts - lag_hr)
        return "unoccupied", 0.0


# ==============================================================================
# [3/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/thermal_id.py
# ==============================================================================

class ZoneThermalModel:
    """Bộ lọc Kalman-6 có Huber outlier rejection và trạng thái điều khiển cho một VAV zone."""

    def __init__(self, zone_meta: dict[str, Any]) -> None:
        self.vav_id: str = zone_meta["vav_id"]
        self.zt_idx: int = int(zone_meta["zt_idx"])
        self.flow_sp_idx: int = int(zone_meta["flow_sp_idx"])
        self.damper_idx: int | None = zone_meta["damper_idx"]
        self.reheat_idx: int | None = zone_meta["reheat_idx"]

        self.v_max: float = 2.0
        # [b_z, a_wall, a_slab, c_out, d_0, d_ig]
        self.theta = np.array([0.40, 0.35, 0.05, 0.015, 0.0, 0.05], dtype=np.float64)
        self.P = np.diag([0.50, 0.25, 0.10, 0.02, 0.30, 0.10]).astype(np.float64)

        self.t_obs_prev: float | None = None
        self.t_wall_prev: float | None = None
        self.t_slab_prev: float | None = None
        self.u_prev1: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.u_prev2: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.cm_prev1: float = 0.0
        self.cm_prev2: float = 0.0
        self.oat_prev1: float = 295.0
        self.oat_prev2: float = 295.0

        self.last_flow: float = 0.0
        self.int_k: float = 0.0

    def _smith_predict(self, t_obs: float, t_wall: float, t_slab: float) -> float:
        """Dự đoán nhiệt độ `t_hat` sau 1 bước trễ đo đạc nhờ hành động vừa phát `u_prev1`."""
        ca1, t_sa1, q_rh1, on1 = self.u_prev1
        th = self.theta
        b_kw = float(th[0]) / 1000.0
        drift = (
            float(th[1]) * (t_wall - t_obs)
            + float(th[2]) * (t_slab - t_obs)
            + float(th[3]) * (self.oat_prev1 - t_obs)
            + float(th[4])
            + float(th[5]) * self.cm_prev1
        )
        if on1:
            t_hat = (t_obs + drift + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
        else:
            t_hat = t_obs + drift
        return min(max(t_hat, t_obs - 6.0), t_obs + 6.0)

    def update_and_predict(
        self,
        step_idx: int,
        t_obs: float,
        t_out: float,
        cm_f: float,
        huber_clip: float = 1.20,
    ) -> tuple[float, float, float, float]:
        """Cập nhật Kalman-6 với Huber clipping và trả về `(t_hat, t_wall_k, t_slab_k, sigma_z)`."""
        if step_idx == 0 or self.t_obs_prev is None:
            self.t_obs_prev = t_obs
            self.t_wall_prev = t_obs
            self.t_slab_prev = t_obs
            t_hat = t_obs
            t_wall_k = t_obs
            t_slab_k = t_obs
        elif step_idx == 1:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat
        else:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            ca2, t_sa2, q_rh2, on2 = self.u_prev2
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            tp = self.t_obs_prev
            phi = np.array(
                [
                    q_exact_kw,
                    self.t_wall_prev - tp,
                    self.t_slab_prev - tp,
                    self.oat_prev2 - tp,
                    1.0,
                    self.cm_prev2,
                ],
                dtype=np.float64,
            )

            p_cov = self.P.copy()
            p_cov[0, 0] += 3e-4 if abs(q_exact_kw) > 0.3 else 1e-6
            p_cov[1, 1] += 1e-4
            p_cov[2, 2] += 3e-5
            p_cov[3, 3] += 2e-5
            p_cov[4, 4] += 0.008
            p_cov[5, 5] += 2e-4 if self.cm_prev2 > 0.5 else 1e-6

            innov = (t_obs - tp) - float(phi @ self.theta)
            innov_eff = min(max(innov, -huber_clip), huber_clip)

            s_cov = float(phi @ p_cov @ phi) + 0.015
            k_gain = (p_cov @ phi) / s_cov
            th = self.theta + k_gain * innov_eff
            th[0] = min(max(float(th[0]), 0.04), 2.50)
            th[1] = min(max(float(th[1]), 0.0), 0.85)
            th[2] = min(max(float(th[2]), 0.0), 0.45)
            th[3] = min(max(float(th[3]), 0.0), 0.25)
            th[4] = min(max(float(th[4]), -2.5), 2.5)
            th[5] = min(max(float(th[5]), 0.0), 2.0)

            p_cov = p_cov - np.outer(k_gain, phi @ p_cov)
            p_cov = 0.5 * (p_cov + p_cov.T)
            for i in range(6):
                p_cov[i, i] = min(max(float(p_cov[i, i]), 1e-6), 4.0)

            self.theta = th
            self.P = p_cov
            self.t_wall_prev = 0.88 * self.t_wall_prev + 0.12 * t_obs
            self.t_slab_prev = 0.98 * self.t_slab_prev + 0.02 * t_obs
            self.t_obs_prev = t_obs

            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat

        phi_p = np.array(
            [0.0, t_wall_k - t_hat, t_slab_k - t_hat, t_out - t_hat, 1.0, cm_f],
            dtype=np.float64,
        )
        pred_var = max(0.0, float(phi_p @ self.P @ phi_p))
        sigma_z = min(max(math.sqrt(pred_var + 0.01), 0.05), 0.80)

        self.cm_prev2 = self.cm_prev1
        self.cm_prev1 = cm_f
        self.oat_prev2 = self.oat_prev1
        self.oat_prev1 = t_out
        return t_hat, t_wall_k, t_slab_k, sigma_z

    def predict_free_next(
        self, t_hat: float, t_wall_k: float, t_slab_k: float, t_out: float, cm_f: float
    ) -> float:
        """Dự đoán nhiệt độ vùng ở bước tiếp theo nếu tắt hoàn toàn HVAC."""
        th = self.theta
        return (
            t_hat
            + float(th[1]) * (t_wall_k - t_hat)
            + float(th[2]) * (t_slab_k - t_hat)
            + float(th[3]) * (t_out - t_hat)
            + float(th[4])
            + float(th[5]) * cm_f
        )

    def rollout_free_drift(
        self,
        t_start: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        steps: int,
    ) -> list[float]:
        """Mô phỏng quỹ đạo thả trôi tự do trong `steps` bước."""
        th = self.theta
        a_w, a_s, c_out, d_0, d_ig = (
            float(th[1]),
            float(th[2]),
            float(th[3]),
            float(th[4]),
            float(th[5]),
        )
        tz, tw, ts = t_start, t_wall_k, t_slab_k
        traj: list[float] = []
        for _ in range(steps):
            tz = tz + a_w * (tw - tz) + a_s * (ts - tz) + c_out * (t_out - tz) + d_0 + d_ig * cm_f
            tw = 0.88 * tw + 0.12 * tz
            ts = 0.98 * ts + 0.02 * tz
            traj.append(tz)
        return traj

    def record_action(
        self,
        ca_act: float,
        t_sa: float,
        q_reheat: float,
        on: bool,
        flow_m3s: float,
    ) -> None:
        """Lưu hành động thực tế cho pha học Kalman sau 2 bước trễ."""
        self.u_prev2 = self.u_prev1
        self.u_prev1 = (ca_act, t_sa, q_reheat, on)
        self.last_flow = flow_m3s


# ==============================================================================
# [4/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/ahu_mpc.py
# ==============================================================================

def compute_heat_static_pressure(
    zones: Sequence[ZoneThermalModel],
    t_targets_lo: Sequence[float],
    q_reqs: Sequence[float],
    t_sa_actual: float,
    t_w_sensor: float,
    p_floor: float,
    p_hi: float,
) -> float:
    """Tính áp suất tĩnh tối thiểu để đáp ứng lưu lượng cho các vùng cần sưởi."""
    if t_w_sensor <= t_sa_actual + 0.5:
        return p_floor
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_actual, 0.0) / max(t_cap - t_sa_actual, 0.5)
    p_ratio_sq = 0.0
    for z, t_lo_z, q in zip(zones, t_targets_lo, q_reqs):
        if q > Q_NOISE_FLOOR_W:
            if t_sa_actual > t_lo_z + 0.5:
                v_req = q / (AIR_CP_VOL * (t_sa_actual - t_lo_z))
            elif t_cap > t_lo_z + 0.2:
                q_eff = min(q, ca_sat * (t_cap - t_lo_z))
                v_req = q_eff / (AIR_CP_VOL * (t_cap - t_lo_z))
            else:
                v_req = 0.0
            p_ratio_sq = max(p_ratio_sq, (v_req / max(z.v_max, 0.05)) ** 2)
    return min(max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi)


def _estimate_return_air_temp(
    zones: Sequence[ZoneThermalModel],
    t_hats: Sequence[float],
    q_reqs: Sequence[float],
) -> float:
    """Ước lượng nhiệt độ gió hồi theo trọng số lưu lượng thực (`last_flow`) nếu đã có."""
    flow_sum = sum(max(float(z.last_flow), 0.0) for z in zones)
    if flow_sum > 1e-6:
        return sum(th * max(float(z.last_flow), 0.0) for z, th in zip(zones, t_hats)) / flow_sum

    w_sum = 0.0
    t_sum = 0.0
    for z, th, q in zip(zones, t_hats, q_reqs):
        w_z = max(MIN_DAMPER * z.v_max, min(z.v_max, abs(q) / (AIR_CP_VOL * 12.0)))
        t_sum += th * w_z
        w_sum += w_z
    return t_sum / w_sum if w_sum > 1e-6 else float(np.mean(t_hats))


def plan_ahu_airside(
    zones: Sequence[ZoneThermalModel],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    comfort_lo: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
) -> tuple[float, float, float, float, float, float]:
    """Tối ưu 1D cặp `(t_set, r_cmd)` và suy ra `(r_eff, t_mix, t_sa_actual, p_k)` cho AHU."""
    t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
    sat_lo, sat_hi = sat_bounds
    p_lo, p_hi = press_bounds
    p_floor = max(MIN_STATIC_PRESSURE_PA, p_lo)
    fr2 = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)
    mean_t_hi = float(np.mean(t_hi_list))

    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

    if need_heat and not need_cool:
        r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
        r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
        t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
        t_sa_actual = min(t_mix, sat_hi)
        p_k = compute_heat_static_pressure(zones, t_lo_list, q_reqs, t_sa_actual, t_w_sensor, p_floor, p_hi)
        return sat_hi, r_cmd, r_eff, t_mix, t_sa_actual, p_k

    t_sa_needed_200 = min(
        t_hi_z - (-q) / max(AIR_CP_VOL * z.v_max * fr2, 1.0)
        for z, t_hi_z, q in zip(zones, t_hi_list, q_reqs)
        if q < -Q_NOISE_FLOOR_W
    )
    t_safe_list = [
        th
        - (max(0.0, tf - (comfort_lo + 0.12)) * (1000.0 / float(z.theta[0])))
        / max(AIR_CP_VOL * MIN_DAMPER * z.v_max * fr2, 1.0)
        for z, th, tf, q in zip(zones, t_hats, t_free_nexts, q_reqs)
        if q >= -Q_NOISE_FLOOR_W
    ]
    t_sa_safe = max(sat_lo, min(mean_t_hi - 0.8, max(t_safe_list))) if t_safe_list else sat_lo

    cands: list[tuple[float, float]] = []
    if t_out < mean_t_hi - 0.3:
        for rc in (0.0, 0.25, 0.50, 0.70):
            cands.append((sat_hi, rc))
        if t_ret > t_out + 0.1:
            for tgt in (t_sa_needed_200, t_sa_safe, mean_t_hi - 1.5, mean_t_hi - 3.0):
                cands.append((sat_hi, min(max((tgt - t_out) / (t_ret - t_out), 0.0), 1.0)))

    r_mech = 0.0 if (t_out < t_ret - p_floor * ECON_K_PER_PA) else 1.0
    for tc in (
        sat_lo,
        sat_lo + 1.25,
        sat_lo + 2.5,
        sat_lo + 3.75,
        sat_lo + 5.0,
        sat_lo + 6.5,
        sat_lo + 8.0,
        t_sa_needed_200,
        t_sa_safe,
        mean_t_hi - 1.5,
        mean_t_hi - 0.8,
    ):
        tcl = min(max(tc, sat_lo), sat_hi)
        cands.append((tcl, r_mech))
        if need_heat and r_mech < 0.7:
            cands.append((tcl, 1.0))

    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    inv_zones = 0.6 / max(n_total_zones, 1)
    best_cost = 1e18
    best_sol: tuple[float, float, float, float, float, float] | None = None

    for t_set, rc in cands:
        re = min(max(rc, 0.0), MAX_RECIRCULATION)
        tm = re * t_ret + (1.0 - re) * t_out
        tsa = min(tm, t_set)
        pcsq = 0.0
        infp = 0.0
        for z, thi, q in zip(zones, t_hi_list, q_reqs):
            if q < -Q_NOISE_FLOOR_W:
                if thi <= tsa + 0.2:
                    infp += 10.0
                else:
                    pcsq = max(
                        pcsq,
                        ((-q) / (AIR_CP_VOL * (thi - tsa)) / max(z.v_max, 0.05)) ** 2,
                    )
        p_cool = min(max(DESIGN_STATIC_PRESSURE_PA * pcsq, p_floor), p_hi)
        pk = (
            max(p_cool, compute_heat_static_pressure(zones, t_lo_list, q_reqs, tsa, t_w_sensor, p_floor, p_hi))
            if need_heat
            else p_cool
        )
        fr = math.sqrt(pk / DESIGN_STATIC_PRESSURE_PA)
        v_tot = 0.0
        q_gas = 0.0
        p_pen = infp
        for z, tf, tl, thi, q in zip(zones, t_free_nexts, t_lo_list, t_hi_list, q_reqs):
            ca_f = AIR_CP_VOL * z.v_max * fr
            b_z = float(z.theta[0])
            b_kw = b_z / 1000.0
            if q < -Q_NOISE_FLOOR_W:
                dz = (
                    min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * (thi - tsa), 1.0)))
                    if thi > tsa + 0.2
                    else 1.0
                )
                t_end = (tf + b_kw * dz * ca_f * tsa) / (1.0 + b_kw * dz * ca_f)
                if t_end > thi:
                    p_pen += inv_zones * (t_end - thi) / 5.0
            elif q > Q_NOISE_FLOOR_W:
                if tsa > tl + 0.5:
                    dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * (tsa - tl), 1.0)))
                else:
                    dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.2), 1.0)))
                    q_gas += q + dz * ca_f * max(0.0, tl - tsa)
            else:
                dz = MIN_DAMPER
                t_end = (tf + b_kw * dz * ca_f * tsa) / (1.0 + b_kw * dz * ca_f)
                if t_end < tl:
                    if need_heat and t_w_sensor > tsa + 1.0:
                        q_gas += (tl - t_end) * (1000.0 / b_z)
                    else:
                        p_pen += inv_zones * max(0.0, tl - t_end) / 5.0
            v_tot += dz * z.v_max * fr

        cost = (
            w_elec
            * (
                v_tot * AIR_CP_VOL * max(0.0, tm - tsa) / CHILLER_COP
                + v_tot * pk * (2.0 - re) / FAN_EFF
            )
            + w_gas * q_gas
            + p_pen
        )
        if cost < best_cost:
            best_cost = cost
            best_sol = (t_set, rc, re, tm, tsa, pk)

    assert best_sol is not None
    return best_sol


def maybe_apply_free_cooling_storage(
    zones: Sequence[ZoneThermalModel],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: list[float],
    q_reqs: list[float],
    gamma_c_list: Sequence[float],
    base_sol: tuple[float, float, float, float, float, float],
    hour: float,
    comfort_lo: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    free_cool_shift_max_k: float,
    free_cool_oat_gap_k: float,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float]]:
    """Cơ chế B1: Tích trữ lạnh miễn phí buổi sáng bằng gió tươi (zero-chiller constraint)."""
    if free_cool_shift_max_k <= 0.0 or hour >= 11.75 or t_out <= 284.0:
        return base_sol, t_hi_list, q_reqs
    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if not (need_cool and not need_heat):
        return base_sol, t_hi_list, q_reqs

    t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
    if (t_ret - t_out) <= free_cool_oat_gap_k:
        return base_sol, t_hi_list, q_reqs

    shift_t_hi: list[float] = []
    shift_q: list[float] = []
    changed = False
    for z, th, tf, thi, q, gam_c in zip(zones, t_hats, t_free_nexts, t_hi_list, q_reqs, gamma_c_list):
        if tf > th + 0.02:
            thi_s = max(comfort_lo + 0.60, thi - free_cool_shift_max_k)
            c_eff_z = 1000.0 / float(z.theta[0])
            if tf > thi_s or th > thi_s:
                qs = c_eff_z * min(0.0, gam_c * (thi_s - tf) + z.int_k)
                qs = 0.0 if abs(qs) <= Q_NOISE_FLOOR_W else qs
            else:
                qs = 0.0
            shift_t_hi.append(thi_s)
            shift_q.append(qs)
            changed = changed or (qs < q - 1.0)
        else:
            shift_t_hi.append(thi)
            shift_q.append(q)

    if not changed or not any(q < -Q_NOISE_FLOOR_W for q in shift_q):
        return base_sol, t_hi_list, q_reqs

    sol_s = plan_ahu_airside(
        zones,
        sat_bounds,
        press_bounds,
        t_out,
        t_w_sensor,
        t_hats,
        t_free_nexts,
        t_lo_list,
        shift_t_hi,
        shift_q,
        comfort_lo,
        n_total_zones,
        w_elec,
        w_gas,
    )
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    _, _, _, tm_s, tsa_s, pk_s = sol_s
    if tsa_s >= tm_s - 0.05 and pk_s <= p_floor + 60.0:
        return sol_s, shift_t_hi, shift_q
    return base_sol, t_hi_list, q_reqs


def maybe_apply_tou_precooling(
    zones: Sequence[ZoneThermalModel],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: list[float],
    q_reqs: list[float],
    gamma_c_list: Sequence[float],
    base_sol: tuple[float, float, float, float, float, float],
    hour: float,
    dow: int,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    tou_precool_max_k: float,
    tou_precool_start_hr: float,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float]]:
    """Cơ chế B2: Làm mát trước cơ học trước giờ cao điểm 12:00 (18->20c + carbon đỉnh)."""
    if tou_precool_max_k <= 0.0 or dow >= 5:
        return base_sol, t_hi_list, q_reqs
    if not (tou_precool_start_hr <= hour < 12.0):
        return base_sol, t_hi_list, q_reqs
    if t_out <= comfort_hi - 1.5:
        return base_sol, t_hi_list, q_reqs
    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if not (need_cool and not need_heat):
        return base_sol, t_hi_list, q_reqs

    ramp = (hour - tou_precool_start_hr) / max(12.0 - tou_precool_start_hr, 0.25)
    ramp = min(1.0, max(0.0, ramp))
    shift_t_hi: list[float] = []
    shift_q: list[float] = []
    changed = False
    for z, th, tf, thi, q, gam_c in zip(zones, t_hats, t_free_nexts, t_hi_list, q_reqs, gamma_c_list):
        c_out = float(z.theta[3])
        ret_fac = math.exp(-c_out * 18.0)  # độ giữ nhiệt qua 1.5 giờ (18 bước)
        if ret_fac >= 0.72 and tf > th + 0.01:
            depth = tou_precool_max_k * ramp * min(1.0, (ret_fac - 0.70) / 0.25)
            thi_s = max(comfort_lo + 0.55, thi - depth)
            c_eff_z = 1000.0 / float(z.theta[0])
            if tf > thi_s or th > thi_s:
                qs = c_eff_z * min(0.0, gam_c * (thi_s - tf) + z.int_k)
                qs = 0.0 if abs(qs) <= Q_NOISE_FLOOR_W else qs
            else:
                qs = 0.0
            shift_t_hi.append(thi_s)
            shift_q.append(qs)
            changed = changed or (qs < q - 1.0)
        else:
            shift_t_hi.append(thi)
            shift_q.append(q)

    if not changed or not any(q < -Q_NOISE_FLOOR_W for q in shift_q):
        return base_sol, t_hi_list, q_reqs

    sol_s = plan_ahu_airside(
        zones,
        sat_bounds,
        press_bounds,
        t_out,
        t_w_sensor,
        t_hats,
        t_free_nexts,
        t_lo_list,
        shift_t_hi,
        shift_q,
        comfort_lo,
        n_total_zones,
        w_elec,
        w_gas,
    )
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    if sol_s[5] <= p_floor + 60.0:
        return sol_s, shift_t_hi, shift_q
    return base_sol, t_hi_list, q_reqs


def maybe_apply_idle_pulse_modulation(
    zones: Sequence[ZoneThermalModel],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: list[float],
    t_hi_list: list[float],
    q_reqs: list[float],
    gamma_h: float,
    gamma_c_list: Sequence[float],
    base_sol: tuple[float, float, float, float, float, float],
    hour: float,
    evening_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    pulse_max_k: float,
    pulse_idle_thr: float,
    kkt_max_steps: int,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float], list[float]]:
    """Cơ chế C: Điều biến xung AHU khi tỷ lệ gió rảnh cao để bước kế tiếp tắt hẳn AHU."""
    if pulse_max_k <= 0.0:
        return base_sol, t_lo_list, t_hi_list, q_reqs
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= kkt_max_steps / 12.0 + 0.10:
        return base_sol, t_lo_list, t_hi_list, q_reqs

    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if not (need_heat ^ need_cool):
        return base_sol, t_lo_list, t_hi_list, q_reqs

    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    _, _, _, base_tm, base_tsa, base_pk = base_sol
    if base_pk > p_floor + 40.0:
        return base_sol, t_lo_list, t_hi_list, q_reqs

    fr = math.sqrt(base_pk / DESIGN_STATIC_PRESSURE_PA)
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    v_idle = 0.0
    v_active = 0.0
    for z, tl, thi, q in zip(zones, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        if q < -Q_NOISE_FLOOR_W:
            dz = (
                min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * (thi - base_tsa), 1.0)))
                if thi > base_tsa + 0.2
                else 1.0
            )
            v_active += dz * z.v_max * fr
        elif q > Q_NOISE_FLOOR_W:
            if base_tsa > tl + 0.5:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * (base_tsa - tl), 1.0)))
            else:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.2), 1.0)))
            v_active += dz * z.v_max * fr
        else:
            v_idle += MIN_DAMPER * z.v_max * fr

    f_idle = v_idle / max(v_idle + v_active, 1e-6)
    if f_idle < pulse_idle_thr:
        return base_sol, t_lo_list, t_hi_list, q_reqs

    pulse_eff = pulse_max_k * min(1.0, (f_idle - pulse_idle_thr) / max(1.0 - pulse_idle_thr, 0.15))
    new_lo = list(t_lo_list)
    new_hi = list(t_hi_list)
    new_q = list(q_reqs)
    changed = False

    if need_heat:
        for i, (z, th, tf, tl, q) in enumerate(zip(zones, t_hats, t_free_nexts, t_lo_list, q_reqs)):
            if q > Q_NOISE_FLOOR_W:
                leak_att = 1.0 + 1.5 * float(z.theta[3]) * max(0.0, th - t_out)
                tl_p = min(comfort_hi - 0.50, tl + pulse_eff / leak_att)
                if tl_p > tl + 0.03:
                    c_eff_z = 1000.0 / float(z.theta[0])
                    qp = c_eff_z * max(0.0, gamma_h * (tl_p - tf) + z.int_k)
                    new_lo[i] = tl_p
                    new_q[i] = 0.0 if abs(qp) <= Q_NOISE_FLOOR_W else qp
                    changed = True
    else:
        for i, (z, th, tf, thi, q, gam_c) in enumerate(
            zip(zones, t_hats, t_free_nexts, t_hi_list, q_reqs, gamma_c_list)
        ):
            if q < -Q_NOISE_FLOOR_W:
                leak_att = 1.0 + 1.5 * float(z.theta[3]) * max(0.0, t_out - th)
                thi_p = max(comfort_lo + 0.50, thi - pulse_eff / leak_att)
                if thi_p < thi - 0.03:
                    c_eff_z = 1000.0 / float(z.theta[0])
                    qp = c_eff_z * min(0.0, gam_c * (thi_p - tf) + z.int_k)
                    new_hi[i] = thi_p
                    new_q[i] = 0.0 if abs(qp) <= Q_NOISE_FLOOR_W else qp
                    changed = True

    if not changed:
        return base_sol, t_lo_list, t_hi_list, q_reqs

    sol_p = plan_ahu_airside(
        zones,
        sat_bounds,
        press_bounds,
        t_out,
        t_w_sensor,
        t_hats,
        t_free_nexts,
        new_lo,
        new_hi,
        new_q,
        comfort_lo,
        n_total_zones,
        w_elec,
        w_gas,
    )
    _, _, _, tm_p, tsa_p, pk_p = sol_p
    base_chiller_off = base_tsa >= base_tm - 0.05
    new_chiller_off = tsa_p >= tm_p - 0.05
    if pk_p > p_floor + 40.0 or (base_chiller_off and not new_chiller_off):
        return base_sol, t_lo_list, t_hi_list, q_reqs
    return sol_p, new_lo, new_hi, new_q


def relax_zone_loads_kkt_terminal(
    zones: Sequence[ZoneThermalModel],
    z_states: Sequence[tuple[float, float, float, float]],
    q_reqs: Sequence[float],
    t_out: float,
    hour: float,
    evening_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 16,
) -> list[float]:
    """Cơ chế D1: Nới lỏng tải cuối ngày theo từng vùng trên cửa sổ mở rộng `kkt_max_steps`."""
    if kkt_term_mult <= 0.0:
        return list(q_reqs)
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    hrem_max = kkt_max_steps / 12.0 + 0.02
    if hrem <= -1e-3 or hrem > hrem_max:
        return list(q_reqs)
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > kkt_max_steps:
        return list(q_reqs)

    inv_zones = 0.6 / max(n_total_zones, 1)
    out: list[float] = []
    for z, st, q in zip(zones, z_states, q_reqs):
        if abs(q) <= Q_NOISE_FLOOR_W:
            out.append(0.0)
            continue
        t_hat, twk, tsk, _ = st
        j_prod_z_off = 0.0
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > 0.0:
                sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                j_prod_z_off += inv_zones * sf

        if q < 0.0:
            if t_out < t_hat - 2.0:
                marg_cost = w_elec * ((-q) / AIR_CP_VOL) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
            else:
                marg_cost = w_elec * (
                    (-q) / CHILLER_COP + ((-q) / (AIR_CP_VOL * 10.0)) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
                )
        else:
            marg_cost = w_gas * q

        if j_prod_z_off < steps_left * marg_cost * (0.85 * kkt_term_mult):
            out.append(0.0)
        else:
            out.append(q)
    return out


def should_kkt_coast_terminal(
    zones: Sequence[ZoneThermalModel],
    z_states: Sequence[tuple[float, float, float, float]],
    t_out: float,
    t_w_sensor: float,
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    t_mix: float,
    t_sa_actual: float,
    p_k: float,
    r_eff: float,
    hour: float,
    evening_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 16,
) -> bool:
    """Cơ chế D2: Quyết định tắt sớm toàn AHU (KKT terminal coasting) trước 18:55."""
    if kkt_term_mult <= 0.0:
        return False
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    hrem_max = kkt_max_steps / 12.0 + 0.02
    if hrem <= -1e-3 or hrem > hrem_max:
        return False
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > kkt_max_steps:
        return False

    fr = math.sqrt(max(p_k, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
    v_tot = 0.0
    q_gas_est = 0.0
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    for z, tl, thi, q in zip(zones, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        if q < -Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
        elif q > Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.5), 1.0)))
            q_gas_est += q + dz * ca_f * max(0.0, tl - t_sa_actual)
        else:
            dz = MIN_DAMPER
        v_tot += dz * z.v_max * fr

    q_chill_e = (v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual)) / CHILLER_COP
    q_fan_e = v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
    step_fuel_cost = w_elec * (q_chill_e + q_fan_e) + w_gas * q_gas_est

    j_prod_off = 0.0
    inv_zones = 0.6 / max(n_total_zones, 1)
    for z, st in zip(zones, z_states):
        t_hat, twk, tsk, _ = st
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > 0.0:
                sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                j_prod_off += inv_zones * sf

    return j_prod_off < steps_left * step_fuel_cost * min(1.80, kkt_term_mult)


# ==============================================================================
# [5/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/hws_opt.py
# ==============================================================================

class PlantIdentifier:
    """Bộ nhận dạng trực tuyến Boiler có bình chứa vs ASHP tức thời."""

    def __init__(self) -> None:
        self.has_boiler_tank: bool | None = None
        self.prev_tw_obs: float | None = None
        self.prev_tw_cmd: float | None = None

    def update(self, t_w_sensor: float, t_w_set_obs: float | None) -> bool | None:
        """Cập nhật kết luận từ đáp ứng bước nhiệt độ nước nóng."""
        if t_w_set_obs is not None and abs(t_w_sensor - t_w_set_obs) > 1.2:
            self.has_boiler_tank = True
        elif (
            self.prev_tw_obs is not None
            and self.prev_tw_cmd is not None
            and abs(self.prev_tw_cmd - self.prev_tw_obs) >= 2.0
        ):
            if abs(t_w_sensor - self.prev_tw_cmd) > 1.0:
                self.has_boiler_tank = True
            elif abs(t_w_sensor - self.prev_tw_cmd) < 0.25 and (
                t_w_set_obs is None or abs(t_w_sensor - t_w_set_obs) < 0.25
            ):
                self.has_boiler_tank = False
        self.prev_tw_obs = t_w_sensor
        return self.has_boiler_tank


def solve_vav_commands(
    zones: Sequence[ZoneThermalModel],
    plan: Mapping[str, Any],
    t_w_sensor: float,
    any_building_heat: bool,
) -> tuple[list[tuple[float, float, float]], float, float]:
    """Tính `(z_cmds, ahu_max_v_20, ahu_q_rh_tot)` cho một AHU."""
    p_eff = max(float(plan["p_k"]), MIN_STATIC_PRESSURE_PA)
    flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
    t_sa = float(plan["t_sa_actual"])
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)

    z_cmds: list[tuple[float, float, float]] = []
    max_v_20 = 0.0
    q_rh_tot = 0.0
    for z, t_free_next, t_lo_z, t_hi_z, q_req in zip(
        zones,
        plan["t_free_nexts"],
        plan["t_lo_list"],
        plan["t_hi_list"],
        plan["q_reqs"],
    ):
        ca_full = AIR_CP_VOL * z.v_max * flow_ratio
        d_z = MIN_DAMPER
        v_z_20 = 0.0

        if q_req < -Q_NOISE_FLOOR_W:
            d_z = min(
                1.0,
                max(MIN_DAMPER, (-q_req) / max(ca_full * max(t_hi_z - t_sa, 0.5), 1.0)),
            )
        elif q_req > Q_NOISE_FLOOR_W:
            if t_sa > t_lo_z + 0.5:
                d_z = min(
                    1.0,
                    max(MIN_DAMPER, q_req / max(ca_full * (t_sa - t_lo_z), 1.0)),
                )
            elif t_w_sensor > t_sa + 0.5 and t_cap > t_lo_z + 0.2:
                ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 0.0) / max(t_cap - t_sa, 0.5)
                d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_full, 1e-6)))
                q_target = min(q_req, (d_cap * ca_full) * max(t_cap - t_lo_z, 0.2))
                d_z = min(
                    d_cap,
                    max(MIN_DAMPER, q_target / max(ca_full * max(t_cap - t_lo_z, 0.2), 1.0)),
                )
                ca_act = d_z * ca_full
                q_rh_need = q_target + ca_act * (t_lo_z - t_sa)
                q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                v_z_20 = min(1.0, max(0.0, q_rh_need / q_rh_max))
                q_rh_tot += q_rh_need
        elif any_building_heat and t_sa < t_free_next - 1.0 and t_w_sensor > t_sa + 1.0:
            b_kw = float(z.theta[0]) / 1000.0
            ca_min = MIN_DAMPER * ca_full
            t_after_min = (t_free_next + b_kw * ca_min * t_sa) / (1.0 + b_kw * ca_min)
            if t_after_min < t_lo_z:
                q_temper = (t_lo_z - t_after_min) * (1000.0 / float(z.theta[0]))
                q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                v_z_20 = min(1.0, max(0.0, q_temper / q_rh_max))
                q_rh_tot += q_temper

        if v_z_20 > max_v_20:
            max_v_20 = v_z_20
        z_cmds.append((d_z, v_z_20, ca_full))

    return z_cmds, max_v_20, q_rh_tot


def optimize_hws_and_pump(
    any_building_heat: bool,
    max_v_20: float,
    sum_v_20: float,
    q_rh_tot: float,
    max_building_heat_err: float,
    regime: str,
    mean_oat: float,
    hour: float,
    evening_start_hour: int,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    water_temp_bounds: tuple[float, float],
    water_dp_bounds: tuple[float, float],
    w_elec: float,
    w_gas: float,
    params: Mapping[str, float],
) -> tuple[bool, float, float, float]:
    """Tối ưu nhiệt độ nước cấp HWS (Boiler Drain + ASHP an toàn) và áp suất bơm `target_dp`."""
    lo_tw, hi_tw = water_temp_bounds
    lo_dp, hi_dp = water_dp_bounds
    if not (any_building_heat and max_v_20 > 1e-4):
        return False, lo_tw, lo_dp, 1.0

    dp_floor = min(hi_dp, max(lo_dp, params["hws_dp_floor"]))
    target_dp = min(hi_dp, max(dp_floor, hi_dp * (max_v_20 / 0.96) ** 2))
    dp_scale = math.sqrt(max(hi_dp, 1e-6) / max(target_dp, 1e-6))

    if has_boiler_tank is True and mean_oat < 282.0:
        if regime == "occupied":
            hrem = max(0.0, float(evening_start_hour) - 1.0 / 12.0 - hour)
        elif regime == "precond":
            hrem = 2.0 if mean_oat < 276.0 else 0.5
        else:
            hrem = 0.5

        t_w_harv = lo_tw + max(
            0.0, params["hws_harv_frac"] * q_rh_tot * hrem * 3600.0 / BOILER_TANK_CAP_JK
        )
        p_pump_nom = (
            (sum_v_20 * PUMP_KV_MAX * math.sqrt(target_dp) / 3600.0) * target_dp * 1e5 / PUMP_EFF
        )
        dp_dtw = 3.0 * p_pump_nom / max(t_w_sensor - 285.0, 15.0)
        if (
            (w_elec * dp_dtw > w_gas * BOILER_UA_WK)
            or max_v_20 > params["hws_boiler_boost_v_thr"]
            or max_building_heat_err > 0.7
        ):
            t_w_set = min(hi_tw, max(lo_tw, t_w_harv))
        else:
            t_w_set = lo_tw
        if regime == "precond" and max_building_heat_err > 1.5 and mean_oat < 285.0:
            t_w_set = max(t_w_set, min(hi_tw, 338.0))

        # Cơ chế A (v10): Điều chỉnh sát tải + Xả nhiệt tồn dư bình Boiler cuối ngày
        if params.get("hws_drain_enable", 0.0) > 0.5:
            v_tgt = params["hws_boiler_v_target"]
            if max_v_20 <= v_tgt and max_building_heat_err <= 0.7:
                t_w_need = lo_tw
            else:
                frac_v = max(0.0, (max_v_20 - v_tgt) / max(0.98 - v_tgt, 0.05))
                frac_err = max(0.0, (max_building_heat_err - 0.5) / 2.0)
                t_w_need = lo_tw + (hi_tw - lo_tw) * min(1.0, max(frac_v, frac_err))

            # Tối thiểu không vượt quá nhiệt độ thật sự cần nếu hệ số bình không ép tăng
            if max_v_20 <= v_tgt and max_building_heat_err <= 0.7 and (w_elec * dp_dtw <= w_gas * BOILER_UA_WK):
                t_w_set = min(t_w_set, t_w_need)

            drain_hr = params["hws_drain_horizon_hr"]
            if regime == "occupied" and 0.0 < hrem <= drain_hr:
                e_rem_j = q_rh_tot * hrem * 3600.0 * params["hws_drain_reserve_frac"]
                t_w_min_finish = max(lo_tw, min(322.0, lo_tw + 10.0 * max_v_20))
                e_tank_j = BOILER_TANK_CAP_JK * max(0.0, t_w_sensor - t_w_min_finish)
                if e_tank_j >= e_rem_j or (hrem <= 0.25 and t_w_sensor > lo_tw + 3.0 and max_v_20 < 0.92):
                    t_w_set = lo_tw
                else:
                    t_w_cap = lo_tw + max(0.0, e_rem_j / BOILER_TANK_CAP_JK)
                    t_w_set = max(t_w_need, min(t_w_set, t_w_cap))
    else:
        v_thr = params["hws_ashp_boost_v_thr"]
        if regime == "precond" and max_building_heat_err > 1.5 and mean_oat < 285.0:
            t_w_set = min(hi_tw, 338.0)
        elif max_v_20 > v_thr or max_building_heat_err > 0.8:
            frac = min(
                1.0,
                max(
                    (max_v_20 - max(0.25, v_thr - 0.05)) / max(0.95 - v_thr, 0.10),
                    max_building_heat_err / 2.5,
                ),
            )
            t_w_set = lo_tw + (hi_tw - lo_tw) * frac
        else:
            t_w_set = lo_tw

    return True, t_w_set, target_dp, dp_scale


def estimate_zone_reheat_watts(
    hws_on: bool,
    v_z: float,
    dp_flow_ratio: float,
    ca_act: float,
    t_w_sensor: float,
    t_sa: float,
) -> float:
    """Ước lượng công suất reheat thực tế (W) cung cấp cho vùng để phản hồi về Kalman-6."""
    if not (hws_on and v_z > 0.0 and t_w_sensor > t_sa):
        return 0.0
    c_w = v_z * dp_flow_ratio * DEFAULT_C_W_MAX
    eff = min(1.0, c_w / max(ca_act, 1e-6))
    eff = min(eff, max(0.0, MAX_DISCHARGE_TEMP_K - t_sa) / (t_w_sensor - t_sa))
    return eff * ca_act * (t_w_sensor - t_sa)


# ==============================================================================
# [6/22] Nguồn từ: smart_buildings/policies/v10_energy_mpc/policy.py
# ==============================================================================

class EnergyOptimalMPCV10Policy:
    """Bộ điều khiển Economic MPC tối ưu năng lượng & carbon (`v10_energy_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        p = dict(DEFAULT_V10_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V10_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        self.params = p

        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])

        temp_indices = list(building_meta_data["temp_indices"])
        pressure_indices = list(building_meta_data["pressure_indices"])
        water_indices = list(building_meta_data.get("water_indices", []))
        recirc_indices = list(building_meta_data.get("recirculation_indices", []))
        zone_action_indices = building_meta_data["zone_action_indices"]
        ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        field_names = list(building_meta_data["observation_field_names"])

        self.comfort_lo, self.comfort_hi = map(float, building_meta_data["comfort_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        if "sample_std" in zt_norm:
            self.zone_temp_std = float(zt_norm["sample_std"])
        else:
            self.zone_temp_std = math.sqrt(float(zt_norm.get("sample_variance", 25.0)))

        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.water_temp_bounds = find_bounds(act_norm, ("supply_water_temperature_setpoint",), (310.0, 350.0))
        self.water_dp_bounds = find_bounds(act_norm, ("differential_pressure_setpoint",), (0.0, 20.0))
        self.damper_bounds = find_bounds(act_norm, ("supply_air_damper_percentage_command",), (0.0, 1.0))
        self.reheat_bounds = find_bounds(act_norm, ("reheat_valve_percentage_command",), (0.0, 1.0))

        f2i = {name: i for i, name in enumerate(field_names)}
        self.hod_sin_idx = f2i.get("hod_sin_000", -1)
        self.hod_cos_idx = f2i.get("hod_cos_000", -1)
        self.dow_sin_idx = f2i.get("dow_sin_000", -1)
        self.dow_cos_idx = f2i.get("dow_cos_000", -1)
        self.hws_temp_sensor_idx = f2i.get("hws_supply_water_temperature_sensor", -1)
        self.hws_temp_sp_obs_idx = f2i.get("hws_supply_water_temperature_setpoint", -1)

        self.schedule = ScheduleTracker(
            morning_start_hour=self.morning_start_hour,
            evening_start_hour=self.evening_start_hour,
            comfort_now_idx=f2i.get("comfort_mode_now", -1),
            comfort_soon_idx=f2i.get("comfort_mode_soon", -1),
            num_occupants_idx=f2i.get("num_occupants", -1),
        )
        self.plant_id = PlantIdentifier()

        ahu_ids = sorted(ahu_zone_assignments.keys(), key=numeric_suffix)
        self.n_ahu = min(len(temp_indices), len(ahu_ids))

        self.water_temp_idx = water_indices[0] if water_indices else None
        self.water_pressure_idx = pressure_indices[-1] if len(pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1 if self.n_discrete > self.n_ahu else -1

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[ZoneThermalModel] = []
            for room in ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                zt_idx = f2i.get(f"{vav_id}_zone_air_temperature_sensor")
                if zt_idx is None:
                    continue
                act = zone_action_indices.get(vav_id, {})
                zones.append(
                    ZoneThermalModel(
                        {
                            "vav_id": vav_id,
                            "zt_idx": int(zt_idx),
                            "flow_sp_idx": int(f2i.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)),
                            "damper_idx": act.get("supply_air_damper_percentage_command"),
                            "reheat_idx": act.get("reheat_valve_percentage_command"),
                        }
                    )
                )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": temp_indices[i],
                    "pressure_idx": pressure_indices[i] if i < len(pressure_indices) else None,
                    "recirc_idx": recirc_indices[i] if i < len(recirc_indices) else None,
                    "run_discrete_idx": i if i < self.n_discrete else -1,
                    "oat_idx": f2i.get(f"ahs_{ahu_id}_outside_air_temperature_sensor", -1),
                    "flow_sensor_idx": f2i.get(f"ahs_{ahu_id}_supply_air_flowrate_sensor", -1),
                    "sat_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_supply_air_temperature_setpoint", "supply_air_temperature_setpoint"), (285.0, 305.0)
                    ),
                    "press_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_supply_air_static_pressure_setpoint", "supply_air_static_pressure_setpoint"), (0.0, 2000.0)
                    ),
                    "recirc_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_recirculation_percentage_command", "recirculation_percentage_command"), (0.0, 1.0)
                    ),
                    "zones": zones,
                    "guard_active": False,
                    "last_v_dem": 0.0,
                    "observed_flow_ratio": 1.0,
                }
            )

        self.n_total_zones = sum(len(a["zones"]) for a in self.ahu_controllers)
        self.step_idx: int = 0

    def _denormalize_temp(self, norm_val: float, fallback: float) -> float:
        if not math.isfinite(norm_val):
            return fallback
        return norm_val * self.zone_temp_std + self.zone_temp_mean

    def _compute_zone_targets_and_loads(
        self,
        ahu: dict[str, Any],
        z_states: list[tuple[float, float, float, float]],
        t_out: float,
        cm_f: float,
        regime: str,
        lead_hr: float,
        hour: float,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
        """Tính mục tiêu biên `[t_lo_z, t_hi_z]`, `gamma_c_list` và phụ tải nhiệt `q_reqs`."""
        p = self.params
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tts = float(self.morning_start_hour) - hour
        since_open = hour - float(self.morning_start_hour)

        warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
        ig_cool_margin = 0.0
        ig_heat_margin = 0.0
        if regime == "precond" and 0.0 < tts <= 0.26:
            ig_cool_margin = p["ig_pre_cool"] * warm_gate
            ig_heat_margin = 0.15 if t_out < 285.0 else 0.0
        elif regime == "occupied" and 0.0 <= since_open < 0.40:
            ig_cool_margin = 0.50 * p["ig_pre_cool"] * warm_gate * (1.0 - since_open / 0.40)

        t_hats: list[float] = []
        t_free_nexts: list[float] = []
        t_lo_list: list[float] = []
        t_hi_list: list[float] = []
        gamma_c_list: list[float] = []

        for z, (t_hat, t_wall_k, t_slab_k, sigma_z) in zip(ahu["zones"], z_states):
            t_free_next = z.predict_free_next(t_hat, t_wall_k, t_slab_k, t_out, cm_f)
            if regime == "occupied" and 0.0 <= since_open < 0.40 and t_hat > t_mid:
                unlearned_ig = max(0.0, p["ig_drift_jump"] - float(z.theta[5]))
                t_free_next += unlearned_ig * warm_gate * (1.0 - since_open / 0.40)

            if regime == "occupied":
                m_lo_z = min(0.45, max(0.0, p["margin_lo_base"] + p["k_unc_margin"] * sigma_z))
                m_hi_z = min(0.55, max(0.0, p["margin_hi_base"] + p["k_unc_margin"] * sigma_z + ig_cool_margin))
                t_lo_z = self.comfort_lo + m_lo_z
                t_hi_z = self.comfort_hi - m_hi_z
            elif regime == "precond":
                t_lo_z = max(
                    self.comfort_lo - p["unocc_heat_guard"],
                    self.comfort_lo + 0.06 + ig_heat_margin - p["precond_heat_rate"] * lead_hr,
                )
                t_hi_z = min(
                    self.comfort_hi + p["unocc_cool_guard"],
                    self.comfort_hi - 0.06 - ig_cool_margin + p["precond_cool_rate"] * lead_hr,
                )
            else:
                t_lo_z = self.comfort_lo - p["unocc_heat_guard"]
                t_hi_z = self.comfort_hi + p["unocc_cool_guard"]

            t_hats.append(t_hat)
            t_free_nexts.append(t_free_next)
            t_lo_list.append(t_lo_z)
            t_hi_list.append(t_hi_z)
            gamma_c_list.append(p["gamma_cool"])

        q_reqs: list[float] = []
        if regime == "unoccupied":
            hyst = 0.8 if ahu["guard_active"] else 0.0
            for z, t_hat, tl, thi in zip(ahu["zones"], t_hats, t_lo_list, t_hi_list):
                z.int_k = 0.0
                c_eff_z = 1000.0 / float(z.theta[0])
                if t_hat < tl + hyst:
                    q_req = 0.70 * c_eff_z * (tl + hyst - t_hat)
                elif t_hat > thi - hyst:
                    q_req = 0.70 * c_eff_z * (thi - hyst - t_hat)
                else:
                    q_req = 0.0
                q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)
            ahu["guard_active"] = any(q != 0.0 for q in q_reqs)
        else:
            ahu["guard_active"] = False
            for z, t_hat, tf, tl, thi in zip(ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list):
                if t_hat < tl:
                    z.int_k = min(1.5, max(0.0, z.int_k) + p["ki_zone"] * (tl - t_hat))
                elif t_hat > thi:
                    z.int_k = max(-1.5, min(0.0, z.int_k) + p["ki_zone"] * (thi - t_hat))
                else:
                    z.int_k *= 0.7

                c_eff_z = 1000.0 / float(z.theta[0])
                if tf < tl or t_hat < tl:
                    q_req = c_eff_z * max(0.0, p["gamma_heat"] * (tl - tf) + z.int_k)
                elif tf > thi or t_hat > thi:
                    q_req = c_eff_z * min(0.0, p["gamma_cool"] * (thi - tf) + z.int_k)
                else:
                    q_req = 0.0
                q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)

        return t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc tại mỗi bước 5 phút."""
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw = self.schedule.detect_occupancy(
            obs, hour, dow, self.n_total_zones
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            for z in ahu["zones"]:
                t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
                if z.flow_sp_idx >= 0:
                    raw_f = float(obs[z.flow_sp_idx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z.v_max = min(max(raw_f, 0.05), 10.0)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)

        regime, lead_hr = self.schedule.select_regime(
            is_occupied,
            comfort_soon,
            hour,
            dow,
            all_t_hat,
            self.comfort_lo,
            self.comfort_hi,
            p,
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, z_states, t_out in zip(self.ahu_controllers, ahu_states, ahu_oats):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_gas,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_gas,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_and_pump(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
        )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [7/22] Nguồn từ: smart_buildings/policies/v12_physics_opt/opt_modules.py
# ==============================================================================

def optimize_hws_v12(
    any_building_heat: bool,
    max_v_20: float,
    sum_v_20: float,
    q_rh_tot: float,
    max_building_heat_err: float,
    regime: str,
    seen_occ_today: bool,
    mean_oat: float,
    hour: float,
    evening_start_hour: int,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    water_temp_bounds: tuple[float, float],
    water_dp_bounds: tuple[float, float],
    w_elec: float,
    w_gas: float,
    params: Mapping[str, float],
) -> tuple[bool, float, float, float]:
    """Tối ưu nhiệt độ nước cấp HWS có cổng Holiday & giới hạn nạp bình ngày dịu mát."""
    lo_tw, hi_tw = water_temp_bounds
    lo_dp, hi_dp = water_dp_bounds
    if not (any_building_heat and max_v_20 > 1e-4):
        return False, lo_tw, lo_dp, 1.0

    dp_floor = min(hi_dp, max(lo_dp, params["hws_dp_floor"]))
    target_dp = min(hi_dp, max(dp_floor, hi_dp * (max_v_20 / 0.96) ** 2))
    dp_scale = math.sqrt(max(hi_dp, 1e-6) / max(target_dp, 1e-6))

    if has_boiler_tank is True and mean_oat < 285.0:
        if regime == "occupied":
            hrem = max(0.0, float(evening_start_hour) - 1.0 / 12.0 - hour)
            if not seen_occ_today:
                hrem = min(hrem, 0.25)
            elif mean_oat > 273.0:
                mild_cap = max(0.35, (284.0 - mean_oat) / 11.0 * 4.0)
                hrem = min(hrem, mild_cap)
        elif regime == "precond":
            hrem = 2.0 if mean_oat < 276.0 else 0.5
        else:
            hrem = 0.5

        t_w_harv = lo_tw + max(
            0.0, params["hws_harv_frac"] * q_rh_tot * hrem * 3600.0 / BOILER_TANK_CAP_JK
        )
        p_pump_nom = (
            (sum_v_20 * PUMP_KV_MAX * math.sqrt(target_dp) / 3600.0) * target_dp * 1e5 / PUMP_EFF
        )
        dp_dtw = 3.0 * p_pump_nom / max(t_w_sensor - 285.0, 15.0)
        if (
            (w_elec * dp_dtw > w_gas * BOILER_UA_WK)
            or max_v_20 > params["hws_boiler_boost_v_thr"]
            or max_building_heat_err > 0.7
        ):
            t_w_set = min(hi_tw, max(lo_tw, t_w_harv))
        else:
            t_w_set = lo_tw
        if regime == "precond" and max_building_heat_err > 1.5 and mean_oat < 285.0:
            t_w_set = max(t_w_set, min(hi_tw, 338.0))

        if params.get("hws_drain_enable", 0.0) > 0.5:
            v_tgt = params["hws_boiler_v_target"]
            if max_v_20 <= v_tgt and max_building_heat_err <= 0.7:
                t_w_need = lo_tw
            else:
                frac_v = max(0.0, (max_v_20 - v_tgt) / max(0.98 - v_tgt, 0.05))
                frac_err = max(0.0, (max_building_heat_err - 0.5) / 2.0)
                t_w_need = lo_tw + (hi_tw - lo_tw) * min(1.0, max(frac_v, frac_err))

            if max_v_20 <= v_tgt and max_building_heat_err <= 0.7 and (w_elec * dp_dtw <= w_gas * BOILER_UA_WK):
                t_w_set = min(t_w_set, t_w_need)

            drain_hr = params["hws_drain_horizon_hr"]
            if regime == "occupied" and 0.0 < hrem <= drain_hr:
                e_rem_j = q_rh_tot * hrem * 3600.0 * params["hws_drain_reserve_frac"]
                t_w_min_finish = max(lo_tw, min(322.0, lo_tw + 10.0 * max_v_20))
                e_tank_j = BOILER_TANK_CAP_JK * max(0.0, t_w_sensor - t_w_min_finish)
                if e_tank_j >= e_rem_j or (hrem <= 0.25 and t_w_sensor > lo_tw + 3.0 and max_v_20 < 0.92):
                    t_w_set = lo_tw
                else:
                    t_w_cap = lo_tw + max(0.0, e_rem_j / BOILER_TANK_CAP_JK)
                    t_w_set = max(t_w_need, min(t_w_set, t_w_cap))
    else:
        v_thr = params["hws_ashp_boost_v_thr"]
        if regime == "precond" and max_building_heat_err > 1.5 and mean_oat < 285.0:
            t_w_set = min(hi_tw, 338.0)
        elif max_v_20 > v_thr or max_building_heat_err > 0.8:
            frac = min(
                1.0,
                max(
                    (max_v_20 - max(0.25, v_thr - 0.05)) / max(0.95 - v_thr, 0.10),
                    max_building_heat_err / 2.5,
                ),
            )
            t_w_set = lo_tw + (hi_tw - lo_tw) * frac
        else:
            t_w_set = lo_tw

    return True, t_w_set, target_dp, dp_scale


# ==============================================================================
# [8/22] Nguồn từ: smart_buildings/policies/v12_physics_opt/policy.py
# ==============================================================================

DEFAULT_V12_PARAMS: dict[str, float] = {
    **DEFAULT_V10_PARAMS,
    "m_c_boiler_fix_enable": 1.0,
    "m_c_fix_precond_heat": 1.0,
}

V12_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V10_PARAM_BOUNDS,
    "m_c_boiler_fix_enable": (0.0, 1.0),
    "m_c_fix_precond_heat": (0.0, 1.0),
}


class PhysicsOptMPCV12Policy(EnergyOptimalMPCV10Policy):
    """Economic MPC tối ưu vật lý trên nền `v10_energy_mpc` (`0.00964`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=None)
        p = dict(DEFAULT_V12_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V12_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        self.params = p

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động mỗi 5 phút."""
        p = self.params
        use_c_boiler = p["m_c_boiler_fix_enable"] > 0.5
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        if not (use_c_boiler or use_c_precond):
            return super().get_action(obs)

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw = self.schedule.detect_occupancy(
            obs, hour, dow, self.n_total_zones
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            for z in ahu["zones"]:
                t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
                if z.flow_sp_idx >= 0:
                    raw_f = float(obs[z.flow_sp_idx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z.v_max = min(max(raw_f, 0.05), 10.0)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)

        regime, lead_hr = self.schedule.select_regime(
            is_occupied,
            comfort_soon,
            hour,
            dow,
            all_t_hat,
            self.comfort_lo,
            self.comfort_hi,
            p,
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, z_states, t_out in zip(self.ahu_controllers, ahu_states, ahu_oats):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            # Bỏ phần sưởi dư +0.15K ở precond lạnh vì internal gain lúc 06:00 vốn làm ấm phòng
            if use_c_precond and regime == "precond" and t_out < 285.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= 0.26:
                    for zi, z in enumerate(ahu["zones"]):
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 - p["precond_heat_rate"] * lead_hr,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_gas,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_gas,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        if use_c_boiler:
            hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v12(
                any_building_heat,
                max_v_20,
                sum_v_20,
                q_rh_tot,
                max_building_heat_err,
                regime,
                self.schedule.seen_occ_today,
                mean_oat,
                hour,
                self.evening_start_hour,
                t_w_sensor,
                has_boiler_tank,
                self.water_temp_bounds,
                self.water_dp_bounds,
                w_elec,
                w_gas,
                p,
            )
        else:
            hws_on, t_w_set, target_dp, dp_scale = optimize_hws_and_pump(
                any_building_heat,
                max_v_20,
                sum_v_20,
                q_rh_tot,
                max_building_heat_err,
                regime,
                mean_oat,
                hour,
                self.evening_start_hour,
                t_w_sensor,
                has_boiler_tank,
                self.water_temp_bounds,
                self.water_dp_bounds,
                w_elec,
                w_gas,
                p,
            )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [9/22] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/graph_builder.py
# ==============================================================================

def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra == rb:
        return
    if ra < rb:
        parent[rb] = ra
    else:
        parent[ra] = rb


def _label_interior_components_numpy(interior_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Gán nhãn thành phần liên thông 4 hướng bằng Run-Length Union-Find (khớp row-major `cv2`)."""
    h, w = interior_mask.shape
    m_u8 = np.ascontiguousarray(interior_mask, dtype=np.uint8)
    padded = np.zeros((h, w + 2), dtype=np.uint8)
    padded[:, 1:-1] = m_u8
    diffs = np.diff(padded, axis=1)

    runs_per_row: list[list[tuple[int, int, int]]] = [[] for _ in range(h)]
    parent: list[int] = []

    rs_all, cs_all = np.nonzero(diffs == 1)
    _, ce_all = np.nonzero(diffs == 255)  # uint8 wrap-around: 0 - 1 == 255

    prev_runs: list[tuple[int, int, int]] = []
    n_runs = int(len(rs_all))
    idx = 0
    for r in range(h):
        cur_runs: list[tuple[int, int, int]] = []
        while idx < n_runs and int(rs_all[idx]) == r:
            rid = len(parent)
            parent.append(rid)
            cur_runs.append((int(cs_all[idx]), int(ce_all[idx]), rid))
            idx += 1

        if cur_runs and prev_runs:
            i, j = 0, 0
            na, nb = len(prev_runs), len(cur_runs)
            while i < na and j < nb:
                s1, e1, id1 = prev_runs[i]
                s2, e2, id2 = cur_runs[j]
                if s1 < e2 and s2 < e1:
                    _union(parent, id1, id2)
                if e1 <= e2:
                    i += 1
                else:
                    j += 1

        runs_per_row[r] = cur_runs
        prev_runs = cur_runs

    root_to_label: dict[int, int] = {}
    next_label = 1
    labels = np.zeros((h, w), dtype=np.int32)
    for r in range(h):
        for c_s, c_e, rid in runs_per_row[r]:
            rt = _find(parent, rid)
            lbl = root_to_label.get(rt)
            if lbl is None:
                lbl = next_label
                root_to_label[rt] = lbl
                next_label += 1
            labels[r, c_s:c_e] = lbl

    return labels, next_label - 1


def extract_building_graph(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    ahu_zone_assignments: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Trích xuất đồ thị không gian `Zone<->Zone` + hình học cho tất cả `VAV_k`."""
    ordered_vavs: list[str] = []
    room_to_vav: dict[str, str] = {}
    for ahu_id in sorted(ahu_zone_assignments.keys()):
        for room_name in ahu_zone_assignments[ahu_id]:
            vav_id = room_name.replace("room_", "VAV_")
            ordered_vavs.append(vav_id)
            room_to_vav[room_name] = vav_id

    if zone_map is None and floor_plan is not None:
        zone_map = floor_plan

    if zone_map is None or not isinstance(zone_map, np.ndarray) or zone_map.ndim != 2:
        return _fallback_graph(ahu_zone_assignments)

    zmap = np.asarray(zone_map)
    # Tái lập guarantee_air_padding_in_frame nhẹ nếu biên chưa phải không khí ngoài trời (=2)
    need_pad_top = not bool(np.all(zmap[0, :] == 2))
    need_pad_bot = not bool(np.all(zmap[-1, :] == 2))
    need_pad_left = not bool(np.all(zmap[:, 0] == 2))
    need_pad_right = not bool(np.all(zmap[:, -1] == 2))
    if need_pad_top or need_pad_bot or need_pad_left or need_pad_right:
        zmap = np.pad(
            zmap,
            ((1 if need_pad_top else 0, 1 if need_pad_bot else 0), (1 if need_pad_left else 0, 1 if need_pad_right else 0)),
            mode="constant",
            constant_values=2,
        )

    interior_mask = zmap == 0
    labels, n_comp = _label_interior_components_numpy(interior_mask)
    if n_comp <= 0:
        return _fallback_graph(ahu_zone_assignments)

    counts = np.bincount(labels.ravel(), minlength=n_comp + 1)
    ext_mask = zmap == 2

    # Vách ngăn tường ngoài dày ~2 CV hoặc tường trong dày ~1-2 CV; kiểm tra lân cận trong dải 1..3 bước
    ext_near = np.zeros_like(interior_mask, dtype=bool)
    wall_zone = np.zeros_like(interior_mask, dtype=bool)
    for shift in (1, 2):
        ext_near[shift:, :] |= ext_mask[:-shift, :]
        ext_near[:-shift, :] |= ext_mask[shift:, :]
        ext_near[:, shift:] |= ext_mask[:, :-shift]
        ext_near[:, :-shift] |= ext_mask[:, shift:]

    wall_mask = zmap == 1
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sr = slice(max(0, dr), labels.shape[0] + min(0, dr))
        sc = slice(max(0, dc), labels.shape[1] + min(0, dc))
        tr = slice(max(0, -dr), labels.shape[0] - max(0, dr))
        tc = slice(max(0, -dc), labels.shape[1] - max(0, dc))
        wall_zone[tr, tc] |= interior_mask[tr, tc] & (wall_mask[sr, sc] | ext_mask[sr, sc])

    ext_boundary_pix = interior_mask & ext_near
    ext_counts = np.bincount(labels[ext_boundary_pix], minlength=n_comp + 1)
    wall_counts = np.bincount(labels[wall_zone], minlength=n_comp + 1)

    # Tìm cặp phòng lân cận qua vách ngăn (bước 2 hoặc 3 ô dọc/ngang, qua các ô != 0)
    adj_counts: dict[tuple[int, int], int] = {}
    base_scale = int(n_comp + 1)
    for gap in (2, 3):
        # Dọc
        a = labels[:-gap, :]
        b = labels[gap:, :]
        mid_ok = labels[1 : labels.shape[0] - gap + 1, :] == 0
        if gap == 3:
            mid_ok &= labels[2 : labels.shape[0] - 1, :] == 0
        valid = (a > 0) & (b > 0) & (a != b) & mid_ok
        if np.any(valid):
            pairs = a[valid].astype(np.int64) * base_scale + b[valid].astype(np.int64)
            u_p, u_c = np.unique(pairs, return_counts=True)
            for p_val, c_val in zip(u_p, u_c):
                u_i, v_i = int(p_val // base_scale), int(p_val % base_scale)
                adj_counts[(u_i, v_i)] = adj_counts.get((u_i, v_i), 0) + int(c_val)
                adj_counts[(v_i, u_i)] = adj_counts.get((v_i, u_i), 0) + int(c_val)
        # Ngang
        a = labels[:, :-gap]
        b = labels[:, gap:]
        mid_ok = labels[:, 1 : labels.shape[1] - gap + 1] == 0
        if gap == 3:
            mid_ok &= labels[:, 2 : labels.shape[1] - 1] == 0
        valid = (a > 0) & (b > 0) & (a != b) & mid_ok
        if np.any(valid):
            pairs = a[valid].astype(np.int64) * base_scale + b[valid].astype(np.int64)
            u_p, u_c = np.unique(pairs, return_counts=True)
            for p_val, c_val in zip(u_p, u_c):
                u_i, v_i = int(p_val // base_scale), int(p_val % base_scale)
                adj_counts[(u_i, v_i)] = adj_counts.get((u_i, v_i), 0) + int(c_val)
                adj_counts[(v_i, u_i)] = adj_counts.get((v_i, u_i), 0) + int(c_val)

    # Diện tích chuẩn: 1 CV mặc định 0.2m x 0.2m = 0.04 m^2
    all_areas = [max(1, int(counts[k])) * 0.04 for k in range(1, n_comp + 1)]
    med_area = float(np.median(all_areas)) if all_areas else 25.0

    # Xây adjacency dict per comp id -> VAV id
    comp_neighbors: dict[int, dict[str, float]] = {k: {} for k in range(1, n_comp + 1)}
    raw_by_src: dict[int, dict[int, float]] = {k: {} for k in range(1, n_comp + 1)}
    for (u_i, v_i), cnt in adj_counts.items():
        if f"room_{v_i}" in room_to_vav:
            raw_by_src[u_i][v_i] = float(cnt)

    zones_info: dict[str, dict[str, Any]] = {}
    for comp_id in range(1, n_comp + 1):
        rname = f"room_{comp_id}"
        if rname not in room_to_vav:
            continue
        vid = room_to_vav[rname]
        area_m2 = max(1.0, float(counts[comp_id]) * 0.04)
        w_tot = max(float(wall_counts[comp_id]), 1.0)
        ext_ratio = min(1.0, max(0.0, float(ext_counts[comp_id]) / w_tot))

        nbr_raw = raw_by_src.get(comp_id, {})
        nbr_sum = sum(nbr_raw.values())
        nbr_weights: dict[str, float] = {}
        if nbr_sum > 0.0:
            for nb_c, val in nbr_raw.items():
                nbr_weights[room_to_vav[f"room_{nb_c}"]] = val / nbr_sum

        zones_info[vid] = {
            "area_m2": area_m2,
            "area_rel": area_m2 / max(med_area, 1e-6),
            "ext_wall_ratio": ext_ratio,
            "nbr_degree": len(nbr_weights),
            "nbr_weights": nbr_weights,
        }

    # Bổ sung fallback an toàn cho VAV nếu chưa khớp số thành phần
    for vid in ordered_vavs:
        if vid not in zones_info:
            zones_info[vid] = {
                "area_m2": med_area,
                "area_rel": 1.0,
                "ext_wall_ratio": 0.4,
                "nbr_degree": 0,
                "nbr_weights": {},
            }

    return {"has_spatial_graph": True, "n_components": n_comp, "med_area_m2": med_area, "zones": zones_info}


def _fallback_graph(ahu_zone_assignments: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    zones_info: dict[str, dict[str, Any]] = {}
    for ahu_id in sorted(ahu_zone_assignments.keys()):
        rooms = list(ahu_zone_assignments[ahu_id])
        vids = [r.replace("room_", "VAV_") for r in rooms]
        n_v = len(vids)
        for v in vids:
            nbrs = {o: 1.0 / max(n_v - 1, 1) for o in vids if o != v}
            zones_info[v] = {
                "area_m2": 25.0,
                "area_rel": 1.0,
                "ext_wall_ratio": 0.4,
                "nbr_degree": len(nbrs),
                "nbr_weights": nbrs,
            }
    return {"has_spatial_graph": False, "n_components": len(zones_info), "med_area_m2": 25.0, "zones": zones_info}


# ==============================================================================
# [10/22] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/forecaster.py
# ==============================================================================

OAT_FEAT_DIM = 11
OAT_HORIZONS = 4  # [+1h (12b), +2h (24b), +4h (48b), +6h (72b)]


def extract_oat_features(oat_hist: list[float], hour: float) -> np.ndarray:
    """Trích xuất vector đặc trưng 11 chiều bất biến vị trí từ lịch sử OAT 5 phút/bước."""
    n = len(oat_hist)
    cur = oat_hist[-1] if n > 0 else 288.0
    t_1h = oat_hist[-13] if n >= 13 else oat_hist[0]
    t_3h = oat_hist[-37] if n >= 37 else oat_hist[0]
    t_6h = oat_hist[-73] if n >= 73 else oat_hist[0]
    t_24h = oat_hist[0] if n >= 288 else oat_hist[0]
    day_mean = float(np.mean(oat_hist)) if n > 0 else cur

    rad = 2.0 * math.pi * (hour / 24.0)
    return np.array(
        [
            1.0,
            (cur - 288.0) / 15.0,
            min(max((cur - t_1h) / 5.0, -3.0), 3.0),
            min(max((cur - t_3h) / 8.0, -3.0), 3.0),
            min(max((cur - t_6h) / 10.0, -3.0), 3.0),
            min(max((cur - t_24h) / 12.0, -3.0), 3.0),
            math.sin(rad),
            math.cos(rad),
            math.sin(2.0 * rad),
            math.cos(2.0 * rad),
            (day_mean - 288.0) / 15.0,
        ],
        dtype=np.float64,
    )


class DiurnalOATForecaster:
    """Bộ dự báo biến thiên OAT đa chân trời `[dT_+1h, dT_+2h, dT_+4h, dT_+6h]` (Kelvin)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        self.oat_hist: list[float] = []
        if weights is None:
            self.W = np.zeros((OAT_FEAT_DIM, OAT_HORIZONS), dtype=np.float64)
            self.is_zero = True
        else:
            self.W = np.asarray(weights["W"], dtype=np.float64).reshape(OAT_FEAT_DIM, OAT_HORIZONS)
            self.is_zero = float(np.max(np.abs(self.W))) == 0.0

    def update(self, mean_oat: float, hour: float) -> tuple[float, float, float, float]:
        """Cập nhật bộ đệm 288 bước (24h) và trả về dự báo `(dT_+1h, dT_+2h, dT_+4h, dT_+6h)`."""
        self.oat_hist.append(float(mean_oat))
        if len(self.oat_hist) > 288:
            del self.oat_hist[0]
        if self.is_zero or len(self.oat_hist) < 6:
            return 0.0, 0.0, 0.0, 0.0
        feat = extract_oat_features(self.oat_hist, hour)
        pred = np.clip(feat @ self.W, -12.0, 12.0)
        return float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3])


class OccupancySurvivalFilter:
    """Theo dõi mức lấp đầy chuẩn hóa theo tòa nhà & xu hướng rời đi 30 phút."""

    def __init__(self, num_occupants_idx: int) -> None:
        self.idx = int(num_occupants_idx)
        self.min_occ: float | None = None
        self.peak_occ: float = 1e-3
        self.hist: list[float] = []

    def update(self, obs: np.ndarray, hour: float, evening_start_hour: int) -> tuple[float, float, float]:
        """Trả về `(occ_frac, occ_trend_30m, est_rem_occ_hr)`."""
        raw = 0.0
        if self.idx >= 0:
            val = float(obs[self.idx])
            if math.isfinite(val):
                if self.min_occ is None or val < self.min_occ:
                    self.min_occ = val
                zero_ref = 0.0 if self.min_occ is None else min(0.0, self.min_occ)
                raw = max(0.0, val - zero_ref)
                if raw > self.peak_occ:
                    self.peak_occ = raw

        self.hist.append(raw)
        if len(self.hist) > 12:
            del self.hist[0]

        occ_frac = min(1.0, raw / max(self.peak_occ, 1e-3)) if self.peak_occ > 0.05 else (1.0 if raw > 1e-4 else 0.0)
        prev_6 = self.hist[-7] if len(self.hist) >= 7 else self.hist[0]
        occ_trend = min(1.0, max(-1.0, (raw - prev_6) / max(self.peak_occ, 1e-3))) if self.peak_occ > 0.05 else 0.0
        rem_hr = max(0.0, float(evening_start_hour) - hour) / 13.0
        return float(occ_frac), float(occ_trend), float(min(1.0, rem_hr))


# ==============================================================================
# [11/22] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/thermal_gnn.py
# ==============================================================================

class GeomThermalPriorMLP:
    """Mạng MLP thuần NumPy ánh xạ hình học vùng -> tiên nghiệm tham số nhiệt."""

    IN_DIM = 5
    HID_DIM = 16
    OUT_DIM = 3

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(self.IN_DIM, self.HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(self.HID_DIM)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(self.HID_DIM, self.OUT_DIM)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(self.OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 13) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(GeomThermalPriorMLP.IN_DIM, GeomThermalPriorMLP.HID_DIM)).tolist(),
            "b1": np.zeros(GeomThermalPriorMLP.HID_DIM, dtype=np.float64).tolist(),
            "W2": np.zeros((GeomThermalPriorMLP.HID_DIM, GeomThermalPriorMLP.OUT_DIM), dtype=np.float64).tolist(),
            "b2": np.zeros(GeomThermalPriorMLP.OUT_DIM, dtype=np.float64).tolist(),
        }

    def predict_prior(
        self, area_m2: float, ext_wall_ratio: float, nbr_degree: int, area_rel: float, v_max: float
    ) -> tuple[float, float, float]:
        """Trả về `(b_z_init, c_out_init, a_nbr_init)` bị chặn biên vật lý."""
        if self.is_zero:
            return 0.40, 0.015, 0.04
        x = np.array(
            [
                math.log(max(area_m2, 1.0)) / 4.0 - 0.8,
                min(max(ext_wall_ratio, 0.0), 1.0),
                min(max(float(nbr_degree), 0.0), 8.0) / 6.0,
                math.log(min(max(area_rel, 0.1), 5.0)),
                math.log(min(max(v_max, 0.1), 10.0)),
            ],
            dtype=np.float64,
        )
        h = np.tanh(x @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2)
        bz_0 = min(max(0.40 * math.exp(0.8 * float(out[0])), 0.08), 1.60)
        cout_0 = min(max(0.015 * math.exp(1.2 * float(out[1])), 0.002), 0.10)
        anbr_0 = min(max(0.04 + 0.08 * float(out[2]), 0.005), 0.20)
        return bz_0, cout_0, anbr_0


class GraphZoneThermalModel:
    """Bộ lọc Kalman-7 liên kết đồ thị phòng (`use_graph_kalman=True`) hoặc Kalman-6 (`False`)."""

    def __init__(self, zone_meta: Mapping[str, Any], use_graph_kalman: bool = True) -> None:
        self.vav_id: str = str(zone_meta["vav_id"])
        self.zt_idx: int = int(zone_meta["zt_idx"])
        self.flow_sp_idx: int = int(zone_meta["flow_sp_idx"])
        self.damper_idx: int | None = zone_meta["damper_idx"]
        self.reheat_idx: int | None = zone_meta["reheat_idx"]

        self.use_graph_kalman: bool = bool(use_graph_kalman)
        self.area_m2: float = float(zone_meta.get("area_m2", 25.0))
        self.area_rel: float = float(zone_meta.get("area_rel", 1.0))
        self.ext_wall_ratio: float = float(zone_meta.get("ext_wall_ratio", 0.4))
        self.nbr_degree: int = int(zone_meta.get("nbr_degree", 0))
        self.nbr_weights: dict[str, float] = dict(zone_meta.get("nbr_weights", {}))

        self.v_max: float = 2.0
        bz_0 = float(zone_meta.get("bz_prior", 0.40)) if self.use_graph_kalman else 0.40
        cout_0 = float(zone_meta.get("cout_prior", 0.015)) if self.use_graph_kalman else 0.015
        anbr_0 = float(zone_meta.get("anbr_prior", 0.04)) if (self.use_graph_kalman and self.nbr_weights) else 0.0

        # [b_z, a_wall, a_slab, c_out, d_0, d_ig, a_nbr]
        self.theta = np.array([bz_0, 0.35, 0.05, cout_0, 0.0, 0.05, anbr_0], dtype=np.float64)
        self.P = np.diag([0.50, 0.25, 0.10, 0.02, 0.30, 0.10, 0.02 if anbr_0 > 0.0 else 0.0]).astype(np.float64)

        self.t_obs_prev: float | None = None
        self.t_wall_prev: float | None = None
        self.t_slab_prev: float | None = None
        self.u_prev1: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.u_prev2: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.cm_prev1: float = 0.0
        self.cm_prev2: float = 0.0
        self.oat_prev1: float = 295.0
        self.oat_prev2: float = 295.0
        self.nbr_prev1: float = 295.0
        self.nbr_prev2: float = 295.0

        self.last_flow: float = 0.0
        self.int_k: float = 0.0

    def _smith_predict(self, t_obs: float, t_wall: float, t_slab: float, t_nbr_1: float) -> float:
        ca1, t_sa1, q_rh1, on1 = self.u_prev1
        th = self.theta
        b_kw = float(th[0]) / 1000.0
        nbr_term = float(th[6]) * (t_nbr_1 - t_obs) if self.use_graph_kalman and self.nbr_weights else 0.0
        drift = (
            float(th[1]) * (t_wall - t_obs)
            + float(th[2]) * (t_slab - t_obs)
            + float(th[3]) * (self.oat_prev1 - t_obs)
            + float(th[4])
            + float(th[5]) * self.cm_prev1
            + nbr_term
        )
        if on1:
            t_hat = (t_obs + drift + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
        else:
            t_hat = t_obs + drift
        return min(max(t_hat, t_obs - 6.0), t_obs + 6.0)

    def update_and_predict(
        self,
        step_idx: int,
        t_obs: float,
        t_out: float,
        cm_f: float,
        t_nbr_now: float | None = None,
        huber_clip: float = 1.20,
    ) -> tuple[float, float, float, float]:
        """Cập nhật Graph Kalman với Huber clipping và trả về `(t_hat, t_wall_k, t_slab_k, sigma_z)`."""
        nbr_cur = t_obs if t_nbr_now is None else float(t_nbr_now)
        if step_idx == 0 or self.t_obs_prev is None:
            self.t_obs_prev = t_obs
            self.t_wall_prev = t_obs
            self.t_slab_prev = t_obs
            self.nbr_prev1 = nbr_cur
            self.nbr_prev2 = nbr_cur
            t_hat = t_obs
            t_wall_k = t_obs
            t_slab_k = t_obs
        elif step_idx == 1:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev, self.nbr_prev1)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat
        else:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            ca2, t_sa2, q_rh2, on2 = self.u_prev2
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            tp = self.t_obs_prev
            use_nbr = self.use_graph_kalman and bool(self.nbr_weights)
            d_nbr_2 = (self.nbr_prev2 - tp) if use_nbr else 0.0
            phi = np.array(
                [
                    q_exact_kw,
                    self.t_wall_prev - tp,
                    self.t_slab_prev - tp,
                    self.oat_prev2 - tp,
                    1.0,
                    self.cm_prev2,
                    d_nbr_2,
                ],
                dtype=np.float64,
            )

            p_cov = self.P.copy()
            p_cov[0, 0] += 3e-4 if abs(q_exact_kw) > 0.3 else 1e-6
            p_cov[1, 1] += 1e-4
            p_cov[2, 2] += 3e-5
            p_cov[3, 3] += 2e-5
            p_cov[4, 4] += 0.008
            p_cov[5, 5] += 2e-4 if self.cm_prev2 > 0.5 else 1e-6
            if use_nbr:
                p_cov[6, 6] += 2e-5

            innov = (t_obs - tp) - float(phi @ self.theta)
            innov_eff = min(max(innov, -huber_clip), huber_clip)

            s_cov = float(phi @ p_cov @ phi) + 0.015
            k_gain = (p_cov @ phi) / s_cov
            th = self.theta + k_gain * innov_eff
            th[0] = min(max(float(th[0]), 0.04), 2.50)
            th[1] = min(max(float(th[1]), 0.0), 0.85)
            th[2] = min(max(float(th[2]), 0.0), 0.45)
            th[3] = min(max(float(th[3]), 0.0), 0.25)
            th[4] = min(max(float(th[4]), -2.5), 2.5)
            th[5] = min(max(float(th[5]), 0.0), 2.0)
            th[6] = min(max(float(th[6]), 0.0), 0.35) if use_nbr else 0.0

            p_cov = p_cov - np.outer(k_gain, phi @ p_cov)
            p_cov = 0.5 * (p_cov + p_cov.T)
            n_dim = 7 if use_nbr else 6
            for i in range(n_dim):
                p_cov[i, i] = min(max(float(p_cov[i, i]), 1e-6), 4.0)
            if not use_nbr:
                p_cov[6, :] = 0.0
                p_cov[:, 6] = 0.0

            self.theta = th
            self.P = p_cov
            self.t_wall_prev = 0.88 * self.t_wall_prev + 0.12 * t_obs
            self.t_slab_prev = 0.98 * self.t_slab_prev + 0.02 * t_obs
            self.t_obs_prev = t_obs

            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev, self.nbr_prev1)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat

        d_nbr_p = (nbr_cur - t_hat) if (self.use_graph_kalman and self.nbr_weights) else 0.0
        phi_p = np.array(
            [0.0, t_wall_k - t_hat, t_slab_k - t_hat, t_out - t_hat, 1.0, cm_f, d_nbr_p],
            dtype=np.float64,
        )
        pred_var = max(0.0, float(phi_p @ self.P @ phi_p))
        sigma_z = min(max(math.sqrt(pred_var + 0.01), 0.05), 0.80)

        self.cm_prev2 = self.cm_prev1
        self.cm_prev1 = cm_f
        self.oat_prev2 = self.oat_prev1
        self.oat_prev1 = t_out
        self.nbr_prev2 = self.nbr_prev1
        self.nbr_prev1 = nbr_cur
        return t_hat, t_wall_k, t_slab_k, sigma_z

    def predict_free_next(
        self,
        t_hat: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        t_nbr: float | None = None,
    ) -> float:
        """Dự đoán nhiệt độ vùng ở bước kế tiếp khi tắt HVAC (có truyền nhiệt lân cận)."""
        th = self.theta
        nbr_term = (
            float(th[6]) * (float(t_nbr) - t_hat)
            if (self.use_graph_kalman and self.nbr_weights and t_nbr is not None)
            else 0.0
        )
        return (
            t_hat
            + float(th[1]) * (t_wall_k - t_hat)
            + float(th[2]) * (t_slab_k - t_hat)
            + float(th[3]) * (t_out - t_hat)
            + float(th[4])
            + float(th[5]) * cm_f
            + nbr_term
        )

    def rollout_free_drift(
        self,
        t_start: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        steps: int,
        t_nbr: float | None = None,
    ) -> list[float]:
        """Mô phỏng quỹ đạo thả trôi tự do `steps` bước."""
        th = self.theta
        a_w, a_s, c_out, d_0, d_ig, a_nbr = (
            float(th[1]),
            float(th[2]),
            float(th[3]),
            float(th[4]),
            float(th[5]),
            float(th[6]) if (self.use_graph_kalman and self.nbr_weights and t_nbr is not None) else 0.0,
        )
        nbr_ref = t_start if t_nbr is None else float(t_nbr)
        tz, tw, ts = t_start, t_wall_k, t_slab_k
        traj: list[float] = []
        for _ in range(steps):
            tz = (
                tz
                + a_w * (tw - tz)
                + a_s * (ts - tz)
                + c_out * (t_out - tz)
                + d_0
                + d_ig * cm_f
                + a_nbr * (nbr_ref - tz)
            )
            tw = 0.88 * tw + 0.12 * tz
            ts = 0.98 * ts + 0.02 * tz
            traj.append(tz)
        return traj

    def record_action(
        self,
        ca_act: float,
        t_sa: float,
        q_reheat: float,
        on: bool,
        flow_m3s: float,
    ) -> None:
        self.u_prev2 = self.u_prev1
        self.u_prev1 = (ca_act, t_sa, q_reheat, on)
        self.last_flow = flow_m3s


# ==============================================================================
# [12/22] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/models.py
# ==============================================================================

ZONE_RAW_DIM = 12
ZONE_EMB_DIM = 8
AHU_POOL_DIM = 20
ZONE_HEAD_IN_DIM = 20  # h_z (8) + m_nbr (8) + ahu_pool[:4] (4)
PLANT_IN_DIM = 10


class _MLP:
    """MLP 2 lớp `in -> hid (tanh) -> out`, khởi tạo lớp cuối tại 0."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        weights: Mapping[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.out_dim = int(out_dim)
        if weights is None:
            weights = self.init_zero(self.in_dim, self.hid_dim, self.out_dim, seed=seed)
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(self.in_dim, self.hid_dim)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(self.hid_dim)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(self.hid_dim, self.out_dim)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(self.out_dim)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(in_dim: int, hid_dim: int, out_dim: int, seed: int = 42) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(in_dim, hid_dim)).tolist(),
            "b1": np.zeros(hid_dim, dtype=np.float64).tolist(),
            "W2": np.zeros((hid_dim, out_dim), dtype=np.float64).tolist(),
            "b2": np.zeros(out_dim, dtype=np.float64).tolist(),
        }

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        """Lan truyền thẳng trả về logit trước hàm kích hoạt đầu ra."""
        h = np.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def n_trainable(self, train_encoder: bool = True) -> int:
        if train_encoder:
            return self.W1.size + self.b1.size + self.W2.size + self.b2.size
        return self.W2.size + self.b2.size

    def get_flat(self, include_l1: bool = True) -> np.ndarray:
        if include_l1:
            return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])
        return np.concatenate([self.W2.ravel(), self.b2.ravel()])

    def set_flat(self, vec: np.ndarray, include_l1: bool = True) -> None:
        v = np.asarray(vec, dtype=np.float64)
        idx = 0
        if include_l1:
            n = self.W1.size
            self.W1 = v[idx : idx + n].reshape(self.W1.shape).copy()
            idx += n
            n = self.b1.size
            self.b1 = v[idx : idx + n].reshape(self.b1.shape).copy()
            idx += n
        n = self.W2.size
        self.W2 = v[idx : idx + n].reshape(self.W2.shape).copy()
        idx += n
        n = self.b2.size
        self.b2 = v[idx : idx + n].reshape(self.b2.shape).copy()
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }


class ZoneEncoder:
    """Bộ mã hóa đặc trưng vùng dùng chung (`12 -> 8 tanh`)."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 101) -> None:
        if weights is None:
            rng = np.random.default_rng(seed)
            self.W = rng.normal(0.0, 0.30, size=(ZONE_RAW_DIM, ZONE_EMB_DIM))
            self.b = np.zeros(ZONE_EMB_DIM, dtype=np.float64)
        else:
            self.W = np.asarray(weights["W"], dtype=np.float64).reshape(ZONE_RAW_DIM, ZONE_EMB_DIM)
            self.b = np.asarray(weights["b"], dtype=np.float64).reshape(ZONE_EMB_DIM)

    def encode(self, x_zones: np.ndarray) -> np.ndarray:
        """Ánh xạ `(N_z, 12) -> (N_z, 8)`."""
        return np.tanh(x_zones @ self.W + self.b)

    def get_flat(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b.ravel()])

    def set_flat(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64)
        n = self.W.size
        self.W = v[:n].reshape(self.W.shape).copy()
        self.b = v[n : n + self.b.size].reshape(self.b.shape).copy()

    def to_dict(self) -> dict[str, Any]:
        return {"W": self.W.tolist(), "b": self.b.tolist()}


class HeteroGNNEcoPolicy:
    """Chính sách Heterogeneous GNN RL-MPC (Zone<->Zone + Zone->AHU + Plant)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        w = weights or {}
        self.zone_encoder = ZoneEncoder(w.get("zone_encoder"), seed=101)
        self.eco_head = _MLP(AHU_POOL_DIM, 12, 2, weights=w.get("eco_head"), seed=202)
        self.zone_head = _MLP(ZONE_HEAD_IN_DIM, 10, 2, weights=w.get("zone_head"), seed=303)
        self.plant_head = _MLP(PLANT_IN_DIM, 10, 2, weights=w.get("plant_head"), seed=404)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "HeteroGNNEcoPolicy":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_encoder": self.zone_encoder.to_dict(),
            "eco_head": self.eco_head.to_dict(),
            "zone_head": self.zone_head.to_dict(),
            "plant_head": self.plant_head.to_dict(),
        }

    def predict_ahu_and_zones(
        self,
        h_ahu: np.ndarray,
        m_nbr_ahu: np.ndarray,
        ahu_scalars: Sequence[float],
    ) -> tuple[tuple[float, float], np.ndarray]:
        """Suy luận đồng thời `eco_mult=(m_heat, m_cool)` và `d_zone=(N_a, 2)` cho một AHU."""
        n_z = h_ahu.shape[0]
        if n_z == 0:
            return (0.0, 0.0), np.zeros((0, 2), dtype=np.float64)

        h_mean = np.mean(h_ahu, axis=0)
        h_max = np.max(h_ahu, axis=0)
        pool_vec = np.concatenate([h_mean[:4], h_max[:4], np.asarray(ahu_scalars, dtype=np.float64)])
        assert pool_vec.shape[0] == AHU_POOL_DIM

        if self.eco_head.is_zero:
            eco_heat, eco_cool = 0.0, 0.0
        else:
            raw_e = self.eco_head.forward_raw(pool_vec)
            # Khởi tạo W2=0,b2=0 -> raw_e=0 -> eco=0.0; chỉ dương khi thực sự mang lại lợi ích
            eco_heat = float(max(0.0, np.tanh(raw_e[0]))) * 1.80
            eco_cool = float(max(0.0, np.tanh(raw_e[1]))) * 1.80

        if self.zone_head.is_zero:
            d_zones = np.zeros((n_z, 2), dtype=np.float64)
        else:
            pool_bc = np.broadcast_to(h_mean[:4], (n_z, 4))
            z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
            d_zones = np.tanh(self.zone_head.forward_raw(z_in)) * 0.20

        return (eco_heat, eco_cool), d_zones

    def predict_plant(self, plant_feat: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_hrem_mult, d_precond_lag)` cho Boiler/ASHP và pha precond."""
        if self.plant_head.is_zero:
            return 0.0, 0.0
        raw_p = self.plant_head.forward_raw(plant_feat)
        out = np.tanh(raw_p)
        return float(out[0]) * 0.40, float(out[1]) * 0.06


# ==============================================================================
# [13/22] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/policy.py
# ==============================================================================

REGIME_TO_ID = {"unoccupied": 0, "precond": 1, "occupied": 2}


class GNNRLMPCV13Policy(PhysicsOptMPCV12Policy):
    """Chính sách Heterogeneous GNN + RL-MPC trên nền `PhysicsOptMPCV12Policy`."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=params)
        art = artifacts or {}

        self.use_graph_kalman = bool(art.get("use_graph_kalman", False))
        self.alpha_eco = float(art.get("alpha_eco", 0.0))
        self.alpha_zone = float(art.get("alpha_zone", 0.0))
        self.alpha_zone_heat = float(art.get("alpha_zone_heat", self.alpha_zone))
        self.alpha_zone_cool = float(art.get("alpha_zone_cool", self.alpha_zone))
        self.alpha_plant = float(art.get("alpha_plant", 0.0))
        self.alpha_plant_hrem = float(art.get("alpha_plant_hrem", self.alpha_plant))
        self.alpha_plant_precond = float(art.get("alpha_plant_precond", self.alpha_plant))

        self.oat_forecaster = DiurnalOATForecaster(art.get("oat_forecaster"))
        self.geom_prior = GeomThermalPriorMLP(art.get("geom_prior"))
        self.gnn_policy = HeteroGNNEcoPolicy.from_dict(art.get("gnn_policy"))
        self.occ_filter = OccupancySurvivalFilter(self.schedule.num_occupants_idx)

        self.building_graph = extract_building_graph(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            building_meta_data["ahu_zone_assignments"],
        )
        zone_graph_map = self.building_graph["zones"]

        # Thay thế `ZoneThermalModel` bằng `GraphZoneThermalModel` kèm đặc trưng đồ thị vùng
        self.zone_by_vav: dict[str, GraphZoneThermalModel] = {}
        self.zone_list_global: list[GraphZoneThermalModel] = []
        for ahu in self.ahu_controllers:
            new_zones: list[GraphZoneThermalModel] = []
            for z in ahu["zones"]:
                g_z = zone_graph_map.get(z.vav_id, {})
                area_m2 = float(g_z.get("area_m2", 25.0))
                area_rel = float(g_z.get("area_rel", 1.0))
                ext_ratio = float(g_z.get("ext_wall_ratio", 0.4))
                nbr_deg = int(g_z.get("nbr_degree", 0))
                bz_0, cout_0, anbr_0 = self.geom_prior.predict_prior(
                    area_m2, ext_ratio, nbr_deg, area_rel, z.v_max
                )
                gz = GraphZoneThermalModel(
                    {
                        "vav_id": z.vav_id,
                        "zt_idx": z.zt_idx,
                        "flow_sp_idx": z.flow_sp_idx,
                        "damper_idx": z.damper_idx,
                        "reheat_idx": z.reheat_idx,
                        "area_m2": area_m2,
                        "area_rel": area_rel,
                        "ext_wall_ratio": ext_ratio,
                        "nbr_degree": nbr_deg,
                        "nbr_weights": g_z.get("nbr_weights", {}),
                        "bz_prior": bz_0,
                        "cout_prior": cout_0,
                        "anbr_prior": anbr_0,
                    },
                    use_graph_kalman=self.use_graph_kalman,
                )
                new_zones.append(gz)
                self.zone_by_vav[gz.vav_id] = gz
                self.zone_list_global.append(gz)
            ahu["zones"] = new_zones

        # Ánh xạ index hàng xóm để truyền thông điệp đồ thị O(|E|)
        self._vav_to_global_idx = {z.vav_id: i for i, z in enumerate(self.zone_list_global)}

    def _is_passthrough(self) -> bool:
        return (
            not self.use_graph_kalman
            and self.alpha_eco == 0.0
            and self.alpha_zone_heat == 0.0
            and self.alpha_zone_cool == 0.0
            and self.alpha_plant_hrem == 0.0
            and self.alpha_plant_precond == 0.0
        )

    def _compute_nbr_temp(self, z: GraphZoneThermalModel, t_obs_map: dict[str, float], fallback: float) -> float:
        if not z.nbr_weights:
            return fallback
        num = 0.0
        den = 0.0
        for nb_id, w_ij in z.nbr_weights.items():
            t_j = t_obs_map.get(nb_id)
            if t_j is not None:
                num += w_ij * t_j
                den += w_ij
        return (num / den) if den > 1e-6 else fallback

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        if self._is_passthrough():
            return super().get_action(obs)

        p = self.params
        use_c_boiler = p["m_c_boiler_fix_enable"] > 0.5
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw = self.schedule.detect_occupancy(
            obs, hour, dow, self.n_total_zones
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0
        occ_frac, _, _ = self.occ_filter.update(obs, hour, self.evening_start_hour)

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0
        _, d_oat_2h, _, d_oat_6h = self.oat_forecaster.update(mean_oat, hour)

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx,
                    t_obs,
                    t_oa,
                    cm_f,
                    t_nbr_now=t_nbr,
                    huber_clip=p["huber_innov_clip"],
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        regime, lead_hr = self.schedule.select_regime(
            is_occupied,
            comfort_soon,
            hour,
            dow,
            all_t_hat,
            self.comfort_lo,
            self.comfort_hi,
            p,
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        # Điều biến `precond` & `Boiler horizon` bằng `PlantForecastHead`
        d_hrem_mult, d_precond_lag = 0.0, 0.0
        if self.alpha_plant_hrem > 0.0 or self.alpha_plant_precond > 0.0:
            hrem_raw = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)
            ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
            tou_now = (float(ptable[int(hour) % 24]) - 18.0) / 2.0
            p_feat = np.array(
                [
                    min(max(d_oat_2h / 6.0, -2.0), 2.0),
                    min(max(d_oat_6h / 8.0, -2.0), 2.0),
                    min(max((mean_oat - 280.0) / 15.0, -2.5), 2.5),
                    (t_w_sensor - 325.0) / 20.0,
                    0.0,
                    min(hrem_raw / 12.0, 1.0),
                    occ_frac,
                    1.0 if has_boiler_tank is True else 0.0,
                    tou_now,
                    REGIME_TO_ID[regime] / 2.0,
                ],
                dtype=np.float64,
            )
            dh, dl = self.gnn_policy.predict_plant(p_feat)
            d_hrem_mult = self.alpha_plant_hrem * dh
            d_precond_lag = self.alpha_plant_precond * dl
            if regime == "precond":
                lead_hr = max(0.0, lead_hr + d_precond_lag)

        # Tính trước toàn bộ mục tiêu và `h_z` để thực hiện 1-hop Graph Message Passing toàn tòa nhà
        ahu_preplans: list[dict[str, Any]] = []
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)
        need_gnn = (
            self.alpha_eco > 0.0 or self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0
        ) and regime == "occupied"

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
        h_idx = int(hour) % 24
        tou_now = (float(ptable[h_idx]) - 18.0) / 2.0
        tou_ahead = (float(ptable[(h_idx + 2) % 24]) - float(ptable[h_idx])) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 4.0, 0.0), 1.0)

        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            if use_c_precond and regime == "precond" and t_out < 285.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= 0.26:
                    for zi, z in enumerate(ahu["zones"]):
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 - p["precond_heat_rate"] * lead_hr,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None

            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        inv_z = 0.6 / max(self.n_total_zones, 1)

        for ahu, pre in zip(self.ahu_controllers, ahu_preplans):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                continue

            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]

            if need_gnn:
                h_ahu = pre["h_ahu"]
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]

                j_prod_1step = 0.0
                for tf in t_free_nexts:
                    dev = max(0.0, self.comfort_lo - tf, tf - self.comfort_hi)
                    if dev > 0.0:
                        sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                        j_prod_1step += inv_z * sf

                fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
                v_min = sum(MIN_DAMPER * z.v_max * fr_min for z in ahu["zones"])
                p_fan_min = v_min * MIN_STATIC_PRESSURE_PA * 1.3 / FAN_EFF
                q_oa_min = 0.3 * v_min * AIR_CP_VOL * abs(float(np.mean(t_hats)) - t_out)
                need_h_raw = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
                need_c_raw = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
                if need_h_raw:
                    c_ahu_min = w_elec * p_fan_min + w_gas * (sum(max(0.0, q) for q in q_reqs) + q_oa_min)
                elif need_c_raw:
                    c_ahu_min = w_elec * (p_fan_min + (sum(max(0.0, -q) for q in q_reqs) + q_oa_min) / CHILLER_COP)
                else:
                    c_ahu_min = 0.0

                n_heat = sum(1 for q in q_reqs if q > Q_NOISE_FLOOR_W)
                n_cool = sum(1 for q in q_reqs if q < -Q_NOISE_FLOOR_W)
                ahu_scalars = [
                    n_heat / max(n_a, 1),
                    n_cool / max(n_a, 1),
                    (n_a - n_heat - n_cool) / max(n_a, 1),
                    min(j_prod_1step * 100.0, 3.0),
                    min(c_ahu_min * 100.0, 3.0),
                    min(max(d_oat_2h / 6.0, -2.0), 2.0),
                    min(max(d_oat_6h / 8.0, -2.0), 2.0),
                    tou_now,
                    tou_ahead,
                    ttc_norm,
                    occ_frac,
                    1.0 if has_boiler_tank is True else 0.0,
                ]
                (eco_h, eco_c), d_zones = self.gnn_policy.predict_ahu_and_zones(
                    h_ahu, m_nbr_ahu, ahu_scalars
                )

                # Đầu 2: Điều chỉnh ngưỡng nhiệt từng vùng bất biến cấu trúc bằng GNN (tách sưởi / làm mát)
                if (self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0) and float(np.max(np.abs(d_zones))) > 0.0:
                    for zi, z in enumerate(ahu["zones"]):
                        if self.alpha_zone_heat > 0.0:
                            d_lo = self.alpha_zone_heat * float(d_zones[zi, 0])
                            t_lo_list[zi] = min(max(t_lo_list[zi] + d_lo, self.comfort_lo - 0.15), self.comfort_hi - 0.50)
                        if self.alpha_zone_cool > 0.0:
                            d_hi = self.alpha_zone_cool * float(d_zones[zi, 1])
                            t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                # Đầu 1: Cổng tắt AHU kinh tế phụ thuộc trạng thái (`EcoSwitchHead`)
                if self.alpha_eco > 0.0 and c_ahu_min > 0.0 and (need_h_raw or need_c_raw):
                    max_dev = max((max(0.0, self.comfort_lo - th, th - self.comfort_hi) for th in t_hats), default=0.0)
                    eco_mult = self.alpha_eco * (eco_h if need_h_raw else eco_c)
                    if max_dev < 0.75 and j_prod_1step < eco_mult * c_ahu_min:
                        ahu_plans.append({"on": False})
                        continue

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_gas,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_gas,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        # Điều chỉnh nhẹ `evening_start_hour` hiệu dụng qua `d_hrem_mult` (giữ nguyên khi `alpha_plant_hrem==0`)
        eff_evening = float(self.evening_start_hour)
        if self.alpha_plant_hrem > 0.0 and d_hrem_mult != 0.0 and regime == "occupied":
            hrem_base = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)
            eff_evening = hour + 1.0 / 12.0 + hrem_base * min(max(1.0 + d_hrem_mult, 0.5), 1.5)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v12(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            int(round(eff_evening)) if d_hrem_mult == 0.0 else eff_evening,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
        )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [14/22] Nguồn từ: smart_buildings/policies/v16_adaptive_gnn_mpc/physics_v16.py
# ==============================================================================

def detect_occupancy_bayesian_v16(
    schedule: Any,
    obs: Any,
    hour: float,
    dow: int,
    n_total_zones: int,
    peak_occ_seen: float,
) -> tuple[bool, bool, bool, float, bool]:
    """Phát hiện có người / ngày lễ kiểu Bayes + cờ `in_holiday_soft_coast`.

    Trả về `(is_occupied, comfort_soon, comfort_mode_raw, new_peak_occ_seen, in_holiday_soft_coast)`.
    """
    if schedule.comfort_now_idx >= 0 and math.isfinite(float(obs[schedule.comfort_now_idx])):
        comfort_now = float(obs[schedule.comfort_now_idx]) > 0.5
    else:
        comfort_now = (dow < 5) and (schedule.morning_start_hour <= hour < schedule.evening_start_hour)

    if schedule.comfort_soon_idx >= 0 and math.isfinite(float(obs[schedule.comfort_soon_idx])):
        comfort_soon = float(obs[schedule.comfort_soon_idx]) > 0.5
    else:
        comfort_soon = False

    if dow != schedule.last_dow or (schedule.last_hour >= 0.0 and hour < schedule.last_hour - 12.0):
        schedule.seen_occ_today = False
        schedule.cm_steps_today = 0
    schedule.last_dow = dow
    schedule.last_hour = hour

    has_occ = False
    new_peak = float(peak_occ_seen)
    if schedule.num_occupants_idx >= 0:
        occ_val = float(obs[schedule.num_occupants_idx])
        if math.isfinite(occ_val):
            if schedule.min_occ_seen is None or occ_val < schedule.min_occ_seen:
                schedule.min_occ_seen = occ_val
            occ_zero = 0.0 if schedule.min_occ_seen is None else min(0.0, schedule.min_occ_seen)
            occ_raw = max(0.0, occ_val - occ_zero)
            has_occ = occ_raw > 1e-4
            if comfort_now and occ_raw > new_peak:
                new_peak = max(new_peak, occ_raw)

    if comfort_now and has_occ:
        schedule.seen_occ_today = True
    schedule.cm_steps_today = (schedule.cm_steps_today + 1) if comfort_now else 0

    if comfort_now and hour >= float(schedule.evening_start_hour) - (1.0 / 12.0) - 1e-3:
        return False, False, comfort_now, new_peak, False
    if not comfort_now:
        return False, comfort_soon, comfort_now, new_peak, False

    if new_peak >= 5.0:
        m_est = max(10.0, new_peak * 1.10)
        hol_steps_hard = max(2, min(8, 1 + int(math.ceil(196.0 / m_est))))
    else:
        hol_steps_hard = 3 if n_total_zones >= 38 else 5

    if not has_occ and not schedule.seen_occ_today and schedule.cm_steps_today >= hol_steps_hard:
        return False, False, comfort_now, new_peak, False

    if not has_occ and schedule.seen_occ_today and hour >= 13.0:
        return False, False, comfort_now, new_peak, False

    # Giữ False dựa trên kiểm chứng fairbanks_7 Tue12: giảm ga/áp ở [3..hol_steps_hard)
    # gây trễ phục hồi sáng nhiều hơn lợi ích tiết kiệm ngày lễ giả định.
    return True, comfort_soon, comfort_now, new_peak, False


def compute_ashp_cop_v16(t_out_k: float) -> float:
    """Tính COP tức thời của bơm nhiệt không khí (khớp `AirSourceHeatPump._calculate_dynamic_cop`)."""
    t_out_c = float(t_out_k) - 273.15
    cop = 3.2 + (t_out_c - 7.0) * 0.05
    return min(max(cop, 1.0), 5.0)


def effective_heat_weight_v16(
    has_boiler_tank: bool | None,
    mean_oat: float,
    w_elec: float,
    w_gas: float,
) -> float:
    """Trả về trọng số chi phí/carbon cho mỗi Watt nhiệt cấp (Boiler dùng gas, ASHP dùng điện/COP)."""
    if has_boiler_tank is False:
        return float(w_elec) / compute_ashp_cop_v16(mean_oat)
    return float(w_gas)


def apply_day1_morning_cooling_v16(
    zones: Sequence[Any],
    t_hats: Sequence[float],
    t_free_nexts: list[float],
    t_lo_list: Sequence[float],
    t_hi_list: list[float],
    gamma_c_list: list[float],
    q_reqs: list[float],
    t_out: float,
    regime: str,
    hour: float,
    morning_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
    params: Mapping[str, float],
) -> None:
    """Bù tải làm mát sáng sớm Ngày 1 khi Kalman chưa học xong bước nhảy nội sinh (`d_ig`)."""
    since_open = hour - float(morning_start_hour)
    if regime != "occupied" or not (0.0 <= since_open < 0.70):
        return
    warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
    if warm_gate <= 0.05:
        return

    t_mid = 0.5 * (comfort_lo + comfort_hi)
    fade = 1.0 - since_open / 0.70
    ig_jump = float(params["ig_drift_jump"])
    base_m = float(params["margin_hi_base"])

    for j, (z, th, tf) in enumerate(zip(zones, t_hats, t_free_nexts)):
        unlearned = max(0.0, ig_jump - float(z.theta[5]))
        if unlearned > 0.08 and th > t_mid:
            extra_m = 0.12 * warm_gate * (unlearned / 0.35) * fade
            t_hi_list[j] = min(t_hi_list[j], comfort_hi - (base_m + extra_m))
            if since_open >= 0.40:
                tf = tf + 0.5 * unlearned * warm_gate * fade
                t_free_nexts[j] = tf
            gamma_c_list[j] = 0.98
            c_eff_z = 1000.0 / float(z.theta[0])
            if tf > t_hi_list[j] or th > t_hi_list[j]:
                qr = c_eff_z * min(0.0, 0.98 * (t_hi_list[j] - tf) + z.int_k)
                q_reqs[j] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr


def plan_ahu_airside_v16(
    zones: Sequence[Any],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    comfort_lo: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    regime: str,
    in_holiday_soft_coast: bool,
) -> tuple[float, float, float, float, float, float]:
    """Kế hoạch AHU kế thừa `plan_ahu_airside` + Holiday Soft-Coast + quét kinh tế áp suất sưởi."""
    sol = plan_ahu_airside(
        zones,
        sat_bounds,
        press_bounds,
        t_out,
        t_w_sensor,
        t_hats,
        t_free_nexts,
        t_lo_list,
        t_hi_list,
        q_reqs,
        comfort_lo,
        n_total_zones,
        w_elec,
        w_heat,
    )
    t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_req = sol
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    if in_holiday_soft_coast:
        return t_set, r_cmd, r_eff, t_mix, t_sa_actual, min(p_floor, press_bounds[1])

    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if (
        regime == "occupied"
        and t_lo_list
        and min(t_lo_list) >= comfort_lo - 0.15
        and need_heat
        and not need_cool
        and p_req > p_floor + 10.0
    ):
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_actual, 0.0) / max(t_cap - t_sa_actual, 0.5)
        inv_z = 0.6 / max(n_total_zones, 1)
        best_p, best_c = p_req, 1e18
        for frac in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
            pk = p_floor + frac * (p_req - p_floor)
            fr = math.sqrt(pk / DESIGN_STATIC_PRESSURE_PA)
            v_tot, q_oa_idle, p_pen = 0.0, 0.0, 0.0
            for z, tf, tl, q in zip(zones, t_free_nexts, t_lo_list, q_reqs):
                ca_f = AIR_CP_VOL * z.v_max * fr
                b_kw = float(z.theta[0]) / 1000.0
                if q > Q_NOISE_FLOOR_W and t_cap > tl + 0.2:
                    d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_f, 1e-6)))
                    q_cap = d_cap * ca_f * (t_cap - tl)
                    q_del = min(q, q_cap)
                    dz = min(d_cap, max(MIN_DAMPER, q_del / max(ca_f * (t_cap - tl), 1.0)))
                    t_end = tf + b_kw * q_del
                    if t_end < comfort_lo:
                        dev = comfort_lo - t_end
                        sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                        p_pen += 2.5 * inv_z * sf
                else:
                    dz = MIN_DAMPER
                    q_oa_idle += dz * ca_f * max(0.0, tl - t_sa_actual)
                v_tot += dz * z.v_max * fr
            cost = w_elec * (v_tot * pk * (2.0 - r_eff) / FAN_EFF) + w_heat * q_oa_idle + p_pen
            if cost < best_c:
                best_c, best_p = cost, pk
        return t_set, r_cmd, r_eff, t_mix, t_sa_actual, best_p

    return sol


def optimize_hws_v16(
    any_building_heat: bool,
    max_v_20: float,
    sum_v_20: float,
    q_rh_tot: float,
    max_building_heat_err: float,
    regime: str,
    seen_occ_today: bool,
    mean_oat: float,
    hour: float,
    evening_start_hour: float | int,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    water_temp_bounds: tuple[float, float],
    water_dp_bounds: tuple[float, float],
    w_elec: float,
    w_gas: float,
    params: Mapping[str, float],
    in_holiday_soft_coast: bool,
) -> tuple[bool, float, float, float]:
    """Tối ưu HWS với siết bơm (`0.995`), nhánh ASHP chính xác (`hi_tw`) và Holiday Soft-Coast."""
    lo_tw, hi_tw = water_temp_bounds
    lo_dp, hi_dp = water_dp_bounds
    hws_on, t_w_set, _, _ = optimize_hws_v12(
        any_building_heat,
        max_v_20,
        sum_v_20,
        q_rh_tot,
        max_building_heat_err,
        regime,
        seen_occ_today,
        mean_oat,
        hour,
        evening_start_hour,
        t_w_sensor,
        has_boiler_tank,
        water_temp_bounds,
        water_dp_bounds,
        w_elec,
        w_gas,
        params,
    )
    if not hws_on:
        return False, lo_tw, lo_dp, 1.0

    dp_floor = min(hi_dp, max(lo_dp, float(params["hws_dp_floor"])))
    target_dp = min(hi_dp, max(dp_floor, hi_dp * (max_v_20 / 0.995) ** 2))
    dp_scale = math.sqrt(max(hi_dp, 1e-6) / max(target_dp, 1e-6))

    if has_boiler_tank is False:
        t_w_set = hi_tw
    elif in_holiday_soft_coast and has_boiler_tank is True:
        t_w_set = lo_tw

    return True, t_w_set, target_dp, dp_scale


# ==============================================================================
# [15/22] Nguồn từ: smart_buildings/policies/v16_adaptive_gnn_mpc/world_model_v16.py
# ==============================================================================

WM16_IN_DIM = 16
WM16_HID1 = 24
WM16_HID2 = 12
WM16_OUT_SCALE = 0.35


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def build_wm16_zone_features(
    zones: Sequence[Any],
    t_obs_map: Mapping[str, float],
    z_states: Sequence[tuple[float, float, float, float]],
    z_nbr_list: Sequence[float],
    t_out: float,
    cm_f: float,
    hour: float,
    t_mid: float,
    last_innovs: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Xây ma trận đặc trưng `(N_a, 16)` giống hệt giữa inference online và huấn luyện."""
    n_a = len(zones)
    x_mat = np.empty((n_a, WM16_IN_DIM), dtype=np.float64)
    ang = 2.0 * math.pi * (float(hour) / 24.0)
    sin_h = math.sin(ang)
    cos_h = math.cos(ang)

    for zi, (z, st, t_nbr) in enumerate(zip(zones, z_states, z_nbr_list)):
        t_obs = float(t_obs_map[z.vav_id])
        _, t_wall_k, t_slab_k, _ = st
        th = z.theta
        ca1, t_sa1, q_rh1, on1 = z.u_prev1
        q_prev1_kw = ((ca1 * (t_sa1 - t_obs) + q_rh1) / 1000.0) if on1 else 0.0
        innov_p = 0.0 if last_innovs is None else float(last_innovs.get(z.vav_id, 0.0))

        x_mat[zi] = [
            _clip((t_obs - t_mid) / 4.0, -3.0, 3.0),
            _clip((t_wall_k - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_slab_k - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_nbr - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_out - t_obs) / 20.0, -2.5, 2.5),
            float(cm_f),
            sin_h,
            cos_h,
            _clip(float(getattr(z, "ext_wall_ratio", 0.4)), 0.0, 1.0),
            math.log(max(float(getattr(z, "area_m2", 25.0)), 1.0)) / 4.0,
            _clip(float(getattr(z, "nbr_degree", 0)) / 6.0, 0.0, 2.0),
            min(max(float(th[0]), 0.0), 2.5),
            min(max(float(th[3]) * 20.0, 0.0), 3.0),
            min(max(float(th[5]), 0.0), 1.0),
            _clip(q_prev1_kw / 5.0, -3.0, 3.0),
            _clip(innov_p / 1.0, -2.0, 2.0),
        ]
    return x_mat


class SpatialResidualWM1Step:
    """MLP 3 lớp thuần NumPy `16 -> 24 -> 12 -> 1` dự đoán phần dư 1-bước `[K]`."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 801) -> None:
        w = weights or self.init_zero(seed=seed)
        self.W1 = np.asarray(w["W1"], dtype=np.float64).reshape(WM16_IN_DIM, WM16_HID1)
        self.b1 = np.asarray(w["b1"], dtype=np.float64).reshape(WM16_HID1)
        self.W2 = np.asarray(w["W2"], dtype=np.float64).reshape(WM16_HID1, WM16_HID2)
        self.b2 = np.asarray(w["b2"], dtype=np.float64).reshape(WM16_HID2)
        self.W3 = np.asarray(w["W3"], dtype=np.float64).reshape(WM16_HID2, 1)
        self.b3 = np.asarray(w["b3"], dtype=np.float64).reshape(1)
        self.is_zero = (
            float(np.max(np.abs(self.W3))) == 0.0 and float(np.max(np.abs(self.b3))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 801) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.20, size=(WM16_IN_DIM, WM16_HID1)).tolist(),
            "b1": np.zeros(WM16_HID1, dtype=np.float64).tolist(),
            "W2": rng.normal(0.0, 0.22, size=(WM16_HID1, WM16_HID2)).tolist(),
            "b2": np.zeros(WM16_HID2, dtype=np.float64).tolist(),
            "W3": np.zeros((WM16_HID2, 1), dtype=np.float64).tolist(),
            "b3": np.zeros(1, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SpatialResidualWM1Step":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "W3": self.W3.tolist(),
            "b3": self.b3.tolist(),
        }

    def predict_batch(self, x_mat: np.ndarray) -> np.ndarray:
        """Trả về vector `(N,)` phần dư nhiệt độ 1-bước `[K]`."""
        n_rows = int(x_mat.shape[0])
        if n_rows == 0 or self.is_zero:
            return np.zeros(n_rows, dtype=np.float64)
        h1 = np.tanh(x_mat @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3)[:, 0] * WM16_OUT_SCALE


# ==============================================================================
# [16/22] Nguồn từ: smart_buildings/policies/v16_adaptive_gnn_mpc/policy.py
# ==============================================================================

DEFAULT_V16_PARAMS: dict[str, float] = {
    **DEFAULT_V12_PARAMS,
    "precond_cool_rate": 12.0,
    "hws_dp_floor": 0.005,
}

V16_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V12_PARAM_BOUNDS,
    "precond_cool_rate": (6.0, 26.0),
    "hws_dp_floor": (0.002, 0.30),
}


class AdaptiveGNNMPCV16Policy(GNNRLMPCV13Policy):
    """Bộ điều khiển Adaptive Physics + 1-Step Spatial World Model + Cooling GNN (`v16`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=None, artifacts=artifacts)
        art = artifacts or {}

        p = dict(DEFAULT_V16_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V16_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        if "precond_cool_rate" in art and art["precond_cool_rate"] is not None:
            lo, hi = V16_PARAM_BOUNDS["precond_cool_rate"]
            p["precond_cool_rate"] = min(max(float(art["precond_cool_rate"]), lo), hi)
        if "hws_dp_floor" in art and art["hws_dp_floor"] is not None:
            lo, hi = V16_PARAM_BOUNDS["hws_dp_floor"]
            p["hws_dp_floor"] = min(max(float(art["hws_dp_floor"]), lo), hi)
        self.params = p

        self.wm16 = SpatialResidualWM1Step.from_dict(art.get("v16_world_model"))
        self.alpha_v16_wm_drift = float(art.get("alpha_v16_wm_drift", 0.0))
        if "alpha_v16_cool_gnn" in art and art["alpha_v16_cool_gnn"] is not None:
            self.alpha_v16_cool_gnn = float(art["alpha_v16_cool_gnn"])
        else:
            self.alpha_v16_cool_gnn = float(self.alpha_zone_cool)

        self.peak_occ_seen: float = 0.0
        self._confirmed_boiler: bool = False
        self._last_innovs: dict[str, float] = {}
        self._prev_pred_obs: dict[str, float] = {}
        self.trace_records: list[dict[str, Any]] | None = [] if collect_traces else None

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        collecting = self.trace_records is not None

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw, self.peak_occ_seen, in_holiday_soft_coast = (
            detect_occupancy_bayesian_v16(
                self.schedule, obs, hour, dow, self.n_total_zones, self.peak_occ_seen
            )
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)
        if has_boiler_tank is True:
            self._confirmed_boiler = True
        elif self._confirmed_boiler:
            has_boiler_tank = True
            self.plant_id.has_boiler_tank = True

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if self._prev_pred_obs and z.vav_id in self._prev_pred_obs:
                self._last_innovs[z.vav_id] = min(max(t_obs - self._prev_pred_obs[z.vav_id], -2.0), 2.0)
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx,
                    t_obs,
                    t_oa,
                    cm_f,
                    t_nbr_now=t_nbr,
                    huber_clip=p["huber_innov_clip"],
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        regime, lead_hr = self.schedule.select_regime(
            is_occupied,
            comfort_soon,
            hour,
            dow,
            all_t_hat,
            self.comfort_lo,
            self.comfort_hi,
            p,
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            collecting
            or (
                self.alpha_v16_wm_drift > 0.0
                and mean_oat > 277.5
                and not self.wm16.is_zero
                and regime in ("occupied", "precond")
            )
        )

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)

        ahu_preplans: list[dict[str, Any]] = []
        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            if use_c_precond and regime == "precond" and t_out < 285.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= 0.26:
                    for zi, z in enumerate(ahu["zones"]):
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 - p["precond_heat_rate"] * lead_hr,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            x_wm_ahu = None
            t_free_obs_list: list[float] | None = None
            if need_wm:
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if (
                    self.alpha_v16_wm_drift > 0.0
                    and wm_warm_gate > 0.0
                    and not self.wm16.is_zero
                    and regime in ("occupied", "precond")
                ):
                    deltas = self.wm16.predict_batch(x_wm_ahu)
                    eff_alpha_wm = self.alpha_v16_wm_drift * wm_warm_gate
                    for zi, (z, th) in enumerate(zip(ahu["zones"], t_hats)):
                        tf = t_free_nexts[zi] + eff_alpha_wm * float(deltas[zi])
                        t_free_nexts[zi] = tf
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                if collecting:
                    t_free_obs_list = []
                    for z, tnb in zip(ahu["zones"], z_nbr_list):
                        assert z.t_wall_prev is not None and z.t_slab_prev is not None
                        t_free_obs_list.append(
                            z.predict_free_next(t_obs_map[z.vav_id], z.t_wall_prev, z.t_slab_prev, t_out, cm_f, t_nbr=tnb)
                        )

            for z in ahu["zones"]:
                assert z.t_wall_prev is not None and z.t_slab_prev is not None
                ca1, t_sa1, q_rh1, on1 = z.u_prev1
                b_kw = float(z.theta[0]) / 1000.0
                to_z = t_obs_map[z.vav_id]
                q1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                tf_obs = z.predict_free_next(to_z, z.t_wall_prev, z.t_slab_prev, t_out, cm_f)
                self._prev_pred_obs[z.vav_id] = tf_obs + b_kw * 1000.0 * q1_kw

            if need_cool_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None

            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "x_wm": x_wm_ahu,
                    "t_free_obs": t_free_obs_list,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, pre in zip(self.ahu_controllers, ahu_preplans):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                continue

            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]

            # GNN biên làm mát từ v13 (đã sửa: rào theo t_out > 297 K + không đè vùng sưởi + giữ gamma_c_list)
            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                assert h_ahu is not None
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]

                pool_bc = np.broadcast_to(np.mean(h_ahu, axis=0)[:4], (n_a, 4))
                z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
                d_zones = np.tanh(self.gnn_policy.zone_head.forward_raw(z_in)) * 0.20

                for zi, z in enumerate(ahu["zones"]):
                    d_hi = self.alpha_v16_cool_gnn * warm_gnn_gate * float(d_zones[zi, 1])
                    t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                    if q_reqs[zi] <= 0.0:
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            apply_day1_morning_cooling_v16(
                ahu["zones"],
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                gamma_c_list,
                q_reqs,
                t_out,
                regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
            )

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside_v16(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_heat,
                regime,
                in_holiday_soft_coast,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v16(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
            in_holiday_soft_coast,
        )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        step_x_wm: list[np.ndarray] | None = [] if collecting else None
        step_t_obs: list[float] | None = [] if collecting else None
        step_t_free_obs: list[float] | None = [] if collecting else None
        step_q_curr_kw: list[float] | None = [] if collecting else None
        step_q_prev1_kw: list[float] | None = [] if collecting else None
        step_b_z: list[float] | None = [] if collecting else None

        for ahu, pre, plan, z_cmds in zip(self.ahu_controllers, ahu_preplans, ahu_plans, v_z_plans):
            if collecting and not pre.get("empty"):
                for zi, z in enumerate(ahu["zones"]):
                    to_z = float(t_obs_map[z.vav_id])
                    ca1, t_sa1, q_rh1, on1 = z.u_prev1
                    q_prev1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                    step_t_obs.append(to_z)
                    step_t_free_obs.append(float(pre["t_free_obs"][zi]))
                    step_q_prev1_kw.append(float(q_prev1_kw))
                    step_b_z.append(float(z.theta[0]))
                step_x_wm.append(pre["x_wm"].astype(np.float32))

            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                if collecting and not pre.get("empty"):
                    step_q_curr_kw.extend([0.0] * len(ahu["zones"]))
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)
                if collecting:
                    to_z = float(t_obs_map[z.vav_id])
                    step_q_curr_kw.append(float((ca_act * (t_sa - to_z) + q_reheat) / 1000.0))

        if collecting and step_x_wm:
            assert self.trace_records is not None
            self.trace_records.append(
                {
                    "x_wm": np.concatenate(step_x_wm, axis=0),
                    "t_obs": np.asarray(step_t_obs, dtype=np.float32),
                    "t_free_obs": np.asarray(step_t_free_obs, dtype=np.float32),
                    "q_curr_kw": np.asarray(step_q_curr_kw, dtype=np.float32),
                    "q_prev1_kw": np.asarray(step_q_prev1_kw, dtype=np.float32),
                    "b_z": np.asarray(step_b_z, dtype=np.float32),
                }
            )

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [17/22] Nguồn từ: smart_buildings/policies/v17_ilc_physics_mpc/physics_v17.py
# ==============================================================================

def compute_heat_static_pressure_v17(
    zones: Sequence[Any],
    t_hats: Sequence[float],
    t_lo_list: Sequence[float],
    q_reqs: Sequence[float],
    t_sa_actual: float,
    t_w_sensor: float,
    p_floor: float,
    p_hi: float,
) -> float:
    """Tính áp suất tĩnh tối thiểu chế độ sưởi với rào Fix A (`t_sa > max(t_lo_z, th) + 3.0`)."""
    if t_w_sensor <= t_sa_actual + 0.5:
        return p_floor
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_actual, 0.0) / max(t_cap - t_sa_actual, 0.5)
    p_ratio_sq = 0.0
    for z, th, t_lo_z, q in zip(zones, t_hats, t_lo_list, q_reqs):
        if q > Q_NOISE_FLOOR_W:
            if t_sa_actual > max(t_lo_z, th) + 3.0:
                v_req = q / (AIR_CP_VOL * (t_sa_actual - t_lo_z))
            elif t_cap > t_lo_z + 0.2:
                q_eff = min(q, ca_sat * (t_cap - t_lo_z))
                v_req = q_eff / (AIR_CP_VOL * (t_cap - t_lo_z))
            else:
                v_req = 0.0
            p_ratio_sq = max(p_ratio_sq, (v_req / max(z.v_max, 0.05)) ** 2)
    return min(max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi)


def plan_ahu_airside_v17(
    zones: Sequence[Any],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    comfort_lo: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    regime: str,
    in_holiday_soft_coast: bool,
) -> tuple[float, float, float, float, float, float]:
    """Kế hoạch AHU cho `v17` kết hợp Fix A và rào bảo vệ áp suất tĩnh Fix B."""
    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    sat_hi = sat_bounds[1]
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    p_hi = press_bounds[1]

    if need_heat and not need_cool:
        t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
        r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
        r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
        t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
        t_sa_actual = min(t_mix, sat_hi)
        p_req = compute_heat_static_pressure_v17(
            zones, t_hats, t_lo_list, q_reqs, t_sa_actual, t_w_sensor, p_floor, p_hi
        )
        sol = (sat_hi, r_cmd, r_eff, t_mix, t_sa_actual, p_req)
    else:
        sol = plan_ahu_airside(
            zones,
            sat_bounds,
            press_bounds,
            t_out,
            t_w_sensor,
            t_hats,
            t_free_nexts,
            t_lo_list,
            t_hi_list,
            q_reqs,
            comfort_lo,
            n_total_zones,
            w_elec,
            w_heat,
        )

    t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_req = sol
    if in_holiday_soft_coast:
        return t_set, r_cmd, r_eff, t_mix, t_sa_actual, min(p_floor, p_hi)

    if (
        regime == "occupied"
        and t_lo_list
        and min(t_lo_list) >= comfort_lo - 0.15
        and min(t_hats) >= comfort_lo - 1.0
        and need_heat
        and not need_cool
        and p_req > p_floor + 10.0
    ):
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_actual, 0.0) / max(t_cap - t_sa_actual, 0.5)
        inv_z = 0.6 / max(n_total_zones, 1)
        best_p, best_c = p_req, 1e18
        for frac in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
            pk = p_floor + frac * (p_req - p_floor)
            fr = math.sqrt(pk / DESIGN_STATIC_PRESSURE_PA)
            v_tot, q_oa_idle, p_pen = 0.0, 0.0, 0.0
            for z, tf, tl, q in zip(zones, t_free_nexts, t_lo_list, q_reqs):
                ca_f = AIR_CP_VOL * z.v_max * fr
                b_kw = float(z.theta[0]) / 1000.0
                if q > Q_NOISE_FLOOR_W and t_cap > tl + 0.2:
                    d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_f, 1e-6)))
                    q_cap = d_cap * ca_f * (t_cap - tl)
                    q_del = min(q, q_cap)
                    dz = min(d_cap, max(MIN_DAMPER, q_del / max(ca_f * (t_cap - tl), 1.0)))
                    t_end = tf + b_kw * q_del
                    if t_end < comfort_lo:
                        dev = comfort_lo - t_end
                        sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                        p_pen += 2.5 * inv_z * sf
                else:
                    dz = MIN_DAMPER
                    q_oa_idle += dz * ca_f * max(0.0, tl - t_sa_actual)
                v_tot += dz * z.v_max * fr
            cost = w_elec * (v_tot * pk * (2.0 - r_eff) / FAN_EFF) + w_heat * q_oa_idle + p_pen
            if cost < best_c:
                best_c, best_p = cost, pk
        return t_set, r_cmd, r_eff, t_mix, t_sa_actual, best_p

    return sol


def solve_vav_commands_v17(
    zones: Sequence[Any],
    plan: Mapping[str, Any],
    t_w_sensor: float,
    any_building_heat: bool,
) -> tuple[list[tuple[float, float, float]], float, float]:
    """Tính `(z_cmds, ahu_max_v_20, ahu_q_rh_tot)` cho một AHU với rào Fix A."""
    p_eff = max(float(plan["p_k"]), MIN_STATIC_PRESSURE_PA)
    flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
    t_sa = float(plan["t_sa_actual"])
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)

    z_cmds: list[tuple[float, float, float]] = []
    max_v_20 = 0.0
    q_rh_tot = 0.0
    for z, th, t_free_next, t_lo_z, t_hi_z, q_req in zip(
        zones,
        plan["t_hats"],
        plan["t_free_nexts"],
        plan["t_lo_list"],
        plan["t_hi_list"],
        plan["q_reqs"],
    ):
        ca_full = AIR_CP_VOL * z.v_max * flow_ratio
        d_z = MIN_DAMPER
        v_z_20 = 0.0

        if q_req < -Q_NOISE_FLOOR_W:
            d_z = min(
                1.0,
                max(MIN_DAMPER, (-q_req) / max(ca_full * max(t_hi_z - t_sa, 0.5), 1.0)),
            )
        elif q_req > Q_NOISE_FLOOR_W:
            if t_sa > max(t_lo_z, th) + 3.0:
                d_z = min(
                    1.0,
                    max(MIN_DAMPER, q_req / max(ca_full * (t_sa - t_lo_z), 1.0)),
                )
            elif t_w_sensor > t_sa + 0.5 and t_cap > t_lo_z + 0.2:
                ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 0.0) / max(t_cap - t_sa, 0.5)
                d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_full, 1e-6)))
                q_target = min(q_req, (d_cap * ca_full) * max(t_cap - t_lo_z, 0.2))
                d_z = min(
                    d_cap,
                    max(MIN_DAMPER, q_target / max(ca_full * max(t_cap - t_lo_z, 0.2), 1.0)),
                )
                ca_act = d_z * ca_full
                q_rh_need = q_target + ca_act * (t_lo_z - t_sa)
                q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                v_z_20 = min(1.0, max(0.0, q_rh_need / q_rh_max))
                q_rh_tot += q_rh_need
        elif any_building_heat and t_sa < t_free_next - 1.0 and t_w_sensor > t_sa + 1.0:
            b_kw = float(z.theta[0]) / 1000.0
            ca_min = MIN_DAMPER * ca_full
            t_after_min = (t_free_next + b_kw * ca_min * t_sa) / (1.0 + b_kw * ca_min)
            if t_after_min < t_lo_z:
                q_temper = (t_lo_z - t_after_min) * (1000.0 / float(z.theta[0]))
                q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                v_z_20 = min(1.0, max(0.0, q_temper / q_rh_max))
                q_rh_tot += q_temper

        if v_z_20 > max_v_20:
            max_v_20 = v_z_20
        z_cmds.append((d_z, v_z_20, ca_full))

    return z_cmds, max_v_20, q_rh_tot


def optimize_hws_v17(
    any_building_heat: bool,
    max_v_20: float,
    sum_v_20: float,
    q_rh_tot: float,
    max_building_heat_err: float,
    regime: str,
    seen_occ_today: bool,
    mean_oat: float,
    hour: float,
    evening_start_hour: float | int,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    water_temp_bounds: tuple[float, float],
    water_dp_bounds: tuple[float, float],
    w_elec: float,
    w_gas: float,
    params: Mapping[str, float],
    in_holiday_soft_coast: bool,
) -> tuple[bool, float, float, float]:
    """Tối ưu HWS kế thừa `optimize_hws_v16` + đẩy đỉnh `t_w_set` khi precond lạnh bão hòa (Fix E)."""
    hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v16(
        any_building_heat,
        max_v_20,
        sum_v_20,
        q_rh_tot,
        max_building_heat_err,
        regime,
        seen_occ_today,
        mean_oat,
        hour,
        evening_start_hour,
        t_w_sensor,
        has_boiler_tank,
        water_temp_bounds,
        water_dp_bounds,
        w_elec,
        w_gas,
        params,
        in_holiday_soft_coast,
    )
    if hws_on and regime == "precond" and max_v_20 >= 0.80 and mean_oat < 285.0:
        t_w_set = max(t_w_set, water_temp_bounds[1])
    return hws_on, t_w_set, target_dp, dp_scale


def update_economic_ilc_v17(
    ahu_controllers: Sequence[Mapping[str, Any]],
    zone_list_global: Sequence[Any],
    t_obs_map: Mapping[str, float],
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    mean_oat: float,
    w_elec: float,
    w_heat: float,
    comfort_mode_raw: bool,
    seen_occ_today: bool,
    cm_steps_today: int,
    step_idx: int,
    day_id: int,
    ilc_state: dict[str, Any],
    default_r_heat: float,
    default_r_cool: float,
) -> None:
    """Cập nhật Economic KKT-ILC cuối cửa sổ sáng sớm dựa trên thiệt hại thực tế vs chi phí gió tươi."""
    morn_regret_h: dict[str, float] = ilc_state["morn_regret_h"]
    morn_regret_c: dict[str, float] = ilc_state["morn_regret_c"]
    morn_miss7_h: dict[str, float] = ilc_state["morn_miss7_h"]
    morn_miss7_c: dict[str, float] = ilc_state["morn_miss7_c"]
    ilc_r_heat: dict[str, float] = ilc_state["r_heat"]
    ilc_r_cool: dict[str, float] = ilc_state["r_cool"]

    if ilc_state["morn_day"] != day_id:
        ilc_state["morn_day"] = day_id
        for z in zone_list_global:
            vid = z.vav_id
            morn_regret_h[vid] = 0.0
            morn_regret_c[vid] = 0.0
            morn_miss7_h[vid] = 0.0
            morn_miss7_c[vid] = 0.0

    if not (comfort_mode_raw and seen_occ_today and step_idx > 24):
        return

    if 2 <= cm_steps_today <= 19:
        inv_z = 0.6 / max(n_total_zones, 1)
        for z in zone_list_global:
            vid = z.vav_id
            t_o = t_obs_map[vid]
            dh = max(0.0, comfort_lo - t_o)
            dc = max(0.0, t_o - comfort_hi)
            if dh > 0.0:
                morn_regret_h[vid] += inv_z * ((dh / 5.0) if dh <= 5.0 else (1.0 + ((dh - 5.0) / 5.0) ** 2))
            if dc > 0.0:
                morn_regret_c[vid] += inv_z * ((dc / 5.0) if dc <= 5.0 else (1.0 + ((dc - 5.0) / 5.0) ** 2))
            if cm_steps_today == 7:
                morn_miss7_h[vid] = dh
                morn_miss7_c[vid] = dc

    if cm_steps_today == 19 and ilc_state["ilc_done_day"] != day_id:
        ilc_state["ilc_done_day"] = day_id
        fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
        dt_oa = max(2.0, comfort_lo - mean_oat)
        for ahu in ahu_controllers:
            v_idle_ahu = sum(MIN_DAMPER * z.v_max * fr_min for z in ahu["zones"])
            q_oa_hr_step = v_idle_ahu * AIR_CP_VOL * 0.30 * dt_oa
            c_step_pre = w_heat * q_oa_hr_step + w_elec * (v_idle_ahu * MIN_STATIC_PRESSURE_PA * 1.3 / FAN_EFF)
            cost_half_hr = 6.0 * c_step_pre
            for z in ahu["zones"]:
                vid = z.vav_id
                reg_h = morn_regret_h[vid]
                m7_h = morn_miss7_h[vid]
                if m7_h > 1.5 and reg_h > 1.2 * cost_half_hr:
                    factor = max(0.22, 1.0 / (1.0 + 0.50 * m7_h))
                    ilc_r_heat[vid] = max(3.0, ilc_r_heat[vid] * factor)
                elif m7_h < 0.05 and reg_h < 0.15 * cost_half_hr and ilc_r_heat[vid] < default_r_heat:
                    ilc_r_heat[vid] = min(default_r_heat, ilc_r_heat[vid] * 1.15)

                reg_c = morn_regret_c[vid]
                m7_c = morn_miss7_c[vid]
                if m7_c > 1.5 and reg_c > 1.2 * cost_half_hr:
                    factor = max(0.35, 1.0 / (1.0 + 0.40 * m7_c))
                    ilc_r_cool[vid] = max(4.0, ilc_r_cool[vid] * factor)
                elif m7_c < 0.05 and reg_c < 0.15 * cost_half_hr and ilc_r_cool[vid] < default_r_cool:
                    ilc_r_cool[vid] = min(default_r_cool, ilc_r_cool[vid] * 1.15)


# ==============================================================================
# [18/22] Nguồn từ: smart_buildings/policies/v17_ilc_physics_mpc/policy.py
# ==============================================================================

DEFAULT_V17_PARAMS: dict[str, float] = dict(DEFAULT_V16_PARAMS)
V17_PARAM_BOUNDS: dict[str, tuple[float, float]] = dict(V16_PARAM_BOUNDS)


class ILCPhysicsMPCV17Policy(AdaptiveGNNMPCV16Policy):
    """Bộ điều khiển Adaptive Physics + Economic KKT-ILC + World Model + Cooling GNN (`v17`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            params=params,
            artifacts=artifacts,
            collect_traces=collect_traces,
        )
        default_rh = float(self.params["precond_heat_rate"])
        default_rc = float(self.params["precond_cool_rate"])
        self._ilc_r_heat: dict[str, float] = {}
        self._ilc_r_cool: dict[str, float] = {}
        self._morn_regret_h: dict[str, float] = {}
        self._morn_regret_c: dict[str, float] = {}
        self._morn_miss7_h: dict[str, float] = {}
        self._morn_miss7_c: dict[str, float] = {}
        for z in self.zone_list_global:
            area = max(float(getattr(z, "area_m2", 50.0)), 10.0)
            if area > 120.0:
                z.theta[0] = min(float(z.theta[0]), max(0.08, 38.0 / area))
            vid = z.vav_id
            self._ilc_r_heat[vid] = default_rh
            self._ilc_r_cool[vid] = default_rc
            self._morn_regret_h[vid] = 0.0
            self._morn_regret_c[vid] = 0.0
            self._morn_miss7_h[vid] = 0.0
            self._morn_miss7_c[vid] = 0.0

        self._ilc_state: dict[str, Any] = {
            "morn_day": -1,
            "ilc_done_day": -1,
            "r_heat": self._ilc_r_heat,
            "r_cool": self._ilc_r_cool,
            "morn_regret_h": self._morn_regret_h,
            "morn_regret_c": self._morn_regret_c,
            "morn_miss7_h": self._morn_miss7_h,
            "morn_miss7_c": self._morn_miss7_c,
        }

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        collecting = self.trace_records is not None

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw, self.peak_occ_seen, in_holiday_soft_coast = (
            detect_occupancy_bayesian_v16(
                self.schedule, obs, hour, dow, self.n_total_zones, self.peak_occ_seen
            )
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)
        if has_boiler_tank is True:
            self._confirmed_boiler = True
        elif self._confirmed_boiler:
            has_boiler_tank = True
            self.plant_id.has_boiler_tank = True

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if self._prev_pred_obs and z.vav_id in self._prev_pred_obs:
                self._last_innovs[z.vav_id] = min(max(t_obs - self._prev_pred_obs[z.vav_id], -2.0), 2.0)
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)

        default_r_heat = float(p["precond_heat_rate"])
        default_r_cool = float(p["precond_cool_rate"])
        update_economic_ilc_v17(
            self.ahu_controllers,
            self.zone_list_global,
            t_obs_map,
            self.comfort_lo,
            self.comfort_hi,
            self.n_total_zones,
            mean_oat,
            w_elec,
            w_heat,
            comfort_mode_raw,
            self.schedule.seen_occ_today,
            self.schedule.cm_steps_today,
            self.step_idx,
            self.step_idx // 288,
            self._ilc_state,
            default_r_heat,
            default_r_cool,
        )

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []
        max_req_hr = 0.0

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx,
                    t_obs,
                    t_oa,
                    cm_f,
                    t_nbr_now=t_nbr,
                    huber_clip=p["huber_innov_clip"],
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
                rh_z = self._ilc_r_heat[z.vav_id]
                rc_z = self._ilc_r_cool[z.vav_id]
                req_z = max(
                    max(0.0, self.comfort_lo + 0.08 - st[0]) / max(rh_z, 0.5),
                    max(0.0, st[0] - (self.comfort_hi - 0.08)) / max(rc_z, 0.5),
                )
                if req_z > max_req_hr:
                    max_req_hr = req_z
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        tts = float(self.morning_start_hour) - hour
        lag_hr = float(p["precond_lag_hr"])
        any_ilc_active = any(v < default_r_heat - 0.1 for v in self._ilc_r_heat.values()) or any(
            v < default_r_cool - 0.1 for v in self._ilc_r_cool.values()
        )
        max_lead = 3.25 if any_ilc_active else float(p["precond_max_lead_hr"])
        if is_occupied:
            regime, lead_hr = "occupied", 0.0
        elif comfort_soon:
            regime, lead_hr = "precond", max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
        elif dow < 5 and 1.0 < tts <= max_lead and max_req_hr > (max(1.0, tts - lag_hr) if any_ilc_active else 1.0):
            regime, lead_hr = "precond", max(0.0, tts - lag_hr)
        else:
            regime, lead_hr = "unoccupied", 0.0

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            collecting
            or (
                self.alpha_v16_wm_drift > 0.0
                and mean_oat > 277.5
                and not self.wm16.is_zero
                and regime in ("occupied", "precond")
            )
        )

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)

        ahu_preplans: list[dict[str, Any]] = []
        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            if regime == "precond":
                warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                ig_cool_m = (p["ig_pre_cool"] * warm_gate) if (0.0 < tts <= 0.26) else 0.0
                for zi, z in enumerate(ahu["zones"]):
                    rh_z = self._ilc_r_heat[z.vav_id]
                    rc_z = self._ilc_r_cool[z.vav_id]
                    is_c_window = use_c_precond and t_out < 285.0 and 0.0 < tts <= 0.26
                    if rh_z < default_r_heat - 0.1 or rc_z < default_r_cool - 0.1 or is_c_window:
                        ig_h = 0.0 if is_c_window else (0.15 if (0.0 < tts <= 0.26 and t_out < 285.0) else 0.0)
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - rh_z * lead_hr,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_cool_m + rc_z * lead_hr,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            x_wm_ahu = None
            t_free_obs_list: list[float] | None = None
            if need_wm:
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if (
                    self.alpha_v16_wm_drift > 0.0
                    and wm_warm_gate > 0.0
                    and not self.wm16.is_zero
                    and regime in ("occupied", "precond")
                ):
                    deltas = self.wm16.predict_batch(x_wm_ahu)
                    eff_alpha_wm = self.alpha_v16_wm_drift * wm_warm_gate
                    for zi, (z, th) in enumerate(zip(ahu["zones"], t_hats)):
                        tf = t_free_nexts[zi] + eff_alpha_wm * float(deltas[zi])
                        t_free_nexts[zi] = tf
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                if collecting:
                    t_free_obs_list = []
                    for z, tnb in zip(ahu["zones"], z_nbr_list):
                        assert z.t_wall_prev is not None and z.t_slab_prev is not None
                        t_free_obs_list.append(
                            z.predict_free_next(t_obs_map[z.vav_id], z.t_wall_prev, z.t_slab_prev, t_out, cm_f, t_nbr=tnb)
                        )

            for z in ahu["zones"]:
                assert z.t_wall_prev is not None and z.t_slab_prev is not None
                ca1, t_sa1, q_rh1, on1 = z.u_prev1
                b_kw = float(z.theta[0]) / 1000.0
                to_z = t_obs_map[z.vav_id]
                q1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                tf_obs = z.predict_free_next(to_z, z.t_wall_prev, z.t_slab_prev, t_out, cm_f)
                self._prev_pred_obs[z.vav_id] = tf_obs + b_kw * 1000.0 * q1_kw

            if need_cool_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None

            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "x_wm": x_wm_ahu,
                    "t_free_obs": t_free_obs_list,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, pre in zip(self.ahu_controllers, ahu_preplans):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                continue

            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]

            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                assert h_ahu is not None
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]

                pool_bc = np.broadcast_to(np.mean(h_ahu, axis=0)[:4], (n_a, 4))
                z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
                d_zones = np.tanh(self.gnn_policy.zone_head.forward_raw(z_in)) * 0.20

                for zi, z in enumerate(ahu["zones"]):
                    d_hi = self.alpha_v16_cool_gnn * warm_gnn_gate * float(d_zones[zi, 1])
                    t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                    if q_reqs[zi] <= 0.0:
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            apply_day1_morning_cooling_v16(
                ahu["zones"],
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                gamma_c_list,
                q_reqs,
                t_out,
                regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
            )

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside_v17(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_heat,
                regime,
                in_holiday_soft_coast,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands_v17(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v17(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
            in_holiday_soft_coast,
        )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        step_x_wm: list[np.ndarray] | None = [] if collecting else None
        step_t_obs: list[float] | None = [] if collecting else None
        step_t_free_obs: list[float] | None = [] if collecting else None
        step_q_curr_kw: list[float] | None = [] if collecting else None
        step_q_prev1_kw: list[float] | None = [] if collecting else None
        step_b_z: list[float] | None = [] if collecting else None

        for ahu, pre, plan, z_cmds in zip(self.ahu_controllers, ahu_preplans, ahu_plans, v_z_plans):
            if collecting and not pre.get("empty"):
                assert step_t_obs is not None and step_t_free_obs is not None
                assert step_q_prev1_kw is not None and step_b_z is not None and step_x_wm is not None
                for zi, z in enumerate(ahu["zones"]):
                    to_z = float(t_obs_map[z.vav_id])
                    ca1, t_sa1, q_rh1, on1 = z.u_prev1
                    q_prev1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                    step_t_obs.append(to_z)
                    step_t_free_obs.append(float(pre["t_free_obs"][zi]))
                    step_q_prev1_kw.append(float(q_prev1_kw))
                    step_b_z.append(float(z.theta[0]))
                step_x_wm.append(pre["x_wm"].astype(np.float32))

            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                if collecting and not pre.get("empty"):
                    assert step_q_curr_kw is not None
                    step_q_curr_kw.extend([0.0] * len(ahu["zones"]))
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)
                if collecting:
                    assert step_q_curr_kw is not None
                    to_z = float(t_obs_map[z.vav_id])
                    step_q_curr_kw.append(float((ca_act * (t_sa - to_z) + q_reheat) / 1000.0))

        if collecting and step_x_wm:
            assert self.trace_records is not None
            self.trace_records.append(
                {
                    "x_wm": np.concatenate(step_x_wm, axis=0),
                    "t_obs": np.asarray(step_t_obs, dtype=np.float32),
                    "t_free_obs": np.asarray(step_t_free_obs, dtype=np.float32),
                    "q_curr_kw": np.asarray(step_q_curr_kw, dtype=np.float32),
                    "q_prev1_kw": np.asarray(step_q_prev1_kw, dtype=np.float32),
                    "b_z": np.asarray(step_b_z, dtype=np.float32),
                }
            )

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [19/22] Nguồn từ: smart_buildings/policies/v18_multiday_physics_mpc/physics_v18.py
# ==============================================================================

def _shortfall_v18(dev: float) -> float:
    """Hàm phạt năng suất phi tuyến khớp chính xác với `SetpointEnergyCarbonRegretFunction`."""
    if dev <= 0.0:
        return 0.0
    return (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)


def _pulse_sensitivity_v18(z: Any, k_steps: int) -> float:
    """Độ nhạy nhiệt độ không khí ở bước `k_steps` đối với xung nhiệt `+1 K` ở bước 0."""
    a_w, a_s, c_out = float(z.theta[1]), float(z.theta[2]), float(z.theta[3])
    dt_air, dt_w, dt_s = 1.0, 0.12, 0.02
    for _ in range(k_steps - 1):
        dt_air = dt_air + a_w * (dt_w - dt_air) + a_s * (dt_s - dt_air) - c_out * dt_air
        dt_w = 0.88 * dt_w + 0.12 * dt_air
        dt_s = 0.98 * dt_s + 0.02 * dt_air
    return max(dt_air, 0.25)


def sim_zone_warmup_prod_v18(
    z: Any,
    st: tuple[float, float, float, float],
    t_out: float,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    comfort_lo: float,
    s_rem: int,
    delay_steps: int,
    inv_zones: float,
    safety_f: float = 0.72,
    occ_horizon: int = 48,
) -> float:
    """Mô phỏng RC tích lũy thiệt hại năng suất buổi sáng nếu trễ khởi động `delay_steps` bước."""
    tz, twk, tsk, _ = st
    th = z.theta
    b_kw = float(th[0]) / 1000.0
    a_w, a_s, c_out, d_0, d_ig = (
        float(th[1]),
        float(th[2]),
        float(th[3]),
        float(th[4]),
        float(th[5]),
    )
    # Chặn sai số trôi intercept Kalman để tránh ước lượng quá mức thời gian làm ấm
    d_0_eff = min(max(d_0, -0.08), 0.05)
    fr_cap = 0.52  # ~540 Pa áp suất tĩnh đại diện khi precond
    ca_max_p = AIR_CP_VOL * z.v_max * fr_cap
    tw_cur = max(t_w_sensor, 310.0)
    is_ashp = has_boiler_tank is False

    target = comfort_lo + 0.06
    heat_step = 0
    prod_regret = 0.0

    total_steps = s_rem + occ_horizon
    for k in range(1, total_steps + 1):
        is_occ_k = k > s_rem
        cm_k = 1.0 if is_occ_k else 0.0
        if k > delay_steps and tz < target:
            heat_step += 1
            tw_j = 350.0 if is_ashp else min(350.0, tw_cur + 2.5 * heat_step)
            t_cap_j = min(tw_j, MAX_DISCHARGE_TEMP_K)
            t_sa_j = MAX_RECIRCULATION * tz + (1.0 - MAX_RECIRCULATION) * t_out
            if t_cap_j > tz + 0.5 and tw_j > t_sa_j + 1.0:
                ca_sat = DEFAULT_C_W_MAX * max(tw_j - t_sa_j, 0.0) / max(t_cap_j - t_sa_j, 0.5)
                q_max = min(ca_sat, ca_max_p) * (t_cap_j - tz)
            else:
                q_max = 0.0
            q_eff = safety_f * q_max
        else:
            q_eff = 0.0

        tz_next = (
            tz
            + a_w * (twk - tz)
            + a_s * (tsk - tz)
            + c_out * (t_out - tz)
            + d_0_eff
            + d_ig * cm_k
            + b_kw * q_eff
        )
        if k > delay_steps and tz_next > target and q_eff > 0.0:
            tz_next = target
        twk = 0.88 * twk + 0.12 * tz_next
        tsk = 0.98 * tsk + 0.02 * tz_next
        tz = tz_next
        if k == s_rem and tz >= comfort_lo:
            return 0.0
        if is_occ_k:
            if tz < comfort_lo:
                prod_regret += inv_zones * _shortfall_v18(comfort_lo - tz)
            else:
                break
    return prod_regret


def eval_ahu_multiday_coldsoak_v18(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_out: float,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    comfort_lo: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    s_rem: int,
    already_latched: bool,
    bldg_med_gap_k: float,
    med_gap_k: float = 15.5,
    oat_max_k: float = 256.0,
    safety_f: float = 0.72,
    k_econ: float = 1.8,
    max_cs_steps: int = 54,
) -> tuple[bool, list[bool]]:
    """Đánh giá kinh tế KKT có nên đánh thức AHU sớm sau kỳ nghỉ dài ngày lạnh sâu hay không."""
    n_z = len(zones)
    flags = [False] * n_z
    if s_rem < 1 or s_rem > max_cs_steps or t_out >= 282.0 or n_z == 0:
        return False, flags
    if not already_latched:
        if s_rem <= 12:
            return False, flags
        # Chỉ kích hoạt khi toàn tòa nhà thật sự đóng băng sâu và OAT dưới ngưỡng lạnh sâu
        if bldg_med_gap_k < med_gap_k or t_out > oat_max_k:
            return False, flags

    inv_zones = 0.6 / max(n_total_zones, 1)
    delta_prod_ahu = 0.0
    for zi, (z, st) in enumerate(zip(zones, z_states)):
        gap_air = comfort_lo - st[0]
        gap_wall = comfort_lo - st[1]
        gate_k = 3.0 if already_latched else 8.0
        if gap_air <= gate_k and gap_wall <= gate_k + 2.0:
            continue
        prod_wait = sim_zone_warmup_prod_v18(
            z, st, t_out, t_w_sensor, has_boiler_tank, comfort_lo, s_rem, 1, inv_zones, safety_f=safety_f
        )
        if prod_wait <= 1e-9:
            continue
        prod_now = sim_zone_warmup_prod_v18(
            z, st, t_out, t_w_sensor, has_boiler_tank, comfort_lo, s_rem, 0, inv_zones, safety_f=safety_f
        )
        dp_z = max(0.0, prod_wait - prod_now)
        if dp_z > 1e-9:
            delta_prod_ahu += dp_z
            flags[zi] = True

    if delta_prod_ahu <= 1e-9:
        return False, flags

    fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
    v_tot = 0.0
    t_ret_sum = 0.0
    for zi, (z, st) in enumerate(zip(zones, z_states)):
        d_est = 0.60 if flags[zi] else MIN_DAMPER
        vf = d_est * z.v_max * fr_min
        v_tot += vf
        t_ret_sum += vf * st[0]
    t_ret_est = t_ret_sum / max(v_tot, 1e-6)
    q_oa_step = v_tot * AIR_CP_VOL * (1.0 - MAX_RECIRCULATION) * max(0.0, t_ret_est - t_out)
    q_fan_step = v_tot * MIN_STATIC_PRESSURE_PA * (2.0 - MAX_RECIRCULATION) / FAN_EFF
    c_extra_step = w_heat * (1.20 * q_oa_step) + w_elec * q_fan_step
    return (delta_prod_ahu > k_econ * c_extra_step), flags


def plan_mindamper_pulse_v18(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    sol: tuple[float, float, float, float, float, float],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    gamma_heat: float,
    ahu_regime: str,
    max_cost_ratio: float = 0.90,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float], int] | None:
    """Nạp xung đồng bộ `MIN_DAMPER` khóa chặt tại `p_floor + 5 Pa` cho chế độ sưởi thuần."""
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    _, _, base_re, _, base_tsa, base_pk = sol
    nh_p = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    nc_p = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if not (
        nh_p
        and (not nc_p)
        and base_pk <= p_floor + 5.0
        and t_out < comfort_lo - 5.0
        and t_w_sensor > base_tsa + 5.0
    ):
        return None

    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    if t_cap <= comfort_lo + 5.0:
        return None

    fr_min = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)
    ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - base_tsa, 0.0) / max(t_cap - base_tsa, 0.5)
    v_cont = 0.0
    q_cont_tot = 0.0
    for z, tl, q in zip(zones, t_lo_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr_min
        if q > Q_NOISE_FLOOR_W:
            d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_f, 1e-6)))
            dz = min(d_cap, max(MIN_DAMPER, q / max(ca_f * (t_cap - tl), 1.0)))
            q_cont_tot += q
        else:
            dz = MIN_DAMPER
        v_cont += dz * z.v_max * fr_min
    oa_cont_w = v_cont * AIR_CP_VOL * (1.0 - base_re) * max(0.0, comfort_lo - t_out)
    fan_cont_w = v_cont * p_floor * (2.0 - base_re) / FAN_EFF
    cost_cont_1 = w_heat * (q_cont_tot + oa_cont_w) + w_elec * fan_cont_w

    best_k = 1
    best_ratio = max_cost_ratio
    best_pulse_q: list[float] | None = None
    best_pulse_lo: list[float] | None = None
    for k_cycle in (2, 3):
        cand_q: list[float] = []
        cand_lo: list[float] = []
        v_p = 0.0
        q_p_tot = 0.0
        env_extra_w = 0.0
        feasible = True
        for z, st, th, tf, tl in zip(zones, z_states, t_hats, t_free_nexts, t_lo_list):
            _, twk, tsk, _ = st
            traj = z.rollout_free_drift(th, twk, tsk, t_out, 1.0, k_cycle)
            t_min_k = min(traj)
            safe_floor = tl + 0.03 + 0.03 * (k_cycle - 1)
            if t_min_k < safe_floor:
                sens = _pulse_sensitivity_v18(z, k_cycle)
                dt_need = (safe_floor - t_min_k) / sens
                tl_p = tf + dt_need
                if tl_p > comfort_hi - 0.50:
                    feasible = False
                    break
                c_eff_z = 1000.0 / float(z.theta[0])
                qp = c_eff_z * max(0.0, gamma_heat * (tl_p - tf) + z.int_k)
                ca_f = AIR_CP_VOL * z.v_max * fr_min
                d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_f, 1e-6)))
                q_max_200 = d_cap * ca_f * (t_cap - tl_p)
                if qp > 0.92 * q_max_200:
                    feasible = False
                    break
                dz = min(d_cap, max(MIN_DAMPER, qp / max(ca_f * (t_cap - tl_p), 1.0)))
                q_rh_need = qp + dz * ca_f * max(0.0, tl_p - base_tsa)
                if q_rh_need > 0.88 * DEFAULT_C_W_MAX * max(t_w_sensor - base_tsa, 1.0):
                    feasible = False
                    break
                cand_q.append(qp if qp > Q_NOISE_FLOOR_W else 0.0)
                cand_lo.append(max(tl, tl_p))
                v_p += dz * z.v_max * fr_min
                q_p_tot += max(0.0, qp)
                env_extra_w += 0.5 * max(0.0, tl_p - tl) * float(z.theta[3]) * c_eff_z * (k_cycle - 1)
            else:
                cand_q.append(0.0)
                cand_lo.append(tl)
                v_p += MIN_DAMPER * z.v_max * fr_min
        if not feasible:
            continue
        oa_p_w = v_p * AIR_CP_VOL * (1.0 - base_re) * max(0.0, comfort_lo - t_out)
        fan_p_w = v_p * p_floor * (2.0 - base_re) / FAN_EFF
        cost_pulse_k = w_heat * (q_p_tot + oa_p_w + env_extra_w) + w_elec * fan_p_w
        ratio = cost_pulse_k / max(k_cycle * cost_cont_1, 1e-12)
        if ratio < best_ratio:
            best_ratio = ratio
            best_k = k_cycle
            best_pulse_q = cand_q
            best_pulse_lo = cand_lo

    if best_k >= 2 and best_pulse_q is not None and best_pulse_lo is not None:
        sol_p = plan_ahu_airside_v17(
            zones,
            sat_bounds,
            press_bounds,
            t_out,
            t_w_sensor,
            t_hats,
            t_free_nexts,
            best_pulse_lo,
            t_hi_list,
            best_pulse_q,
            comfort_lo,
            n_total_zones,
            w_elec,
            w_heat,
            ahu_regime,
            False,
        )
        if sol_p[5] <= p_floor + 5.0:
            return sol_p, best_pulse_lo, best_pulse_q, best_k - 1
    return None


def relax_zone_loads_kkt_v18(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    q_reqs: Sequence[float],
    t_out: float,
    t_w_sensor: float,
    hour: float,
    evening_start_hour: int | float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 8,
) -> list[float]:
    """Nới lỏng tải KKT cuối ngày chính xác (sửa lỗi lệch +1 bước `18:50` + hệ số enthalpy OA)."""
    if kkt_term_mult <= 0.0:
        return list(q_reqs)
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= 1e-3 or hrem > kkt_max_steps / 12.0 + 0.02:
        return list(q_reqs)
    steps_left = max(1, int(round(hrem * 12.0)))
    if steps_left > kkt_max_steps:
        return list(q_reqs)

    inv_zones = 0.6 / max(n_total_zones, 1)
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    out: list[float] = []
    for z, st, q in zip(zones, z_states, q_reqs):
        if abs(q) <= Q_NOISE_FLOOR_W:
            out.append(0.0)
            continue
        t_hat, twk, tsk, _ = st
        j_prod = 0.0
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > 0.0:
                j_prod += inv_zones * _shortfall_v18(dev)
        if q < 0.0:
            if t_out < t_hat - 2.0:
                marg_cost = w_elec * ((-q) / AIR_CP_VOL) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
            else:
                t_sa_est = 285.0
                t_mix_est = MAX_RECIRCULATION * t_hat + (1.0 - MAX_RECIRCULATION) * t_out
                oa_mult = max(1.0, (t_mix_est - t_sa_est) / max(t_hat - t_sa_est, 2.0))
                marg_cost = w_elec * (
                    ((-q) * oa_mult) / CHILLER_COP
                    + ((-q) / (AIR_CP_VOL * 10.0)) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
                )
        else:
            t_sa_est = MAX_RECIRCULATION * t_hat + (1.0 - MAX_RECIRCULATION) * t_out
            oa_mult = (
                min(2.5, max(1.0, (t_cap - t_sa_est) / max(t_cap - t_hat, 2.0)))
                if (t_cap > t_hat + 1.0 and t_sa_est < t_hat)
                else 1.0
            )
            marg_cost = w_heat * q * oa_mult
        if j_prod < steps_left * marg_cost * (0.85 * kkt_term_mult):
            out.append(0.0)
        else:
            out.append(q)
    return out


def should_kkt_coast_terminal_v18(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_free_nexts: Sequence[float],
    t_out: float,
    t_w_sensor: float,
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    t_mix: float,
    t_sa_actual: float,
    p_k: float,
    r_eff: float,
    hour: float,
    evening_start_hour: int | float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 8,
) -> bool:
    """Quyết định tắt sớm toàn AHU cuối ngày chính xác (sửa +1 bước + tính gas hâm vùng rảnh)."""
    if kkt_term_mult <= 0.0:
        return False
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= 1e-3 or hrem > kkt_max_steps / 12.0 + 0.02:
        return False
    steps_left = max(1, int(round(hrem * 12.0)))
    if steps_left > kkt_max_steps:
        return False

    fr = math.sqrt(max(p_k, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
    v_tot = 0.0
    q_gas_est = 0.0
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    any_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    for z, tf, tl, thi, q in zip(zones, t_free_nexts, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        if q < -Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
        elif q > Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.5), 1.0)))
            q_gas_est += q + dz * ca_f * max(0.0, tl - t_sa_actual)
        else:
            dz = MIN_DAMPER
            if any_heat and t_sa_actual < tf - 1.0 and t_w_sensor > t_sa_actual + 1.0:
                b_kw = float(z.theta[0]) / 1000.0
                ca_min = MIN_DAMPER * ca_f
                t_after_min = (tf + b_kw * ca_min * t_sa_actual) / (1.0 + b_kw * ca_min)
                if t_after_min < tl:
                    q_gas_est += (tl - t_after_min) * (1000.0 / float(z.theta[0]))
        v_tot += dz * z.v_max * fr

    q_chill_e = (v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual)) / CHILLER_COP
    q_fan_e = v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
    step_fuel_cost = w_elec * (q_chill_e + q_fan_e) + w_heat * q_gas_est

    j_prod_off = 0.0
    inv_zones = 0.6 / max(n_total_zones, 1)
    for z, st in zip(zones, z_states):
        t_hat, twk, tsk, _ = st
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > 0.0:
                j_prod_off += inv_zones * _shortfall_v18(dev)

    return j_prod_off < steps_left * step_fuel_cost * min(1.80, kkt_term_mult)


# ==============================================================================
# [20/22] Nguồn từ: smart_buildings/policies/v18_multiday_physics_mpc/policy.py
# ==============================================================================

DEFAULT_V18_PARAMS: dict[str, float] = {
    **DEFAULT_V17_PARAMS,
    "unocc_heat_guard": 60.0,
    "unocc_cool_guard": 40.0,
    "v18_rc_hot": 16.0,
    "v18_rc_free": 8.0,
    "v18_cs_med_gap_k": 15.5,
    "v18_cs_oat_max_k": 256.0,
    "v18_cs_p_cap_pa": 500.0,
    "v18_pulse_ratio_thr": 0.90,
}

V18_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V17_PARAM_BOUNDS,
    "unocc_heat_guard": (25.0, 70.0),
    "unocc_cool_guard": (15.0, 50.0),
    "v18_rc_hot": (12.0, 22.0),
    "v18_rc_free": (6.0, 12.0),
    "v18_cs_med_gap_k": (12.0, 18.0),
    "v18_cs_oat_max_k": (250.0, 265.0),
    "v18_cs_p_cap_pa": (350.0, 800.0),
    "v18_pulse_ratio_thr": (0.85, 0.95),
}


class MultidayPhysicsMPCV18Policy(ILCPhysicsMPCV17Policy):
    """Bộ điều khiển Multi-Day Cold-Soak + Synchronized Pulse + Exact KKT + Regime-Aware Cooling (`v18`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        merged_params = dict(DEFAULT_V18_PARAMS)
        if params:
            merged_params.update({k: float(v) for k, v in params.items()})
        super().__init__(
            building_meta_data,
            action_spec,
            params=merged_params,
            artifacts=artifacts,
            collect_traces=collect_traces,
        )
        # Ghi đè rào đêm & tham số v18 (tránh bị mặc định v10/v16 hạ ngược lại)
        self.params["unocc_heat_guard"] = float(merged_params["unocc_heat_guard"])
        self.params["unocc_cool_guard"] = float(merged_params["unocc_cool_guard"])
        for k in (
            "v18_rc_hot",
            "v18_rc_free",
            "v18_cs_med_gap_k",
            "v18_cs_oat_max_k",
            "v18_cs_p_cap_pa",
            "v18_pulse_ratio_thr",
        ):
            self.params[k] = float(merged_params[k])

        self._steps_since_occ: int = 0
        self._day_was_multiday_cs: bool = False
        self._ahu_cs_latched: list[bool] = [False] * len(self.ahu_controllers)
        self._ahu_coast_rem: list[int] = [0] * len(self.ahu_controllers)
        self._cs_dow: int = -1
        self._cs_last_hr: float = -1.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw, self.peak_occ_seen, in_holiday_soft_coast = (
            detect_occupancy_bayesian_v16(
                self.schedule, obs, hour, dow, self.n_total_zones, self.peak_occ_seen
            )
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        if is_occupied and self.schedule.seen_occ_today:
            self._steps_since_occ = 0
        else:
            self._steps_since_occ += 1

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)
        if has_boiler_tank is True:
            self._confirmed_boiler = True
        elif self._confirmed_boiler:
            has_boiler_tank = True
            self.plant_id.has_boiler_tank = True

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if self._prev_pred_obs and z.vav_id in self._prev_pred_obs:
                self._last_innovs[z.vav_id] = min(max(t_obs - self._prev_pred_obs[z.vav_id], -2.0), 2.0)
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        day_id = self.step_idx // 288
        if dow != self._cs_dow or (self._cs_last_hr >= 0.0 and hour < self._cs_last_hr - 12.0):
            self._cs_dow = dow
            self._day_was_multiday_cs = False
            if dow != 0:
                self._ahu_cs_latched = [False] * len(self.ahu_controllers)
        self._cs_last_hr = hour
        if is_occupied:
            self._ahu_cs_latched = [False] * len(self.ahu_controllers)

        bldg_med_gap_k = (self.comfort_lo - float(np.median(list(t_obs_map.values())))) if t_obs_map else 0.0
        cs_med_gap_thr = float(p["v18_cs_med_gap_k"])
        cs_oat_max = float(p["v18_cs_oat_max_k"])
        is_multiday_unocc = (self._steps_since_occ >= 320) and (self.step_idx >= 320)
        if is_multiday_unocc and (dow < 5 and hour < 6.0) and bldg_med_gap_k >= cs_med_gap_thr and mean_oat < cs_oat_max:
            self._day_was_multiday_cs = True

        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)
        default_r_heat = float(p["precond_heat_rate"])
        default_r_cool = float(p["precond_cool_rate"])
        if not self._day_was_multiday_cs:
            update_economic_ilc_v17(
                self.ahu_controllers,
                self.zone_list_global,
                t_obs_map,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                mean_oat,
                w_elec,
                w_heat,
                comfort_mode_raw,
                self.schedule.seen_occ_today,
                self.schedule.cm_steps_today,
                self.step_idx,
                day_id,
                self._ilc_state,
                default_r_heat,
                default_r_cool,
            )

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []
        max_req_hr = 0.0
        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))
            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)
            z_states: list[tuple[float, float, float, float]] = []
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, t_nbr_now=t_nbr, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
                rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                req_z = max(
                    max(0.0, self.comfort_lo + 0.08 - st[0]) / max(rh_z, 0.5),
                    max(0.0, st[0] - (self.comfort_hi - 0.08)) / max(rc_z, 0.5),
                )
                if req_z > max_req_hr:
                    max_req_hr = req_z
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        tts_raw = float(self.morning_start_hour) - hour
        is_pre_weekday = (dow < 5 and 0.0 < tts_raw <= 6.0) or (dow == 6 and hour >= 23.0)
        tts_eff = tts_raw if tts_raw > 0.0 else (tts_raw + 24.0)
        steps_to_open = max(0, int(round(tts_eff * 12.0)))

        ahu_cs_wake: list[bool] = []
        ahu_cs_flags: list[list[bool]] = []
        any_ahu_cs_wake = False
        for ahu_i, (ahu, z_states, t_oa) in enumerate(zip(self.ahu_controllers, ahu_states, ahu_oats)):
            if (not is_occupied) and is_pre_weekday and is_multiday_unocc and 1 <= steps_to_open <= 54:
                wake, fl = eval_ahu_multiday_coldsoak_v18(
                    ahu["zones"],
                    z_states,
                    t_oa,
                    t_w_sensor,
                    has_boiler_tank,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    steps_to_open,
                    already_latched=self._ahu_cs_latched[ahu_i],
                    bldg_med_gap_k=bldg_med_gap_k,
                    med_gap_k=cs_med_gap_thr,
                    oat_max_k=cs_oat_max,
                )
                if wake:
                    self._ahu_cs_latched[ahu_i] = True
            else:
                wake, fl = False, [False] * len(ahu["zones"])
            ahu_cs_wake.append(wake)
            ahu_cs_flags.append(fl)
            if wake:
                any_ahu_cs_wake = True
        if any_ahu_cs_wake and dow < 5 and hour < 6.0:
            self._day_was_multiday_cs = True

        tts = tts_raw
        lag_hr = float(p["precond_lag_hr"])
        any_ilc_active = any(v < default_r_heat - 0.1 for v in self._ilc_r_heat.values()) or any(
            v < default_r_cool - 0.1 for v in self._ilc_r_cool.values()
        )
        max_lead = 3.25 if any_ilc_active else float(p["precond_max_lead_hr"])
        if is_occupied:
            base_regime, lead_hr = "occupied", 0.0
        elif comfort_soon:
            base_regime, lead_hr = "precond", max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
        elif dow < 5 and 1.0 < tts <= max_lead and max_req_hr > (max(1.0, tts - lag_hr) if any_ilc_active else 1.0):
            base_regime, lead_hr = "precond", max(0.0, tts - lag_hr)
        else:
            base_regime, lead_hr = "unoccupied", 0.0
        regime = "precond" if (base_regime == "unoccupied" and any_ahu_cs_wake) else base_regime

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            self.alpha_v16_wm_drift > 0.0
            and mean_oat > 277.5
            and not self.wm16.is_zero
            and regime in ("occupied", "precond")
        )
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        h_global = np.zeros((len(self.zone_list_global), 8), dtype=np.float64)

        rc_hot = float(p["v18_rc_hot"])
        rc_free = float(p["v18_rc_free"])
        ahu_preplans: list[dict[str, Any]] = []
        for ahu_i, (ahu, z_states, z_nbr_list, t_out) in enumerate(
            zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats)
        ):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue
            ahu_regime = "precond" if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else base_regime
            ahu_lead = max(0.0, tts_eff - lag_hr) if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else lead_hr

            orig_rc = p["precond_cool_rate"]
            if ahu_regime == "precond":
                if t_out < self.comfort_hi - 2.5:
                    p["precond_cool_rate"] = rc_free
                elif t_out > self.comfort_hi - 0.5:
                    p["precond_cool_rate"] = rc_hot
            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, ahu_regime, ahu_lead, hour
            )
            p["precond_cool_rate"] = orig_rc

            if ahu_regime == "precond":
                warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                ig_cool_m = (p["ig_pre_cool"] * warm_gate) if (0.0 < tts_eff <= 0.26) else 0.0
                for zi, z in enumerate(ahu["zones"]):
                    rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                    is_c_window = use_c_precond and t_out < 285.0 and 0.0 < tts_eff <= 0.26
                    if ahu_cs_wake[ahu_i] and ahu_cs_flags[ahu_i][zi]:
                        t_lo_list[zi] = max(t_lo_list[zi], self.comfort_lo + 0.06)
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                            q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr
                    elif rh_z < default_r_heat - 0.1 or rc_z < default_r_cool - 0.1 or is_c_window:
                        ig_h = 0.0 if is_c_window else (0.15 if (0.0 < tts_eff <= 0.26 and t_out < 285.0) else 0.0)
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - rh_z * ahu_lead,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_cool_m + rc_z * ahu_lead,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_wm and ahu_regime in ("occupied", "precond"):
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if self.alpha_v16_wm_drift > 0.0 and wm_warm_gate > 0.0 and not self.wm16.is_zero:
                    deltas = self.wm16.predict_batch(x_wm_ahu)
                    eff_alpha_wm = self.alpha_v16_wm_drift * wm_warm_gate
                    for zi, (z, th) in enumerate(zip(ahu["zones"], t_hats)):
                        tf = t_free_nexts[zi] + eff_alpha_wm * float(deltas[zi])
                        t_free_nexts[zi] = tf
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            for z in ahu["zones"]:
                ca1, t_sa1, q_rh1, on1 = z.u_prev1
                b_kw = float(z.theta[0]) / 1000.0
                to_z = t_obs_map[z.vav_id]
                q1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                tf_obs = z.predict_free_next(to_z, z.t_wall_prev, z.t_slab_prev, t_out, cm_f)
                self._prev_pred_obs[z.vav_id] = tf_obs + b_kw * 1000.0 * q1_kw

            if need_cool_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None
            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "ahu_regime": ahu_regime,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        cs_p_cap = float(p["v18_cs_p_cap_pa"])
        pulse_ratio_thr = float(p["v18_pulse_ratio_thr"])
        for ahu_i, (ahu, pre) in enumerate(zip(self.ahu_controllers, ahu_preplans)):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                self._ahu_coast_rem[ahu_i] = 0
                continue
            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]
            ahu_regime = pre["ahu_regime"]

            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]
                pool_bc = np.broadcast_to(np.mean(h_ahu, axis=0)[:4], (n_a, 4))
                z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
                d_zones = np.tanh(self.gnn_policy.zone_head.forward_raw(z_in)) * 0.20
                for zi, z in enumerate(ahu["zones"]):
                    d_hi = self.alpha_v16_cool_gnn * warm_gnn_gate * float(d_zones[zi, 1])
                    t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                    if q_reqs[zi] <= 0.0:
                        tf, th = t_free_nexts[zi], t_hats[zi]
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            apply_day1_morning_cooling_v16(
                ahu["zones"],
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                gamma_c_list,
                q_reqs,
                t_out,
                ahu_regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
            )
            if ahu_regime == "occupied":
                q_reqs = relax_zone_loads_kkt_v18(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    t_w_sensor,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            if ahu_regime != "occupied":
                self._ahu_coast_rem[ahu_i] = 0
            elif self._ahu_coast_rem[ahu_i] > 0:
                safe = all(
                    (
                        tf >= self.comfort_lo + 0.03
                        and th >= self.comfort_lo + 0.03
                        and tf <= self.comfort_hi - 0.03
                        and th <= self.comfort_hi - 0.03
                    )
                    for th, tf in zip(t_hats, t_free_nexts)
                )
                if safe:
                    self._ahu_coast_rem[ahu_i] -= 1
                    ahu_plans.append({"on": False})
                    continue
                self._ahu_coast_rem[ahu_i] = 0

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside_v17(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_heat,
                ahu_regime,
                in_holiday_soft_coast,
            )
            if ahu_cs_wake[ahu_i] and steps_to_open > 4 and sol[5] > cs_p_cap:
                sol = (sol[0], sol[1], sol[2], sol[3], sol[4], cs_p_cap)

            if ahu_regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )

            hrem = (float(self.evening_start_hour) - 1.0 / 12.0) - hour
            if (
                ahu_regime == "occupied"
                and self.step_idx > 24
                and hrem > kkt_steps / 12.0 + 0.15
                and not in_holiday_soft_coast
            ):
                p_res = plan_mindamper_pulse_v18(
                    ahu["zones"],
                    z_states,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    sol,
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["gamma_heat"],
                    ahu_regime,
                    max_cost_ratio=pulse_ratio_thr,
                )
                if p_res is not None:
                    sol, t_lo_list, q_reqs, c_rem = p_res
                    self._ahu_coast_rem[ahu_i] = c_rem

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol
            if ahu_regime == "occupied" and should_kkt_coast_terminal_v18(
                ahu["zones"],
                z_states,
                t_free_nexts,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands_v17(ahu["zones"], plan, t_w_sensor, any_building_heat)
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v17(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
            in_holiday_soft_coast,
        )
        self.plant_id.prev_tw_cmd = t_w_set
        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue
            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])
            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])
            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)
                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.clip(np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# [21/22] Nguồn từ: smart_buildings/policies/v19_unified_physics_mpc/physics_v19.py
# ==============================================================================

def _shortfall_v19(dev: float) -> float:
    """Hàm phạt năng suất phi tuyến khớp với hàm thưởng chuẩn."""
    if dev <= 0.0:
        return 0.0
    return (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)


def _cooling_sweep_v19(
    zones: Sequence[Any],
    sol: tuple[float, float, float, float, float, float],
    press_bounds: tuple[float, float],
    t_free_nexts: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
) -> tuple[float, float, float, float, float, float]:
    """Quét giảm áp suất tĩnh kinh tế khi làm mát thuần mà biên trên vẫn an toàn."""
    t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_req = sol
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    inv_z = 0.6 / max(n_total_zones, 1)
    best_p, best_c = p_req, 1e18

    for frac in (1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0):
        pk = p_floor + frac * (p_req - p_floor)
        fr = math.sqrt(pk / DESIGN_STATIC_PRESSURE_PA)
        v_tot, p_pen = 0.0, 0.0
        for z, tf, thi, q in zip(zones, t_free_nexts, t_hi_list, q_reqs):
            ca_f = AIR_CP_VOL * z.v_max * fr
            b_kw = float(z.theta[0]) / 1000.0
            if q < -Q_NOISE_FLOOR_W:
                dz = (
                    min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
                    if thi > t_sa_actual + 0.2
                    else 1.0
                )
            else:
                dz = MIN_DAMPER
            t_end = (tf + b_kw * dz * ca_f * t_sa_actual) / (1.0 + b_kw * dz * ca_f)
            if t_end > comfort_hi:
                p_pen += 2.5 * inv_z * _shortfall_v19(t_end - comfort_hi)
            elif q < -Q_NOISE_FLOOR_W and t_end < comfort_lo:
                p_pen += 2.5 * inv_z * _shortfall_v19(comfort_lo - t_end)
            v_tot += dz * z.v_max * fr

        q_chill_e = v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual) / CHILLER_COP
        q_fan_e = v_tot * pk * (2.0 - r_eff) / FAN_EFF
        cost = w_elec * (q_chill_e + q_fan_e) + p_pen
        if cost < best_c:
            best_c, best_p = cost, pk

    return t_set, r_cmd, r_eff, t_mix, t_sa_actual, best_p


def plan_ahu_airside_v19(
    zones: Sequence[Any],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    regime: str,
    in_holiday_soft_coast: bool,
) -> tuple[float, float, float, float, float, float]:
    """Kế hoạch AHU `v19`: kế thừa `v17` (sưởi) + quét áp suất tĩnh kinh tế cho làm mát thuần."""
    sol = plan_ahu_airside_v17(
        zones,
        sat_bounds,
        press_bounds,
        t_out,
        t_w_sensor,
        t_hats,
        t_free_nexts,
        t_lo_list,
        t_hi_list,
        q_reqs,
        comfort_lo,
        n_total_zones,
        w_elec,
        w_heat,
        regime,
        in_holiday_soft_coast,
    )
    if in_holiday_soft_coast or regime != "occupied":
        return sol

    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    if (
        need_cool
        and (not need_heat)
        and t_hi_list
        and sol[5] > p_floor + 10.0
        and max(t_hats) <= comfort_hi + 0.5
    ):
        return _cooling_sweep_v19(
            zones,
            sol,
            press_bounds,
            t_free_nexts,
            t_hi_list,
            q_reqs,
            comfort_lo,
            comfort_hi,
            n_total_zones,
            w_elec,
        )
    return sol


def _eval_cold_heat_pulse_v19(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    q_reqs: Sequence[float],
    sol: tuple[float, float, float, float, float, float],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    comfort_lo: float,
    comfort_hi: float,
    w_elec: float,
    w_heat: float,
    gamma_heat: float,
    max_cost_ratio: float,
    max_p_pa: float,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float], int] | None:
    """Nạp xung sưởi đa áp suất (`t_out < 273 K`, `k_cycle=2..5`, `p <= max_p_pa`)."""
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    p_cap_lim = min(press_bounds[1], max_p_pa)
    _, _, base_re, _, base_tsa, base_pk = sol
    if not (base_pk <= p_floor + 5.0 and t_out < comfort_lo - 5.0 and t_w_sensor > base_tsa + 5.0):
        return None
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    if t_cap <= comfort_lo + 5.0:
        return None

    fr_base = math.sqrt(base_pk / DESIGN_STATIC_PRESSURE_PA)
    ca_sat_base = DEFAULT_C_W_MAX * max(t_w_sensor - base_tsa, 0.0) / max(t_cap - base_tsa, 0.5)
    v_cont, q_cont_tot = 0.0, 0.0
    for z, tl, q in zip(zones, t_lo_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr_base
        if q > Q_NOISE_FLOOR_W:
            d_cap = min(1.0, max(MIN_DAMPER, ca_sat_base / max(ca_f, 1e-6)))
            dz = min(d_cap, max(MIN_DAMPER, q / max(ca_f * (t_cap - tl), 1.0)))
            q_cont_tot += q
        else:
            dz = MIN_DAMPER
        v_cont += dz * z.v_max * fr_base
    oa_cont_w = v_cont * AIR_CP_VOL * (1.0 - base_re) * max(0.0, comfort_lo - t_out)
    fan_cont_w = v_cont * base_pk * (2.0 - base_re) / FAN_EFF
    cost_cont_1 = w_heat * (q_cont_tot + oa_cont_w) + w_elec * fan_cont_w

    best_k = 1
    best_ratio = max_cost_ratio
    best_sol: tuple[float, float, float, float, float, float] | None = None
    best_lo: list[float] | None = None
    best_q: list[float] | None = None

    for k_cycle in (2, 3, 4, 5):
        cand_q: list[float] = []
        cand_lo: list[float] = []
        feasible = True
        for z, st, th, tf, tl in zip(zones, z_states, t_hats, t_free_nexts, t_lo_list):
            _, twk, tsk, _ = st
            t_min_k = min(z.rollout_free_drift(th, twk, tsk, t_out, 1.0, k_cycle))
            safe_floor = tl + 0.03 + 0.03 * (k_cycle - 1)
            if t_min_k < safe_floor:
                sens = _pulse_sensitivity_v18(z, k_cycle)
                tl_p = tf + (safe_floor - t_min_k) / sens
                if tl_p > comfort_hi - 0.50 or t_cap <= tl_p + 0.30:
                    feasible = False
                    break
                c_eff_z = 1000.0 / float(z.theta[0])
                qp = c_eff_z * max(0.0, gamma_heat * (tl_p - tf) + z.int_k)
                cand_q.append(qp if qp > Q_NOISE_FLOOR_W else 0.0)
                cand_lo.append(max(tl, tl_p))
            else:
                cand_q.append(0.0)
                cand_lo.append(tl)

        if not feasible or not any(q > Q_NOISE_FLOOR_W for q in cand_q):
            continue

        t_ret_p = _estimate_return_air_temp(zones, t_hats, cand_q)
        r_cmd_p = 0.0 if t_out > t_ret_p + 0.8 else 1.0
        r_eff_p = min(max(r_cmd_p, 0.0), MAX_RECIRCULATION)
        t_mix_p = r_eff_p * t_ret_p + (1.0 - r_eff_p) * t_out
        t_sa_p = min(t_mix_p, sat_bounds[1])
        if t_w_sensor <= t_sa_p + 5.0:
            continue

        ca_sat_p = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_p, 0.0) / max(t_cap - t_sa_p, 0.5)
        p_req_p = compute_heat_static_pressure_v17(
            zones, t_hats, cand_lo, cand_q, t_sa_p, t_w_sensor, p_floor, press_bounds[1]
        )
        if p_req_p > p_cap_lim + 5.0:
            continue

        fr_p = math.sqrt(p_req_p / DESIGN_STATIC_PRESSURE_PA)
        v_p, q_p_tot, env_extra_w = 0.0, 0.0, 0.0
        for z, tl_orig, tl_p, qp in zip(zones, t_lo_list, cand_lo, cand_q):
            ca_f = AIR_CP_VOL * z.v_max * fr_p
            if qp > Q_NOISE_FLOOR_W:
                d_cap = min(1.0, max(MIN_DAMPER, ca_sat_p / max(ca_f, 1e-6)))
                q_cap = d_cap * ca_f * (t_cap - tl_p)
                if qp > 0.92 * q_cap:
                    feasible = False
                    break
                dz = min(d_cap, max(MIN_DAMPER, qp / max(ca_f * (t_cap - tl_p), 1.0)))
                q_rh_need = qp + dz * ca_f * max(0.0, tl_p - t_sa_p)
                if q_rh_need > 0.88 * DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_p, 1.0):
                    feasible = False
                    break
                v_p += dz * z.v_max * fr_p
                q_p_tot += qp
                c_eff_z = 1000.0 / float(z.theta[0])
                env_extra_w += 0.5 * max(0.0, tl_p - tl_orig) * float(z.theta[3]) * c_eff_z * (k_cycle - 1)
            else:
                v_p += MIN_DAMPER * z.v_max * fr_p
        if not feasible:
            continue

        oa_p_w = v_p * AIR_CP_VOL * (1.0 - r_eff_p) * max(0.0, comfort_lo - t_out)
        fan_p_w = v_p * p_req_p * (2.0 - r_eff_p) / FAN_EFF
        cost_pulse_k = w_heat * (q_p_tot + oa_p_w + env_extra_w) + w_elec * fan_p_w
        ratio = cost_pulse_k / max(k_cycle * cost_cont_1, 1e-12)
        if ratio < best_ratio:
            best_ratio = ratio
            best_k = k_cycle
            best_sol = (sat_bounds[1], r_cmd_p, r_eff_p, t_mix_p, t_sa_p, p_req_p)
            best_lo = cand_lo
            best_q = cand_q

    if best_k >= 2 and best_sol is not None and best_lo is not None and best_q is not None:
        return best_sol, best_lo, best_q, best_k - 1
    return None


def _eval_hot_cool_pulse_v19(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    gamma_c_list: Sequence[float],
    q_reqs: Sequence[float],
    sol: tuple[float, float, float, float, float, float],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    comfort_lo: float,
    comfort_hi: float,
    w_elec: float,
    max_cost_ratio: float,
    max_p_pa: float,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float], int] | None:
    """Nạp xung làm mát CHỈ KHI Chiller ĐANG BẬT và trời nóng (`t_sa < t_mix - 0.05`, `t_out > comfort_hi - 0.5`)."""
    sat_lo, sat_hi = sat_bounds
    p_floor = max(MIN_STATIC_PRESSURE_PA, press_bounds[0])
    p_hi = press_bounds[1]
    p_cap_lim = min(p_hi, max_p_pa)
    _, _, base_re, base_tm, base_tsa, base_pk = sol
    if not (base_tsa < base_tm - 0.05 and t_out > comfort_hi - 0.5):
        return None

    fr_base = math.sqrt(base_pk / DESIGN_STATIC_PRESSURE_PA)
    v_cont = 0.0
    for z, thi, q in zip(zones, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr_base
        if q < -Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - base_tsa, 0.5), 1.0)))
        else:
            dz = MIN_DAMPER
        v_cont += dz * z.v_max * fr_base
    chill_cont_w = v_cont * AIR_CP_VOL * max(0.0, base_tm - base_tsa) / CHILLER_COP
    fan_cont_w = v_cont * base_pk * (2.0 - base_re) / FAN_EFF
    cost_cont_1 = w_elec * (chill_cont_w + fan_cont_w)

    tsa_cands = [base_tsa] if abs(base_tsa - sat_lo) <= 0.05 else [base_tsa, sat_lo]
    best_k = 1
    best_ratio = max_cost_ratio
    best_sol: tuple[float, float, float, float, float, float] | None = None
    best_hi: list[float] | None = None
    best_q: list[float] | None = None

    for k_cycle in (2, 3, 4, 5):
        cand_q: list[float] = []
        cand_hi: list[float] = []
        feasible_k = True
        for z, st, th, tf, thi, gam_c in zip(zones, z_states, t_hats, t_free_nexts, t_hi_list, gamma_c_list):
            _, twk, tsk, _ = st
            t_max_k = max(z.rollout_free_drift(th, twk, tsk, t_out, 1.0, k_cycle))
            safe_ceil = thi - 0.03 - 0.03 * (k_cycle - 1)
            if t_max_k > safe_ceil:
                sens = _pulse_sensitivity_v18(z, k_cycle)
                thi_p = tf - (t_max_k - safe_ceil) / sens
                if thi_p < comfort_lo + 0.50:
                    feasible_k = False
                    break
                c_eff_z = 1000.0 / float(z.theta[0])
                qp = c_eff_z * min(0.0, gam_c * (thi_p - tf) + z.int_k)
                cand_q.append(qp if qp < -Q_NOISE_FLOOR_W else 0.0)
                cand_hi.append(min(thi, thi_p))
            else:
                cand_q.append(0.0)
                cand_hi.append(thi)

        if not feasible_k or not any(q < -Q_NOISE_FLOOR_W for q in cand_q):
            continue

        t_ret_p = _estimate_return_air_temp(zones, t_hats, cand_q)
        for t_sa_p in tsa_cands:
            if t_sa_p > sat_hi:
                continue
            pcsq = 0.0
            ok_tsa = True
            for z, thi_p, qp in zip(zones, cand_hi, cand_q):
                if qp < -Q_NOISE_FLOOR_W:
                    if thi_p <= t_sa_p + 0.50:
                        ok_tsa = False
                        break
                    v_req = (-qp) / (AIR_CP_VOL * (thi_p - t_sa_p))
                    pcsq = max(pcsq, (v_req / max(z.v_max, 0.05)) ** 2)
            if not ok_tsa:
                continue
            p_raw = DESIGN_STATIC_PRESSURE_PA * pcsq
            if p_raw > p_cap_lim + 1.0:
                continue
            p_req_p = min(max(p_raw, p_floor), p_hi)
            r_cmd_p = 0.0 if (t_out < t_ret_p - p_req_p * ECON_K_PER_PA) else 1.0
            r_eff_p = min(max(r_cmd_p, 0.0), MAX_RECIRCULATION)
            t_mix_p = r_eff_p * t_ret_p + (1.0 - r_eff_p) * t_out
            if not (t_sa_p < t_mix_p - 0.05):
                continue

            fr_p = math.sqrt(p_req_p / DESIGN_STATIC_PRESSURE_PA)
            v_p = 0.0
            env_extra_w = 0.0
            idle_safe = True
            for z, tf, tl, thi_orig, thi_p, qp in zip(zones, t_free_nexts, t_lo_list, t_hi_list, cand_hi, cand_q):
                ca_f = AIR_CP_VOL * z.v_max * fr_p
                b_kw = float(z.theta[0]) / 1000.0
                if qp < -Q_NOISE_FLOOR_W:
                    dz = (-qp) / (ca_f * (thi_p - t_sa_p))
                    if dz > 1.001:
                        idle_safe = False
                        break
                    dz = min(1.0, max(MIN_DAMPER, dz))
                    v_p += dz * z.v_max * fr_p
                    c_eff_z = 1000.0 / float(z.theta[0])
                    env_extra_w += 0.5 * max(0.0, thi_orig - thi_p) * float(z.theta[3]) * c_eff_z * (k_cycle - 1)
                else:
                    t_end_idle = (tf + b_kw * MIN_DAMPER * ca_f * t_sa_p) / (1.0 + b_kw * MIN_DAMPER * ca_f)
                    if t_end_idle < tl + 0.25:
                        idle_safe = False
                        break
                    v_p += MIN_DAMPER * z.v_max * fr_p
            if not idle_safe:
                continue

            chill_p_w = v_p * AIR_CP_VOL * max(0.0, t_mix_p - t_sa_p) / CHILLER_COP
            fan_p_w = v_p * p_req_p * (2.0 - r_eff_p) / FAN_EFF
            cost_pulse_k = w_elec * (chill_p_w + fan_p_w + env_extra_w / CHILLER_COP)
            ratio = cost_pulse_k / max(k_cycle * cost_cont_1, 1e-12)
            if ratio < best_ratio:
                best_ratio = ratio
                best_k = k_cycle
                best_sol = (t_sa_p, r_cmd_p, r_eff_p, t_mix_p, t_sa_p, p_req_p)
                best_hi = cand_hi
                best_q = cand_q

    if best_k >= 2 and best_sol is not None and best_hi is not None and best_q is not None:
        return best_sol, best_hi, best_q, best_k - 1
    return None


def plan_unified_pulse_v19(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: list[float],
    t_hi_list: list[float],
    gamma_c_list: Sequence[float],
    q_reqs: list[float],
    sol: tuple[float, float, float, float, float, float],
    sat_bounds: tuple[float, float],
    press_bounds: tuple[float, float],
    t_out: float,
    t_w_sensor: float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_heat: float,
    gamma_heat: float,
    ahu_regime: str,
    mild_heat_ratio: float = 0.90,
    cold_heat_ratio: float = 0.94,
    cold_heat_p_cap_pa: float = 1200.0,
    hot_cool_ratio: float = 0.95,
    hot_cool_p_cap_pa: float = 900.0,
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float], list[float], int] | None:
    """Bộ lập lịch xung thống nhất `v19` (sưởi nhẹ `v18`, sưởi lạnh đa áp suất, làm mát Chiller-ON nóng)."""
    nh_p = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    nc_p = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if nh_p and not nc_p:
        if t_out >= 273.0:
            res_m = plan_mindamper_pulse_v18(
                zones,
                z_states,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                sol,
                sat_bounds,
                press_bounds,
                t_out,
                t_w_sensor,
                comfort_lo,
                comfort_hi,
                n_total_zones,
                w_elec,
                w_heat,
                gamma_heat,
                ahu_regime,
                max_cost_ratio=mild_heat_ratio,
            )
            if res_m is None:
                return None
            sol_m, lo_m, q_m, c_rem_m = res_m
            return sol_m, lo_m, t_hi_list, q_m, c_rem_m

        res_c = _eval_cold_heat_pulse_v19(
            zones,
            z_states,
            t_hats,
            t_free_nexts,
            t_lo_list,
            q_reqs,
            sol,
            sat_bounds,
            press_bounds,
            t_out,
            t_w_sensor,
            comfort_lo,
            comfort_hi,
            w_elec,
            w_heat,
            gamma_heat,
            cold_heat_ratio,
            cold_heat_p_cap_pa,
        )
        if res_c is None:
            return None
        sol_c, lo_c, q_c, c_rem_c = res_c
        return sol_c, lo_c, t_hi_list, q_c, c_rem_c

    if nc_p and not nh_p:
        res_cool = _eval_hot_cool_pulse_v19(
            zones,
            z_states,
            t_hats,
            t_free_nexts,
            t_lo_list,
            t_hi_list,
            gamma_c_list,
            q_reqs,
            sol,
            sat_bounds,
            press_bounds,
            t_out,
            comfort_lo,
            comfort_hi,
            w_elec,
            hot_cool_ratio,
            hot_cool_p_cap_pa,
        )
        if res_cool is None:
            return None
        sol_cool, hi_cool, q_cool, c_rem_cool = res_cool
        return sol_cool, t_lo_list, hi_cool, q_cool, c_rem_cool

    return None


# ==============================================================================
# [22/22] Nguồn từ: smart_buildings/policies/v19_unified_physics_mpc/policy.py
# ==============================================================================

DEFAULT_V19_PARAMS: dict[str, float] = {
    **DEFAULT_V18_PARAMS,
    "v19_heat_pulse_cold_ratio": 0.94,
    "v19_heat_pulse_cold_p_cap_pa": 1200.0,
    "v19_cool_pulse_ratio": 0.95,
    "v19_cool_pulse_p_cap_pa": 900.0,
}

V19_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V18_PARAM_BOUNDS,
    "v19_heat_pulse_cold_ratio": (0.85, 0.98),
    "v19_heat_pulse_cold_p_cap_pa": (250.0, 1500.0),
    "v19_cool_pulse_ratio": (0.85, 0.98),
    "v19_cool_pulse_p_cap_pa": (250.0, 1500.0),
}


class UnifiedPhysicsMPCV19Policy(MultidayPhysicsMPCV18Policy):
    """Bộ điều khiển Vật lý Thống nhất `v19` (M3 Revert + Cooling P-Sweep + Unified Charge-and-Coast)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        merged_params = dict(DEFAULT_V19_PARAMS)
        if params:
            merged_params.update({k: float(v) for k, v in params.items()})
        super().__init__(
            building_meta_data,
            action_spec,
            params=merged_params,
            artifacts=artifacts,
            collect_traces=collect_traces,
        )
        for k in (
            "v19_heat_pulse_cold_ratio",
            "v19_heat_pulse_cold_p_cap_pa",
            "v19_cool_pulse_ratio",
            "v19_cool_pulse_p_cap_pa",
        ):
            self.params[k] = float(merged_params[k])

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw, self.peak_occ_seen, in_holiday_soft_coast = (
            detect_occupancy_bayesian_v16(
                self.schedule, obs, hour, dow, self.n_total_zones, self.peak_occ_seen
            )
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        if is_occupied and self.schedule.seen_occ_today:
            self._steps_since_occ = 0
        else:
            self._steps_since_occ += 1

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)
        if has_boiler_tank is True:
            self._confirmed_boiler = True
        elif self._confirmed_boiler:
            has_boiler_tank = True
            self.plant_id.has_boiler_tank = True

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if self._prev_pred_obs and z.vav_id in self._prev_pred_obs:
                self._last_innovs[z.vav_id] = min(max(t_obs - self._prev_pred_obs[z.vav_id], -2.0), 2.0)
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        day_id = self.step_idx // 288
        if dow != self._cs_dow or (self._cs_last_hr >= 0.0 and hour < self._cs_last_hr - 12.0):
            self._cs_dow = dow
            self._day_was_multiday_cs = False
            if dow != 0:
                self._ahu_cs_latched = [False] * len(self.ahu_controllers)
        self._cs_last_hr = hour
        if is_occupied:
            self._ahu_cs_latched = [False] * len(self.ahu_controllers)

        bldg_med_gap_k = (self.comfort_lo - float(np.median(list(t_obs_map.values())))) if t_obs_map else 0.0
        cs_med_gap_thr = float(p["v18_cs_med_gap_k"])
        cs_oat_max = float(p["v18_cs_oat_max_k"])
        is_multiday_unocc = (self._steps_since_occ >= 320) and (self.step_idx >= 320)
        if is_multiday_unocc and (dow < 5 and hour < 6.0) and bldg_med_gap_k >= cs_med_gap_thr and mean_oat < cs_oat_max:
            self._day_was_multiday_cs = True

        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)
        default_r_heat = float(p["precond_heat_rate"])
        default_r_cool = float(p["precond_cool_rate"])
        if not self._day_was_multiday_cs:
            update_economic_ilc_v17(
                self.ahu_controllers,
                self.zone_list_global,
                t_obs_map,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                mean_oat,
                w_elec,
                w_heat,
                comfort_mode_raw,
                self.schedule.seen_occ_today,
                self.schedule.cm_steps_today,
                self.step_idx,
                day_id,
                self._ilc_state,
                default_r_heat,
                default_r_cool,
            )

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []
        max_req_hr = 0.0
        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))
            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)
            z_states: list[tuple[float, float, float, float]] = []
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, t_nbr_now=t_nbr, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
                rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                req_z = max(
                    max(0.0, self.comfort_lo + 0.08 - st[0]) / max(rh_z, 0.5),
                    max(0.0, st[0] - (self.comfort_hi - 0.08)) / max(rc_z, 0.5),
                )
                if req_z > max_req_hr:
                    max_req_hr = req_z
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        tts_raw = float(self.morning_start_hour) - hour
        is_pre_weekday = (dow < 5 and 0.0 < tts_raw <= 6.0) or (dow == 6 and hour >= 23.0)
        tts_eff = tts_raw if tts_raw > 0.0 else (tts_raw + 24.0)
        steps_to_open = max(0, int(round(tts_eff * 12.0)))

        ahu_cs_wake: list[bool] = []
        ahu_cs_flags: list[list[bool]] = []
        any_ahu_cs_wake = False
        for ahu_i, (ahu, z_states, t_oa) in enumerate(zip(self.ahu_controllers, ahu_states, ahu_oats)):
            if (not is_occupied) and is_pre_weekday and is_multiday_unocc and 1 <= steps_to_open <= 54:
                wake, fl = eval_ahu_multiday_coldsoak_v18(
                    ahu["zones"],
                    z_states,
                    t_oa,
                    t_w_sensor,
                    has_boiler_tank,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    steps_to_open,
                    already_latched=self._ahu_cs_latched[ahu_i],
                    bldg_med_gap_k=bldg_med_gap_k,
                    med_gap_k=cs_med_gap_thr,
                    oat_max_k=cs_oat_max,
                )
                if wake:
                    self._ahu_cs_latched[ahu_i] = True
            else:
                wake, fl = False, [False] * len(ahu["zones"])
            ahu_cs_wake.append(wake)
            ahu_cs_flags.append(fl)
            if wake:
                any_ahu_cs_wake = True
        if any_ahu_cs_wake and dow < 5 and hour < 6.0:
            self._day_was_multiday_cs = True

        tts = tts_raw
        lag_hr = float(p["precond_lag_hr"])
        any_ilc_active = any(v < default_r_heat - 0.1 for v in self._ilc_r_heat.values()) or any(
            v < default_r_cool - 0.1 for v in self._ilc_r_cool.values()
        )
        max_lead = 3.25 if any_ilc_active else float(p["precond_max_lead_hr"])
        if is_occupied:
            base_regime, lead_hr = "occupied", 0.0
        elif comfort_soon:
            base_regime, lead_hr = "precond", max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
        elif dow < 5 and 1.0 < tts <= max_lead and max_req_hr > (max(1.0, tts - lag_hr) if any_ilc_active else 1.0):
            base_regime, lead_hr = "precond", max(0.0, tts - lag_hr)
        else:
            base_regime, lead_hr = "unoccupied", 0.0
        regime = "precond" if (base_regime == "unoccupied" and any_ahu_cs_wake) else base_regime

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            self.alpha_v16_wm_drift > 0.0
            and mean_oat > 277.5
            and not self.wm16.is_zero
            and regime in ("occupied", "precond")
        )
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        h_global = np.zeros((len(self.zone_list_global), 8), dtype=np.float64)

        rc_hot = float(p["v18_rc_hot"])
        rc_free = float(p["v18_rc_free"])
        ahu_preplans: list[dict[str, Any]] = []
        for ahu_i, (ahu, z_states, z_nbr_list, t_out) in enumerate(
            zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats)
        ):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue
            ahu_regime = "precond" if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else base_regime
            ahu_lead = max(0.0, tts_eff - lag_hr) if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else lead_hr

            orig_rc = p["precond_cool_rate"]
            if ahu_regime == "precond":
                if t_out < self.comfort_hi - 2.5:
                    p["precond_cool_rate"] = rc_free
                elif t_out > self.comfort_hi - 0.5:
                    p["precond_cool_rate"] = rc_hot
            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, ahu_regime, ahu_lead, hour
            )
            p["precond_cool_rate"] = orig_rc

            if ahu_regime == "precond":
                warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                ig_cool_m = (p["ig_pre_cool"] * warm_gate) if (0.0 < tts_eff <= 0.26) else 0.0
                for zi, z in enumerate(ahu["zones"]):
                    rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                    is_c_window = use_c_precond and t_out < 285.0 and 0.0 < tts_eff <= 0.26
                    if ahu_cs_wake[ahu_i] and ahu_cs_flags[ahu_i][zi]:
                        t_lo_list[zi] = max(t_lo_list[zi], self.comfort_lo + 0.06)
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                            q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr
                    elif rh_z < default_r_heat - 0.1 or rc_z < default_r_cool - 0.1 or is_c_window:
                        ig_h = 0.0 if is_c_window else (0.15 if (0.0 < tts_eff <= 0.26 and t_out < 285.0) else 0.0)
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - rh_z * ahu_lead,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_cool_m + rc_z * ahu_lead,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_wm and ahu_regime in ("occupied", "precond"):
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if self.alpha_v16_wm_drift > 0.0 and wm_warm_gate > 0.0 and not self.wm16.is_zero:
                    deltas = self.wm16.predict_batch(x_wm_ahu)
                    eff_alpha_wm = self.alpha_v16_wm_drift * wm_warm_gate
                    for zi, (z, th) in enumerate(zip(ahu["zones"], t_hats)):
                        tf = t_free_nexts[zi] + eff_alpha_wm * float(deltas[zi])
                        t_free_nexts[zi] = tf
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            for z in ahu["zones"]:
                ca1, t_sa1, q_rh1, on1 = z.u_prev1
                b_kw = float(z.theta[0]) / 1000.0
                to_z = t_obs_map[z.vav_id]
                q1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                tf_obs = z.predict_free_next(to_z, z.t_wall_prev, z.t_slab_prev, t_out, cm_f)
                self._prev_pred_obs[z.vav_id] = tf_obs + b_kw * 1000.0 * q1_kw

            if need_cool_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None
            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "ahu_regime": ahu_regime,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        cs_p_cap = float(p["v18_cs_p_cap_pa"])
        mild_heat_ratio = float(p["v18_pulse_ratio_thr"])
        cold_heat_ratio = float(p["v19_heat_pulse_cold_ratio"])
        cold_heat_p_cap = float(p["v19_heat_pulse_cold_p_cap_pa"])
        hot_cool_ratio = float(p["v19_cool_pulse_ratio"])
        hot_cool_p_cap = float(p["v19_cool_pulse_p_cap_pa"])

        for ahu_i, (ahu, pre) in enumerate(zip(self.ahu_controllers, ahu_preplans)):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                self._ahu_coast_rem[ahu_i] = 0
                continue
            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]
            ahu_regime = pre["ahu_regime"]

            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]
                pool_bc = np.broadcast_to(np.mean(h_ahu, axis=0)[:4], (n_a, 4))
                z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
                d_zones = np.tanh(self.gnn_policy.zone_head.forward_raw(z_in)) * 0.20
                for zi, z in enumerate(ahu["zones"]):
                    d_hi = self.alpha_v16_cool_gnn * warm_gnn_gate * float(d_zones[zi, 1])
                    t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                    if q_reqs[zi] <= 0.0:
                        tf, th = t_free_nexts[zi], t_hats[zi]
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            apply_day1_morning_cooling_v16(
                ahu["zones"],
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                gamma_c_list,
                q_reqs,
                t_out,
                ahu_regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
            )
            # Fix 1: dùng bộ KKT terminal chuẩn `v10` để giữ nguyên -0.12% trên `fairbanks_1`
            if ahu_regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            if ahu_regime != "occupied":
                self._ahu_coast_rem[ahu_i] = 0
            elif self._ahu_coast_rem[ahu_i] > 0:
                safe = all(
                    (
                        tf >= self.comfort_lo + 0.03
                        and th >= self.comfort_lo + 0.03
                        and tf <= self.comfort_hi - 0.03
                        and th <= self.comfort_hi - 0.03
                    )
                    for th, tf in zip(t_hats, t_free_nexts)
                )
                if safe:
                    self._ahu_coast_rem[ahu_i] -= 1
                    ahu_plans.append({"on": False})
                    continue
                self._ahu_coast_rem[ahu_i] = 0

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            # Fix 2: kế hoạch AHU với quét áp suất tĩnh kinh tế đối ngẫu cho làm mát thuần
            sol = plan_ahu_airside_v19(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                ahu_regime,
                in_holiday_soft_coast,
            )
            if ahu_cs_wake[ahu_i] and steps_to_open > 4 and sol[5] > cs_p_cap:
                sol = (sol[0], sol[1], sol[2], sol[3], sol[4], cs_p_cap)

            if ahu_regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )

            # Fix 3: nạp xung thống nhất (sưởi nhẹ + sưởi lạnh đa áp suất + làm mát Chiller-ON nóng)
            hrem = (float(self.evening_start_hour) - 1.0 / 12.0) - hour
            if (
                ahu_regime == "occupied"
                and self.step_idx > 24
                and hrem > kkt_steps / 12.0 + 0.15
                and not in_holiday_soft_coast
            ):
                p_res = plan_unified_pulse_v19(
                    ahu["zones"],
                    z_states,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    gamma_c_list,
                    q_reqs,
                    sol,
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["gamma_heat"],
                    ahu_regime,
                    mild_heat_ratio=mild_heat_ratio,
                    cold_heat_ratio=cold_heat_ratio,
                    cold_heat_p_cap_pa=cold_heat_p_cap,
                    hot_cool_ratio=hot_cool_ratio,
                    hot_cool_p_cap_pa=hot_cool_p_cap,
                )
                if p_res is not None:
                    sol, t_lo_list, t_hi_list, q_reqs, c_rem = p_res
                    self._ahu_coast_rem[ahu_i] = c_rem

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol
            if ahu_regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands_v17(ahu["zones"], plan, t_w_sensor, any_building_heat)
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v17(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
            in_holiday_soft_coast,
        )
        self.plant_id.prev_tw_cmd = t_w_set
        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue
            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])
            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])
            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)
                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.clip(np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# Trọng số đã kiểm định nguyên vẹn (`v19_unified_physics_mpc`, thuần NumPy)
# ==============================================================================
_EMBEDDED_V19_ARTIFACTS: Dict[str, Any] = {'oat_forecaster': {'W': [[0.008833289536109625, 0.01888692133442012, 0.03962654306149123, 0.059724534108375804], [-2.495764465648605, -5.638864545383704, -11.988253560448843, -17.150911383926502], [0.5732624165260362, 0.6342522633328265, 1.1201253570268184, 1.0181813088452796], [0.498639135577517, 0.9184249023763158, 1.157443763840511, 1.5983411907280356], [0.6308321757402311, 1.3903213157653396, 2.6595266628163103, 3.0526157308498996], [0.45262068059469657, 1.1720275067551515, 2.822385686935125, 4.3250315910523005], [0.2820097301324612, 0.6497332515536575, 1.4989480299457592, 2.244208099451348], [-0.465589464294306, -0.8445285445180815, -1.074358425491254, -0.5478289578483021], [-0.3125674271019455, -0.6121452960985546, -0.7387461380770795, -0.13989808771236728], [-0.046363782577022006, -0.24634271010437134, -0.8965151344465242, -1.2917884846319017], [2.465630672867724, 5.573230322878727, 11.84744570116337, 16.936006499479817]]}, 'geom_prior': {'W1': [[0.21984543525657863, -0.0662471987562057, 0.02309442499257031, 0.07108754235045231, 0.02703741843399377, 0.09316154140856293, 0.0948844153557749, 0.07076918465313645, -0.049242867637957426, 0.051677102124073795, 0.00966732858930986, -0.04795904813429719, -0.06421423244633154, 0.15935848587307017, -0.03022557628995263, -0.11672588103707748], [-0.28168748417821143, -0.6276779981166982, 0.6962735542377947, -0.42327964092042053, 0.6395002445441389, -0.17068722302976647, 0.653508778506361, 0.3913330551567484, 0.46314149870388766, 0.6119234188095015, -0.14989415926369778, 0.5652363387443164, -0.6770131162835988, -0.2078505048091085, 0.5260393537636542, 0.28645649516470134], [-0.02856515740862485, 0.05604970164213068, -0.11796755324215041, 0.22649972350327274, 0.05765411997225862, 0.10287069314227716, -0.03479982574708332, 0.06632811219077336, -0.24137899296970305, -0.04339214251752882, 0.039761414196103975, -0.060622595589274436, -0.010179036726276219, 0.04336050842346177, 0.020168056668829478, -0.047408548557398074], [0.364496230829568, 0.3044758265841857, -0.07196933873229781, 0.3788501290348345, 0.07029164511960394, 0.42732491508075526, 0.33190319163995696, 0.3963372095542271, -0.16065446024070823, 0.3972409159905746, -0.011610518680911907, -0.19462477888512364, -0.32939183758810614, 0.3480834364893142, -0.21483893858483755, -0.30571043180395713], [0.1903644508263259, 0.02242304316122465, 0.04161548906505318, -0.17392432411726966, -0.03473830845948922, -0.08202599886503455, -0.1258770292058631, -0.08705485926654714, 0.1012066644979145, -0.0504120075938737, -0.006006268116838747, 0.0279817477438299, 0.045179788636592375, 0.10183434045581012, -0.04432330571697928, -0.0682830131699829]], 'b1': [0.21957589226850383, 0.00858648327164677, 0.007151150888359185, -0.13224894293493922, -0.12939236666637038, -0.11487365223944421, -0.08294787803380226, -0.1931605162877683, 0.1178587434460495, -0.09559098413511471, 0.021975200026611148, -0.022838954498718693, 0.19079439604873605, 0.17661075385868802, -0.09309790756695803, -0.1393467602304886], 'W2': [[-0.26925917481411304, -0.36041506832277953, -0.23488500371189114], [-0.18838029623283697, -0.5168631039888721, 0.05762490169150191], [-0.04926533522960758, 0.5174190424308098, -0.03541780063974125], [-0.25199769547805245, -0.34928978185416537, 0.1760431282244544], [-0.23596352540746587, 0.5166914153270347, 0.05368818378440373], [-0.29894644974204776, -0.17023602245626915, 0.13516786781383966], [-0.37412694917913725, 0.46130078914398337, 0.02385414385181121], [-0.35868104274489954, 0.33890741710170413, 0.031262750321986874], [0.1367445742150546, 0.4006089935795687, -0.12516762352401783], [-0.3540210708643588, 0.49729112342789583, -0.034501631348443806], [0.023483078635316026, -0.14104035991254685, 0.031148698028073515], [0.15167598089892645, 0.4992252333325023, -0.033767106169854955], [0.401608073583008, -0.5207968433450592, 0.004897249232611464], [-0.2830994609713691, -0.28667582765247807, -0.16666866555720256], [0.18110089632948664, 0.4885802811300038, 0.12334519318267934], [0.2644143083625638, 0.33267945721607045, 0.13988033742033676]], 'b2': [0.15423682123934868, -0.11909335649507316, -0.12150827903314174]}, 'gnn_policy': {'zone_encoder': {'W': [[-0.23704574998890438, -0.6103876445495618, 0.1809905240774294, 0.22328835896397356, -0.0929060399598814, 0.11019641188366207, 0.5131182874432935, 0.3182393520197441], [0.21229170624182261, 0.20632481655163348, -0.25907023612570795, 0.2892050195020685, -0.494538844702461, -0.09962754383059869, -0.13118815228023376, -0.5185556117538032], [-0.03310166610043599, 0.4930365229903205, -0.10203820128753445, -0.362281002077801, -0.027316115551930774, 0.25617729495029634, 0.05796543469511483, -0.0007997149389517637], [-0.42276667752228336, 0.15030472273662784, 0.14571932603510934, 0.40237986171517554, 0.4467159820862859, 0.20657489403031462, -0.492725064355834, -0.43061805066458075], [-0.32939353651231806, 0.08847748733478515, -0.23617383061666702, 0.3928612983229087, 0.0731565782226231, 0.10943021871016927, 0.22515243141454744, 0.10207437042837153], [-0.4231701025557852, 0.7355787539741222, 0.43889667169854185, 0.45693860139622383, -0.22424478990165178, -0.5542493327258319, -0.4519904136661238, -0.3160389641912235], [0.2646418398505027, 0.27009582324240056, 0.4375178743476798, 0.642734986790881, 0.1562722825924185, 0.106368547458321, -0.10890069967238537, -0.10093880844741905], [-0.34733511259918687, 0.15324003803419584, 0.0954513119861818, -0.12155948551544714, -0.2431756554154429, 0.137085428505818, 0.39184801944007547, 0.024449435887307396], [0.08513071319751449, -0.16444993164110705, -0.07455775497907448, -0.0949506686618607, -0.08552359312549253, -0.17917343368274705, 0.11891501344639588, 0.3899187883754454], [-0.2841526552132871, 0.4197620201288766, -0.12090073282929753, -0.11012663496066782, -0.6469397673095384, -0.726442710844414, 0.2206509125685604, -0.3273250233558506], [0.24159249580636305, 0.015187762479076588, 0.0751419433256738, 0.39999142950876826, -0.021706523431950824, -0.9798328880702343, -0.521587614490633, 0.2917896118083019], [0.5990040827218415, -0.02878532137468428, -0.2106596988472412, -0.4176645853122004, 0.16381617683490374, -0.5393660973096727, -0.37374332911466274, 0.04077991024529131]], 'b': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, 'eco_head': {'W1': [[0.45293008845382793, -0.1822633898274901, -0.2714066215542105, -0.10047776350297463, -0.28814810506321664, 0.37705614948857946, 0.21997509378583155, 0.15940827770976895, 0.35246779922935845, -0.15033428587520106, -0.3285323821910658, 0.08676776481126801], [0.07732132581439244, -0.21388056734173236, 0.13396195971605135, 0.36801875905857423, -0.13332834504038885, 0.04867021669245857, 0.08606083585057588, 0.12145466751473055, 0.2557261564180151, 0.1471203244848571, 0.34991492252113493, -0.2025651726604037], [-0.11802905115262885, 0.20492913016021058, -0.11060761771574167, -0.1399653653051242, -0.011372712883670037, 0.08806246851400082, -0.1244192708321784, 0.14828897173411829, 0.3468935783832356, -0.4461237409312796, -0.5716870176859902, 0.1882381499030058], [-0.19908187333811397, 0.36408467815451523, 0.7173549050835557, -0.03543891329367853, -0.09590187526718322, -0.0017389178589937273, 0.07039083895138423, -0.011344481074460767, -0.22594844748789453, 0.10356741076059868, -0.5047810390697751, 0.09833481602545097], [0.025123186630485846, 0.3270603722805681, 0.04083737475389458, 0.12134154932367573, -0.23658725158326516, 0.04361913738764498, 0.194248256483539, 0.2552548163148803, 0.029680113979453377, 0.3963485803717072, 0.31886981096039657, -0.16300527685650773], [-0.616921870409086, -0.2743902338480552, 0.017086766010609673, 0.03983015897082601, -0.0733777259213359, -0.10502161676990494, 0.16230432050137897, -0.1470534353906114, -0.5318397415143846, -0.0775863497581191, 0.25451341881399075, -0.2127138780307629], [0.15991594139097035, 0.14381203606163234, -0.004071649591618754, 0.10220296078532412, -0.22938139415952777, 0.015072858561866548, 0.37506170696883084, -0.019025178417499847, -0.2755839959756034, 0.3659423449507444, -0.34035562625993476, 0.41303041007840463], [0.023796334677400142, 0.15451667512963446, 0.08846530744964666, 0.005091841479517567, 0.2696074442383366, -0.019272391232706805, -0.20435038777316072, 0.011209717446649831, -0.43620747050378256, -0.03578647540182431, -0.44291517952378734, 0.006062665314473201], [0.18236565701460944, 0.16159441985881984, -0.034224687718301686, -0.6734271009084062, -0.11728805937309564, 0.32112316517307327, -0.15280592088855563, 0.13860961693475202, -0.16211405375747237, 0.3992802376069688, -0.5216828345928399, -0.12512541606499075], [-0.09090653014388299, 0.1316098680714006, 0.011620605149725799, 0.043382763120094606, -0.5688026351508046, 0.4992052358699068, 0.05189195054119478, -0.156467660331385, 0.34836255488481777, -0.27728236051950483, 0.0891623684931255, 0.2526913053946314], [0.19618263512550432, 0.064571751328935, -0.018521314943065494, -0.24803968180163427, 0.0880667565398572, -0.3165794865397749, 0.26974436935954393, 0.2204871367629264, 0.009407352881093907, -0.47340164974095905, 0.1679224649875294, 0.16630779540746413], [-0.26391553022960423, -0.09652131005438842, 0.04436243958988551, 0.18330328018903694, -0.08519894642365458, -0.1995140573026868, -0.12192406259295598, -0.23675469936651833, 0.44807785273132333, 0.46358300862536106, -0.505103192050841, -0.09347407626865455], [0.3941448521931878, 0.35375161212900913, 0.4944652528763645, 0.3176052850110559, 0.11950027007003879, 0.08030899116411977, 0.3518218377470778, 0.1161573491991943, -0.4063111767978621, 0.04175387922329691, -0.43972762739835747, 0.2095772536071658], [0.08756879056976051, -0.030251095430751742, 0.07200354120343733, -0.426641300989676, -0.12419286738859636, -0.14575316765113605, 0.0269863691911809, -0.05001930729726215, 0.04683286697841871, 0.05854987086544638, -0.3445718021670074, -0.30518298850858133], [0.28308343300280836, -0.20994346856164778, -0.04058441744642649, 0.20127074896256508, -0.08182804542073684, 0.5430630113348369, -0.22822589617416889, -0.15169868145185633, -0.5039567479288826, 0.21074571138833723, -0.09645851038409055, 0.15422634402284696], [0.1288564018550562, 0.610316509927262, 0.13891452797200562, -0.10216178579337985, -0.11305570105589384, 0.19973554774392221, -0.4749562934855576, -0.12470137496551159, -0.3833231075857366, -0.24088566704446415, 0.2999825446432896, -0.22718682634169052], [-0.11247847722349302, 0.2097500570246977, -0.38459048864944634, 0.029296557555730376, -0.29959853297769007, 0.049928369032377594, -0.11250401891141333, 0.2526376299506312, -0.020580503577952394, 0.11771620262835616, 0.3609501504371965, -0.018439695723513214], [0.3354809003683445, 0.18013427332143891, 0.2332109082607094, -0.17792855341852096, 0.05589529579381898, 0.04019484646661985, 0.1889522319803329, 0.28505914184619435, 0.256505007860246, 0.16140397766710998, -0.12823228009976598, -0.11260268744929622], [0.1300938602868704, -0.281548131602022, -0.07896596252399687, -0.020838796769140105, 0.12015490810823035, 0.14811418985546307, -0.2847132395033912, 0.16927768954173794, -0.47002123394141176, -0.15596686752568314, 0.23379849386817778, -0.07047118969321475], [0.10993450594369761, 0.62798671603381, -0.049429857617052986, -0.043012646476011315, -0.519061627594781, 0.08671687050222061, 0.3587695453814111, 0.05352269350392917, 0.024041132677825684, 0.7437541661059467, 0.044691665913923644, 0.04412773955128542]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.12027566195565839, -0.23193630273880952], [0.12235410242783147, -0.10618235381845847], [-0.2337391416349184, 0.0892929005846361], [0.19602426581125423, -0.04385855346315202], [0.14927121362290954, 0.12573694081825731], [-0.20583045014995482, -0.06562371030457612], [0.21837531136247035, 0.04264941836693573], [-0.01293287702602839, -0.012710912519493363], [-0.016981299636700715, -0.15201562840694482], [0.022939505774111052, 0.20266811084867747], [0.14386203961177346, -0.22888022398358449], [-0.20413338603009495, -0.1844505040499504]], 'b2': [0.013903213080938557, -0.1397862710556595]}, 'zone_head': {'W1': [[-0.1920210743642025, -0.11158882795959832, -0.21861401726109184, 0.05894650066240704, -0.16929002611665558, 0.4060655016459323, -0.2621255039292062, -0.25248681393316214, -0.3293276484534473, 0.10042886211672922], [-0.2911174190098964, 0.266744747877139, -0.19670099600707808, 0.18557234794648172, 0.48072382023413146, -0.19484337117184228, -0.77726853914828, 0.15999876419864908, 0.1596306693744432, -0.013920596753929988], [0.0017339752753964541, 0.29493529808288166, -0.40882483099055505, -0.0073823766423406455, 0.45795553474066025, -0.14264832721315943, -0.01675701203039705, -0.024025266505770464, 0.2643312501677188, -0.3998582727800749], [-0.09703469677598707, 0.21675303630110382, 0.3199945918512634, -0.287450546268439, 0.11324648102951147, -0.04532211684924674, 0.11124200932505347, 0.3843588424222909, -0.3774558038867739, -0.20662473720851837], [-0.06849330713869728, -0.515805504313407, -0.43188526542944394, -0.05323358119587664, 0.15876436315810996, 0.04215121133629977, -0.11395521046807165, 0.008663519676310764, 0.12958277798395895, 0.10775420939680003], [-0.356443740648984, -0.3818281037742549, 0.21912270939908618, -0.4289314492502837, 0.22976979602402325, 0.1659887316944233, -0.1717010596627184, 0.026012062697471795, 0.16598249327336057, -0.08773650894158964], [-0.19714791872817278, 0.16589330008884254, 0.1453641013994039, 0.27213091324535177, -0.25836163669532136, 0.08292936439647196, -0.002764506361204771, 0.24345236481804827, -0.07512818635349915, -0.26174112883728423], [0.0797347519126947, -0.4235049816642712, -0.251657509725073, -0.04523593810034982, 0.29037966497616413, -0.3600643716326966, -0.11969731863190215, -0.10987823744761926, -0.49995779424449843, 0.09349049480439649], [-0.1531577992120131, -0.07734503501012788, 0.043883041149115065, -0.31326901612378516, -0.30618829173425066, 0.3376876868447522, -0.017382184953533334, 0.2648553073391514, 0.3542148609189758, 0.08908049773801349], [-0.24217719557044298, 0.45809706894997854, -0.06329014658857403, -0.1441044753554394, 0.09886221692995542, 0.2202766884961028, 0.13362495440063718, -0.09677373693614114, 0.23104662749507318, -0.18454004242769786], [0.10005274788566519, -0.061260783776875154, -0.2318114357529139, 0.17491123058618127, 0.12329936403355214, -0.1297574355958967, -0.1413589716654986, 0.032590836396577796, 0.24804278735834695, 0.35953210796552587], [-0.11340283071572622, 0.17406129620111688, 0.26879254245250617, -0.26231791014799677, -0.013595811820242661, -0.35660770348703047, -0.017571846794677153, 0.17989722889589105, 0.08742188630458432, 0.23554706285670998], [0.03184162442297721, -0.2768285035374839, -0.002365692165474197, 0.37722858253968833, -0.29404204098892794, 0.5565480632751141, -0.010686554825799716, -0.018521434576817788, -0.21694878853294072, 0.37727723166167737], [-0.7801394371384667, 0.13815406258813018, 0.3792252396833442, 0.043197602869348935, 0.07832242081862625, 0.5103035981541021, -0.3066669274891747, 0.21472833408029313, -0.2021793642578672, 0.009945961808409733], [0.3308881839463168, -0.17784093397819611, 0.10255526648067163, -0.25765921243929224, -0.019155510211292946, 0.15501591309889126, 0.13844161712830969, -0.07706623442914061, -0.03244058960718058, 0.06098571580148876], [-0.07390432853739491, -0.1510398232387212, 0.5543502485526007, 0.07014331162071114, -0.21494757699903216, 0.7959161425270804, 0.20250055823948526, -0.10116750182567372, 0.06460320190055276, -0.08589779623694978], [0.3323944017817384, 0.33611610832763056, -0.4058742857783457, -0.2725102500759604, 0.038330799851684146, -0.2180735113347552, -0.03120376378356368, -0.012061289445802313, 0.34583618482985123, 0.3704238210870536], [0.2614274346721179, -0.24084964930044284, -0.05194835098979488, -0.13812695248733056, 0.05216707543534017, 0.04715026074826208, -0.03640736603215467, 0.22154368637217234, 0.08648270072413958, -0.16438553026981795], [0.1649311022159141, 0.047811648979505995, 0.09098629882184063, 0.1541303783930924, -0.04650866771482605, 0.24501227395689693, -0.1255426702983008, 0.6161518040145177, 0.270043840177426, 0.29013551935843196], [-0.1992574192199713, 0.09813113908226385, -0.23471621090245712, -0.1946230509132669, 0.17475882301457182, 0.4255411742100897, 0.11570119122860294, 0.17730780620620226, -0.20307792984134582, -0.5375678025511518]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.1523380036059433, -0.12905506067319233], [0.025617911533173367, -0.16761763391894047], [-0.004914846512432229, -0.21370006257707166], [-0.08018987348318289, -0.03140070442422385], [0.1886483010595849, -0.14874800014534018], [0.22859970661248924, 0.18613692973010473], [-0.23882763764614837, 0.010434251572651335], [-0.21755380049984246, 0.0011686748550450536], [0.23617779926925847, -0.15094916609976666], [-0.1365689564733945, 0.14751508508080152]], 'b2': [-0.1652423314094257, 0.024145572567686742]}, 'plant_head': {'W1': [[0.0990824151173527, -0.15401537007982136, 0.1142198539143227, 0.22323873088347504, 0.07485872447405463, -0.006335884206746334, 0.07422755897695407, 0.34111656450739786, -0.365158202176102, 0.41311865972217215], [-0.12554146417069353, -0.06687034122964554, -0.12475200327395337, -0.18004237357559416, -0.0595832325540192, 0.11192731026312391, 0.09603062962956087, 0.09309395382549604, -0.041871410533284435, 0.20740123237973504], [-0.26566738023153896, 0.1064336599022289, 0.06494080154036336, 0.1895783895660694, 0.2857340023209234, -0.5529667477697872, -0.03399963218247993, -0.05987578478193909, -0.21969637673371578, -0.48686015094508334], [0.22658068793286731, 0.2631537776672641, 0.14863160290079347, 0.03817240600634558, -0.10332814334292889, 0.025662589356339367, 0.007407808603154729, -0.777433101801308, 0.19228601845699553, 0.279122784381427], [-0.06490749345768133, -0.00970974123384362, 0.6096719682609987, -0.25946412562140797, -0.19748685493030863, -0.016195905585737077, 0.0008101075364108163, 0.0968230034520163, 0.052960983942806426, 0.28200108120010925], [-0.03285999097435189, -0.15691573031319925, 0.331589553242626, 0.1132444730326647, -0.19243137069060465, 0.21318487724725543, 0.13399855806954736, 0.09912663205214495, -0.21427966237991647, -0.14984968332453832], [-0.07098805299044211, 0.3368905348943928, -0.5419812153317972, 0.189006769033207, 0.18398104879456478, 0.43423455806874056, -0.06938221861437383, -0.1942609877928304, -0.29108665123311794, -0.08493502421491975], [0.22038140599722383, -0.3164956999927502, 0.17760371721686927, 0.037352987536438814, 0.29124736225507364, 0.07490118744351106, 0.06763775018840439, -0.1303582942845925, -0.1404914015254997, -0.006002513315316009], [-0.20723328102274158, 0.2846709921024817, -0.08437512040839776, -0.046306168781436174, -0.0183523625047708, 0.4270872601253314, 0.27785493657411164, 0.48666033474703685, 0.007382065760841373, 0.013954044800141107], [0.22048117044889706, 0.008693852527406638, 0.3844542473251501, 0.0820287836098766, -0.18938333065847912, -0.17440652697371922, -0.4254489012223, -0.23499409733194934, 0.043086069234226136, -0.19799189205284584]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[-0.176511922140431, -0.12975012259865337], [-0.04129394212718307, -0.012824668249801677], [0.23969230768917704, -0.22793341872689968], [0.04507423574544809, 0.029304968525292137], [-0.052577827813652264, 0.13858841933285948], [-0.061016032744644726, 0.20791057050534348], [0.13956125042685324, 0.06933379907550062], [0.064666903012823, 0.14617841885879795], [0.14084125961913202, 0.04641185933745704], [0.08090526973262949, 0.05105499824806951]], 'b2': [0.23288404482607306, -0.2271257740462262]}}, 'use_graph_kalman': False, 'alpha_eco': 0.0, 'alpha_zone': 0.0, 'alpha_zone_heat': 0.0, 'alpha_zone_cool': 0.5, 'alpha_plant': 0.0, 'alpha_plant_hrem': 0.0, 'alpha_plant_precond': 0.0, 'precond_cool_rate': 12.0, 'hws_dp_floor': 0.005, 'v16_world_model': {'W1': [[-0.27468299865722656, -0.08625240623950958, 0.5470203757286072, -0.010425294749438763, -0.1065557673573494, 0.04348278045654297, 0.34687650203704834, -0.1512952297925949, -0.2200305163860321, 0.5467051863670349, 0.3507470190525055, -0.12499217689037323, -0.09138127416372299, 0.5601900815963745, -0.5312524437904358, -0.2043105810880661, -0.3532138168811798, -0.04387903958559036, -0.20271830260753632, 0.018775679171085358, -0.26276537775993347, -0.1670396775007248, 0.04537978395819664, 0.19492647051811218], [0.4891939163208008, -0.2718239724636078, -0.08292465656995773, -0.3284376263618469, -0.38291165232658386, -0.2243034690618515, 0.4303915202617645, -0.032815948128700256, 0.5340121388435364, -0.7436791658401489, 0.2120320349931717, 0.23806700110435486, -0.42668959498405457, 0.17210753262043, -0.03912605717778206, -0.014178535901010036, 0.6808848977088928, 0.055482037365436554, -0.048635926097631454, 0.2115088850259781, -0.1909962147474289, -0.3780772387981415, 0.18154722452163696, -0.2687433063983917], [0.0753549113869667, 0.02176586166024208, -0.2912556827068329, 0.5508462190628052, -0.4465632736682892, -0.3184584677219391, -0.49813133478164673, 0.1709396243095398, 0.6353985071182251, -0.08453134447336197, -0.24448522925376892, -0.5394143462181091, 0.39026132225990295, 0.4416690468788147, 0.10723306983709335, -0.2010640650987625, -0.3059599697589874, 0.03144284710288048, 0.673736035823822, -0.17752398550510406, -0.1966133415699005, -0.07519388198852539, -0.14763227105140686, -0.046482961624860764], [-0.19121809303760529, 0.12892819941043854, 0.11614400148391724, -0.36801156401634216, -0.24858255684375763, 0.06991437822580338, 0.055479422211647034, 0.2257556915283203, 0.1424843817949295, 0.006558540277183056, -0.3112284541130066, 0.02435256913304329, -0.07374001294374466, -0.024098308756947517, -0.11118734627962112, -0.30818259716033936, 0.011584495194256306, -0.13169747591018677, 0.022211212664842606, 0.23465856909751892, 0.06460350006818771, -0.08622266352176666, 0.327308714389801, 0.2560361623764038], [-0.03692195937037468, 0.08415909111499786, 0.29122287034988403, -0.25081440806388855, 0.24869923293590546, 0.4678991436958313, -0.19677892327308655, -0.009072520770132542, 0.61939936876297, 0.2177501916885376, -0.08287078142166138, -0.16937927901744843, 0.13622288405895233, 0.06916550546884537, 0.3979007601737976, 0.5774248838424683, -0.37474656105041504, 0.020259268581867218, -0.03415533900260925, 0.07668636739253998, 0.052018389105796814, 0.36121034622192383, -0.24143536388874054, 0.17407482862472534], [-0.4075695872306824, -0.1139422059059143, 0.1902487576007843, -0.6840449571609497, -0.033794041723012924, -0.540137767791748, 0.20182810723781586, 0.023190535604953766, -0.2644779086112976, 0.2704286575317383, 0.391492635011673, -0.19746844470500946, 0.4340779781341553, -0.21901454031467438, -0.46368977427482605, -0.35160553455352783, -0.37866175174713135, 0.17105188965797424, -0.168675497174263, -0.05470980331301689, -0.08093243092298508, -0.7931227684020996, -0.019860904663801193, -0.2807318866252899], [-0.03120901994407177, 0.06367377936840057, 0.549016535282135, -0.05331217870116234, -0.4300776422023773, 0.17312702536582947, 0.03283397853374481, -0.14880894124507904, 0.07561108469963074, 0.13101215660572052, 0.14932338893413544, 0.09330347925424576, 0.3108046352863312, -0.10929408669471741, 0.15935684740543365, 0.3080517649650574, 0.0513182058930397, 0.3620143532752991, 0.2635779082775116, -0.06641121953725815, -0.7124394178390503, 0.049533773213624954, -0.14195244014263153, -0.2656502425670624], [0.2216486632823944, 0.08807600289583206, 0.07951492816209793, 0.2085692435503006, -0.2254589945077896, 0.3422904908657074, 0.03895604982972145, -0.19869178533554077, 0.25265583395957947, -0.1598314791917801, -0.11856693029403687, 0.40896278619766235, 0.43400314450263977, -0.12735524773597717, 0.25648775696754456, 0.24193403124809265, -0.336470365524292, 0.7080874443054199, 0.36381796002388, 0.056589070707559586, 0.18182039260864258, 0.06389513611793518, 0.09377116709947586, 0.25153589248657227], [0.34939223527908325, 0.4571068286895752, 0.0401621013879776, 0.09741289913654327, -0.5274052619934082, -0.21314457058906555, -0.21668140590190887, 0.3644210398197174, -0.044358834624290466, 0.034057047218084335, 0.12976744771003723, -0.2691662907600403, -0.5507135987281799, 0.0016137040220201015, -0.1141611710190773, -0.02261330932378769, 0.19336451590061188, 0.3997401297092438, -0.4982246458530426, -0.09870323538780212, 0.8344325423240662, 0.15744857490062714, 0.21706464886665344, 0.06956884264945984], [-0.33614787459373474, -0.1506330370903015, -0.08731851726770401, -0.20510485768318176, 0.5110456943511963, -0.17679019272327423, -0.24102090299129486, 0.01780400425195694, 0.19736774265766144, -0.02824578247964382, -0.39198845624923706, 0.161118283867836, -0.05929161235690117, 0.13468405604362488, -0.3459762632846832, -0.13033606112003326, 0.370078444480896, -0.32648569345474243, -0.09002256393432617, 0.14264319837093353, 0.21504423022270203, -0.1809171885251999, -0.16143099963665009, -0.25084295868873596], [0.004296120256185532, -0.01601322554051876, 0.10417541861534119, -0.08480740338563919, 0.1506742388010025, 0.06986689567565918, -0.20764975249767303, 0.13482756912708282, 0.1994943469762802, 0.17304207384586334, -0.24744421243667603, 0.1198701485991478, 0.09009790420532227, 0.1699140965938568, 0.0945843830704689, -0.3595828413963318, -0.01614144816994667, -0.0609428696334362, -0.14616861939430237, 0.3447313904762268, 0.03794647380709648, -0.04800821468234062, 0.11971031874418259, 0.3130525052547455], [0.2646579146385193, -0.05948425084352493, 0.10185864567756653, 0.14608842134475708, -0.12627781927585602, 0.15362556278705597, 0.06562583148479462, -0.11313305050134659, -0.05142143368721008, 0.374895840883255, -0.32778051495552063, -0.1888897866010666, -0.06992761790752411, -0.20549002289772034, -0.15660123527050018, 0.19265708327293396, 0.0030555124394595623, 0.0362095907330513, 0.14746658504009247, -0.24927878379821777, -0.026952039450407028, 0.08687388896942139, 0.17592372000217438, -0.18281421065330505], [-0.21211516857147217, 0.15347759425640106, -0.4910079538822174, -0.4820561707019806, 0.8527317047119141, -0.31346195936203003, 0.03457018360495567, 0.20599357783794403, -0.038720495998859406, 0.300050288438797, 0.06553155183792114, -0.28715747594833374, 0.12622322142124176, 0.4655493497848511, -0.3442164659500122, 0.14034974575042725, 0.5461374521255493, -0.0551484189927578, 0.11447039246559143, 0.7448251247406006, 0.8824114203453064, 0.3191538155078888, -0.02716880850493908, 0.11122400313615799], [0.27095234394073486, 0.26849597692489624, -0.2840937077999115, -0.6329318284988403, 1.5345449447631836, 0.10126347094774246, -0.28892022371292114, 0.2670673131942749, 0.1773892343044281, 0.10519743710756302, -0.29487887024879456, -0.16849100589752197, -0.08212627470493317, 0.42980214953422546, -0.8703565001487732, -0.036909859627485275, 0.012971936725080013, 0.16358458995819092, 0.07411245256662369, 0.9877105951309204, 0.24334482848644257, -0.21582496166229248, -0.07385344058275223, 0.4071362316608429], [-0.3202168047428131, -0.30645859241485596, 0.2758066654205322, 0.6461623311042786, -0.047611262649297714, 0.6336960792541504, -0.025897929444909096, 0.07590916752815247, -0.39104002714157104, 0.3021276593208313, 0.08317812532186508, -0.4686860144138336, 0.5322983264923096, -0.03415738791227341, 0.5008882880210876, -0.1738540530204773, 0.6997427344322205, -0.0628618448972702, 0.26947006583213806, -0.29597708582878113, 0.26732441782951355, -0.05200870335102081, 0.1307535618543625, 0.5148193836212158], [0.7870002388954163, 0.28646841645240784, 0.5161414742469788, 0.5167661905288696, -0.3690318465232849, 1.1158207654953003, -0.08628827333450317, -0.14678893983364105, -0.24446448683738708, -0.9023779630661011, 0.2233170121908188, 0.08587207645177841, 0.09265261143445969, 0.3561692237854004, -0.2542758584022522, -1.489888310432434, 0.5311965942382812, -1.5434577465057373, -0.28410768508911133, 0.15204088389873505, -0.2914985418319702, -0.193521186709404, 1.049249291419983, -0.14923572540283203]], 'b1': [0.0024514903780072927, 0.06321129947900772, -0.08546140044927597, -0.03423534333705902, 0.19951337575912476, -0.06641045957803726, -0.03192654997110367, 0.05141836777329445, -0.01470679696649313, -0.027363192290067673, -0.05268382653594017, -0.01953667588531971, -0.10548772662878036, -0.06340252608060837, -0.09278236329555511, 0.06962922215461731, 0.03737222030758858, 0.007160451263189316, -0.04924050346016884, 0.13508008420467377, 0.10212390869855881, -0.17306700348854065, 0.014852543361485004, -0.02028469555079937], 'W2': [[-0.3629753589630127, -0.5058621764183044, -0.42849624156951904, -0.11622168123722076, -0.30930212140083313, -0.596781313419342, -0.29607805609703064, 0.4682847857475281, 0.027755683287978172, 0.6020334959030151, 0.2354280650615692, -0.2034509927034378], [-0.03581133484840393, -0.14046591520309448, -0.35546478629112244, 0.03687579929828644, -0.07955116033554077, 0.10350571572780609, 0.2891755700111389, -0.37258556485176086, -0.29211896657943726, -0.17585812509059906, 0.19488459825515747, -0.38409021496772766], [-0.07682418823242188, -0.022080140188336372, 0.13543830811977386, 0.0492989718914032, -0.12595219910144806, -0.3660154342651367, -0.14569860696792603, 0.13399969041347504, -0.39483046531677246, 0.4900188744068146, 0.15392927825450897, 0.21132111549377441], [0.16125629842281342, -0.06903369724750519, 0.7495052814483643, -0.13589689135551453, 0.3846333920955658, -0.10727401822805405, 0.17360427975654602, -0.08162645250558853, -0.758913516998291, 0.053434133529663086, 0.01744716614484787, -0.30434224009513855], [-0.05146601051092148, 0.28800490498542786, -0.8992995619773865, 0.2032146155834198, 0.32589462399482727, 0.09402570128440857, 0.0427963063120842, -0.05848867446184158, 0.4215402901172638, -0.04609561711549759, 0.29685887694358826, 0.22954899072647095], [-0.16612450778484344, 0.008104006759822369, 0.5960935950279236, 0.02045753039419651, 0.03927995264530182, -0.2584713399410248, 0.016296252608299255, -0.5126993060112, -0.33177950978279114, -0.5523771047592163, 0.3460138440132141, -0.1689605414867401], [-0.3823176920413971, 0.038121748715639114, -0.15839718282222748, -0.21711961925029755, -0.11081605404615402, 0.026279814541339874, -0.5203238725662231, 0.750142514705658, 0.24015940725803375, -0.12771034240722656, -0.20968373119831085, 0.09874279052019119], [0.3565600514411926, 0.029898155480623245, 0.04699952155351639, 0.4704500436782837, -0.009744525887072086, -0.026177523657679558, 0.6285799741744995, 0.03401501476764679, -0.10793186724185944, -0.3465149402618408, -0.12608760595321655, -0.11655407398939133], [-0.8089913129806519, -0.3635045886039734, -0.4224925637245178, -0.41175535321235657, -0.5138953328132629, -0.26314350962638855, -0.3674573004245758, -0.05217009782791138, 0.5321287512779236, 0.1452229917049408, -0.2331748902797699, 0.27246755361557007], [-0.601285994052887, 0.41162794828414917, 0.549802303314209, 0.10383555293083191, 0.1381296068429947, 0.5141919255256653, 0.15434463322162628, -0.20416489243507385, -0.3160581886768341, 0.17831061780452728, 0.12219402194023132, -0.13842158019542694], [-0.30629709362983704, -0.058733053505420685, -0.09102080017328262, 0.12313435226678848, -0.43485161662101746, -0.4347038269042969, 0.09554231911897659, 0.3684196472167969, 0.2649134397506714, 0.15154233574867249, 0.205988347530365, 0.0603189580142498], [0.4017924666404724, 0.01970599964261055, -0.2366672158241272, 0.049213606864213943, 0.12105005234479904, -0.02506478875875473, -0.2301943004131317, 0.24773837625980377, 0.024076873436570168, 0.16989721357822418, 0.33186644315719604, -0.2885335087776184], [-0.34822943806648254, 0.021161122247576714, -0.36494940519332886, 0.42023247480392456, -0.02346029318869114, 0.3368366062641144, -0.21918202936649323, -0.2270020693540573, -0.031920962035655975, 0.17660751938819885, -0.12379366159439087, 0.46438905596733093], [-0.2360934317111969, -0.14022435247898102, 0.2668941020965576, -0.07967626303434372, -0.04697999358177185, 0.298125684261322, 0.3158131241798401, -0.4384811222553253, 0.09564288705587387, -0.4560045301914215, -0.40519681572914124, 0.26325199007987976], [0.024524355307221413, 0.29179322719573975, 0.4002128541469574, 0.13563139736652374, -0.13139145076274872, -0.1340450942516327, -0.05500035732984543, -0.030441973358392715, -0.19817398488521576, -0.33620551228523254, -0.07091730087995529, -0.3343642055988312], [0.14512579143047333, 0.29343315958976746, -0.001304429373703897, -0.35395070910453796, -0.64035964012146, -0.19532939791679382, -0.2117931842803955, -0.34695395827293396, 0.049896664917469025, 0.0749746561050415, -0.3693535625934601, 0.20619133114814758], [0.06800578534603119, -0.4622196853160858, 0.47780370712280273, 0.3788718581199646, -0.18124596774578094, 0.21251177787780762, -0.19917932152748108, 0.21978038549423218, 0.34438392519950867, 0.08924569189548492, 0.10630123317241669, 0.019944120198488235], [-0.46624112129211426, 0.4979364573955536, -0.033979516476392746, -0.1341378092765808, -0.19442826509475708, -0.2542102336883545, -0.11882895231246948, 0.0357428640127182, -0.19939975440502167, -0.1864929497241974, 0.19022217392921448, -0.12334384024143219], [0.024599134922027588, 0.1904105544090271, 0.530620276927948, 0.006208566948771477, 0.2895248830318451, 0.26559320092201233, 0.011326524429023266, -0.2315269112586975, -0.29282858967781067, 0.00995438639074564, 0.32433396577835083, 0.10210086405277252], [-0.32530730962753296, -0.055163025856018066, -0.47670188546180725, 0.050253432244062424, 0.2666076123714447, -0.15439927577972412, -0.025192741304636, -0.1774516999721527, 0.3383888602256775, -0.3593728244304657, 0.15784300863742828, 0.40832459926605225], [0.08333423733711243, -0.16990861296653748, -0.30230018496513367, 0.022450704127550125, 0.07048288732767105, 0.35877710580825806, 0.40848639607429504, 0.0748247355222702, 0.12330394983291626, -0.0495670884847641, -0.1778046190738678, -0.43842896819114685], [-0.24527940154075623, -0.11956467479467392, 0.6243366003036499, -0.4076472818851471, 0.19257047772407532, -0.22709423303604126, 0.1443895548582077, -0.29779085516929626, -0.6387452483177185, 0.3957499861717224, -0.14136916399002075, -0.11826332658529282], [0.1957087218761444, -0.4370708763599396, -0.11064771562814713, 0.21305273473262787, 0.3917331397533417, 0.15158089995384216, -0.22149892151355743, 0.32650265097618103, -0.3153191804885864, -0.06018674746155739, 0.1193794310092926, -0.2912696599960327], [-0.2851114273071289, -0.12954603135585785, -0.07016352564096451, -0.21610799431800842, -0.3043575584888458, 0.1250426471233368, -0.4941217601299286, -0.26399168372154236, 0.024020032957196236, 0.0641874372959137, 0.002241346286609769, 0.16558721661567688]], 'b2': [0.0678708627820015, -0.034341830760240555, -0.09424252063035965, 0.052935194224119186, 0.022422362118959427, 0.02262243442237377, 0.02580154687166214, -0.01996450498700142, 0.00681705167517066, -0.09609182924032211, 0.03440416231751442, -0.011632896028459072], 'W3': [[-0.10440386831760406], [-0.3989483118057251], [-0.2545275092124939], [-0.1407483071088791], [-0.15088492631912231], [-0.09917830675840378], [-0.2589852213859558], [0.2647545635700226], [0.22154483199119568], [0.22440291941165924], [-0.22077086567878723], [0.2453458607196808]], 'b3': [-0.048881929367780685]}, 'alpha_v16_wm_drift': 0.7, 'alpha_v16_cool_gnn': 0.5}


# ==============================================================================
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển UnifiedPhysicsMPCV19Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            a = _EMBEDDED_V19_ARTIFACTS
            gates = (
                f"wm16={a.get('alpha_v16_wm_drift', 0.0)}, "
                f"cool_gnn={a.get('alpha_v16_cool_gnn', 0.0)}, "
                f"pcr={a.get('precond_cool_rate', 12.0)}, "
                f"dpf={a.get('hws_dp_floor', 0.005)}"
            )
            print(
                f"[TransferPolicy v19_unified_physics_mpc] schema=v19_1.0 | pure_numpy=True | m3_revert+cool_psweep+unified_pulse | {gates}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = UnifiedPhysicsMPCV19Policy(
            building_meta_data, action_spec, artifacts=_EMBEDDED_V19_ARTIFACTS
        )

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
