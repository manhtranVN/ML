"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v12_physics_opt`.

TỰ ĐỘNG SINH từ `v10_energy_mpc/` + `v12_physics_opt/` qua `python submissions/build_v12_submit.py`.
Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server


# ==============================================================================
# [1/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/constants.py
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
# [2/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/schedule.py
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
# [3/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/thermal_id.py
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
# [4/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/ahu_mpc.py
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
# [5/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/hws_opt.py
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
# [6/8] Nguồn từ: smart_buildings/policies/v10_energy_mpc/policy.py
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
# [7/8] Nguồn từ: smart_buildings/policies/v12_physics_opt/opt_modules.py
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
# [8/8] Nguồn từ: smart_buildings/policies/v12_physics_opt/policy.py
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
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển PhysicsOptMPCV12Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            print(
                "[TransferPolicy v12_physics_opt] schema=v12_physics_opt_1.0 | pure_numpy=True",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = PhysicsOptMPCV12Policy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
