"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v15_world_mpc`.

TỰ ĐỘNG SINH từ `v10..v15_world_mpc` + trọng số ML/World-Model qua
`python submissions/build_v15_submit.py`. Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy < 15ms/step).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server


# ==============================================================================
# [1/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/constants.py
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
# [2/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/schedule.py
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
# [3/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/thermal_id.py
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
# [4/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/ahu_mpc.py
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
# [5/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/hws_opt.py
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
# [6/16] Nguồn từ: smart_buildings/policies/v10_energy_mpc/policy.py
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
# [7/16] Nguồn từ: smart_buildings/policies/v12_physics_opt/opt_modules.py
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
# [8/16] Nguồn từ: smart_buildings/policies/v12_physics_opt/policy.py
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
# [9/16] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/graph_builder.py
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
# [10/16] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/forecaster.py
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
# [11/16] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/thermal_gnn.py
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
# [12/16] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/models.py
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
# [13/16] Nguồn từ: smart_buildings/policies/v13_gnn_rl_mpc/policy.py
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
# [14/16] Nguồn từ: smart_buildings/policies/v15_world_mpc/world_model.py
# ==============================================================================

WM_IN_DIM = 18
WM_HID1 = 32
WM_HID2 = 16
WM_OUT_DIM = 2
WM_SCALES = np.array([0.50, 1.50], dtype=np.float64)

GNN_ZONE_IN = 24
GNN_ZONE_HID = 16
GNN_PRE_HID = 16
GNN_ECO_IN = 16
GNN_ECO_HID = 12
GNN_PLANT_IN = 14
GNN_PLANT_HID = 12

ZONE_MARGIN_SCALES = np.array([0.40, 0.40], dtype=np.float64)
PRECOND_SCALE = 0.60
ECO_SCALES = np.array([0.80, 0.80], dtype=np.float64)
PLANT_SCALES = np.array([0.50, 8.0], dtype=np.float64)


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class GraphResidualWorldModel:
    """MLP 3 lớp thuần NumPy `18 -> 32 -> 16 -> 2` dự đoán sai số `[1-bước, 6-bước]` của Kalman-6."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 701) -> None:
        w = weights or self.init_zero(seed=seed)
        self.W1 = np.asarray(w["W1"], dtype=np.float64).reshape(WM_IN_DIM, WM_HID1)
        self.b1 = np.asarray(w["b1"], dtype=np.float64).reshape(WM_HID1)
        self.W2 = np.asarray(w["W2"], dtype=np.float64).reshape(WM_HID1, WM_HID2)
        self.b2 = np.asarray(w["b2"], dtype=np.float64).reshape(WM_HID2)
        self.W3 = np.asarray(w["W3"], dtype=np.float64).reshape(WM_HID2, WM_OUT_DIM)
        self.b3 = np.asarray(w["b3"], dtype=np.float64).reshape(WM_OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W3))) == 0.0 and float(np.max(np.abs(self.b3))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 701) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.18, size=(WM_IN_DIM, WM_HID1)).tolist(),
            "b1": np.zeros(WM_HID1, dtype=np.float64).tolist(),
            "W2": rng.normal(0.0, 0.22, size=(WM_HID1, WM_HID2)).tolist(),
            "b2": np.zeros(WM_HID2, dtype=np.float64).tolist(),
            "W3": np.zeros((WM_HID2, WM_OUT_DIM), dtype=np.float64).tolist(),
            "b3": np.zeros(WM_OUT_DIM, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "GraphResidualWorldModel":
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
        """Dự đoán hàng loạt `(N, 2) = [delta_1step, delta_6step]` theo đơn vị Kelvin."""
        n_rows = int(x_mat.shape[0])
        if n_rows == 0 or self.is_zero:
            return np.zeros((n_rows, WM_OUT_DIM), dtype=np.float64)
        h1 = np.tanh(x_mat @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3) * WM_SCALES


class GNNWorldMPCPolicy:
    """Bộ 4 đầu GNN + World-Model thuần NumPy khởi tạo lớp cuối = `0.0`."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        w = weights or {}
        self.zone_margin_head = _MLP(
            GNN_ZONE_IN, GNN_ZONE_HID, 2, weights=w.get("zone_margin_head"), seed=711
        )
        self.precond_head = _MLP(
            GNN_ZONE_IN, GNN_PRE_HID, 1, weights=w.get("precond_head"), seed=722
        )
        self.ahu_eco_head = _MLP(
            GNN_ECO_IN, GNN_ECO_HID, 2, weights=w.get("ahu_eco_head"), seed=733
        )
        self.plant_head = _MLP(
            GNN_PLANT_IN, GNN_PLANT_HID, 2, weights=w.get("plant_head"), seed=744
        )
        self._heads = (
            self.zone_margin_head,
            self.precond_head,
            self.ahu_eco_head,
            self.plant_head,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "GNNWorldMPCPolicy":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_margin_head": self.zone_margin_head.to_dict(),
            "precond_head": self.precond_head.to_dict(),
            "ahu_eco_head": self.ahu_eco_head.to_dict(),
            "plant_head": self.plant_head.to_dict(),
        }

    def predict_zone_margins(
        self, h_ahu: np.ndarray, m_nbr: np.ndarray, wm_ctx: np.ndarray
    ) -> np.ndarray:
        """Trả về `(N, 2) = [d_t_lo, d_t_hi]` theo K cho từng vùng của một AHU."""
        n_z = int(h_ahu.shape[0])
        if n_z == 0 or self.zone_margin_head.is_zero:
            return np.zeros((n_z, 2), dtype=np.float64)
        x = np.concatenate([h_ahu, m_nbr, wm_ctx], axis=1)
        return np.tanh(self.zone_margin_head.forward_raw(x)) * ZONE_MARGIN_SCALES

    def predict_precond(
        self, h_ahu: np.ndarray, m_nbr: np.ndarray, wm_ctx: np.ndarray
    ) -> np.ndarray:
        """Trả về vector `(N,)` log-hệ số precond từng vùng `∈ [-0.60, +0.60]`."""
        n_z = int(h_ahu.shape[0])
        if n_z == 0 or self.precond_head.is_zero:
            return np.zeros(n_z, dtype=np.float64)
        x = np.concatenate([h_ahu, m_nbr, wm_ctx], axis=1)
        return np.tanh(self.precond_head.forward_raw(x)[:, 0]) * PRECOND_SCALE

    def predict_ahu_eco(self, x_eco: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_eco_mult, d_kkt_mult) ∈ [-0.80, +0.80]` cho AHU."""
        if self.ahu_eco_head.is_zero:
            return 0.0, 0.0
        out = np.tanh(self.ahu_eco_head.forward_raw(x_eco)) * ECO_SCALES
        return float(out[0]), float(out[1])

    def predict_plant(self, x_plant: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_hrem_mult ∈ [-0.50, 0.50], d_precond_tw_k ∈ [-8.0, 8.0])`."""
        if self.plant_head.is_zero:
            return 0.0, 0.0
        out = np.tanh(self.plant_head.forward_raw(x_plant)) * PLANT_SCALES
        return float(out[0]), float(out[1])

    def param_dim(self, include_l1: bool = False) -> int:
        return sum(h.n_trainable(train_encoder=include_l1) for h in self._heads)

    def get_flat(self, include_l1: bool = False) -> np.ndarray:
        return np.concatenate([h.get_flat(include_l1=include_l1) for h in self._heads])

    def set_flat(self, vec: np.ndarray, include_l1: bool = False) -> None:
        v = np.asarray(vec, dtype=np.float64)
        idx = 0
        for head in self._heads:
            n = head.n_trainable(train_encoder=include_l1)
            head.set_flat(v[idx : idx + n], include_l1=include_l1)
            idx += n
        assert idx == v.size, f"Expected flat vector length {idx}, got {v.size}"


def build_wm_zone_features(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    z_nbr_list: Sequence[float],
    t_out: float,
    d_oat_1h: float,
    d_oat_2h: float,
    t_mid: float,
    hour: float,
    cm_f: float,
    occ_frac: float,
    q_ctrl_kw_list: Sequence[float] | None = None,
) -> np.ndarray:
    """Tạo ma trận đặc trưng `(N, 18)` dùng chung cho suy luận & Stage 0/Stage 1."""
    n_z = len(zones)
    out = np.empty((n_z, WM_IN_DIM), dtype=np.float64)
    ang = 2.0 * math.pi * (hour / 24.0)
    sin_h = math.sin(ang)
    cos_h = math.cos(ang)
    do1 = _clip(d_oat_1h / 4.0, -2.0, 2.0)
    do2 = _clip(d_oat_2h / 6.0, -2.0, 2.0)
    for zi, (z, st, t_nbr) in enumerate(zip(zones, z_states, z_nbr_list)):
        t_hat, t_wall, t_slab, _ = st
        q_kw = float(q_ctrl_kw_list[zi]) if q_ctrl_kw_list is not None else 0.0
        th = z.theta
        out[zi] = (
            _clip((t_hat - t_mid) / 2.0, -3.0, 3.0),
            _clip((t_wall - t_hat) / 2.0, -3.0, 3.0),
            _clip((t_slab - t_hat) / 4.0, -3.0, 3.0),
            _clip((t_out - t_hat) / 20.0, -3.0, 3.0),
            _clip((t_nbr - t_hat) / 2.0, -3.0, 3.0),
            do1,
            do2,
            _clip(q_kw / 10.0, -3.0, 3.0),
            _clip(float(th[0]), 0.0, 2.5),
            _clip(float(th[1]), 0.0, 2.0),
            _clip(float(th[2]), 0.0, 1.0),
            _clip(float(th[3]) * 20.0, 0.0, 3.0),
            _clip(float(z.ext_wall_ratio), 0.0, 1.0),
            math.log(max(float(z.area_m2), 1.0)) / 4.0,
            sin_h,
            cos_h,
            cm_f,
            occ_frac,
        )
    return out


def build_wm_ctx_features(
    wm_preds: np.ndarray,
    t_hats: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    d_oat_2h: float,
    d_oat_6h: float,
    tou_now: float,
    tou_ahead: float,
) -> np.ndarray:
    """Tạo ngữ cảnh World-Model 8 chiều `(N, 8)` cho đầu GNN theo từng vùng."""
    n_z = len(t_hats)
    out = np.empty((n_z, 8), dtype=np.float64)
    do2 = _clip(d_oat_2h / 6.0, -2.0, 2.0)
    do6 = _clip(d_oat_6h / 8.0, -2.0, 2.0)
    tn = _clip(tou_now, -3.0, 3.0)
    ta = _clip(tou_ahead, -3.0, 3.0)
    for zi in range(n_z):
        out[zi] = (
            float(wm_preds[zi, 0]),
            float(wm_preds[zi, 1]) * 0.5,
            _clip((t_hats[zi] - t_lo_list[zi]) / 2.0, -3.0, 3.0),
            _clip((t_hi_list[zi] - t_hats[zi]) / 2.0, -3.0, 3.0),
            do2,
            do6,
            tn,
            ta,
        )
    return out


def build_ahu_eco_features(
    t_out: float,
    d_oat_2h: float,
    t_w_sensor: float,
    mean_t_hat: float,
    min_margin: float,
    mean_abs_q_kw: float,
    idle_flow_frac: float,
    heat_frac: float,
    cool_frac: float,
    j_prod_norm: float,
    c_ahu_norm: float,
    hrem_norm: float,
    occ_frac: float,
    tou_now: float,
    tou_ahead: float,
    regime_id: float,
) -> np.ndarray:
    """Vector ngữ cảnh kinh tế AHU 16 chiều cho `ahu_eco_head`."""
    return np.array(
        [
            _clip((t_out - 285.0) / 15.0, -2.5, 2.5),
            _clip(d_oat_2h / 6.0, -2.0, 2.0),
            _clip((t_w_sensor - 325.0) / 20.0, -2.0, 2.0),
            _clip((mean_t_hat - 295.0) / 5.0, -2.5, 2.5),
            _clip(min_margin / 2.0, -2.0, 2.0),
            _clip(mean_abs_q_kw / 10.0, 0.0, 3.0),
            _clip(idle_flow_frac, 0.0, 1.0),
            _clip(heat_frac, 0.0, 1.0),
            _clip(cool_frac, 0.0, 1.0),
            _clip(j_prod_norm, 0.0, 3.0),
            _clip(c_ahu_norm, 0.0, 3.0),
            _clip(hrem_norm, 0.0, 1.0),
            _clip(occ_frac, 0.0, 1.0),
            _clip(tou_now, -3.0, 3.0),
            _clip(tou_ahead, -3.0, 3.0),
            regime_id,
        ],
        dtype=np.float64,
    )


def build_plant_features(
    d_oat_1h: float,
    d_oat_2h: float,
    d_oat_6h: float,
    mean_oat: float,
    t_w_sensor: float,
    hrem_raw: float,
    occ_frac: float,
    has_boiler_tank: bool | None,
    any_heat: bool,
    mean_q_rh_kw: float,
    max_heat_err: float,
    tou_now: float,
    tou_ahead: float,
    regime_id: float,
) -> np.ndarray:
    """Vector trạng thái nhà máy 14 chiều cho `plant_head`."""
    return np.array(
        [
            _clip(d_oat_1h / 4.0, -2.0, 2.0),
            _clip(d_oat_2h / 6.0, -2.0, 2.0),
            _clip(d_oat_6h / 8.0, -2.0, 2.0),
            _clip((mean_oat - 280.0) / 15.0, -2.5, 2.5),
            _clip((t_w_sensor - 325.0) / 20.0, -2.0, 2.0),
            min(max(hrem_raw, 0.0) / 12.0, 1.0),
            _clip(occ_frac, 0.0, 1.0),
            1.0 if has_boiler_tank is True else 0.0,
            1.0 if any_heat else 0.0,
            _clip(mean_q_rh_kw / 50.0, 0.0, 3.0),
            _clip(max_heat_err / 2.0, 0.0, 3.0),
            _clip(tou_now, -3.0, 3.0),
            _clip(tou_ahead, -3.0, 3.0),
            regime_id,
        ],
        dtype=np.float64,
    )


# ==============================================================================
# [15/16] Nguồn từ: smart_buildings/policies/v15_world_mpc/multi_step_mpc.py
# ==============================================================================

def _shortfall_v15(dev: float) -> float:
    if dev <= 0.0:
        return 0.0
    if dev <= 5.0:
        return dev / 5.0
    return 1.0 + ((dev - 5.0) / 5.0) ** 2


def plan_multistep_precond(
    zones: Sequence[ZoneThermalModel],
    z_states: Sequence[tuple[float, float, float, float]],
    t_out: float,
    d_oat_1h: float,
    t_w_sensor: float,
    sat_lo: float,
    comfort_lo: float,
    comfort_hi: float,
    lead_hr: float,
    unocc_heat_guard: float,
    unocc_cool_guard: float,
    base_heat_rate: float,
    base_cool_rate: float,
    ig_h: float,
    ig_c: float,
    ahu_flow_ratio: float,
    wm_delta_1: Sequence[float],
    wm_delta_6: Sequence[float],
    precond_u: Sequence[float],
    alpha_precond: float,
) -> tuple[list[float], list[float]]:
    """Tính biên `[t_lo_list, t_hi_list]` precond từng vùng bằng rollout vật lý + World Model `K` bước."""
    del unocc_heat_guard, unocc_cool_guard
    if lead_hr <= 1e-4:
        lo_base = comfort_lo + 0.06 + ig_h
        hi_base = comfort_hi - 0.06 - ig_c
        return [lo_base] * len(zones), [hi_base] * len(zones)

    k_steps = max(1, min(15, int(round(lead_hr * 12.0))))
    fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
    flow_cap = min(1.0, max(0.25, float(ahu_flow_ratio)))

    hr_out: list[float] = []
    cr_out: list[float] = []
    for idx, (z, st) in enumerate(zip(zones, z_states)):
        p00 = max(float(z.P[0, 0]), 0.0)
        if p00 > 0.10:
            hr_out.append(base_heat_rate)
            cr_out.append(base_cool_rate)
            continue

        t_hat, t_wall, t_slab, _ = st
        th = z.theta
        b_lcb = max(0.05, float(th[0]) - 0.5 * math.sqrt(p00))
        b_kw = b_lcb / 1000.0
        a_w, a_s, c_out, d_0 = float(th[1]), float(th[2]), float(th[3]), float(th[4])
        ca_pre = AIR_CP_VOL * z.v_max * fr_min * flow_cap

        wm1 = float(wm_delta_1[idx])
        wm_step = float(wm_delta_6[idx]) / 6.0

        # Nhánh gia nhiệt (rollout K bước với bồn nước ấm dần)
        tz_h, tw_h, ts_h = t_hat, t_wall, t_slab
        # Nhánh làm lạnh (rollout K bước)
        tz_c, tw_c, ts_c = t_hat, t_wall, t_slab

        for k in range(k_steps):
            t_oa_k = t_out + d_oat_1h * (k / 12.0)
            res_k = wm1 if k == 0 else wm_step

            t_w_k = min(340.0, t_w_sensor + 2.5 * k)
            t_cap_k = min(t_w_k, MAX_DISCHARGE_TEMP_K)
            t_sa_est = 0.7 * comfort_lo + 0.3 * t_oa_k
            q_cap_h = min(
                ca_pre * max(t_cap_k - tz_h, 4.0),
                DEFAULT_C_W_MAX * max(t_w_k - t_sa_est, 8.0),
            )
            drift_h = a_w * (tw_h - tz_h) + a_s * (ts_h - tz_h) + c_out * (t_oa_k - tz_h) + d_0 + res_k
            tz_h_next = tz_h + drift_h + b_kw * q_cap_h
            tz_h = min(tz_h_next, comfort_lo + 0.5)
            tw_h = 0.88 * tw_h + 0.12 * tz_h
            ts_h = 0.98 * ts_h + 0.02 * tz_h

            q_cap_c = -ca_pre * max(tz_c - sat_lo, 4.0)
            drift_c = a_w * (tw_c - tz_c) + a_s * (ts_c - tz_c) + c_out * (t_oa_k - tz_c) + d_0 + res_k
            tz_c_next = tz_c + drift_c + b_kw * q_cap_c
            tz_c = max(tz_c_next, comfort_hi - 0.5)
            tw_c = 0.88 * tw_c + 0.12 * tz_c
            ts_c = 0.98 * ts_c + 0.02 * tz_c

        reach_h = max(0.0, tz_h - t_hat)
        reach_c = max(0.0, t_hat - tz_c)
        safety_z = min(1.15, max(0.35, 0.62 * math.exp(alpha_precond * float(precond_u[idx]))))

        eff_hr = min(32.0, max(base_heat_rate, (safety_z * reach_h) / max(lead_hr, 1e-3)))
        eff_cr = min(30.0, max(base_cool_rate, (safety_z * reach_c) / max(lead_hr, 1e-3)))
        hr_out.append(eff_hr)
        cr_out.append(eff_cr)

    return hr_out, cr_out


def should_multistep_coast(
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
    wm_delta_1: Sequence[float],
    wm_delta_6: Sequence[float],
    eco_mult_scale: float,
    kkt_mult_scale: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 12,
    max_pred_dev_k: float = 0.70,
) -> bool:
    """Đánh giá dừng AHU đa bước có bù phần dư World Model (KKT cuối ngày + Eco chu kỳ ngắn)."""
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    is_terminal = (kkt_term_mult > 0.0) and (-1e-3 < hrem <= kkt_max_steps / 12.0 + 0.02)

    fr = math.sqrt(max(p_k, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
    v_tot = 0.0
    v_idle = 0.0
    q_gas_est = 0.0
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    t_ret = sum(st[0] for st in z_states) / max(len(z_states), 1)
    any_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)

    for z, tl, thi, q in zip(zones, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        if q < -Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
        elif q > Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.5), 1.0)))
            q_gas_est += q + dz * ca_f * max(0.0, tl - t_sa_actual)
        else:
            dz = MIN_DAMPER
            v_idle += dz * z.v_max * fr
        v_tot += dz * z.v_max * fr

    if any_heat:
        q_gas_est += (1.0 - r_eff) * v_idle * AIR_CP_VOL * max(0.0, t_ret - t_out)

    idle_flow_frac = v_idle / max(v_tot, 1e-6)
    if is_terminal:
        horizon = max(1, min(kkt_max_steps, int(round(hrem * 12.0)) + 1))
        dev_cap = max_pred_dev_k
    elif eco_mult_scale > 0.05 and idle_flow_frac >= 0.50 and hrem > 0.25:
        horizon = 2
        dev_cap = 0.45
    else:
        return False

    inv_zones = 0.6 / max(n_total_zones, 1)
    j_prod_off = 0.0
    max_dev = 0.0
    for idx, (z, st) in enumerate(zip(zones, z_states)):
        t_hat, twk, tsk, _ = st
        wm1 = float(wm_delta_1[idx])
        wm_step = float(wm_delta_6[idx]) / 6.0
        for step_k, tz_base in enumerate(z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, horizon)):
            wm_corr = wm1 + step_k * wm_step
            tz = tz_base + wm_corr
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > max_dev:
                max_dev = dev
            if dev > 0.0:
                j_prod_off += inv_zones * _shortfall_v15(dev)

    if max_dev >= dev_cap:
        return False

    q_chill_e = (v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual)) / CHILLER_COP
    q_fan_e = v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
    step_fuel_cost = w_elec * (q_chill_e + q_fan_e) + w_gas * q_gas_est
    if is_terminal:
        mult = min(1.80, kkt_term_mult * kkt_mult_scale)
    else:
        mult = min(1.50, eco_mult_scale)
    return j_prod_off < horizon * step_fuel_cost * mult


# ==============================================================================
# [16/16] Nguồn từ: smart_buildings/policies/v15_world_mpc/policy.py
# ==============================================================================

V15_ALPHA_KEYS: tuple[str, ...] = (
    "alpha_v15_wm_drift",
    "alpha_v15_ms_precond",
    "alpha_v15_zone_cool",
    "alpha_v15_zone_heat",
    "alpha_v15_eco",
    "alpha_v15_plant_hrem",
    "alpha_v15_plant_tw",
)


class WorldModelMPCV15Policy(GNNRLMPCV13Policy):
    """Chính sách Multi-Building World-Model + Multi-Step MPC + GNN-RL (`v15_world_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=params, artifacts=artifacts)
        art = artifacts or {}
        self.world_model = GraphResidualWorldModel.from_dict(art.get("v15_world_model"))
        self.v15_gnn = GNNWorldMPCPolicy.from_dict(art.get("v15_gnn_policy"))
        self.v15_alphas: dict[str, float] = {k: float(art.get(k, 0.0)) for k in V15_ALPHA_KEYS}
        self.trace_records: list[dict[str, Any]] | None = [] if collect_traces else None

    def _is_v15_noop(self) -> bool:
        return (self.trace_records is None) and all(v == 0.0 for v in self.v15_alphas.values())

    def _encode_ahu_zones(
        self,
        zones: list[Any],
        z_states: list[tuple[float, float, float, float]],
        t_free_nexts: list[float],
        t_lo_list: list[float],
        t_hi_list: list[float],
        z_nbr_list: list[float],
        t_mid: float,
        t_out: float,
        cm_f: float,
        tou_now: float,
    ) -> np.ndarray:
        x_ahu = np.empty((len(zones), 12), dtype=np.float64)
        for zi, (z, st, tf, tl, thi, tnb) in enumerate(
            zip(zones, z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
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
        return self.gnn_policy.zone_encoder.encode(x_ahu)

    def _gather_nbr_messages(self, zones: list[Any], h_ahu: np.ndarray, h_global: np.ndarray) -> np.ndarray:
        n_a = len(zones)
        m_nbr = np.empty((n_a, 8), dtype=np.float64)
        for zi, z in enumerate(zones):
            if z.nbr_weights:
                acc = np.zeros(8, dtype=np.float64)
                wsum = 0.0
                for nb_id, wij in z.nbr_weights.items():
                    g_idx = self._vav_to_global_idx.get(nb_id)
                    if g_idx is not None:
                        acc += wij * h_global[g_idx]
                        wsum += wij
                m_nbr[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
            else:
                m_nbr[zi] = h_ahu[zi]
        return m_nbr

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        if self._is_v15_noop():
            return super().get_action(obs)

        p = self.params
        a15 = self.v15_alphas
        a_wm = a15["alpha_v15_wm_drift"]
        a_ms_pre = a15["alpha_v15_ms_precond"]
        a_zc15 = a15["alpha_v15_zone_cool"]
        a_zh15 = a15["alpha_v15_zone_heat"]
        a_eco15 = a15["alpha_v15_eco"]
        a_phrem15 = a15["alpha_v15_plant_hrem"]
        a_ptw15 = a15["alpha_v15_plant_tw"]
        collecting = self.trace_records is not None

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
        d_oat_1h, d_oat_2h, _, d_oat_6h = self.oat_forecaster.update(mean_oat, hour)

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
            is_occupied, comfort_soon, hour, dow, all_t_hat, self.comfort_lo, self.comfort_hi, p
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
        h_idx = int(hour) % 24
        tou_now = (float(ptable[h_idx]) - 18.0) / 2.0
        tou_ahead = (float(ptable[(h_idx + 2) % 24]) - float(ptable[h_idx])) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 4.0, 0.0), 1.0)
        hrem_raw = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)

        d_hrem_mult = 0.0
        if self.alpha_plant_hrem > 0.0 or self.alpha_plant_precond > 0.0:
            p_feat13 = np.array(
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
            dh13, dl13 = self.gnn_policy.predict_plant(p_feat13)
            d_hrem_mult += self.alpha_plant_hrem * dh13
            if regime == "precond":
                lead_hr = max(0.0, lead_hr + self.alpha_plant_precond * dl13)

        need_wm = (
            (not self.world_model.is_zero)
            and (a_wm > 0.0 or a_ms_pre > 0.0 or a_zc15 > 0.0 or a_zh15 > 0.0 or a_eco15 > 0.0)
        )
        need_v13_gnn = (
            self.alpha_eco > 0.0 or self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0
        ) and regime == "occupied"
        need_v15_gnn = (
            (a_zc15 > 0.0 and regime == "occupied")
            or (a_zh15 > 0.0 and regime == "occupied")
            or (a_ms_pre > 0.0 and regime == "precond")
            or (a_eco15 > 0.0 and regime == "occupied")
        )
        need_enc = need_v13_gnn or need_v15_gnn or collecting

        ahu_preplans: list[dict[str, Any]] = []
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)

        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            t_free_k6 = list(t_free_nexts)

            if need_wm or collecting:
                x_wm = build_wm_zone_features(
                    ahu["zones"], z_states, z_nbr_list, t_out, d_oat_1h, d_oat_2h, t_mid, hour, cm_f, occ_frac
                )
                wm_preds = self.world_model.predict_batch(x_wm)
            else:
                x_wm = None
                wm_preds = np.zeros((len(ahu["zones"]), 2), dtype=np.float64)

            if a_wm > 0.0 and not self.world_model.is_zero:
                for zi, z in enumerate(ahu["zones"]):
                    tf = t_free_nexts[zi] + a_wm * float(wm_preds[zi, 0])
                    t_free_nexts[zi] = tf
                    c_eff_z = 1000.0 / float(z.theta[0])
                    th = t_hats[zi]
                    if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                        qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                    elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                        qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                    else:
                        qr = 0.0
                    q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_enc:
                h_ahu = self._encode_ahu_zones(
                    ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list,
                    t_mid, t_out, cm_f, tou_now,
                )
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None

            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "z_nbr_list": z_nbr_list,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_free_k6": t_free_k6,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "wm_preds": wm_preds,
                    "x_wm": x_wm,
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
            wm_preds = pre["wm_preds"]

            h_ahu = pre["h_ahu"]
            m_nbr_ahu = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global) if h_ahu is not None else None
            wm_ctx = (
                build_wm_ctx_features(wm_preds, t_hats, t_lo_list, t_hi_list, d_oat_2h, d_oat_6h, tou_now, tou_ahead)
                if (need_v15_gnn or collecting)
                else None
            )

            # Multi-step Preconditioning (Kalman-6 LCB + Boiler ramp + World Model)
            if regime == "precond" and a_ms_pre > 0.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= p["precond_max_lead_hr"] and lead_hr > 0.0:
                    warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                    ig_c = p["ig_pre_cool"] * warm_gate if 0.0 < tts <= 0.26 else 0.0
                    ig_h = 0.15 if (p["m_c_fix_precond_heat"] <= 0.5 and t_out < 285.0 and 0.0 < tts <= 0.26) else 0.0
                    pre_u = (
                        self.v15_gnn.predict_precond(h_ahu, m_nbr_ahu, wm_ctx)
                        if (h_ahu is not None and m_nbr_ahu is not None and wm_ctx is not None)
                        else np.zeros(len(ahu["zones"]), dtype=np.float64)
                    )
                    hr_list, cr_list = plan_multistep_precond(
                        ahu["zones"],
                        z_states,
                        t_out,
                        d_oat_1h,
                        t_w_sensor,
                        float(ahu["sat_bounds"][0]),
                        self.comfort_lo,
                        self.comfort_hi,
                        lead_hr,
                        p["unocc_heat_guard"],
                        p["unocc_cool_guard"],
                        p["precond_heat_rate"],
                        p["precond_cool_rate"],
                        ig_h,
                        ig_c,
                        float(ahu["observed_flow_ratio"]),
                        wm_preds[:, 0],
                        wm_preds[:, 1],
                        pre_u,
                        a_ms_pre,
                    )
                    for zi, z in enumerate(ahu["zones"]):
                        hr_eff = p["precond_heat_rate"] + a_ms_pre * (hr_list[zi] - p["precond_heat_rate"])
                        cr_eff = p["precond_cool_rate"] + a_ms_pre * (cr_list[zi] - p["precond_cool_rate"])
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - hr_eff * lead_hr,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_c + cr_eff * lead_hr,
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

            n_a = len(ahu["zones"])
            j_prod_1step = 0.0
            c_ahu_min = 0.0
            need_h_raw = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_c_raw = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

            if need_v13_gnn or a_eco15 > 0.0 or collecting:
                for tf in t_free_nexts:
                    dev = max(0.0, self.comfort_lo - tf, tf - self.comfort_hi)
                    if dev > 0.0:
                        sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                        j_prod_1step += inv_z * sf
                fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
                v_min = sum(MIN_DAMPER * z.v_max * fr_min for z in ahu["zones"])
                p_fan_min = v_min * MIN_STATIC_PRESSURE_PA * 1.3 / FAN_EFF
                q_oa_min = 0.3 * v_min * AIR_CP_VOL * abs(float(np.mean(t_hats)) - t_out)
                if need_h_raw:
                    c_ahu_min = w_elec * p_fan_min + w_gas * (sum(max(0.0, q) for q in q_reqs) + q_oa_min)
                elif need_c_raw:
                    c_ahu_min = w_elec * (p_fan_min + (sum(max(0.0, -q) for q in q_reqs) + q_oa_min) / CHILLER_COP)

            if need_v13_gnn and h_ahu is not None and m_nbr_ahu is not None:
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
                (eco_h, eco_c), d_zones13 = self.gnn_policy.predict_ahu_and_zones(h_ahu, m_nbr_ahu, ahu_scalars)
                if self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0:
                    for zi, z in enumerate(ahu["zones"]):
                        if self.alpha_zone_heat > 0.0:
                            t_lo_list[zi] = min(
                                max(t_lo_list[zi] + self.alpha_zone_heat * float(d_zones13[zi, 0]), self.comfort_lo - 0.16),
                                self.comfort_hi - 0.50,
                            )
                        if self.alpha_zone_cool > 0.0:
                            t_hi_list[zi] = min(
                                max(t_hi_list[zi] + self.alpha_zone_cool * float(d_zones13[zi, 1]), self.comfort_lo + 0.50),
                                self.comfort_hi + 0.15,
                            )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                if self.alpha_eco > 0.0 and c_ahu_min > 0.0 and (need_h_raw or need_c_raw):
                    max_dev = max((max(0.0, self.comfort_lo - th, th - self.comfort_hi) for th in t_hats), default=0.0)
                    eco_mult = self.alpha_eco * (eco_h if need_h_raw else eco_c)
                    if max_dev < 0.75 and j_prod_1step < eco_mult * c_ahu_min:
                        ahu_plans.append({"on": False})
                        continue

            if regime == "occupied" and (a_zc15 > 0.0 or a_zh15 > 0.0) and h_ahu is not None and m_nbr_ahu is not None and wm_ctx is not None:
                d_m15 = self.v15_gnn.predict_zone_margins(h_ahu, m_nbr_ahu, wm_ctx)
                for zi, z in enumerate(ahu["zones"]):
                    if a_zh15 > 0.0:
                        t_lo_list[zi] = min(
                            max(t_lo_list[zi] + a_zh15 * float(d_m15[zi, 0]), self.comfort_lo - 0.25),
                            self.comfort_hi - 0.50,
                        )
                    if a_zc15 > 0.0:
                        t_hi_list[zi] = min(
                            max(t_hi_list[zi] + a_zc15 * float(d_m15[zi, 1]), self.comfort_lo + 0.50),
                            self.comfort_hi + 0.20,
                        )
                    c_eff_z = 1000.0 / float(z.theta[0])
                    tf = t_free_nexts[zi]
                    th = t_hats[zi]
                    if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                        qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                    elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                        qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                    else:
                        qr = 0.0
                    q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"], z_states, q_reqs, t_out, hour, self.evening_start_hour,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                    p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                self.comfort_lo, self.n_total_zones, w_elec, w_gas,
            )

            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, gamma_c_list, sol, hour,
                    self.comfort_lo, self.n_total_zones, w_elec, w_gas,
                    p["free_cool_shift_max_k"], p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, gamma_c_list, sol, hour, dow,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                    p["tou_precool_max_k"], p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, p["gamma_heat"], gamma_c_list,
                    sol, hour, self.evening_start_hour, self.comfort_lo, self.comfort_hi,
                    self.n_total_zones, w_elec, w_gas, p["pulse_max_k"], p["pulse_idle_thr"], kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied":
                if a_eco15 > 0.0:
                    min_marg = min(
                        min(th - self.comfort_lo, self.comfort_hi - th) for th in t_hats
                    )
                    n_h_cur = sum(1 for q in q_reqs if q > Q_NOISE_FLOOR_W)
                    n_c_cur = sum(1 for q in q_reqs if q < -Q_NOISE_FLOOR_W)
                    v_idle_est = sum(MIN_DAMPER * z.v_max for z, q in zip(ahu["zones"], q_reqs) if abs(q) <= Q_NOISE_FLOOR_W)
                    v_tot_est = sum(z.v_max for z in ahu["zones"])
                    x_eco = build_ahu_eco_features(
                        t_out, d_oat_2h, t_w_sensor, float(np.mean(t_hats)), min_marg,
                        float(np.mean([abs(q) / 1000.0 for q in q_reqs])),
                        v_idle_est / max(v_tot_est, 1e-6),
                        n_h_cur / max(n_a, 1), n_c_cur / max(n_a, 1),
                        min(j_prod_1step * 100.0, 3.0), min(c_ahu_min * 100.0, 3.0),
                        min(hrem_raw / 12.0, 1.0), occ_frac, tou_now, tou_ahead,
                        REGIME_TO_ID[regime] / 2.0,
                    )
                    d_eco_m, d_kkt_m = self.v15_gnn.predict_ahu_eco(x_eco)
                    coast = should_multistep_coast(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        wm_preds[:, 0], wm_preds[:, 1],
                        eco_mult_scale=a_eco15 * max(0.0, 0.5 + d_eco_m),
                        kkt_mult_scale=min(1.5, max(0.5, 1.0 + a_eco15 * d_kkt_m)),
                        kkt_term_mult=p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                    )
                else:
                    coast = should_kkt_coast_terminal(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                    )
                if coast:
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

        d_tw_offset = 0.0
        if a_phrem15 > 0.0 or a_ptw15 > 0.0:
            x_plant = build_plant_features(
                d_oat_1h, d_oat_2h, d_oat_6h, mean_oat, t_w_sensor, hrem_raw, occ_frac,
                has_boiler_tank, any_building_heat, q_rh_tot / 1000.0, max_building_heat_err,
                tou_now, tou_ahead, REGIME_TO_ID[regime] / 2.0,
            )
            dh15, dtw15 = self.v15_gnn.predict_plant(x_plant)
            d_hrem_mult += a_phrem15 * dh15
            d_tw_offset = a_ptw15 * dtw15

        eff_evening = float(self.evening_start_hour)
        if d_hrem_mult != 0.0 and regime == "occupied":
            eff_evening = hour + 1.0 / 12.0 + hrem_raw * min(max(1.0 + d_hrem_mult, 0.5), 1.5)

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
        if d_tw_offset != 0.0 and hws_on and has_boiler_tank is True:
            lo_tw, hi_tw = self.water_temp_bounds
            t_w_set = min(max(t_w_set + d_tw_offset, lo_tw), hi_tw)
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

        step_x_wm_ctrl: list[np.ndarray] | None = [] if collecting else None
        step_t_obs: list[float] | None = [] if collecting else None
        step_t_free_k6: list[float] | None = [] if collecting else None
        step_q_ctrl_kw: list[float] | None = [] if collecting else None
        step_b_z: list[float] | None = [] if collecting else None
        step_h_zone: list[np.ndarray] | None = [] if collecting else None
        step_m_nbr: list[np.ndarray] | None = [] if collecting else None
        step_wm_ctx: list[np.ndarray] | None = [] if collecting else None

        for ahu, pre, plan, z_cmds in zip(self.ahu_controllers, ahu_preplans, ahu_plans, v_z_plans):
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
                    step_q_ctrl_kw.extend([0.0] * len(ahu["zones"]))
                    step_x_wm_ctrl.append(pre["x_wm"].astype(np.float32))
            else:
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
                q_kw_ahu: list[float] = []

                for zi, (z, (d_z, v_z_20, ca_full)) in enumerate(zip(ahu["zones"], z_cmds)):
                    v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                    ca_act = d_z * ca_full * ahu_flow_ratio
                    q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                    z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)
                    if collecting:
                        q_kw_ahu.append((ca_act * (t_sa - pre["t_hats"][zi]) + q_reheat) / 1000.0)

                if collecting:
                    step_q_ctrl_kw.extend(q_kw_ahu)
                    step_x_wm_ctrl.append(pre["x_wm"].astype(np.float32))

            if collecting and not pre.get("empty"):
                for zi, z in enumerate(ahu["zones"]):
                    step_t_obs.append(float(t_obs_map[z.vav_id]))
                    step_t_free_k6.append(float(pre["t_free_k6"][zi]))
                    step_b_z.append(float(z.theta[0]))
                h_ahu = pre["h_ahu"]
                m_nbr_ahu = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global)
                wm_ctx_ahu = build_wm_ctx_features(
                    pre["wm_preds"], pre["t_hats"], pre["t_lo_list"], pre["t_hi_list"],
                    d_oat_2h, d_oat_6h, tou_now, tou_ahead,
                )
                step_h_zone.append(h_ahu.astype(np.float32))
                step_m_nbr.append(m_nbr_ahu.astype(np.float32))
                step_wm_ctx.append(wm_ctx_ahu.astype(np.float32))

        if collecting and step_x_wm_ctrl:
            self.trace_records.append(
                {
                    "x_wm_ctrl": np.concatenate(step_x_wm_ctrl, axis=0),
                    "t_obs": np.asarray(step_t_obs, dtype=np.float32),
                    "t_free_k6": np.asarray(step_t_free_k6, dtype=np.float32),
                    "q_ctrl_kw": np.asarray(step_q_ctrl_kw, dtype=np.float32),
                    "b_z": np.asarray(step_b_z, dtype=np.float32),
                    "h_zone": np.concatenate(step_h_zone, axis=0),
                    "m_nbr": np.concatenate(step_m_nbr, axis=0),
                    "wm_ctx": np.concatenate(step_wm_ctx, axis=0),
                    "w_elec": float(w_elec),
                    "w_gas": float(w_gas),
                    "is_occ": 1.0 if is_occupied else 0.0,
                }
            )

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


# ==============================================================================
# Trọng số World-Model + Multi-Step GNN-RL đã lọc Holdout building_train_7 (thuần NumPy)
# ==============================================================================
_EMBEDDED_V15_ARTIFACTS: Dict[str, Any] = {'oat_forecaster': {'W': [[0.008833289536109625, 0.01888692133442012, 0.03962654306149123, 0.059724534108375804], [-2.495764465648605, -5.638864545383704, -11.988253560448843, -17.150911383926502], [0.5732624165260362, 0.6342522633328265, 1.1201253570268184, 1.0181813088452796], [0.498639135577517, 0.9184249023763158, 1.157443763840511, 1.5983411907280356], [0.6308321757402311, 1.3903213157653396, 2.6595266628163103, 3.0526157308498996], [0.45262068059469657, 1.1720275067551515, 2.822385686935125, 4.3250315910523005], [0.2820097301324612, 0.6497332515536575, 1.4989480299457592, 2.244208099451348], [-0.465589464294306, -0.8445285445180815, -1.074358425491254, -0.5478289578483021], [-0.3125674271019455, -0.6121452960985546, -0.7387461380770795, -0.13989808771236728], [-0.046363782577022006, -0.24634271010437134, -0.8965151344465242, -1.2917884846319017], [2.465630672867724, 5.573230322878727, 11.84744570116337, 16.936006499479817]]}, 'geom_prior': {'W1': [[0.21984543525657863, -0.0662471987562057, 0.02309442499257031, 0.07108754235045231, 0.02703741843399377, 0.09316154140856293, 0.0948844153557749, 0.07076918465313645, -0.049242867637957426, 0.051677102124073795, 0.00966732858930986, -0.04795904813429719, -0.06421423244633154, 0.15935848587307017, -0.03022557628995263, -0.11672588103707748], [-0.28168748417821143, -0.6276779981166982, 0.6962735542377947, -0.42327964092042053, 0.6395002445441389, -0.17068722302976647, 0.653508778506361, 0.3913330551567484, 0.46314149870388766, 0.6119234188095015, -0.14989415926369778, 0.5652363387443164, -0.6770131162835988, -0.2078505048091085, 0.5260393537636542, 0.28645649516470134], [-0.02856515740862485, 0.05604970164213068, -0.11796755324215041, 0.22649972350327274, 0.05765411997225862, 0.10287069314227716, -0.03479982574708332, 0.06632811219077336, -0.24137899296970305, -0.04339214251752882, 0.039761414196103975, -0.060622595589274436, -0.010179036726276219, 0.04336050842346177, 0.020168056668829478, -0.047408548557398074], [0.364496230829568, 0.3044758265841857, -0.07196933873229781, 0.3788501290348345, 0.07029164511960394, 0.42732491508075526, 0.33190319163995696, 0.3963372095542271, -0.16065446024070823, 0.3972409159905746, -0.011610518680911907, -0.19462477888512364, -0.32939183758810614, 0.3480834364893142, -0.21483893858483755, -0.30571043180395713], [0.1903644508263259, 0.02242304316122465, 0.04161548906505318, -0.17392432411726966, -0.03473830845948922, -0.08202599886503455, -0.1258770292058631, -0.08705485926654714, 0.1012066644979145, -0.0504120075938737, -0.006006268116838747, 0.0279817477438299, 0.045179788636592375, 0.10183434045581012, -0.04432330571697928, -0.0682830131699829]], 'b1': [0.21957589226850383, 0.00858648327164677, 0.007151150888359185, -0.13224894293493922, -0.12939236666637038, -0.11487365223944421, -0.08294787803380226, -0.1931605162877683, 0.1178587434460495, -0.09559098413511471, 0.021975200026611148, -0.022838954498718693, 0.19079439604873605, 0.17661075385868802, -0.09309790756695803, -0.1393467602304886], 'W2': [[-0.26925917481411304, -0.36041506832277953, -0.23488500371189114], [-0.18838029623283697, -0.5168631039888721, 0.05762490169150191], [-0.04926533522960758, 0.5174190424308098, -0.03541780063974125], [-0.25199769547805245, -0.34928978185416537, 0.1760431282244544], [-0.23596352540746587, 0.5166914153270347, 0.05368818378440373], [-0.29894644974204776, -0.17023602245626915, 0.13516786781383966], [-0.37412694917913725, 0.46130078914398337, 0.02385414385181121], [-0.35868104274489954, 0.33890741710170413, 0.031262750321986874], [0.1367445742150546, 0.4006089935795687, -0.12516762352401783], [-0.3540210708643588, 0.49729112342789583, -0.034501631348443806], [0.023483078635316026, -0.14104035991254685, 0.031148698028073515], [0.15167598089892645, 0.4992252333325023, -0.033767106169854955], [0.401608073583008, -0.5207968433450592, 0.004897249232611464], [-0.2830994609713691, -0.28667582765247807, -0.16666866555720256], [0.18110089632948664, 0.4885802811300038, 0.12334519318267934], [0.2644143083625638, 0.33267945721607045, 0.13988033742033676]], 'b2': [0.15423682123934868, -0.11909335649507316, -0.12150827903314174]}, 'gnn_policy': {'zone_encoder': {'W': [[-0.23704574998890438, -0.6103876445495618, 0.1809905240774294, 0.22328835896397356, -0.0929060399598814, 0.11019641188366207, 0.5131182874432935, 0.3182393520197441], [0.21229170624182261, 0.20632481655163348, -0.25907023612570795, 0.2892050195020685, -0.494538844702461, -0.09962754383059869, -0.13118815228023376, -0.5185556117538032], [-0.03310166610043599, 0.4930365229903205, -0.10203820128753445, -0.362281002077801, -0.027316115551930774, 0.25617729495029634, 0.05796543469511483, -0.0007997149389517637], [-0.42276667752228336, 0.15030472273662784, 0.14571932603510934, 0.40237986171517554, 0.4467159820862859, 0.20657489403031462, -0.492725064355834, -0.43061805066458075], [-0.32939353651231806, 0.08847748733478515, -0.23617383061666702, 0.3928612983229087, 0.0731565782226231, 0.10943021871016927, 0.22515243141454744, 0.10207437042837153], [-0.4231701025557852, 0.7355787539741222, 0.43889667169854185, 0.45693860139622383, -0.22424478990165178, -0.5542493327258319, -0.4519904136661238, -0.3160389641912235], [0.2646418398505027, 0.27009582324240056, 0.4375178743476798, 0.642734986790881, 0.1562722825924185, 0.106368547458321, -0.10890069967238537, -0.10093880844741905], [-0.34733511259918687, 0.15324003803419584, 0.0954513119861818, -0.12155948551544714, -0.2431756554154429, 0.137085428505818, 0.39184801944007547, 0.024449435887307396], [0.08513071319751449, -0.16444993164110705, -0.07455775497907448, -0.0949506686618607, -0.08552359312549253, -0.17917343368274705, 0.11891501344639588, 0.3899187883754454], [-0.2841526552132871, 0.4197620201288766, -0.12090073282929753, -0.11012663496066782, -0.6469397673095384, -0.726442710844414, 0.2206509125685604, -0.3273250233558506], [0.24159249580636305, 0.015187762479076588, 0.0751419433256738, 0.39999142950876826, -0.021706523431950824, -0.9798328880702343, -0.521587614490633, 0.2917896118083019], [0.5990040827218415, -0.02878532137468428, -0.2106596988472412, -0.4176645853122004, 0.16381617683490374, -0.5393660973096727, -0.37374332911466274, 0.04077991024529131]], 'b': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, 'eco_head': {'W1': [[0.45293008845382793, -0.1822633898274901, -0.2714066215542105, -0.10047776350297463, -0.28814810506321664, 0.37705614948857946, 0.21997509378583155, 0.15940827770976895, 0.35246779922935845, -0.15033428587520106, -0.3285323821910658, 0.08676776481126801], [0.07732132581439244, -0.21388056734173236, 0.13396195971605135, 0.36801875905857423, -0.13332834504038885, 0.04867021669245857, 0.08606083585057588, 0.12145466751473055, 0.2557261564180151, 0.1471203244848571, 0.34991492252113493, -0.2025651726604037], [-0.11802905115262885, 0.20492913016021058, -0.11060761771574167, -0.1399653653051242, -0.011372712883670037, 0.08806246851400082, -0.1244192708321784, 0.14828897173411829, 0.3468935783832356, -0.4461237409312796, -0.5716870176859902, 0.1882381499030058], [-0.19908187333811397, 0.36408467815451523, 0.7173549050835557, -0.03543891329367853, -0.09590187526718322, -0.0017389178589937273, 0.07039083895138423, -0.011344481074460767, -0.22594844748789453, 0.10356741076059868, -0.5047810390697751, 0.09833481602545097], [0.025123186630485846, 0.3270603722805681, 0.04083737475389458, 0.12134154932367573, -0.23658725158326516, 0.04361913738764498, 0.194248256483539, 0.2552548163148803, 0.029680113979453377, 0.3963485803717072, 0.31886981096039657, -0.16300527685650773], [-0.616921870409086, -0.2743902338480552, 0.017086766010609673, 0.03983015897082601, -0.0733777259213359, -0.10502161676990494, 0.16230432050137897, -0.1470534353906114, -0.5318397415143846, -0.0775863497581191, 0.25451341881399075, -0.2127138780307629], [0.15991594139097035, 0.14381203606163234, -0.004071649591618754, 0.10220296078532412, -0.22938139415952777, 0.015072858561866548, 0.37506170696883084, -0.019025178417499847, -0.2755839959756034, 0.3659423449507444, -0.34035562625993476, 0.41303041007840463], [0.023796334677400142, 0.15451667512963446, 0.08846530744964666, 0.005091841479517567, 0.2696074442383366, -0.019272391232706805, -0.20435038777316072, 0.011209717446649831, -0.43620747050378256, -0.03578647540182431, -0.44291517952378734, 0.006062665314473201], [0.18236565701460944, 0.16159441985881984, -0.034224687718301686, -0.6734271009084062, -0.11728805937309564, 0.32112316517307327, -0.15280592088855563, 0.13860961693475202, -0.16211405375747237, 0.3992802376069688, -0.5216828345928399, -0.12512541606499075], [-0.09090653014388299, 0.1316098680714006, 0.011620605149725799, 0.043382763120094606, -0.5688026351508046, 0.4992052358699068, 0.05189195054119478, -0.156467660331385, 0.34836255488481777, -0.27728236051950483, 0.0891623684931255, 0.2526913053946314], [0.19618263512550432, 0.064571751328935, -0.018521314943065494, -0.24803968180163427, 0.0880667565398572, -0.3165794865397749, 0.26974436935954393, 0.2204871367629264, 0.009407352881093907, -0.47340164974095905, 0.1679224649875294, 0.16630779540746413], [-0.26391553022960423, -0.09652131005438842, 0.04436243958988551, 0.18330328018903694, -0.08519894642365458, -0.1995140573026868, -0.12192406259295598, -0.23675469936651833, 0.44807785273132333, 0.46358300862536106, -0.505103192050841, -0.09347407626865455], [0.3941448521931878, 0.35375161212900913, 0.4944652528763645, 0.3176052850110559, 0.11950027007003879, 0.08030899116411977, 0.3518218377470778, 0.1161573491991943, -0.4063111767978621, 0.04175387922329691, -0.43972762739835747, 0.2095772536071658], [0.08756879056976051, -0.030251095430751742, 0.07200354120343733, -0.426641300989676, -0.12419286738859636, -0.14575316765113605, 0.0269863691911809, -0.05001930729726215, 0.04683286697841871, 0.05854987086544638, -0.3445718021670074, -0.30518298850858133], [0.28308343300280836, -0.20994346856164778, -0.04058441744642649, 0.20127074896256508, -0.08182804542073684, 0.5430630113348369, -0.22822589617416889, -0.15169868145185633, -0.5039567479288826, 0.21074571138833723, -0.09645851038409055, 0.15422634402284696], [0.1288564018550562, 0.610316509927262, 0.13891452797200562, -0.10216178579337985, -0.11305570105589384, 0.19973554774392221, -0.4749562934855576, -0.12470137496551159, -0.3833231075857366, -0.24088566704446415, 0.2999825446432896, -0.22718682634169052], [-0.11247847722349302, 0.2097500570246977, -0.38459048864944634, 0.029296557555730376, -0.29959853297769007, 0.049928369032377594, -0.11250401891141333, 0.2526376299506312, -0.020580503577952394, 0.11771620262835616, 0.3609501504371965, -0.018439695723513214], [0.3354809003683445, 0.18013427332143891, 0.2332109082607094, -0.17792855341852096, 0.05589529579381898, 0.04019484646661985, 0.1889522319803329, 0.28505914184619435, 0.256505007860246, 0.16140397766710998, -0.12823228009976598, -0.11260268744929622], [0.1300938602868704, -0.281548131602022, -0.07896596252399687, -0.020838796769140105, 0.12015490810823035, 0.14811418985546307, -0.2847132395033912, 0.16927768954173794, -0.47002123394141176, -0.15596686752568314, 0.23379849386817778, -0.07047118969321475], [0.10993450594369761, 0.62798671603381, -0.049429857617052986, -0.043012646476011315, -0.519061627594781, 0.08671687050222061, 0.3587695453814111, 0.05352269350392917, 0.024041132677825684, 0.7437541661059467, 0.044691665913923644, 0.04412773955128542]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.12027566195565839, -0.23193630273880952], [0.12235410242783147, -0.10618235381845847], [-0.2337391416349184, 0.0892929005846361], [0.19602426581125423, -0.04385855346315202], [0.14927121362290954, 0.12573694081825731], [-0.20583045014995482, -0.06562371030457612], [0.21837531136247035, 0.04264941836693573], [-0.01293287702602839, -0.012710912519493363], [-0.016981299636700715, -0.15201562840694482], [0.022939505774111052, 0.20266811084867747], [0.14386203961177346, -0.22888022398358449], [-0.20413338603009495, -0.1844505040499504]], 'b2': [0.013903213080938557, -0.1397862710556595]}, 'zone_head': {'W1': [[-0.1920210743642025, -0.11158882795959832, -0.21861401726109184, 0.05894650066240704, -0.16929002611665558, 0.4060655016459323, -0.2621255039292062, -0.25248681393316214, -0.3293276484534473, 0.10042886211672922], [-0.2911174190098964, 0.266744747877139, -0.19670099600707808, 0.18557234794648172, 0.48072382023413146, -0.19484337117184228, -0.77726853914828, 0.15999876419864908, 0.1596306693744432, -0.013920596753929988], [0.0017339752753964541, 0.29493529808288166, -0.40882483099055505, -0.0073823766423406455, 0.45795553474066025, -0.14264832721315943, -0.01675701203039705, -0.024025266505770464, 0.2643312501677188, -0.3998582727800749], [-0.09703469677598707, 0.21675303630110382, 0.3199945918512634, -0.287450546268439, 0.11324648102951147, -0.04532211684924674, 0.11124200932505347, 0.3843588424222909, -0.3774558038867739, -0.20662473720851837], [-0.06849330713869728, -0.515805504313407, -0.43188526542944394, -0.05323358119587664, 0.15876436315810996, 0.04215121133629977, -0.11395521046807165, 0.008663519676310764, 0.12958277798395895, 0.10775420939680003], [-0.356443740648984, -0.3818281037742549, 0.21912270939908618, -0.4289314492502837, 0.22976979602402325, 0.1659887316944233, -0.1717010596627184, 0.026012062697471795, 0.16598249327336057, -0.08773650894158964], [-0.19714791872817278, 0.16589330008884254, 0.1453641013994039, 0.27213091324535177, -0.25836163669532136, 0.08292936439647196, -0.002764506361204771, 0.24345236481804827, -0.07512818635349915, -0.26174112883728423], [0.0797347519126947, -0.4235049816642712, -0.251657509725073, -0.04523593810034982, 0.29037966497616413, -0.3600643716326966, -0.11969731863190215, -0.10987823744761926, -0.49995779424449843, 0.09349049480439649], [-0.1531577992120131, -0.07734503501012788, 0.043883041149115065, -0.31326901612378516, -0.30618829173425066, 0.3376876868447522, -0.017382184953533334, 0.2648553073391514, 0.3542148609189758, 0.08908049773801349], [-0.24217719557044298, 0.45809706894997854, -0.06329014658857403, -0.1441044753554394, 0.09886221692995542, 0.2202766884961028, 0.13362495440063718, -0.09677373693614114, 0.23104662749507318, -0.18454004242769786], [0.10005274788566519, -0.061260783776875154, -0.2318114357529139, 0.17491123058618127, 0.12329936403355214, -0.1297574355958967, -0.1413589716654986, 0.032590836396577796, 0.24804278735834695, 0.35953210796552587], [-0.11340283071572622, 0.17406129620111688, 0.26879254245250617, -0.26231791014799677, -0.013595811820242661, -0.35660770348703047, -0.017571846794677153, 0.17989722889589105, 0.08742188630458432, 0.23554706285670998], [0.03184162442297721, -0.2768285035374839, -0.002365692165474197, 0.37722858253968833, -0.29404204098892794, 0.5565480632751141, -0.010686554825799716, -0.018521434576817788, -0.21694878853294072, 0.37727723166167737], [-0.7801394371384667, 0.13815406258813018, 0.3792252396833442, 0.043197602869348935, 0.07832242081862625, 0.5103035981541021, -0.3066669274891747, 0.21472833408029313, -0.2021793642578672, 0.009945961808409733], [0.3308881839463168, -0.17784093397819611, 0.10255526648067163, -0.25765921243929224, -0.019155510211292946, 0.15501591309889126, 0.13844161712830969, -0.07706623442914061, -0.03244058960718058, 0.06098571580148876], [-0.07390432853739491, -0.1510398232387212, 0.5543502485526007, 0.07014331162071114, -0.21494757699903216, 0.7959161425270804, 0.20250055823948526, -0.10116750182567372, 0.06460320190055276, -0.08589779623694978], [0.3323944017817384, 0.33611610832763056, -0.4058742857783457, -0.2725102500759604, 0.038330799851684146, -0.2180735113347552, -0.03120376378356368, -0.012061289445802313, 0.34583618482985123, 0.3704238210870536], [0.2614274346721179, -0.24084964930044284, -0.05194835098979488, -0.13812695248733056, 0.05216707543534017, 0.04715026074826208, -0.03640736603215467, 0.22154368637217234, 0.08648270072413958, -0.16438553026981795], [0.1649311022159141, 0.047811648979505995, 0.09098629882184063, 0.1541303783930924, -0.04650866771482605, 0.24501227395689693, -0.1255426702983008, 0.6161518040145177, 0.270043840177426, 0.29013551935843196], [-0.1992574192199713, 0.09813113908226385, -0.23471621090245712, -0.1946230509132669, 0.17475882301457182, 0.4255411742100897, 0.11570119122860294, 0.17730780620620226, -0.20307792984134582, -0.5375678025511518]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.1523380036059433, -0.12905506067319233], [0.025617911533173367, -0.16761763391894047], [-0.004914846512432229, -0.21370006257707166], [-0.08018987348318289, -0.03140070442422385], [0.1886483010595849, -0.14874800014534018], [0.22859970661248924, 0.18613692973010473], [-0.23882763764614837, 0.010434251572651335], [-0.21755380049984246, 0.0011686748550450536], [0.23617779926925847, -0.15094916609976666], [-0.1365689564733945, 0.14751508508080152]], 'b2': [-0.1652423314094257, 0.024145572567686742]}, 'plant_head': {'W1': [[0.0990824151173527, -0.15401537007982136, 0.1142198539143227, 0.22323873088347504, 0.07485872447405463, -0.006335884206746334, 0.07422755897695407, 0.34111656450739786, -0.365158202176102, 0.41311865972217215], [-0.12554146417069353, -0.06687034122964554, -0.12475200327395337, -0.18004237357559416, -0.0595832325540192, 0.11192731026312391, 0.09603062962956087, 0.09309395382549604, -0.041871410533284435, 0.20740123237973504], [-0.26566738023153896, 0.1064336599022289, 0.06494080154036336, 0.1895783895660694, 0.2857340023209234, -0.5529667477697872, -0.03399963218247993, -0.05987578478193909, -0.21969637673371578, -0.48686015094508334], [0.22658068793286731, 0.2631537776672641, 0.14863160290079347, 0.03817240600634558, -0.10332814334292889, 0.025662589356339367, 0.007407808603154729, -0.777433101801308, 0.19228601845699553, 0.279122784381427], [-0.06490749345768133, -0.00970974123384362, 0.6096719682609987, -0.25946412562140797, -0.19748685493030863, -0.016195905585737077, 0.0008101075364108163, 0.0968230034520163, 0.052960983942806426, 0.28200108120010925], [-0.03285999097435189, -0.15691573031319925, 0.331589553242626, 0.1132444730326647, -0.19243137069060465, 0.21318487724725543, 0.13399855806954736, 0.09912663205214495, -0.21427966237991647, -0.14984968332453832], [-0.07098805299044211, 0.3368905348943928, -0.5419812153317972, 0.189006769033207, 0.18398104879456478, 0.43423455806874056, -0.06938221861437383, -0.1942609877928304, -0.29108665123311794, -0.08493502421491975], [0.22038140599722383, -0.3164956999927502, 0.17760371721686927, 0.037352987536438814, 0.29124736225507364, 0.07490118744351106, 0.06763775018840439, -0.1303582942845925, -0.1404914015254997, -0.006002513315316009], [-0.20723328102274158, 0.2846709921024817, -0.08437512040839776, -0.046306168781436174, -0.0183523625047708, 0.4270872601253314, 0.27785493657411164, 0.48666033474703685, 0.007382065760841373, 0.013954044800141107], [0.22048117044889706, 0.008693852527406638, 0.3844542473251501, 0.0820287836098766, -0.18938333065847912, -0.17440652697371922, -0.4254489012223, -0.23499409733194934, 0.043086069234226136, -0.19799189205284584]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[-0.176511922140431, -0.12975012259865337], [-0.04129394212718307, -0.012824668249801677], [0.23969230768917704, -0.22793341872689968], [0.04507423574544809, 0.029304968525292137], [-0.052577827813652264, 0.13858841933285948], [-0.061016032744644726, 0.20791057050534348], [0.13956125042685324, 0.06933379907550062], [0.064666903012823, 0.14617841885879795], [0.14084125961913202, 0.04641185933745704], [0.08090526973262949, 0.05105499824806951]], 'b2': [0.23288404482607306, -0.2271257740462262]}}, 'v15_world_model': {'W1': [[0.09800497442483902, -0.04583411291241646, 0.023300806060433388, -0.38948819041252136, 0.14025531709194183, 0.14533671736717224, 0.053218502551317215, -0.21531245112419128, 0.11398997157812119, 0.1744653880596161, 0.10716119408607483, 0.09875170141458511, -0.09654176980257034, -0.15554775297641754, -0.10989688336849213, -0.05418724939227104, 0.04024636372923851, 0.07815512269735336, 0.15785028040409088, 0.1705753654241562, 0.26714345812797546, -0.14216868579387665, 0.10836508870124817, -0.30538442730903625, -0.17738820612430573, -0.14284098148345947, -0.06155449151992798, -0.27441683411598206, 0.549765408039093, 0.14718091487884521, 0.09725618362426758, 0.018209243193268776], [-0.07690292596817017, -0.6621864438056946, -0.3549407422542572, 0.24261224269866943, 0.05717974156141281, -0.12760986387729645, 0.012894771061837673, -0.11657827347517014, -0.008970752358436584, -0.18869534134864807, 0.04558928310871124, -1.6777571439743042, -0.11999513953924179, 0.5283218026161194, 0.8005862236022949, 0.40248844027519226, 0.423682302236557, -0.16010409593582153, -0.32337096333503723, 0.010108990594744682, 1.2167359590530396, 1.8450950384140015, 0.22813840210437775, -0.0740489512681961, -0.19455142319202423, 0.06884267181158066, -0.01682056300342083, 0.5021153688430786, 0.7525753974914551, 0.5484557747840881, -0.13185016810894012, 0.14520135521888733], [0.08737985789775848, 0.25259310007095337, 0.5465778708457947, 0.13352029025554657, 0.31900617480278015, -0.1025257408618927, 0.06404119729995728, -0.03974967449903488, 0.3189135491847992, -0.509702742099762, 0.48248419165611267, -0.5001819729804993, -0.1612735390663147, -0.2197333574295044, 0.24043913185596466, -0.225772887468338, -0.19564630091190338, 0.40792015194892883, -0.39538538455963135, 0.36029767990112305, -0.43822717666625977, 0.16222123801708221, -0.3250427544116974, 0.4466518461704254, 0.3851563334465027, -0.020506618544459343, -0.6856781840324402, -0.6620126962661743, 0.5617437362670898, -0.07704874873161316, -0.019239509478211403, 0.22371836006641388], [0.3878377079963684, 0.029584866017103195, 0.29528287053108215, -0.04360208660364151, -0.2596115171909332, -0.1951070874929428, 0.3687531054019928, -0.07523453235626221, 0.2990325391292572, -0.38378867506980896, 0.22477222979068756, 0.13159213960170746, -0.5450943112373352, 0.05534329637885094, -0.16871756315231323, -0.07843539118766785, -0.08481207489967346, -0.2439969778060913, -0.3485448360443115, -0.16310563683509827, 0.10986441373825073, -0.5240432620048523, 0.21936513483524323, 0.2589552700519562, 0.06394009292125702, 0.030589425936341286, 0.039240382611751556, -0.3014782965183258, 0.3150872588157654, 0.034382808953523636, -0.17297108471393585, 0.11564292013645172], [-0.0969046950340271, -0.18621943891048431, 0.03489219769835472, 0.03202236071228981, -0.21356190741062164, -0.09269945323467255, 0.06444187462329865, 0.10269100219011307, -0.3511813282966614, -0.018005896359682083, -0.06405427306890488, -0.10462000221014023, -0.05189398676156998, -0.01314487587660551, 0.21304084360599518, -0.04738415777683258, 0.014609703794121742, 0.0027577413711696863, -0.04274725541472435, -0.06826767325401306, 0.1335972398519516, 0.02802601270377636, -0.15986593067646027, -0.0316648930311203, -0.027471739798784256, 0.11235176026821136, -0.12545496225357056, 0.1333567500114441, -0.1935620754957199, 0.069114089012146, -0.03535361588001251, -0.27213147282600403], [-0.10419933497905731, -0.43406397104263306, 0.04410432651638985, 0.2010088860988617, -0.16552145779132843, -0.4081314504146576, 0.24747414886951447, -0.20579299330711365, -0.033734407275915146, -0.019462088122963905, -0.26243630051612854, 0.12577180564403534, -0.06043952330946922, 0.08481902629137039, -0.022824572399258614, 0.23743095993995667, -0.0297782551497221, -1.0171838998794556, -0.304507851600647, 0.17502549290657043, 0.02419332042336464, 0.029465310275554657, -0.4250792860984802, 0.5107800960540771, -0.053449343889951706, -0.08673878759145737, -0.41495150327682495, 0.1731109470129013, 0.7156587243080139, -0.22141209244728088, -0.00852662418037653, 0.7704116106033325], [0.22722093760967255, -0.01384912058711052, -0.26472702622413635, -0.10472869873046875, 0.24443049728870392, 0.10085144639015198, 0.23712266981601715, -0.31572386622428894, 0.13891001045703888, 0.15001551806926727, 0.03049634024500847, 0.10245437920093536, 0.005412311293184757, 0.026017457246780396, 0.13835810124874115, -0.09480974823236465, -0.28939276933670044, -0.12608551979064941, -0.00615488737821579, 0.018460435792803764, -0.05865705385804176, 0.15627716481685638, 0.017719723284244537, 0.1450916975736618, 0.015636112540960312, 0.09694384038448334, -0.1452387124300003, -0.16684649884700775, 0.2777553200721741, -0.3027626872062683, -0.15812315046787262, 0.34923437237739563], [0.04665602371096611, 0.029576918110251427, 0.09046865254640579, -0.07421321421861649, -0.11442208290100098, 0.08529993146657944, 0.08709552139043808, 0.2091822773218155, -0.07969335466623306, 0.014064004644751549, -0.006798724178224802, 0.2270878255367279, 0.2104654610157013, -0.11269480735063553, -0.1189216673374176, 0.05230884626507759, 0.1559315323829651, -0.02364921383559704, 0.11382130533456802, 0.19417227804660797, 0.11512720584869385, 0.3306845724582672, -0.12522290647029877, -0.17619596421718597, 0.04422606900334358, -0.034238263964653015, 0.15158680081367493, 0.3788565695285797, -0.037865299731492996, -0.12179125100374222, -0.4297312796115875, 0.13507084548473358], [-0.03943413496017456, -0.022906817495822906, 0.20390605926513672, 0.15748949348926544, -0.20790204405784607, 0.2352561503648758, 0.059839289635419846, -0.13095515966415405, 0.04600370675325394, -0.1740272492170334, 0.06643716245889664, 0.05187542364001274, 0.07032817602157593, 0.12271599471569061, -0.009696469642221928, -0.04608861729502678, 0.21334852278232574, 0.30771976709365845, 0.24478448927402496, 0.09302674978971481, 0.10828889906406403, 0.054474785923957825, -0.03184392675757408, -0.10317662358283997, 0.16502970457077026, -0.2261558473110199, -0.14432159066200256, -0.10470513999462128, -0.05321512371301651, -0.14418244361877441, 0.0038001227658241987, 0.23650898039340973], [-0.12447943538427353, 0.19779646396636963, 0.07832571864128113, -0.10183200240135193, -0.2191038727760315, -0.12203865498304367, 0.13162243366241455, 0.15836840867996216, 0.11275728791952133, -0.22377660870552063, -0.1778118759393692, 0.08446130156517029, 0.07278919965028763, 0.046473778784275055, -0.1273873746395111, -0.06667021661996841, -0.20003168284893036, 0.16323255002498627, -0.09564319252967834, -0.1463892161846161, 0.062335457652807236, 0.11509865522384644, 0.17130151391029358, -0.5137847661972046, 0.06386233866214752, -0.3188050389289856, 0.15472806990146637, -0.0765480324625969, 0.0962226390838623, -0.274772584438324, -0.009241784922778606, -0.051491718739271164], [0.3878464698791504, 0.15589231252670288, 0.15335261821746826, 0.004271225538104773, 0.07372315973043442, -0.013237621635198593, -0.057008158415555954, -0.22228533029556274, 0.14830590784549713, 0.2879737615585327, 0.38748764991760254, 0.3726709485054016, 0.0892186090350151, -0.2960699796676636, 0.1711994707584381, -0.3409184217453003, 0.06621403247117996, -0.38004210591316223, -0.03920893371105194, 0.16788771748542786, -0.4489552080631256, -0.3535153269767761, 0.2889898419380188, 0.4631379544734955, 0.10038641840219498, 0.11258844286203384, 0.2848922908306122, 0.15659449994564056, 0.28055310249328613, 0.1962081491947174, -0.10857854038476944, 0.010490015149116516], [0.3316906690597534, -0.11688277870416641, 0.5181347727775574, 0.06046878546476364, 0.07590419054031372, 0.6825835704803467, -0.08335279673337936, 0.12741588056087494, 0.17505638301372528, 0.1681612730026245, 0.2733200788497925, 0.051583025604486465, -0.2782823145389557, -0.31359395384788513, -0.32479846477508545, -0.21891097724437714, 0.15256841480731964, 0.015397082082927227, 0.30521339178085327, 0.4456752836704254, -0.13771456480026245, 0.46134477853775024, -0.3989858329296112, 0.4033576548099518, -0.1063670739531517, -0.09102803468704224, -0.43676671385765076, 0.05825573205947876, -0.22483062744140625, 0.08664266765117645, -0.03474947437644005, -0.17028874158859253], [-0.26857128739356995, 0.07331575453281403, 0.12255468219518661, -0.03670341894030571, 0.09662768244743347, 0.23954084515571594, 0.2519664168357849, 0.2179115265607834, -0.22714370489120483, 0.3195902109146118, -0.4556182324886322, -0.244432732462883, -0.1794424057006836, 0.18983934819698334, -0.22233086824417114, 0.25226593017578125, 0.21072867512702942, -0.6830615997314453, -0.6226922273635864, -0.005027426406741142, -0.007769046816974878, 0.3508096933364868, -0.31248122453689575, -0.028812410309910774, -0.23076064884662628, -1.326065182685852, -0.3326813280582428, -0.07366766035556793, 0.012291369959712029, 0.03905048966407776, 0.14191709458827972, 0.2677638530731201], [0.006401902996003628, 0.15099389851093292, 0.15684504806995392, -0.038609959185123444, -0.11232432723045349, -0.27649161219596863, 0.1006387397646904, -0.21356600522994995, 0.15330161154270172, -0.3044447600841522, 0.15973956882953644, -0.10735486447811127, 0.18479499220848083, 0.04737343639135361, 0.03452756628394127, 0.025208473205566406, 0.23164965212345123, -0.09017961472272873, 0.3693300187587738, -0.04392855986952782, 0.11775819212198257, 0.018310220912098885, 0.27616602182388306, 0.262433797121048, 0.16310636699199677, -0.24557755887508392, 0.14741171896457672, -0.0266388151794672, -0.023479685187339783, -0.2190808802843094, -0.31330516934394836, 0.12340908497571945], [0.25050801038742065, -0.43048593401908875, 0.24291455745697021, 0.11803272366523743, -0.08497204631567001, -0.15196260809898376, 0.14709244668483734, 0.23067110776901245, -0.1568470150232315, -0.1371535360813141, -0.751379132270813, -0.04554108530282974, 0.01445196196436882, -0.11524439603090286, -0.16364344954490662, -0.06039230898022652, -0.29497602581977844, 0.2605566680431366, 0.011675724759697914, 0.09770595282316208, 0.3307097256183624, -0.006054844707250595, 0.24088738858699799, -0.5149726867675781, -0.08352242410182953, 0.59849613904953, 0.43341246247291565, -0.29135966300964355, -0.14231154322624207, 0.10386490821838379, 0.11927883327007294, 0.14871002733707428], [0.2877526879310608, 0.3120816946029663, 0.20859411358833313, 0.11316250264644623, 0.08922023326158524, 0.10105086863040924, -0.4076366424560547, 0.4264604151248932, -0.41551509499549866, -0.30281952023506165, -0.35606470704078674, 0.10645367950201035, 0.21554329991340637, -0.13375842571258545, -0.12462110817432404, -0.7945526242256165, -0.12907923758029938, 0.4057933986186981, -0.49803391098976135, 0.06695454567670822, 0.26140618324279785, 0.12992501258850098, 0.6289394497871399, -0.5561578273773193, -0.053957369178533554, 0.7151672840118408, -0.02967032790184021, -0.10491963475942612, -0.24784275889396667, 0.1743553727865219, 0.3109099566936493, -0.06674560904502869], [0.13734038174152374, 0.0797208696603775, -0.03810660541057587, 0.4049110412597656, 0.0006009309436194599, 0.17143966257572174, -0.36723053455352783, -1.1425477266311646, 0.13585376739501953, 0.7511723041534424, 0.3256708085536957, 0.06446629762649536, 0.0011932828929275274, 0.09813955426216125, 0.0756092295050621, 0.24832607805728912, -0.1977311372756958, 0.4938935935497284, 0.7528018951416016, 0.3041537404060364, -0.08637302368879318, 0.14215929806232452, 0.005922079551964998, 0.2401094287633896, -0.019810974597930908, 0.5600153803825378, 0.0018034387612715364, -0.3425000011920929, 0.2957056164741516, 0.3025156557559967, -0.38401997089385986, 0.06678526848554611], [0.22000135481357574, -0.029031949117779732, -0.15606337785720825, 0.4886322021484375, 0.05040867254137993, -0.1276906430721283, 0.4717632234096527, 0.023897266015410423, -0.10670609027147293, 0.16543351113796234, -0.1329001784324646, 0.1580338478088379, 0.07807625085115433, -0.24915705621242523, 0.12805481255054474, 0.008931373246014118, 0.3035027086734772, 0.007344614248722792, 0.09103315323591232, 0.200613334774971, 0.14159207046031952, -0.11435587704181671, -0.10306403040885925, -0.15251903235912323, 0.16752225160598755, 0.1772444099187851, 0.3650182783603668, 0.11054597049951553, 0.31889963150024414, -0.5979773998260498, 0.23037603497505188, -0.32209959626197815]], 'b2': [-0.20916050672531128, -0.0949733704328537, 0.05604058876633644, 0.04932684451341629, -0.028243254870176315, -0.03279539570212364, -0.10919567942619324, 0.046098414808511734, -0.03958868235349655, -0.010854162275791168, -0.053287606686353683, -0.048893194645643234, -0.14439897239208221, -0.012862909585237503, 0.05300292372703552, 0.04082107171416283], 'W3': [[-0.12418824434280396, -0.19392648339271545], [-0.08121762424707413, -0.1438426971435547], [0.08238007128238678, 0.16545307636260986], [-0.15289992094039917, -0.23518702387809753], [0.2128167450428009, 0.31873849034309387], [0.08694276958703995, 0.1538313776254654], [0.14320655167102814, 0.2202928066253662], [0.17909088730812073, 0.25620150566101074], [0.1157306432723999, 0.19561198353767395], [0.12615245580673218, 0.19139911234378815], [0.1420053243637085, 0.1831905096769333], [0.09190656989812851, 0.17689654231071472], [0.1071663573384285, 0.22231517732143402], [-0.19545136392116547, -0.2879897654056549], [0.12936833500862122, 0.14667178690433502], [0.12751498818397522, 0.20599399507045746]], 'b3': [-0.008312820456922054, -0.011943938210606575]}, 'v15_gnn_policy': {'zone_margin_head': {'W1': [[-0.07167723497648222, -0.17766262334329233, 0.1600937532438768, -0.08536967842263762, 0.18977525977041534, 0.10346235110988111, -0.23023163187224968, 0.1773534253344462, 0.13537024772459919, -0.2887025962478161, 0.06707742651544178, 0.3060718928012883, 0.09294020770885249, -0.12584129511313535, 0.14515068157793906, -0.14832055695755414], [-0.0066630788379780535, 0.46198777508974354, 0.3895215614809935, -0.24257523268965828, 0.06257615632842761, 0.3480041278583457, -0.397342428842689, 0.41214324040776507, -0.2709385913968807, 0.18210806326944926, -0.19112515849712045, 0.21338738724616593, 0.16978924373065415, 0.10824653475531411, 0.36011794668114144, -0.29197886712738463], [0.026716653975642227, -0.09089141671988044, 0.05320906511672985, -0.12713840407577176, 0.011600474981887897, 0.18353372938828286, -0.279424702495771, 0.3486786920878976, 0.09750497432877518, 0.13679570254085155, -0.054535036026821006, 0.04905389696255993, -0.18766329596965395, 0.08972428692451825, 0.19986960830500528, 0.06315225266155322], [0.12326076880249777, 0.6609903516973782, 0.05987423577877641, 0.08691020960295698, 0.11749344400636934, 0.2253108245528593, 0.20341147832979536, -0.02235353748576262, 0.32561002066959815, -0.011201854884546352, -0.03954906483468497, -0.15328117221686458, 0.301810712376254, -0.07295073211294506, -0.44036657661566275, 0.09856032748137725], [-0.00040899281683671085, 0.2459658068133422, -0.03685664172430824, -0.1389649388190149, -0.28769508093712126, 0.04544674692730217, -0.11790186998125733, -0.1132363030097176, 0.1532690137836695, -0.5669342787401094, -0.290250767422408, 0.44944449991205443, -0.1673323146691331, -0.24485089679422858, 0.2468748395081317, -0.04183282619287897], [-0.3775052263025129, -0.25337358186114767, 0.3974806780080066, -0.11767342437585035, 0.23937887680446565, -0.08549421932365404, 0.2633546182267461, -0.15221066766098632, -0.12012766886830675, -0.24393854958452799, -0.3928936005593111, 0.18196841833828345, -0.0987340444781033, -0.4116875711258351, -0.6111374240267619, -0.34671342427597435], [-0.29693095559485394, -0.2361496224378538, -0.26816839784517876, 0.13759256875166784, -0.24105381013489216, 0.13628946819864077, -0.3123864521501152, 0.08751497470937149, 0.7564372803351705, -0.25961018814590947, 0.26342813396556863, -0.28452340482463956, 0.07807707982084115, -0.220441308117547, -0.28866302853824355, 0.44698313213585417], [-0.15800972151133866, -0.2109137352207455, 0.006863561851961405, -0.22103931636681748, 0.07810768583768762, -0.07023964251041641, -0.42710493412729333, -0.20070536316509272, -0.4154394659413313, -0.19432492597581646, -0.3784030813538481, -0.2012148703539161, -0.1411403114444133, 0.10329475368199394, -0.05937651551986752, 0.44027810936581235], [0.27713993819341204, -0.22946375757159673, -0.13271467404319112, 0.029598563395176154, 0.023692519111158897, -0.36088088931576096, 0.3543421496758018, -0.34071940613515883, -0.07065191566310457, -0.1221459589899269, -0.06792586669388058, -0.2722321022821034, 0.1210032077577169, 0.46914093678437235, 0.06586477718151462, -0.2081190951597056], [-0.252192943215452, -0.055923039125710026, 0.11394844237856201, -0.25805970017451907, 0.04873608253419223, -0.25923494897019594, 0.621323303287252, 0.1154175568345918, -0.16303725613164058, -0.06086948512694882, -0.3579220762962956, 0.17258212282327542, 0.0498674858050704, 0.08866276144530454, -0.10186747057476205, 0.42249050727110227], [-0.1424665834306798, -0.5878395049905955, -0.09897230976304307, 0.023256358817340325, 0.2804840269881376, -0.07519887805735626, -0.15526079730213857, 0.2980561986866267, 0.0986114534682102, 0.18654237262478268, 0.259741401872617, 0.042285421803457214, 0.12604296290910555, -0.29450281041226095, -0.45114921734079033, -0.10531708142351415], [0.14915373412783312, 0.2638426246120112, 0.0548626004737499, -0.027240279149712412, -0.027893535876465314, -0.1403485113713122, -0.45002187486634293, -0.04325955781377142, 0.1104052456187381, -0.06397252549663597, 0.017428321465883436, 0.06500197171519016, 0.315047434950809, 0.4959075703401545, -0.13365662069187095, 0.11820447887588179], [-0.12765649127860398, -0.190218352843572, -0.2248750726067729, -0.24088224917664208, 0.2509958134261677, -0.24868224611705803, 0.08609262619228286, -0.2033068114825308, 0.30260337607494636, -0.030925850904101385, -0.12830848667592515, -0.06947086176654259, 0.06355054343843958, 0.2590786284943678, -0.03128839347487041, 0.3630442338088585], [-0.16290658190590665, 0.11792944070803535, 0.10931040744402935, 0.4342484611355111, 0.6096071416860835, -0.109621271372813, 0.3444749854265345, 0.23803598386684552, -0.10095200293554696, -0.0227428513560591, 0.1769502322844398, -0.218241803212974, 0.05741851876148758, 0.16461444101570322, -0.25404407172789295, -0.07736048795597807], [-0.15792512993431418, -0.24085222298137712, -0.2161906113404408, 0.031179905962796933, 0.14990691284532837, 0.15596473652592546, -0.30367249573497795, 0.02575911195449447, -0.3242887069643375, -0.1576673901307126, -0.12455119517168782, -0.0295535859280484, -0.026119365792674896, 0.025083490179668735, -0.13250181186358187, 0.3668275936670941], [-0.02625028937910293, -0.19362003565323516, 0.11902597261909226, 0.29440295101280284, -0.3272412883420684, 0.5863217522297467, 0.1491363369622617, 0.29228184082059544, -0.19444826151124642, -0.03953204149010444, -0.36937779318905506, 0.024690891791720092, 0.3883758265171213, -0.15317638797836208, -0.05110388459332799, -0.04898236632393782], [0.1723844098359221, -0.05312826097781086, 0.14628230212923204, 0.04841938951906464, 0.2822615798937892, -0.08114097607021234, -0.01534249498766947, -0.059922496559898626, 0.006909824688021984, 0.05418834944171045, 0.2574470414932503, -0.13711843752504213, -0.06757932877629133, 0.11412825333241348, -0.16024277083236654, -0.1294221326926185], [-0.03518590107833597, 0.15401815036604802, -0.17474882937272335, -0.31545083439035937, -0.15336750091915288, 0.0030663838312120426, 0.34783664817864324, 0.1403483000426464, 0.025259606665654164, 0.014825160857161682, 0.053940194104355646, -0.1555506796368882, -0.05075209483137662, 0.22699383696621622, -0.532382556844306, -0.312495660205169], [-0.5201174794508583, 0.10290132065038436, 0.030531391320118798, 0.08628270881355204, 0.10786288629242792, -0.025980896575718792, -0.11733508567144967, 0.2185394723444953, -0.44636772903063515, 0.29068525278750956, -0.18831804464465596, 0.21928343804529823, 0.28919723265511077, 0.04707523539873278, -0.20993088954631386, 0.40496270280327357], [0.42966630764671726, -0.26607545058480603, 0.24921974911527153, -0.648700677610707, -0.5368977418822264, 0.09084310332413119, 0.08698323831879048, -0.10666546643645611, 0.25256760240702175, 8.225768576075007e-05, 0.38291096135899966, 0.2898459329653092, 0.10499230427963231, -0.19090009320185908, 0.09881084243284831, -0.08661078897649314], [0.09784030394263155, -0.16803425616596823, -0.010112377880683901, 0.09444979965033795, -0.17187212779657599, -0.002249985405564153, -0.2207834202152622, 0.44390141163124935, -0.4291655505069997, -0.2672917385928557, -0.020428964390775642, 0.4104996240970764, 0.07171211683118728, 0.3989297318976342, 0.15202768190222593, 0.12791423777478528], [-0.2190330857382938, 0.28776827581846093, -0.06278484351403311, 0.17736932278572556, -0.15831437486874606, 0.11348699689267933, -0.20133088824514284, 0.15263366742489232, 0.16567704188367413, 0.22162516376061459, 0.09588852672362683, -0.008143945066596464, -0.06036435562328516, 0.08432013808339855, 0.18337216311621804, -0.2587414653959371], [0.02599888808853545, 0.21613611140337155, 0.27249940284669744, 0.25447566141418027, -0.18383594794357855, 0.1740943422133813, 0.04894647790078009, -0.4135882257227732, -0.28153909259897986, 0.41958129498302066, -0.09148436550245698, 0.10241685477806313, -0.04326207697581321, 0.036664117398793446, 0.28328671980424724, 0.301175069551401], [-0.4612257763178928, -0.06996057207042773, -0.20254750672453076, -0.1843808171873205, -0.03246541932670602, -0.24376761612190267, 0.09589102785685152, 0.27939148354537446, -0.06551918254611294, 0.24517747627505723, -0.5279418757685294, 0.14992976133634436, 0.35818458339780473, 0.2935635177198391, 0.0966138135448477, -0.2667930786677625]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.08027449788154364, -0.12485657229200578], [-0.025038961035535046, -0.06805732799014003], [-0.23100747897807272, 0.03519316008276714], [-0.06834514223116239, -0.026121424658568145], [0.1468263953553041, -0.046684534095820296], [-0.009286063951532572, 0.010484798499919444], [-0.10141503833935711, 0.08508921183495546], [-0.05559863066011835, 0.00702201312459658], [-0.021480591682865827, -0.16608005894074782], [0.024898471030502065, 0.009507597679395243], [-0.25206617035822565, -0.16361945781673737], [-0.09727402937938415, -0.19506303298268063], [0.07943015613825871, -0.05412145573351058], [0.22403728855441774, 0.006255194073067932], [0.03508179630063234, 0.3037891872507831], [0.06790200228775596, 0.1738580048884107]], 'b2': [-0.15120179460707905, -0.03552955378271024]}, 'precond_head': {'W1': [[0.19957178400555206, 0.05663795657413653, -0.1146974308021954, 0.05566620278941802, 0.10658659058649485, -0.1634237033586982, 0.1161268757768518, -0.437085818141737, 0.3105375365455631, 0.3106469354219449, 0.08642250965440806, -0.31138994559389116, 0.14431670371301775, 0.013776628245784288, -0.3163026208986425, -0.34503570672504424], [-0.17294318504321746, 0.16842439169268372, -0.4996989931598183, 0.2098118984890522, 0.23790162794671044, 0.08947211091270432, 0.2879159373529939, -0.06026350381917046, -0.25079880257545784, 0.021111540926271096, -0.06703129293169974, -0.31577325958977065, -0.06379065337711448, -0.23262898227584766, -0.13780650645227047, 0.1139251944812496], [0.21965816547005412, 0.11319275854918076, -0.2205142014913563, 0.23360930987361858, -0.2481759308661427, 0.2855889752495859, -0.19862520262160804, 0.11017488597129628, -0.1374240542524791, 0.024593475816356215, -0.1841569556079915, 0.01106522968963932, -0.2813096834555802, -0.38361581683027823, -0.05189742538935971, 0.013834940335426985], [0.12284358166154603, 0.06042265856542394, 0.03038156510408354, -0.0720549375264695, -0.4744690248318487, 0.23651868729932596, 0.09669719418765851, -0.2224743518741619, -0.37778551862768067, -0.33709645258836024, 0.04338767690969256, 0.1321701828987854, -0.3213287998814421, 0.33265736455312084, -0.3542852513836173, 0.16579744304795466], [0.2571862528994222, -0.34609666214758583, -0.3428373946316315, -0.13073640406784895, -0.01204845926742261, 0.05274800197711218, -0.24628488319284345, 0.24145829790324735, 0.05358587471953987, 0.3859020318879171, 0.19966638888708566, 0.17018424361186343, 0.3142959719916226, 0.1413756114417514, -0.255670941050102, -0.022655880601317475], [-0.2577056158952034, -0.6451925010149133, -0.04923645202331018, 0.24969812691461898, 0.09467577696501825, -0.18632287027250266, -0.05627051028601565, 0.3251247496376143, -0.22812083629880883, -0.04670308985800393, -0.29259637327653953, 0.31823215143488803, 0.3154398644241821, -0.15852696702114624, -0.19649085298750898, -0.11435026264603111], [0.12591521600635397, 0.11137722598925584, -0.047687684775222415, -0.03926261103895988, -0.20546202191112448, -0.1793254790899987, -0.15566304218289667, 0.15890864006961977, -0.025595415919990976, 0.28341022335542726, -0.09234950480808712, -0.2702768878793153, 0.27396262908641966, 0.37854090750681424, 0.29063293553068814, 0.2930545370055677], [0.010781043133426135, -0.030108679601846915, -0.18439326817205134, 0.14850630439134194, 0.1049677637086495, 0.02726561210547492, -0.08494010118827036, 0.4916527537834646, 0.4622456960779649, -0.5646743531842183, -0.38845214726618404, -0.056568197143792506, -0.032374377529377385, 0.08897256627740072, -0.1839679954311464, -0.041896713043493974], [0.08219592162853563, 0.04727672078383096, 0.07974447597270669, -0.2093680396318305, -0.44355077285442135, 0.29010940193943596, -0.18395307488737744, 0.11455815993919236, -0.018200659843126417, 0.1597634686868616, -0.09993528631033842, 0.2633027214412302, -0.0290915697235722, 0.022544429366631705, -0.39403623999980103, 0.2072587614865792], [0.44430683033176877, 0.21084182210230334, 0.008381851836829267, 0.17997261659190603, 0.19151578310919093, -0.004216292567467525, -0.10437836158399441, 0.1314756519680966, 0.19316500030648281, -0.2132118223049061, 0.012922067226490093, 0.2634095158139717, -0.12118570375354223, 0.32805038034546835, -0.0019830668016993635, 0.29591797356247374], [-0.08497908002377329, 0.07705429135448984, -0.10448500601424557, -0.08356605889685466, -0.1675419805480617, -0.17323801560899083, -0.06614040965065426, 0.039466037831714915, -0.06613133695465394, 0.22330742105389248, 0.0999467017648783, 0.14472824225825281, -0.20789909433564469, -0.362424727666561, -0.15503169392735325, 0.5290346075640666], [0.1406726436815437, 0.07523905638335986, -0.004826698549636203, 0.3086485687923163, 0.2683715358157318, -0.6639968086158787, -0.3151537297780177, -0.0468515255189214, 0.13134971846054372, -0.3225312232092594, -0.323473420611684, -0.1263994084914988, -0.14441882104878323, 0.29535372942531, -0.09800099189298919, -0.2999181328927422], [-0.474315870276135, 0.21504314182730636, 0.14289543957039902, -0.17646007824627105, -0.028106428291345572, -0.31581552352696085, 0.07839654612242784, -0.019457090020562458, 0.13641459897061822, 0.08513778962374897, -0.13382112940880703, -0.25595195196008363, -0.35271115362781097, -0.19307321809641242, -0.16361933881002166, 0.24710001118835864], [0.05199906244858206, -0.1301991258207709, -0.2984965574527976, 0.3124271264965038, 0.06714757835923638, 0.1395524955780141, -0.2759023248881753, -0.43446692513498003, -0.14837587476512817, 0.10762247236168215, 0.1965616562745752, 0.3044358635048247, -0.5052880999873743, -0.1893623911197435, -0.1856577417483745, -0.04497532967469073], [0.05030327468476569, 0.38439448880311033, 0.36333896411090444, 0.05829650685186907, 0.2466289535367572, -0.09603116339853406, 0.05154763812842213, 0.01274469966079398, -0.156154865534236, 0.43540831979183503, 0.3705081526304545, 0.29548400971880867, 0.28191369677931044, -0.07564819756266652, -0.08529631687366464, 0.43042213346039127], [0.3287671192890468, -0.23298200319349577, -0.15615713433941278, 0.044787097344184505, -0.17960705380202685, -0.12865573088701068, 0.06407105060296098, -0.017364953319027775, 0.0646095044571263, 0.49264975026841734, 0.18918946722030164, 0.13189352312223038, -0.1263346677071891, -0.1677306098463265, 0.09937256307634756, 0.021391805294867835], [0.2598843460642638, -0.21569497912700383, -0.09757073074167849, -0.015893625613604186, 0.07569502989352811, -0.18671966875433899, 0.22722308491748985, -0.49207532817163224, -0.035968191559683706, 0.1882609231782991, -0.18447645343932373, -0.021194912236815255, -0.1419755291020227, -0.07330886427160452, -0.27922790876851544, 0.3355671237714227], [-0.14726519938089488, -0.07904525031917549, 0.6940611496919791, -0.35867630991765, -0.11787308548708146, 0.36426344621568346, 0.038862663525582514, -0.1123489782886898, 0.15049716939994517, 0.032603502536207515, 0.032319352266943435, -0.03249435102557879, -0.13974020551633654, -0.049219832792949794, -0.2582811036451495, -0.5239723265699193], [0.044715590374330115, 0.036776055183662434, 0.26916353706604523, -0.22042931008699498, -0.0013249520907588214, -0.01913451860852228, -0.17456990130789093, -0.02444626034292155, 0.3863025553437578, 0.1895250136667635, -0.0031553897800650596, 0.12369324238380552, 0.14476202716021558, 0.037595032712230136, -0.10348102247105644, 0.4894015369295895], [0.42718061670737656, 0.03577470039613004, -0.028466546869146667, -0.24923488358906798, -0.09998468892036866, 0.01423251978930038, -0.30037901063912714, 0.003465376063020843, 0.1747786620844906, 0.16720895363416277, 0.03873203162442602, 0.024508585992380053, 0.5709217928791536, 0.5235202356283681, -0.12509518930678848, -0.44528923742607374], [0.09394991416664986, -0.117281488904035, 0.11574763601430332, 0.057078346832948976, -0.14647685825903303, 0.15657730840145717, -0.2968266589814574, 0.33154931200099746, -0.03533125682218099, -0.09472722415713238, 0.0682993484608953, -0.19828854383304576, 0.04054066674622291, -0.33514225341927795, -0.1744613013807352, -0.04883336570123646], [0.17467099880859105, -0.31692462127372745, 0.12432537936269414, 0.21734921152734016, -0.387672802690185, -0.030089368642371498, -0.40989774182898686, 0.29410685914144624, -0.34366991057876345, -0.10670841160713393, 0.5371735562228478, -0.15364045444891128, -0.028363896295771553, -0.2269845924034682, 0.38494319448186953, 0.5116980543192309], [0.14544783227626976, -0.14834701111940105, 0.23614510789064197, -0.3880170194753666, 0.2276071270912753, 0.18675114973399462, -0.16439176190205984, -0.45564863361388935, -0.07243372336178416, -0.09197339586383786, 0.09054801379708083, -0.03627958317529967, -0.36138354505421605, -0.008651380849718799, -0.2373389999898924, -0.2971626949278201], [0.20021319313501706, 0.08139748244804612, -0.04159739688941319, 0.04038924869126769, 0.09426774246944937, -0.5970626411427242, -0.2609288781014864, 0.06824139217192686, 0.0014058064076574825, -0.10031516406811654, -0.08321552480225348, 0.35513967386178175, 0.18417280193919702, -0.19173880382167277, 0.22647466711032868, 0.06925018968622049]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[-0.14070456149209926], [0.10525306253339603], [0.0776165698556587], [-0.051387732168609375], [0.1885876210012848], [0.13676692593689055], [-0.024884063990559348], [0.19451452067621833], [-0.13389345875838538], [-0.08322407175905835], [-0.19440299504577058], [-0.06240918132264718], [-0.2780322460857417], [0.17488510401463606], [-0.2398286234507484], [0.05216633088240437]], 'b2': [0.2044174064441634]}, 'ahu_eco_head': {'W1': [[-0.2072150049149463, 0.16089325634354407, -0.1551442610367427, -0.052046167139288314, 0.31856489715654174, -0.1943912561950138, -0.21019886126866238, -0.15577150459334463, 0.09370656157829473, 0.0296006492330461, 0.07028115179111394, -0.4144515347007636], [0.47003797214636944, -0.03841461629496346, 0.07073273450720402, 0.3062506013575102, -0.27103097438349427, -0.014604653403799465, -0.15284633888087257, 0.15734132617463353, -0.38441826196669737, 0.11214728401761385, 0.3440716520409608, 0.004907823469190742], [-0.20575499894504592, -0.13741367239638191, -0.38925853817885414, -0.00894622283368046, 0.7293443280019927, -0.26719945266505446, -0.19485355031828697, -0.19796233013642528, 0.17100700619730386, -0.3950733054542894, -0.07303571302855937, 0.04979578786047479], [-0.02903719811007605, -0.23111777118126112, -0.3277164845773346, 0.020047075307437434, 0.10150250661306189, 0.05825953089752081, -0.14076862518841013, -0.1553348099760852, -0.1009547258584051, -0.1005130844618919, -0.281209553718006, -0.17893280259874156], [-0.1392637281337417, -0.040673099929999235, 0.008762106180929307, -0.15701256821480808, 0.13284101257764136, 0.49665779119313375, -0.21781213523039158, 0.3206674040269481, -0.199381480854869, -0.002981565174899833, 0.2794686655484629, 0.5442429084152699], [-0.256906223371057, -0.16632913123675783, 0.31649752376916396, 0.41382647021122243, -0.40418662053086524, -0.47055407989787185, -0.03659427420917843, -0.39643310214843286, 0.1072199882473273, 0.3253277657214859, -0.7072301367004679, -0.2531684075378089], [0.15542074807210268, -0.027624781775257345, 0.1346122122907446, 0.3430875070197142, -0.09020730659159455, 0.14885001424261315, -0.1324386248474614, 0.3217393721410706, -0.4231664955657145, 0.15046773700177618, -0.7884116493180022, -0.06325160332980112], [-0.0912878651318054, 0.17881395876140166, 0.13030508313521633, -0.19280469244363807, -0.014060189889871545, 0.17420084320414211, 0.07161915242276726, -0.5056569512656554, -0.37506358201823864, 0.2559512115879853, 0.00488962531687908, 0.13211042419934296], [0.043014729764950084, -0.3411719312171077, -0.06101240384534936, -0.17895644532977228, -0.3500087112203549, -0.1580442740396388, -0.16253770030979278, -0.00865104868850786, 0.15531292476015818, 0.054707077862264385, 0.3523354547701208, -0.17592016353822307], [-0.1587549917517663, -0.018644303048925517, -0.02482577177532554, -0.03859913327968163, 0.028070153023110223, -0.195328993005376, -0.11177625157098092, 0.3540618349969421, -0.0012631645992918755, 0.004378804833139812, 0.27527048308406654, -0.21608115088764412], [0.33604401890405855, 0.22144096588302242, -0.052384766200521765, 0.3508990086505664, -0.40726681133802545, -0.19037454181712615, 0.24548620331522483, 0.48051918190188414, -0.009661110485099258, 0.1921550267917451, -0.03352699768821996, -0.3306641008792023], [0.04673717878632492, -0.020691331541710635, 0.16012508553144933, 0.027153773450721983, 0.028123937859128617, 0.1618921510036486, -0.008394896183984634, -0.0047314231518328104, -0.13828865356540007, 0.026907087977358732, -0.5725092926655427, 0.4119413417743992], [-0.019166797732339088, -0.2688224774472665, -0.4377674052997045, 0.03726009997869621, 0.1613742944209573, -0.09967490136724284, -0.10321608430459364, -0.26749129596788773, 0.24644487475801333, 0.07962382374254588, 0.0966579395999872, -0.28334153499866066], [0.04718944931876119, -0.11598039397428678, 0.0372730296523787, 0.05180998378816785, -0.2460101597022967, -0.050847697120903826, -0.17415691991802112, 0.7190248692944178, 0.20524622734901093, -0.5753791877182665, 0.46698981356459063, 0.050299772216153726], [-0.1259413944672692, 0.1351704320286956, 0.1038014372488217, 0.09971395578783264, -0.39784557121345165, 0.5215536420868979, 0.584267427721378, -0.03626027761318578, 0.20764852866895184, -0.17397809002419828, -0.3105077130022638, -0.21082505640634386], [0.015116735537819576, -0.03512265723576005, -0.19540877659728118, -0.04075976476098165, 0.022946972862710913, -0.1699024386126661, -0.3240494994537251, -0.22250864891281227, 0.4953382379163126, -0.053139300770032497, 0.4733195646135188, -0.38628077008740364]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[-0.11768305854360525, -0.007695945406107567], [-0.04720881444459027, 0.15698564393854408], [-0.02739537183017493, 0.14261430465797406], [0.11600057564379233, -0.21299546188215346], [0.017961357908440518, 0.2400501552444225], [-0.194769941923005, 0.19239904574769887], [-0.1282141874301687, -0.2123765813660356], [0.02998909211226792, -0.06585066079047619], [-0.07709271708863832, -0.27787893247579865], [-0.04039239770270957, -0.3520523661214144], [-0.14103766655215447, 0.1765912781244587], [0.14733690120014473, -0.15251589343721672]], 'b2': [0.051275700593116605, -0.06471069280548021]}, 'plant_head': {'W1': [[0.13510849293501404, 0.10518704769678719, 0.17668751785345518, -0.03236246704058749, 0.36697981181321404, 0.2940147473339648, -0.026930573640172668, -0.3320156908797852, 0.09821900488582772, -0.2576701021882089, 0.08941774203660971, 0.4116484545937518], [0.12940639347367927, -0.11832657078250909, -0.20987676329625973, 0.20760523494433525, -0.07328457010695524, 0.21471301549188568, -0.07197478310971175, -0.3611311283953584, 0.1712838088123821, -0.13177900524249378, -0.0449171979099663, -0.07793692215604506], [0.0887315438228815, -0.07977490148109503, 0.5084986281887525, -0.09984944253327097, 0.07139261501136757, 0.5402639709266296, -0.22565916482455514, 0.608030772053656, -0.240877783379801, -0.5342308309889965, 0.11258458299104845, 0.07822290183537745], [0.12229910806939688, -0.23802377017380844, -0.07001041084092097, -0.12753853605400944, 0.29208360666419475, -0.4586074656999274, 0.09649840019865616, 0.10244938791124612, -0.288598375273181, 0.23295506033400337, 0.2337401306863917, 0.13442902080087796], [0.09774338744983588, -0.10955481334440254, 0.4505798842022312, -0.06035864598952943, 0.026562573956141214, 0.5373508362335212, -0.0240479061192343, 0.24261868252072574, 0.13709266002621662, -0.12240329669313343, 0.201852014391399, 0.1564730853812404], [-0.05914008550901708, -0.04077670679822308, -0.1232786219118924, 0.4543746336629887, -0.4251720252275284, 0.00023654062934526387, -0.06414085770094548, -0.32357847873821666, 0.033594946895171826, 0.06520625106218271, -0.2977317124418213, 0.09517370019114496], [-0.31865974877447795, -0.10131583431900845, -0.37871119453240054, 0.15933296802889682, 0.020383433262305944, -0.1367427180472779, -0.15919949963411464, -0.13815985157555474, -0.12375885855109307, -0.043755889519327656, -0.18212632930464992, -0.19440891173072625], [0.11801541815113839, -0.1350559134228303, -0.1287894850234859, -0.05343956745891908, -0.34697008133981466, 0.20453739018140515, 0.4702887322271219, 0.02549594869759361, 0.4137664781827803, -0.01887706416211569, -0.15207389751061176, 0.27874544834398357], [-0.031556853928899654, 0.3001425166868827, -0.15468224350623253, -0.020905309510384697, 0.17575725800675565, 0.06018764880519252, 0.017151148946337614, -0.5573961704958806, 0.1521974641230077, 0.16983151159817036, -0.13947130413825445, 0.41614373511392017], [0.12944904234877552, -0.46517503505273344, 0.25329641757879967, 0.3209743751943238, 0.15172035414028318, -0.36298853963424493, 0.18892362550183747, 0.18273382118877388, -0.2699708723232204, 0.06828081499210958, 0.011694522602688676, -0.4215972888775309], [0.18349504132129824, -0.06903461772056335, -0.05766867941234644, -0.04960679111153931, 0.051428677019208856, 0.04028074032404143, 0.015066694649911564, -0.004071621863457062, -0.007032034234130453, -0.2781890976614239, 0.3015296393470093, -0.42205571068490333], [0.05335769851283779, 0.027206370027671435, -0.08160265638769734, 0.12042840392869211, 0.1589567239014165, -0.00845888345044996, 0.11097839708726276, -0.086556210168733, -0.38440591715430905, -0.16766043916812823, 0.17504186931862592, 0.23874781313885562], [0.3164279347432698, -0.34348113825901994, -0.6842005643079403, 0.25485876942726354, -0.24359335765400356, -0.16218388538180947, 0.16829505896608185, 0.2524742883123148, 0.1752887305756326, -0.21169823379610087, -0.20872720084285998, 0.07968994962615422], [0.025178964635870174, 0.7542979099972564, 0.11595136485459417, -0.4665198260985283, -0.169880923115945, -0.14131026844503694, 0.10218487371159594, -0.24868529393758865, -0.11911648990728953, -0.05873130174779695, 0.322230488545891, 0.4295622677429947]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W2': [[0.07722531674172717, -0.16396476436991303], [-0.03863602553038262, -0.08106989396808822], [-0.07889319431812551, 0.09891447535570069], [0.13304676364957777, -0.030602148521005415], [0.1659467017674447, -0.011586912666605494], [-0.14643196908298808, 0.002060207699804339], [-0.23096056731606251, -0.09105244726864781], [-0.012044607768679327, 0.04187917611560583], [0.0178892905184843, -0.07111902116985144], [0.01231497958826595, -0.13703535515971965], [0.0016470851587595398, -0.2427259198781595], [0.11963131969909571, 0.04622606269076773]], 'b2': [0.190512733510353, -0.03766093511855845]}}, 'alpha_v15_wm_drift': 0.0, 'alpha_v15_ms_precond': 1.0, 'alpha_v15_zone_cool': 0.0, 'alpha_v15_zone_heat': 0.0, 'alpha_v15_eco': 0.5, 'alpha_v15_plant_hrem': 0.0, 'alpha_v15_plant_tw': 1.0}


# ==============================================================================
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển WorldModelMPCV15Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            a = _EMBEDDED_V15_ARTIFACTS
            gates = (
                f"wm={a.get('alpha_v15_wm_drift', 0.0)}, "
                f"pre={a.get('alpha_v15_ms_precond', 0.0)}, "
                f"zc={a.get('alpha_v15_zone_cool', 0.0)}, "
                f"zh={a.get('alpha_v15_zone_heat', 0.0)}, "
                f"eco={a.get('alpha_v15_eco', 0.0)}, "
                f"hrem={a.get('alpha_v15_plant_hrem', 0.0)}, "
                f"tw={a.get('alpha_v15_plant_tw', 0.0)}"
            )
            print(
                f"[TransferPolicy v15_world_mpc] schema=v15_world_mpc_1.0 | pure_numpy=True | {gates}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = WorldModelMPCV15Policy(
            building_meta_data, action_spec, artifacts=_EMBEDDED_V15_ARTIFACTS
        )

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
