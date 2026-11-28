"""Notebook / Script nộp bài Kaggle Offline cho nhánh ML/DL `v9_pcnn_dpc`.

LƯU Ý: File này được TỰ ĐỘNG SINH từ `v8_paper_mpc/` + `v9_pcnn_dpc/` + `models/v9_pcnn_dpc_weights.json`
thông qua lệnh `python submissions/build_v9_submit.py`.
Hỗ trợ gắn thêm `trained_artifacts_v9_pcnn_dpc.json` từ notebook PyTorch GPU vào `/kaggle/input/`,
hoặc chạy thẳng với trọng số đã nhúng sẵn (`Internet = OFF`, `Accelerator = None`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server


# ==============================================================================
# [1/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/constants.py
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

# Hằng số bình Boiler & bơm (chỉ kích hoạt khi PlantIdentifier xác nhận có tank)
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

DEFAULT_V8_PARAMS: dict[str, float] = {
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
    "free_cool_shift_max_k": 0.60,
    "hws_dp_floor": 0.03,
    "hws_harv_frac": 0.75,
    "hws_boiler_boost_v_thr": 0.50,
    "hws_ashp_boost_v_thr": 0.65,
    "unocc_heat_guard": 30.0,
    "unocc_cool_guard": 22.0,
}

V8_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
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
    "free_cool_shift_max_k": (0.0, 1.20),
    "hws_dp_floor": (0.02, 0.30),
    "hws_harv_frac": (0.40, 1.00),
    "hws_boiler_boost_v_thr": (0.30, 0.80),
    "hws_ashp_boost_v_thr": (0.40, 0.90),
    "unocc_heat_guard": (10.0, 38.0),
    "unocc_cool_guard": (6.0, 30.0),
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


def fuel_weights(hour: float, n_ahu: int) -> tuple[float, float]:
    """Tính trọng số phạt trên mỗi Watt điện và gas tại giờ `hour` theo công thức reward."""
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


# ==============================================================================
# [2/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/schedule.py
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
# [3/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/thermal_id.py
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
            # Ràng buộc dấu vật lý theo Bünning et al. (2022)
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
# [4/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/ahu_mpc.py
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
) -> tuple[tuple[float, float, float, float, float, float], list[float], list[float]]:
    """Tích trữ lạnh miễn phí buổi sáng bằng gió tươi (Drgoňa 2020) — zero downside."""
    if free_cool_shift_max_k <= 0.0 or hour >= 11.75 or t_out <= 285.0:
        return base_sol, t_hi_list, q_reqs
    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
    if not (need_cool and not need_heat):
        return base_sol, t_hi_list, q_reqs

    t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
    if (t_ret - t_out) <= 3.5:
        return base_sol, t_hi_list, q_reqs

    shift_t_hi: list[float] = []
    shift_q: list[float] = []
    changed = False
    for z, th, tf, thi, q, gam_c in zip(zones, t_hats, t_free_nexts, t_hi_list, q_reqs, gamma_c_list):
        if tf > th + 0.02:
            thi_s = max(comfort_lo + 1.0, thi - free_cool_shift_max_k)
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
    # Chỉ nhận phương án tích lạnh nếu Chiller vẫn TẮT hoàn toàn và áp suất quạt hầu như không tăng
    _, _, _, tm_s, tsa_s, pk_s = sol_s
    if tsa_s >= tm_s - 0.05 and pk_s <= p_floor + 50.0:
        return sol_s, shift_t_hi, shift_q
    return base_sol, t_hi_list, q_reqs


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
) -> list[float]:
    """Nới lỏng tải cuối ngày theo từng vùng (Arroyo 2022 terminal value relaxation)."""
    if kkt_term_mult <= 0.0:
        return list(q_reqs)
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= -1e-3 or hrem > 0.68:
        return list(q_reqs)
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > 8:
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
                marg_cost = w_elec * ((-q) / CHILLER_COP + ((-q) / (AIR_CP_VOL * 10.0)) * (MIN_STATIC_PRESSURE_PA / FAN_EFF))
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
) -> bool:
    """Quyết định tắt sớm toàn AHU (KKT terminal coasting) trước 18:55."""
    if kkt_term_mult <= 0.0:
        return False
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= -1e-3 or hrem > 0.68:
        return False
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > 8:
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
# [5/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/hws_opt.py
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
    """Tối ưu nhiệt độ nước cấp HWS (phân nhánh Boiler vs ASHP) và áp suất bơm `target_dp`."""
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
# [6/9] Nguồn từ: smart_buildings/policies/v8_paper_mpc/policy.py
# ==============================================================================

class PaperEconomicMPCV8Policy:
    """Bộ điều khiển Economic MPC nâng cấp từ paper (`v8_paper_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        p = dict(DEFAULT_V8_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V8_PARAM_BOUNDS[k]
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

        # Cập nhật tỷ lệ lưu lượng AHU thực tế từ cảm biến (không gán cứng 20 m^3/s)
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
        w_elec, w_gas = fuel_weights(hour, self.n_ahu)

        # Tối ưu từng AHU + tích lạnh sáng + KKT từng vùng & toàn AHU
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

        # Giải lệnh VAV & tối ưu HWS (Boiler vs ASHP) + áp suất bơm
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
# [7/9] Nguồn từ: smart_buildings/policies/v9_pcnn_dpc/pcnn_model.py
# ==============================================================================

PCNN_U_DIM = 3
PCNN_C_DIM = 6
PCNN_HID_DIM = 8
PCNN_MAX_RESIDUAL = 0.35


def _softplus(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(arr))) + np.maximum(arr, 0.0)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-arr))


class PCNNThermalResidual:
    """Mạng PCNN thuần NumPy học phần dư phi tuyến của Kalman-6 mà giữ 100% dấu vật lý."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.V1 = np.asarray(weights["V1"], dtype=np.float64).reshape(PCNN_U_DIM, PCNN_HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(PCNN_HID_DIM)
        self.V2 = np.asarray(weights["V2"], dtype=np.float64).reshape(PCNN_HID_DIM, 1)
        self.alpha_raw = float(weights.get("alpha_raw", -40.0))

        self.W_c1 = np.asarray(weights["W_c1"], dtype=np.float64).reshape(PCNN_C_DIM, PCNN_HID_DIM)
        self.b_c1 = np.asarray(weights["b_c1"], dtype=np.float64).reshape(PCNN_HID_DIM)
        self.W_c2 = np.asarray(weights["W_c2"], dtype=np.float64).reshape(PCNN_HID_DIM, 1)
        self.b_c2 = np.asarray(weights["b_c2"], dtype=np.float64).reshape(1)

        self._refresh_cached()

    def _refresh_cached(self) -> None:
        """Tính trước trọng số dương `W1 = softplus(V1)`, `W2 = softplus(V2)` cho inference nhanh."""
        self.W1_pos = _softplus(self.V1)
        self.W2_pos = _softplus(self.V2)
        self.tanh_b1 = np.tanh(self.b1)
        self.alpha = 0.25 * float(_softplus(self.alpha_raw))
        self.is_zero = (
            self.alpha < 1e-9
            and float(np.max(np.abs(self.W_c2))) == 0.0
            and float(np.max(np.abs(self.b_c2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo mạng cho đầu ra bằng 0 tuyệt đối (tương đương 100% với Kalman-6 gốc)."""
        rng = np.random.default_rng(seed)
        return {
            "V1": rng.normal(-0.5, 0.3, size=(PCNN_U_DIM, PCNN_HID_DIM)).tolist(),
            "b1": np.zeros(PCNN_HID_DIM, dtype=np.float64).tolist(),
            "V2": rng.normal(-0.5, 0.3, size=(PCNN_HID_DIM, 1)).tolist(),
            "alpha_raw": -40.0,
            "W_c1": rng.normal(0.0, 0.25, size=(PCNN_C_DIM, PCNN_HID_DIM)).tolist(),
            "b_c1": np.zeros(PCNN_HID_DIM, dtype=np.float64).tolist(),
            "W_c2": np.zeros((PCNN_HID_DIM, 1), dtype=np.float64).tolist(),
            "b_c2": [0.0],
        }

    @staticmethod
    def init_trainable(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo với `alpha` nhỏ và nhánh context zero-init để gradient chảy ngay khi train."""
        w = PCNNThermalResidual.init_zero(seed=seed)
        w["alpha_raw"] = -2.2
        return w

    def to_dict(self) -> dict[str, Any]:
        """Xuất trọng số thành dict thuần JSON."""
        return {
            "V1": self.V1.tolist(),
            "b1": self.b1.tolist(),
            "V2": self.V2.tolist(),
            "alpha_raw": float(self.alpha_raw),
            "W_c1": self.W_c1.tolist(),
            "b_c1": self.b_c1.tolist(),
            "W_c2": self.W_c2.tolist(),
            "b_c2": self.b_c2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PCNNThermalResidual":
        return cls(data)

    def predict(self, u: Sequence[float] | np.ndarray, c: Sequence[float] | np.ndarray) -> float:
        """Dự đoán phần dư nhiệt (K/bước) cho 1 vùng tại 1 bước thời gian."""
        if self.is_zero:
            return 0.0
        u_arr = np.asarray(u, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.float64)
        h_m = np.tanh(u_arr @ self.W1_pos + self.b1) - self.tanh_b1
        f_mono = self.alpha * float((h_m @ self.W2_pos)[0])

        h_c = np.tanh(c_arr @ self.W_c1 + self.b_c1)
        f_dist = 0.25 * float(np.tanh((h_c @ self.W_c2 + self.b_c2)[0]))
        raw = f_mono + f_dist
        return min(max(raw, -PCNN_MAX_RESIDUAL), PCNN_MAX_RESIDUAL)

    def forward_batch(
        self, U: np.ndarray, C: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
        """Lan truyền xuôi theo batch `(N, 3)` và `(N, 6)`, trả về `(out, cache)`."""
        W1 = _softplus(self.V1)
        W2 = _softplus(self.V2)
        alpha = 0.25 * float(_softplus(self.alpha_raw))

        pre1 = U @ W1 + self.b1
        t_pre1 = np.tanh(pre1)
        t_b1 = np.tanh(self.b1)
        h_m = t_pre1 - t_b1
        z_m = (h_m @ W2)[:, 0]
        f_mono = alpha * z_m

        pre_c = C @ self.W_c1 + self.b_c1
        h_c = np.tanh(pre_c)
        pre_c2 = (h_c @ self.W_c2 + self.b_c2)[:, 0]
        t_c2 = np.tanh(pre_c2)
        f_dist = 0.25 * t_c2

        raw = f_mono + f_dist
        out = np.clip(raw, -PCNN_MAX_RESIDUAL, PCNN_MAX_RESIDUAL)
        cache: dict[str, Any] = {
            "U": U,
            "C": C,
            "W1": W1,
            "W2": W2,
            "alpha": alpha,
            "t_pre1": t_pre1,
            "t_b1": t_b1,
            "h_m": h_m,
            "z_m": z_m,
            "h_c": h_c,
            "t_c2": t_c2,
            "raw": raw,
        }
        return out, cache

    def backward_batch(
        self, d_out: np.ndarray, cache: Mapping[str, Any]
    ) -> dict[str, np.ndarray | float]:
        """Lan truyền ngược chính xác toàn bộ gradient theo các tham số không âm & context."""
        raw = cache["raw"]
        d_raw = d_out * ((raw > -PCNN_MAX_RESIDUAL) & (raw < PCNN_MAX_RESIDUAL))

        # Nhánh vật lý đơn điệu
        alpha = float(cache["alpha"])
        z_m = cache["z_m"]
        h_m = cache["h_m"]
        W2 = cache["W2"]
        t_pre1 = cache["t_pre1"]
        t_b1 = cache["t_b1"]
        U = cache["U"]

        d_alpha = float(np.sum(d_raw * z_m))
        d_alpha_raw = d_alpha * 0.25 * float(_sigmoid(self.alpha_raw))
        d_zm = (d_raw * alpha)[:, None]

        d_W2 = h_m.T @ d_zm
        d_V2 = d_W2 * _sigmoid(self.V2)
        d_hm = d_zm @ W2.T

        d_pre1 = d_hm * (1.0 - t_pre1 * t_pre1)
        d_b1 = np.sum(d_pre1 - d_hm * (1.0 - t_b1 * t_b1), axis=0)
        d_W1 = U.T @ d_pre1
        d_V1 = d_W1 * _sigmoid(self.V1)

        # Nhánh nhiễu ngữ cảnh
        h_c = cache["h_c"]
        t_c2 = cache["t_c2"]
        C = cache["C"]
        d_pre_c2 = (d_raw * 0.25 * (1.0 - t_c2 * t_c2))[:, None]
        d_W_c2 = h_c.T @ d_pre_c2
        d_b_c2 = np.sum(d_pre_c2, axis=0)
        d_hc = d_pre_c2 @ self.W_c2.T
        d_pre_c = d_hc * (1.0 - h_c * h_c)
        d_W_c1 = C.T @ d_pre_c
        d_b_c1 = np.sum(d_pre_c, axis=0)

        return {
            "V1": d_V1,
            "b1": d_b1,
            "V2": d_V2,
            "alpha_raw": d_alpha_raw,
            "W_c1": d_W_c1,
            "b_c1": d_b_c1,
            "W_c2": d_W_c2,
            "b_c2": d_b_c2,
        }


# ==============================================================================
# [8/9] Nguồn từ: smart_buildings/policies/v9_pcnn_dpc/dpc_controller.py
# ==============================================================================

DPC_IN_DIM = 10
DPC_HID_DIM = 12
DPC_OUT_DIM = 3
DPC_SCALES = np.array([0.06, 0.18, 0.08], dtype=np.float64)


class DPCControlHead:
    """Policy điều khiển nơ-ron tường minh bất biến kích thước tòa nhà (DPC)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(DPC_IN_DIM, DPC_HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(DPC_HID_DIM)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(DPC_HID_DIM, DPC_OUT_DIM)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(DPC_OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo 10->12->3 với lớp đầu ra bằng 0 tuyệt đối."""
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(DPC_IN_DIM, DPC_HID_DIM)).tolist(),
            "b1": np.zeros(DPC_HID_DIM, dtype=np.float64).tolist(),
            "W2": np.zeros((DPC_HID_DIM, DPC_OUT_DIM), dtype=np.float64).tolist(),
            "b2": np.zeros(DPC_OUT_DIM, dtype=np.float64).tolist(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Xuất trọng số thành dict JSON."""
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DPCControlHead":
        return cls(data)

    def predict(self, z_vec: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
        """Dự đoán `(d_m_lo, d_m_hi, d_gam)` cho 1 vùng tại bước hiện tại."""
        if self.is_zero:
            return 0.0, 0.0, 0.0
        z = np.asarray(z_vec, dtype=np.float64)
        h = np.tanh(z @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2) * DPC_SCALES
        return float(out[0]), float(out[1]), float(out[2])

    def forward_batch(self, Z: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Lan truyền xuôi batch `(N, 10) -> (N, 3)` kèm cache cho backprop DPC."""
        h = np.tanh(Z @ self.W1 + self.b1)
        t_out = np.tanh(h @ self.W2 + self.b2)
        out = t_out * DPC_SCALES
        return out, {"Z": Z, "h": h, "t_out": t_out}

    def backward_batch(
        self, d_out: np.ndarray, cache: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Lan truyền ngược chính xác gradient từ hàm loss H-step rollout về W1, b1, W2, b2."""
        t_out = cache["t_out"]
        h = cache["h"]
        Z = cache["Z"]

        d_pre2 = d_out * DPC_SCALES * (1.0 - t_out * t_out)
        d_W2 = h.T @ d_pre2
        d_b2 = np.sum(d_pre2, axis=0)
        d_h = d_pre2 @ self.W2.T
        d_pre1 = d_h * (1.0 - h * h)
        d_W1 = Z.T @ d_pre1
        d_b1 = np.sum(d_pre1, axis=0)
        d_Z = d_pre1 @ self.W1.T
        return {"W1": d_W1, "b1": d_b1, "W2": d_W2, "b2": d_b2, "dZ": d_Z}


# ==============================================================================
# [9/9] Nguồn từ: smart_buildings/policies/v9_pcnn_dpc/policy.py
# ==============================================================================

def load_v9_artifacts(path: Path | str) -> dict[str, Any]:
    """Đọc file JSON chứa trọng số `pcnn_weights`, `dpc_weights`, `w_pcnn`, `w_dpc`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class PCNNDPCPolicy(PaperEconomicMPCV8Policy):
    """Nhánh ML/DL kết hợp PCNN (Di Natale 2022) + DPC (Drgoňa 2021) trên nền v8."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        record_rollout: bool = False,
    ) -> None:
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, params=params)
        art = artifacts or {}
        self.pcnn = PCNNThermalResidual.from_dict(art.get("pcnn_weights"))
        self.dpc = DPCControlHead.from_dict(art.get("dpc_weights"))
        self.w_pcnn = float(art.get("w_pcnn", 1.0 if art.get("pcnn_weights") else 0.0))
        self.w_dpc = float(art.get("w_dpc", 1.0 if art.get("dpc_weights") else 0.0))

        self.oat_hist: list[float] = []
        self.record_rollout = bool(record_rollout)
        self.rollout_records: list[dict[str, Any]] = []
        self._pending_zone_obs: dict[str, dict[str, Any]] = {}

    def _build_pcnn_and_dpc_features(
        self,
        z: Any,
        t_hat: float,
        t_wall_k: float,
        t_slab_k: float,
        sigma_z: float,
        t_out: float,
        cm_f: float,
        hour: float,
        d_oat_step: float,
    ) -> tuple[list[float], list[float], list[float]]:
        """Tạo 3 vector đặc trưng chuẩn hóa cho PCNN (`u`, `c`) và DPC (`z_dpc`)."""
        hod_rad = 2.0 * math.pi * (hour / 24.0)
        sin_h, cos_h = math.sin(hod_rad), math.cos(hod_rad)
        since_open = hour - float(self.morning_start_hour)
        is_pre_open = (
            1.0
            if (float(self.morning_start_hour) - 0.50 <= hour < float(self.morning_start_hour))
            else 0.0
        )
        post_open_decay = (
            max(0.0, 1.0 - since_open / 0.50) if (cm_f > 0.5 and 0.0 <= since_open < 0.50) else 0.0
        )

        u = [
            (t_out - t_hat) / 20.0,
            (t_wall_k - t_hat) / 5.0,
            (t_slab_k - t_hat) / 5.0,
        ]
        c = [sin_h, cos_h, cm_f, is_pre_open, post_open_decay, d_oat_step]

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        h_idx = int(hour) % 24
        tou_now = (float(WEEKDAY_PRICE_CENTS_KWH[h_idx]) - 18.0) / 2.0
        tou_ahead_diff = (
            float(WEEKDAY_PRICE_CENTS_KWH[(h_idx + 2) % 24]) - float(WEEKDAY_PRICE_CENTS_KWH[h_idx])
        ) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 2.0, 0.0), 1.0)
        free_cool_avail = min(max((t_hat - t_out) / 10.0, -1.0), 1.0)

        z_dpc = [
            (t_hat - t_mid) / 2.0,
            u[0],
            u[1],
            u[2],
            sigma_z,
            float(z.theta[0]),
            tou_now,
            tou_ahead_diff,
            ttc_norm,
            free_cool_avail,
        ]
        return u, c, z_dpc

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động kết hợp V8 Physics + PCNN residual + DPC head."""
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params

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
        if len(self.oat_hist) >= 6:
            d_oat_step = (mean_oat - self.oat_hist[-6]) / 6.0
        elif len(self.oat_hist) >= 1:
            d_oat_step = (mean_oat - self.oat_hist[0]) / float(len(self.oat_hist))
        else:
            d_oat_step = 0.0
        self.oat_hist.append(mean_oat)
        if len(self.oat_hist) > 12:
            self.oat_hist.pop(0)

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_raw_t_obs: list[list[float]] = []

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
            raw_obs_list: list[float] = []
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
                raw_obs_list.append(t_obs)
                all_t_hat.append(st[0])

                # Ghi nhận dữ liệu huấn luyện (PCNN supervised target + DPC rollout context)
                if self.record_rollout and z.vav_id in self._pending_zone_obs:
                    prev = self._pending_zone_obs[z.vav_id]
                    ca_prev, t_sa_prev, q_rh_prev, on_prev = z.u_prev1
                    t_lin_1step = prev["t_free_lin"]
                    if on_prev:
                        b_kw = float(z.theta[0]) / 1000.0
                        t_lin_1step = (prev["t_obs"] + prev["lin_drift"] + b_kw * (ca_prev * t_sa_prev + q_rh_prev)) / (
                            1.0 + b_kw * ca_prev
                        )
                    prev["t_obs_next"] = t_obs
                    prev["t_lin_pred"] = t_lin_1step
                    self.rollout_records.append(prev)
            ahu_states.append(z_states)
            ahu_raw_t_obs.append(raw_obs_list)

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
        w_elec, w_gas = fuel_weights(hour, self.n_ahu)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        tts = float(self.morning_start_hour) - hour
        since_open = hour - float(self.morning_start_hour)
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)

        for ahu, z_states, raw_obs_list, t_out in zip(
            self.ahu_controllers, ahu_states, ahu_raw_t_obs, ahu_oats
        ):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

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
            gamma_h_list: list[float] = []
            gamma_c_list: list[float] = []

            for z, t_obs_now, (t_hat, t_wall_k, t_slab_k, sigma_z) in zip(
                ahu["zones"], raw_obs_list, z_states
            ):
                u_feat, c_feat, z_dpc = self._build_pcnn_and_dpc_features(
                    z, t_hat, t_wall_k, t_slab_k, sigma_z, t_out, cm_f, hour, d_oat_step
                )
                t_free_lin = z.predict_free_next(t_hat, t_wall_k, t_slab_k, t_out, cm_f)

                if self.record_rollout:
                    th = z.theta
                    lin_drift_obs = (
                        float(th[1]) * (float(z.t_wall_prev or t_obs_now) - t_obs_now)
                        + float(th[2]) * (float(z.t_slab_prev or t_obs_now) - t_obs_now)
                        + float(th[3]) * (t_out - t_obs_now)
                        + float(th[4])
                        + float(th[5]) * cm_f
                    )
                    self._pending_zone_obs[z.vav_id] = {
                        "u": u_feat,
                        "c": c_feat,
                        "z_dpc": z_dpc,
                        "t_obs": t_obs_now,
                        "t_wall": float(z.t_wall_prev or t_obs_now),
                        "t_slab": float(z.t_slab_prev or t_obs_now),
                        "t_free_lin": t_free_lin,
                        "lin_drift": lin_drift_obs,
                        "theta": [float(v) for v in th],
                        "t_out": t_out,
                        "cm_f": cm_f,
                        "hour": hour,
                        "regime": regime,
                        "comfort_lo": self.comfort_lo,
                        "comfort_hi": self.comfort_hi,
                        "w_elec": w_elec,
                        "w_gas": w_gas,
                    }

                t_free_next = t_free_lin
                if self.w_pcnn > 0.0 and not self.pcnn.is_zero:
                    t_free_next += self.w_pcnn * self.pcnn.predict(u_feat, c_feat)
                if regime == "occupied" and 0.0 <= since_open < 0.40 and t_hat > t_mid:
                    unlearned_ig = max(0.0, p["ig_drift_jump"] - float(z.theta[5]))
                    t_free_next += unlearned_ig * warm_gate * (1.0 - since_open / 0.40)

                if regime == "occupied":
                    dm_lo, dm_hi, d_gam = (
                        self.dpc.predict(z_dpc)
                        if (self.w_dpc > 0.0 and not self.dpc.is_zero)
                        else (0.0, 0.0, 0.0)
                    )
                    m_lo_z = min(
                        0.45, max(0.005, p["margin_lo_base"] + p["k_unc_margin"] * sigma_z + self.w_dpc * dm_lo)
                    )
                    m_hi_z = min(
                        0.55,
                        max(
                            0.005,
                            p["margin_hi_base"] + p["k_unc_margin"] * sigma_z + ig_cool_margin + self.w_dpc * dm_hi,
                        ),
                    )
                    t_lo_z = self.comfort_lo + m_lo_z
                    t_hi_z = self.comfort_hi - m_hi_z
                    if t_hi_z < t_lo_z + 0.30:
                        t_hi_z = t_lo_z + 0.30
                    gam_h = min(1.00, max(0.80, p["gamma_heat"] + self.w_dpc * d_gam))
                    gam_c = min(1.00, max(0.80, p["gamma_cool"] + self.w_dpc * d_gam))
                elif regime == "precond":
                    t_lo_z = max(
                        self.comfort_lo - p["unocc_heat_guard"],
                        self.comfort_lo + 0.06 + ig_heat_margin - p["precond_heat_rate"] * lead_hr,
                    )
                    t_hi_z = min(
                        self.comfort_hi + p["unocc_cool_guard"],
                        self.comfort_hi - 0.06 - ig_cool_margin + p["precond_cool_rate"] * lead_hr,
                    )
                    gam_h, gam_c = p["gamma_heat"], p["gamma_cool"]
                else:
                    t_lo_z = self.comfort_lo - p["unocc_heat_guard"]
                    t_hi_z = self.comfort_hi + p["unocc_cool_guard"]
                    gam_h, gam_c = p["gamma_heat"], p["gamma_cool"]

                t_hats.append(t_hat)
                t_free_nexts.append(t_free_next)
                t_lo_list.append(t_lo_z)
                t_hi_list.append(t_hi_z)
                gamma_h_list.append(gam_h)
                gamma_c_list.append(gam_c)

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
                for z, t_hat, tf, tl, thi, gh, gc in zip(
                    ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_h_list, gamma_c_list
                ):
                    if t_hat < tl:
                        z.int_k = min(1.5, max(0.0, z.int_k) + p["ki_zone"] * (tl - t_hat))
                    elif t_hat > thi:
                        z.int_k = max(-1.5, min(0.0, z.int_k) + p["ki_zone"] * (thi - t_hat))
                    else:
                        z.int_k *= 0.7

                    c_eff_z = 1000.0 / float(z.theta[0])
                    if tf < tl or t_hat < tl:
                        q_req = c_eff_z * max(0.0, gh * (tl - tf) + z.int_k)
                    elif tf > thi or t_hat > thi:
                        q_req = c_eff_z * min(0.0, gc * (thi - tf) + z.int_k)
                    else:
                        q_req = 0.0
                    q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)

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
# Trọng số PCNN + DPC nhúng sẵn & Bộ nạp Kaggle Input tự động
# ==============================================================================
_EMBEDDED_V9_ARTIFACTS: dict[str, Any] = {'schema_version': 'v9_pcnn_dpc_1.0', 'source': 'local_train_4_buildings', 'w_pcnn': 0.0, 'w_dpc': 1.0, 'pcnn_weights': {'V1': [[-0.4085848760736706, -0.8119952318721486, -0.27486464125806287, -0.21783058508263586, -1.085310556596151, -0.8906538520586954, -0.4616478790498144, -0.5948727777030747], [-0.5050403472512867, -0.755913178272074, -0.23618060754115144, -0.2666624193713155, -0.4801907907316352, -0.16182763790959015, -0.3597471973243863, -0.7577877388649714], [-0.38937476477525035, -0.7876647802486997, -0.23646490960781824, -0.5149777732958759, -0.5554587090635782, -0.7042788633211824, -0.13323759839779092, -0.5463588446206407]], 'b1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'V2': [[-0.6284983466489322], [-0.6056400651464688], [-0.3403072443339954], [-0.3903667806907765], [-0.3761802165212035], [-0.3707536990976352], [0.1424942802611383], [-0.6219245049153846]], 'alpha_raw': -40.0, 'W_c1': [[-0.12806068226788433, -0.20344318206196943, 0.1539948556438739, 0.2822430731802229, -0.028486864413718768, -0.210039119240632, -0.2061203039228099, 0.16264819695617527], [0.18581354280086057, 0.13578856707629874, -0.16637742682217357, 0.05804033076667994, 0.029171452285182056, 0.05467214918225324, 0.21785719448704746, 0.05589888719367057], [0.16972839076797372, 0.016894767372222865, 0.07227984967249604, 0.1578220564596351, -0.3642889549639166, -0.07991780408932533, -0.11759316357319888, -0.15971946206083548], [-0.06878556280667093, 0.37373532780859897, -0.2164577789233108, 0.2420695886478702, -0.4207174429039512, -0.08372125749644371, 0.0406882662762514, 0.14655558283981954], [0.17780664494821374, 0.1983368087999813, -0.0871812680621094, -0.11558794816614179, 0.21449397031428846, -0.04782608122040372, -0.31892158083448047, -0.28332180350087016], [-0.22986307150040283, 0.12429018601344101, 0.03560643401764131, 0.17262133851694206, -0.10681316158413356, 0.03963492276917856, 0.15639759849183418, -0.0773366349300596]], 'b_c1': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'W_c2': [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], 'b_c2': [0.0]}, 'dpc_weights': {'W1': [[0.03426003671885812, -0.31220554709849635, 0.23110157269835643, 0.31892000767968276, -0.5529017338214174, -0.288301195713349, -0.057928560996167965, -0.09375705053363943, 0.0078595368888311, -0.2654508634219484, 0.1639296773306855, 0.14042574018874465], [0.06730223133804931, 0.03634157614331588, 0.1549368438772195, -0.14982774638263957, -0.012818634535875468, -0.22619091034477576, 0.07508909809715526, -0.04331897990324658, 0.017780240920086558, -0.20841475175097776, 0.20702815255726176, -0.16193894584170562], [0.0023426797875081527, -0.010849172764483257, -0.09945359884672043, 0.56838691771638, 0.35483384873057044, -0.007783508982920103, 0.46000699428399505, -0.1132258045300602, -0.22982850537207872, -0.46751191206563397, 0.06411187401113545, 0.35936333810723553], [0.09446142872033392, -0.06625332803496414, -0.24413000528716305, 0.3082341695517833, 0.21849865916888217, 0.09853164078642451, -0.2056478911369616, 0.11994702628029784, -0.13347057923354066, 0.009964765077370465, 0.17783581177699004, 0.2353975803130205], [0.37871082196257017, 0.37704637208819014, -0.039090050179067255, -0.0500261738995737, -0.33072230247120676, -0.19834728096903187, 0.12453612760092522, -0.07724349785758093, -0.25107638279987066, 0.6165738858800082, -0.09696529231406842, 0.5000452996883132], [-0.7309829673149606, -0.368283617017401, 0.3048189699171142, 0.44644928955504376, -0.10023695029319954, 0.4884361545197248, -0.5395588342956766, 0.14660988367008032, 0.0012606059613430667, -0.22540468528481772, -0.5711859300620497, -0.18468163775114166], [-0.21158634412694255, 0.20176998074818103, -0.01451024414259531, 0.07419012684559394, -0.11127568239750353, -0.0062408425394315835, 0.228890739647505, -0.12459261155254789, 0.12268992535353516, -0.06679630419817485, -0.07557464297877511, -0.049964101384048644], [0.08037971593923103, 0.10547734446862796, -0.23557368392989048, 0.15348130422222933, 0.38144744955497883, -0.1378057578871845, 0.35004827512716463, -0.06749897109908003, -0.18198902955991483, 0.009991452942400721, -0.1087544466762155, -0.44467094362021187], [-0.26907102965120144, -0.15752097809995394, 0.154893723248796, -0.21970922960777345, -0.21085649788794666, 0.30430488355478125, -0.1078615156238938, 0.25484715811729086, -0.3273423717564916, 0.002653170783069092, -0.23063584541315438, 0.00503747127441163], [0.11472714159920643, -0.3195574745929237, 0.06925234156119624, 0.05039379306375405, -0.052234994405463454, -0.3421447695533478, 0.08692355655540568, -0.18146510356155224, 0.14157073033415882, -0.03686259598592502, 0.43158547365850125, -0.08110645384786629]], 'b1': [-0.12656831163519341, -0.09714356513619077, 0.13233648639324902, 0.17235017873607233, -0.15024621387820786, 0.11375493502881381, -0.17023747163504757, 0.13074005724033164, -0.1168412784780186, -0.08248993778617505, -0.10402879534326269, 0.03527680174952327], 'W2': [[-0.09360657217687991, -0.04135723179292334, -0.13017210975586663], [-0.16754895213305016, -0.08080232666600602, -0.13700475781307944], [0.30886899893827685, 0.03225903378775247, 0.14394902477328766], [-0.5934717394843609, 0.13651915964840233, 0.1273795231334041], [-0.3263682861708432, -0.010235731128070549, -0.12157237620694777], [-0.03130065067597645, 0.0006538226316162516, 0.14781790111412293], [-0.25755784604202075, -0.004178454500874527, -0.3231190368352438], [-0.2533240965280973, -0.04089620983239901, 0.16947980135775303], [0.6556321837592481, 0.049227322775481315, -0.11005616463735599], [-0.06328850962634797, -0.0980319616761356, -0.10810710695415648], [-0.08378470954443996, 0.00974105325336544, -0.14886067176197734], [-0.48854512112694803, -0.07580421000004202, -0.056223844806095276]], 'b2': [-0.005748748746685772, 0.04825755546653791, 0.1242338213000552]}, 'metrics': {'base_val_rmse': 0.06070284376555494, 'best_val_rmse': 0.06070284376555494, 'ood_monotonicity_violations': 0, 'grad_check_rel_err': 4.009534036189229e-05, 'base_val_rollout': 0.1577016598421982, 'best_val_rollout': 0.14325614840753279, 'holdout_sweep': {'0.0': 0.0021695983062260085, '0.25': 0.0021641672698693684, '0.5': 0.0021569876724861895, '0.75': 0.002152556742007366, '1.0': 0.002151445342968196}, 'n_train': 107525, 'n_val': 43125}}


def _discover_v9_artifacts() -> tuple[dict[str, Any], str]:
    env_p = os.environ.get("SB_V9_ARTIFACTS_PATH")
    if env_p and Path(env_p).is_file():
        obj = json.loads(Path(env_p).read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v9_"):
            return obj, f"env:{env_p}"
    k_dir = Path("/kaggle/input")
    if k_dir.is_dir():
        for cand in sorted(k_dir.rglob("trained_artifacts_v9_pcnn_dpc.json")):
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
                if str(obj.get("schema_version", "")).startswith("v9_"):
                    return obj, f"kaggle_input:{cand}"
            except (OSError, json.JSONDecodeError):
                pass
    return dict(_EMBEDDED_V9_ARTIFACTS), str(_EMBEDDED_V9_ARTIFACTS.get("source", "embedded"))


_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper Kaggle gọi bộ điều khiển PCNNDPCPolicy (PCNN + DPC trên nền v8)."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        artifacts, src = _discover_v9_artifacts()
        if not _LOGGED_ONCE:
            print(
                f"[TransferPolicy v9_pcnn_dpc] source={src} | w_pcnn={artifacts.get('w_pcnn')} "
                f"| w_dpc={artifacts.get('w_dpc')}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = PCNNDPCPolicy(building_meta_data, action_spec, artifacts=artifacts)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
