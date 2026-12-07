"""Mô-đun vật lý cải tiến `v16_adaptive_gnn_mpc` (thuần Python/NumPy, không phụ thuộc PyTorch).

Bao gồm 4 cải tiến đã kiểm chứng trên simulator thật:
1. Bayesian Holiday Gate + Soft-Coast (`detect_occupancy_bayesian_v16`):
   loại bỏ lỗi tắt nhầm ngày làm việc ở tòa nhà 1 người/phòng (`fairbanks_7`, OOD `building_0502`),
   đồng thời giữ nguyên cắt nhanh ngày lễ thật (ví dụ `fairbanks_1` 2/1).
2. Nhánh Vật lý ASHP chính xác (`compute_ashp_cop_v16`, `effective_heat_weight_v16`):
   dùng `w_elec / COP(T_out)` và giữ `t_w_set = hi_tw` để tối thiểu hóa điện bơm.
3. Tối ưu kinh tế áp suất tĩnh chế độ sưởi (`plan_ahu_airside_v16`):
   chỉ chạy ở pha `occupied`, cân bằng công suất quạt `P^1.5`, tổn thất gió tươi `MIN_DAMPER`
   của các vùng rảnh và phạt năng suất tuyến tính.
4. Siết bơm HWS (`optimize_hws_v16`: `0.995` + `dp_floor = 0.005`) và Bù tải sáng Ngày 1
   (`apply_day1_morning_cooling_v16`) có cổng `unlearned_ig > 0.08`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..v10_energy_mpc.ahu_mpc import plan_ahu_airside
from ..v10_energy_mpc.constants import (
    AIR_CP_VOL,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MAX_DISCHARGE_TEMP_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from ..v12_physics_opt.opt_modules import optimize_hws_v12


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
