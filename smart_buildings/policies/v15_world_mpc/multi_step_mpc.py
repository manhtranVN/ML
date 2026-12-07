"""Bộ lập kế hoạch MPC đa bước trực tuyến kết hợp World Model + Kalman-6 LCB (`v15_world_mpc`).

Hai mô-đun ra quyết định dựa trên rollout đa bước:
1. `plan_multistep_precond`: mô phỏng tiến `K = 1..15` bước (tối đa 75 phút) từng vùng
   kèm tăng nhiệt độ bồn Boiler, dự báo OAT, công suất cuộn sưởi/làm lạnh thực với `b_lcb`
   và phần dư World Model (`wm_delta_1, wm_delta_6`), kèm cổng nhận dạng Kalman `P[0,0] <= 0.10`.
2. `should_multistep_coast`: đánh giá dừng AHU ở cuối ngày (KKT terminal) hoặc tiết kiệm
   theo chu kỳ rảnh thấp `H = 2` bước khi tải rảnh lớn (`idle_flow_frac >= 0.50`) dựa trên
   quỹ đạo thả trôi Kalman-6 + World Model.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..v10_energy_mpc.constants import (
    AIR_CP_VOL,
    CHILLER_COP,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MAX_DISCHARGE_TEMP_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from ..v10_energy_mpc.thermal_id import ZoneThermalModel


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
