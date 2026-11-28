"""Tối ưu kinh tế AHU 1D, nới lỏng KKT từng vùng (Arroyo 2022) & Tích lạnh gió tươi buổi sáng (Drgoňa 2020).

Trách nhiệm của module này:
- Tối ưu 1D `(T_set, r_cmd, P_k)` tối thiểu hóa chi phí điện + gas + comfort penalty.
- **Tích lạnh gió tươi miễn phí buổi sáng (Drgoňa 2020):** Trước 11:45, nếu ngoài trời mát (`t_ret - t_out > 3.5 K`)
  và AHU chỉ cần làm mát, thử hạ nhẹ ngưỡng trên thêm tối đa `0.60 K` cho các vùng đang ấm lên —
  CHỈ chấp nhận nếu giữ được **Chiller tắt 100%** và hầu như không tăng áp suất quạt.
- **KKT Terminal Relaxation từng vùng (Arroyo 2022):** Trong <= 40 phút cuối trước `18:55`, kiểm tra từng vùng
  riêng lẻ (trước khi kiểm tra toàn AHU) xem tắt cấp nhiệt/làm mát cho vùng đó có rẻ hơn giữ chạy hay không.
"""

import math
from typing import Sequence

import numpy as np

from .constants import (
    AIR_CP_VOL,
    CHILLER_COP,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    ECON_K_PER_PA,
    FAN_EFF,
    MAX_DISCHARGE_TEMP_K,
    MAX_RECIRCULATION,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from .thermal_id import ZoneThermalModel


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
