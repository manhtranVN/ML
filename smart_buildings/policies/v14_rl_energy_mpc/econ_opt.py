"""Mô-đun tối ưu kinh tế năng lượng + carbon `v14_rl_energy_mpc` (M1–M4).

Bốn cơ chế tách biệt dựa trên kết quả kiểm toán `results/audit_v13_energy_carbon.json`:
- **M1 (`plan_ahu_airside_v14`):** Quét kinh tế 1D áp suất tĩnh AHU (cân bằng giữa quạt + thuế gió tươi 30% OA vùng rảnh vs phạt tiện nghi thiếu tải kiểu ASHRAE Guideline 36 Trim-and-Respond).
- **M2 (`should_eco_shutoff_ahu_v14`):** Công tắc tắt AHU kinh tế toàn thời gian có người (so trực tiếp chi phí điện/gas/OA bước đơn với mất mát năng suất thả trôi 1 bước).
- **M3 (`relax_zone_loads_kkt_v14`, `should_kkt_coast_v14`):** Cửa sổ KKT cuối ngày chính xác chi phí hâm gió lạnh `ca * (T_lo - T_sa)` + gió tươi OA vùng rảnh, có rào chắn độ lệch dự báo & điều biến theo tỷ lệ người ở lại `occ_frac`.
- **M4 (`compute_physics_precond_rates_v14`):** Tốc độ gia nhiệt/làm mát precond theo công suất nhiệt thực tế từng vùng từ `b_z = theta[0]` Kalman-6.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..v10_energy_mpc.ahu_mpc import (
    _estimate_return_air_temp,
    compute_heat_static_pressure,
)
from ..v10_energy_mpc.constants import (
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
from ..v10_energy_mpc.thermal_id import ZoneThermalModel

DEFAULT_V14_FLAGS: dict[str, float] = {
    "m1_econ_pressure": 0.0,
    "m1_prod_mult": 1.0,
    "m2_eco_shutoff": 0.0,
    "m2_eco_mult": 0.75,
    "m2_max_dev_k": 0.40,
    "m3_kkt_exact": 0.0,
    "m3_kkt_max_steps": 12.0,
    "m3_max_pred_dev_k": 0.85,
    "m4_phys_precond_heat": 0.0,
    "m4_phys_precond_cool": 0.0,
    "m4_max_heat_rate": 30.0,
    "m4_max_cool_rate": 30.0,
    "m4_cap_safety": 0.55,
}


def _shortfall(dev: float) -> float:
    """Tính tổn thất logistic 2 đoạn của simulator (`w = 5.0 K`)."""
    if dev <= 0.0:
        return 0.0
    if dev <= 5.0:
        return dev / 5.0
    return 1.0 + ((dev - 5.0) / 5.0) ** 2


def _eval_pressure_cost(
    zones: Sequence[ZoneThermalModel],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    t_ret: float,
    t_out: float,
    t_w_sensor: float,
    t_cap: float,
    t_mix: float,
    t_sa: float,
    r_eff: float,
    p_cand: float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    prod_mult: float,
    any_heat: bool,
) -> float:
    """Tính chi phí tổng 1 bước `[điện + gas (cộng OA vùng rảnh) + phạt thiếu tải]` tại áp suất `p_cand`."""
    fr = math.sqrt(max(p_cand, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
    inv_zones = 0.6 / max(n_total_zones, 1)
    v_tot = 0.0
    v_idle = 0.0
    q_gas = 0.0
    p_pen = 0.0

    for z, tf, tl, thi, q in zip(zones, t_free_nexts, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        b_kw = float(z.theta[0]) / 1000.0
        q_rh = 0.0

        if q < -Q_NOISE_FLOOR_W:
            dz = (
                min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa, 0.5), 1.0)))
                if thi > t_sa + 0.2
                else 1.0
            )
            ca_act = dz * ca_f
            t_end = (tf + b_kw * ca_act * t_sa) / (1.0 + b_kw * ca_act)
            if t_end > comfort_hi:
                p_pen += prod_mult * inv_zones * _shortfall(t_end - comfort_hi)
        elif q > Q_NOISE_FLOOR_W:
            if t_sa > tl + 0.5:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * (t_sa - tl), 1.0)))
            elif t_w_sensor > t_sa + 0.5 and t_cap > tl + 0.2:
                ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 0.0) / max(t_cap - t_sa, 0.5)
                d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_f, 1e-6)))
                q_tgt = min(q, (d_cap * ca_f) * max(t_cap - tl, 0.2))
                dz = min(
                    d_cap,
                    max(MIN_DAMPER, q_tgt / max(ca_f * max(t_cap - tl, 0.2), 1.0)),
                )
                q_rh = q_tgt + dz * ca_f * (tl - t_sa)
            else:
                dz = MIN_DAMPER
            ca_act = dz * ca_f
            t_end = (tf + b_kw * (ca_act * t_sa + q_rh)) / (1.0 + b_kw * ca_act)
            q_gas += q_rh
            if t_end < comfort_lo:
                p_pen += prod_mult * inv_zones * _shortfall(comfort_lo - t_end)
        else:
            dz = MIN_DAMPER
            ca_act = dz * ca_f
            t_end = (tf + b_kw * ca_act * t_sa) / (1.0 + b_kw * ca_act)
            if t_end < tl:
                if any_heat and t_sa < tf - 1.0 and t_w_sensor > t_sa + 1.0:
                    q_gas += (tl - t_end) * (1000.0 / float(z.theta[0]))
                elif t_end < comfort_lo:
                    p_pen += prod_mult * inv_zones * _shortfall(comfort_lo - t_end)
            v_idle += dz * z.v_max * fr

        v_tot += dz * z.v_max * fr

    # Thuế nhiệt gió tươi ngoài trời từ lưu lượng vùng rảnh (với sưởi làm tụt T_ret)
    if any_heat:
        q_gas += (1.0 - r_eff) * v_idle * AIR_CP_VOL * max(0.0, t_ret - t_out)

    elec_w = (
        v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa) / CHILLER_COP
        + v_tot * p_cand * (2.0 - r_eff) / FAN_EFF
    )
    return w_elec * elec_w + w_gas * q_gas + p_pen


def plan_ahu_airside_v14(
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
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    prod_mult: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    """M1: Tối ưu `(T_set, r_cmd, P_k)` cả sưởi lẫn làm mát tính đúng chi phí gió tươi OA vùng rảnh."""
    t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
    sat_lo, sat_hi = sat_bounds
    p_lo, p_hi = press_bounds
    p_floor = max(MIN_STATIC_PRESSURE_PA, p_lo)
    fr2 = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)

    need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
    need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

    if need_heat and not need_cool:
        r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
        r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
        t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
        t_sa_actual = min(t_mix, sat_hi)
        p_max = compute_heat_static_pressure(zones, t_lo_list, q_reqs, t_sa_actual, t_w_sensor, p_floor, p_hi)
        if p_max <= p_floor + 5.0:
            return sat_hi, r_cmd, r_eff, t_mix, t_sa_actual, p_max

        p_cands = sorted(
            {
                min(p_hi, max(p_floor, p_floor + frac * (p_max - p_floor)))
                for frac in (0.0, 0.25, 0.50, 0.75, 1.0)
            }
        )
        best_p = p_max
        best_c = 1e18
        for p_cand in p_cands:
            c = _eval_pressure_cost(
                zones, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                t_ret, t_out, t_w_sensor, t_cap, t_mix, t_sa_actual, r_eff,
                p_cand, comfort_lo, comfort_hi, n_total_zones,
                w_elec, w_gas, prod_mult, True,
            )
            if c < best_c:
                best_c = c
                best_p = p_cand
        return sat_hi, r_cmd, r_eff, t_mix, t_sa_actual, best_p

    mean_t_hi = sum(t_hi_list) / max(len(t_hi_list), 1)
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
        sat_lo, sat_lo + 1.25, sat_lo + 2.5, sat_lo + 3.75, sat_lo + 5.0,
        sat_lo + 6.5, sat_lo + 8.0, t_sa_needed_200, t_sa_safe,
        mean_t_hi - 1.5, mean_t_hi - 0.8,
    ):
        tcl = min(max(tc, sat_lo), sat_hi)
        cands.append((tcl, r_mech))
        if need_heat and r_mech < 0.7:
            cands.append((tcl, 1.0))

    best_cost = 1e18
    best_sol: tuple[float, float, float, float, float, float] | None = None
    for t_set, rc in cands:
        re = min(max(rc, 0.0), MAX_RECIRCULATION)
        tm = re * t_ret + (1.0 - re) * t_out
        tsa = min(tm, t_set)
        pcsq = 0.0
        for z, thi, q in zip(zones, t_hi_list, q_reqs):
            if q < -Q_NOISE_FLOOR_W and thi > tsa + 0.2:
                pcsq = max(
                    pcsq,
                    ((-q) / (AIR_CP_VOL * (thi - tsa)) / max(z.v_max, 0.05)) ** 2,
                )
        p_cool = min(max(DESIGN_STATIC_PRESSURE_PA * pcsq, p_floor), p_hi)
        pk_top = (
            max(p_cool, compute_heat_static_pressure(zones, t_lo_list, q_reqs, tsa, t_w_sensor, p_floor, p_hi))
            if need_heat
            else p_cool
        )
        p_list = (p_floor, 0.5 * (p_floor + pk_top), pk_top) if pk_top > p_floor + 20.0 else (pk_top,)
        for pk in p_list:
            c = _eval_pressure_cost(
                zones, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                t_ret, t_out, t_w_sensor, t_cap, tm, tsa, re,
                pk, comfort_lo, comfort_hi, n_total_zones,
                w_elec, w_gas, prod_mult, need_heat,
            )
            if c < best_cost:
                best_cost = c
                best_sol = (t_set, rc, re, tm, tsa, pk)

    assert best_sol is not None
    return best_sol


def should_eco_shutoff_ahu_v14(
    zones: Sequence[ZoneThermalModel],
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    t_out: float,
    t_w_sensor: float,
    t_mix: float,
    t_sa_actual: float,
    p_k: float,
    r_eff: float,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    eco_mult: float,
    max_dev_k: float,
) -> bool:
    """M2: Tắt hẳn AHU ở bước hiện tại nếu chi phí điện/gas/OA lớn hơn mất mát thả trôi 1 bước."""
    if eco_mult <= 0.0:
        return False
    max_dev = max((max(0.0, comfort_lo - tf, tf - comfort_hi) for tf in t_free_nexts), default=0.0)
    max_cur = max((max(0.0, comfort_lo - th, th - comfort_hi) for th in t_hats), default=0.0)
    if max(max_dev, max_cur) >= max_dev_k:
        return False

    inv_zones = 0.6 / max(n_total_zones, 1)
    j_prod_1step = sum(
        inv_zones * _shortfall(max(0.0, comfort_lo - tf, tf - comfort_hi))
        for tf in t_free_nexts
    )
    t_ret = _estimate_return_air_temp(zones, t_hats, q_reqs)
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    fr = math.sqrt(max(p_k, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
    v_tot = 0.0
    v_idle = 0.0
    q_gas = 0.0
    any_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)

    for z, tl, thi, q in zip(zones, t_lo_list, t_hi_list, q_reqs):
        ca_f = AIR_CP_VOL * z.v_max * fr
        if q < -Q_NOISE_FLOOR_W:
            dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
        elif q > Q_NOISE_FLOOR_W:
            if t_sa_actual > tl + 0.5:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * (t_sa_actual - tl), 1.0)))
            else:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.5), 1.0)))
                q_gas += q + dz * ca_f * max(0.0, tl - t_sa_actual)
        else:
            dz = MIN_DAMPER
            v_idle += dz * z.v_max * fr
        v_tot += dz * z.v_max * fr

    if any_heat:
        q_gas += (1.0 - r_eff) * v_idle * AIR_CP_VOL * max(0.0, t_ret - t_out)

    c_elec = (
        v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual) / CHILLER_COP
        + v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
    )
    c_ahu_step = w_elec * c_elec + w_gas * q_gas
    return j_prod_1step < eco_mult * c_ahu_step


def relax_zone_loads_kkt_v14(
    zones: Sequence[ZoneThermalModel],
    z_states: Sequence[tuple[float, float, float, float]],
    q_reqs: Sequence[float],
    t_out: float,
    t_w_sensor: float,
    hour: float,
    evening_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
    n_total_zones: int,
    w_elec: float,
    w_gas: float,
    occ_frac: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 12,
    max_pred_dev_k: float = 0.85,
) -> list[float]:
    """M3a: Nới lỏng tải cuối ngày chính xác chi phí hâm gió & tỷ lệ chiếm dụng `occ_frac`."""
    if kkt_term_mult <= 0.0:
        return list(q_reqs)
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= -1e-3 or hrem > kkt_max_steps / 12.0 + 0.02:
        return list(q_reqs)
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > kkt_max_steps:
        return list(q_reqs)

    inv_zones = 0.6 / max(n_total_zones, 1)
    occ_scale = min(1.0, max(0.55, 0.55 + 0.45 * occ_frac)) if (hour >= 15.0 and occ_frac < 0.90) else 1.0
    t_sa_est = 0.7 * comfort_lo + 0.3 * t_out
    t_cap = max(min(t_w_sensor, MAX_DISCHARGE_TEMP_K), comfort_lo + 2.0)
    rh_factor = max(1.0, (t_cap - t_sa_est) / max(t_cap - comfort_lo, 2.0))

    out: list[float] = []
    for z, st, q in zip(zones, z_states, q_reqs):
        if abs(q) <= Q_NOISE_FLOOR_W:
            out.append(0.0)
            continue
        t_hat, twk, tsk, _ = st
        j_prod = 0.0
        max_dev = 0.0
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > max_dev:
                max_dev = dev
            if dev > 0.0:
                j_prod += inv_zones * _shortfall(dev)

        if max_dev >= max_pred_dev_k:
            out.append(q)
            continue

        if q < 0.0:
            if t_out < t_hat - 2.0:
                marg_cost = w_elec * ((-q) / AIR_CP_VOL) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
            else:
                marg_cost = w_elec * (
                    (-q) / CHILLER_COP + ((-q) / (AIR_CP_VOL * 10.0)) * (MIN_STATIC_PRESSURE_PA / FAN_EFF)
                )
        else:
            marg_cost = w_gas * q * rh_factor

        if j_prod * occ_scale < steps_left * marg_cost * (0.85 * kkt_term_mult):
            out.append(0.0)
        else:
            out.append(q)
    return out


def should_kkt_coast_v14(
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
    occ_frac: float,
    kkt_term_mult: float,
    kkt_max_steps: int = 12,
    max_pred_dev_k: float = 0.85,
) -> bool:
    """M3b: Tắt hẳn AHU cuối ngày tính đủ thuế gió tươi OA vùng rảnh & kiểm soát lệch biên."""
    if kkt_term_mult <= 0.0:
        return False
    hrem = (float(evening_start_hour) - 1.0 / 12.0) - hour
    if hrem <= -1e-3 or hrem > kkt_max_steps / 12.0 + 0.02:
        return False
    steps_left = max(1, int(round(hrem * 12.0)) + 1)
    if steps_left > kkt_max_steps:
        return False

    inv_zones = 0.6 / max(n_total_zones, 1)
    j_prod_off = 0.0
    max_dev = 0.0
    for z, st in zip(zones, z_states):
        t_hat, twk, tsk, _ = st
        for tz in z.rollout_free_drift(t_hat, twk, tsk, t_out, 1.0, steps_left):
            dev = max(0.0, comfort_lo - tz, tz - comfort_hi)
            if dev > max_dev:
                max_dev = dev
            if dev > 0.0:
                j_prod_off += inv_zones * _shortfall(dev)
    if max_dev >= max_pred_dev_k:
        return False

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

    q_chill_e = (v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual)) / CHILLER_COP
    q_fan_e = v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
    step_fuel_cost = w_elec * (q_chill_e + q_fan_e) + w_gas * q_gas_est
    occ_scale = min(1.0, max(0.55, 0.55 + 0.45 * occ_frac)) if (hour >= 15.0 and occ_frac < 0.90) else 1.0
    return j_prod_off * occ_scale < steps_left * step_fuel_cost * min(1.80, kkt_term_mult)


def compute_physics_precond_rates_v14(
    zones: Sequence[ZoneThermalModel],
    t_out: float,
    t_w_sensor: float,
    sat_lo: float,
    comfort_lo: float,
    comfort_hi: float,
    base_heat_rate: float,
    base_cool_rate: float,
    max_heat_rate: float = 34.0,
    max_cool_rate: float = 30.0,
    cap_safety: float = 0.65,
    t_hats: Sequence[float] | None = None,
    t_free_nexts: Sequence[float] | None = None,
    ahu_flow_ratio: float = 1.0,
) -> tuple[list[float], list[float]]:
    """M4: Tính tốc độ gia nhiệt/làm mát precond theo `b_z` LCB & lưu lượng thực từng vùng."""
    fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
    flow_cap = min(1.0, max(0.25, float(ahu_flow_ratio)))
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
    t_sa_est = 0.7 * comfort_lo + 0.3 * t_out
    heat_rates: list[float] = []
    cool_rates: list[float] = []
    for z in zones:
        p00 = max(float(z.P[0, 0]), 0.0)
        if p00 > 0.10:
            heat_rates.append(base_heat_rate)
            cool_rates.append(base_cool_rate)
            continue
        b_lcb = max(0.05, float(z.theta[0]) - 0.5 * math.sqrt(p00))
        b_kw = b_lcb / 1000.0
        ca_pre = AIR_CP_VOL * z.v_max * fr_min * flow_cap
        q_cap_h = min(
            ca_pre * max(t_cap - comfort_lo, 5.0),
            DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_est, 10.0),
        )
        r_h = min(max_heat_rate, max(base_heat_rate, cap_safety * b_kw * q_cap_h * 12.0))
        q_cap_c = ca_pre * max(comfort_hi - sat_lo, 5.0)
        r_c = min(max_cool_rate, max(base_cool_rate, cap_safety * b_kw * q_cap_c * 12.0))
        heat_rates.append(r_h)
        cool_rates.append(r_c)
    return heat_rates, cool_rates
