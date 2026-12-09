"""Mô-đun vật lý `v19_unified_physics_mpc` (100% thuần Python/NumPy, không phụ thuộc PyTorch).

Kế thừa toàn bộ nền `v17` / `v18` và bổ sung 3 cải tiến vật lý có kiểm chứng:
1. Fix 1 (ở `policy.py`): Khôi phục bộ KKT terminal `v10` (`relax_zone_loads_kkt_terminal` &
   `should_kkt_coast_terminal`), gỡ hồi quy `+0.12%` từ M3 trên `fairbanks_1`.
2. Fix 2 (`plan_ahu_airside_v19`): Quét áp suất tĩnh kinh tế đối ngẫu cho chế độ làm mát thuần
   khi `occupied`, `p_req > p_floor + 10.0` và `max(t_hats) <= comfort_hi + 0.5`.
3. Fix 3 (`plan_unified_pulse_v19`):
   - Sưởi ấm (`t_out >= 273.0`): giữ nguyên `plan_mindamper_pulse_v18(..., max_cost_ratio=0.90)`.
   - Sưởi lạnh (`t_out < 273.0`): cho phép đa áp suất `p_pulse <= 1200 Pa`, `k_cycle in (2, 3, 4, 5)`,
     ngưỡng `max_cost_ratio = 0.94`.
   - Làm mát CHỈ KHI Chiller BẬT & trời nóng (`base_tsa < base_tm - 0.05` và
     `t_out > comfort_hi - 0.5`): thử `t_sa_p in (base_tsa, sat_lo)`, `k_cycle in (2, 3, 4, 5)`,
     `p_pulse <= 900 Pa`, ngưỡng `max_cost_ratio = 0.95`. Tuyệt đối không chạm chế độ free-cooling.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..v10_energy_mpc.ahu_mpc import _estimate_return_air_temp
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
from ..v17_ilc_physics_mpc.physics_v17 import compute_heat_static_pressure_v17, plan_ahu_airside_v17
from ..v18_multiday_physics_mpc.physics_v18 import _pulse_sensitivity_v18, plan_mindamper_pulse_v18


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
