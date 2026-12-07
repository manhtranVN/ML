"""Mô-đun vật lý `v18_multiday_physics_mpc` (100% thuần Python/NumPy, không phụ thuộc PyTorch).

Bổ sung 3 cụm vật lý đã được ablate độc lập trên simulator thật:
1. `sim_zone_warmup_prod_v18` & `eval_ahu_multiday_coldsoak_v18`:
   Mô phỏng warm-up RC (có chặn sai số trôi `d_0_eff in [-0.08, 0.05]`) để quyết định thời điểm đánh thức
   kinh tế tối ưu sau kỳ nghỉ dài ngày lạnh sâu (`steps_since_occ >= 320`, `bldg_med_gap_k >= 15.5 K`,
   `t_out < 256 K`), giữ mượt tới 06:00 với áp suất tĩnh trần `500 Pa`.
2. `plan_mindamper_pulse_v18`:
   Nạp xung đồng bộ & nghỉ (`Charge-and-Coast`) khóa chặt tại `p_floor + 5 Pa` khi tỷ lệ gió rảnh
   `MIN_DAMPER` cao ở chế độ sưởi thuần (`t_out < comfort_lo - 5.0`, `ratio < max_cost_ratio`).
3. `relax_zone_loads_kkt_v18` & `should_kkt_coast_terminal_v18`:
   Khắc phục lỗi lệch `+1` bước `steps_left` lúc `18:50` (`hrem = 1/12 -> steps_left = 1`),
   đồng thời tính đủ gas hâm phòng rảnh và hệ số enthalpy gió tươi trong quyết định KKT cuối ngày.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..v10_energy_mpc.constants import (
    AIR_CP_VOL,
    CHILLER_COP,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MAX_DISCHARGE_TEMP_K,
    MAX_RECIRCULATION,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from ..v17_ilc_physics_mpc.physics_v17 import plan_ahu_airside_v17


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
