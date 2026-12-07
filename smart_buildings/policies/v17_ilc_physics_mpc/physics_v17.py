"""Mô-đun vật lý `v17_ilc_physics_mpc` (thuần Python/NumPy, không phụ thuộc PyTorch).

Kế thừa và khắc phục 4 lỗi vật lý đã kiểm chứng trên `v16_adaptive_gnn_mpc`:
1. Fix A (`compute_heat_static_pressure_v17`, `solve_vav_commands_v17`):
   yêu cầu `t_sa_actual > max(t_lo_z, th) + 3.0` mới bật nhánh sưởi miễn phí bằng gió AHU,
   chặn bùng nổ áp suất quạt và thổi gió lạnh khi `t_sa` thấp hơn nhiệt độ phòng.
2. Fix B (`plan_ahu_airside_v17`):
   chỉ cho phép quét giảm áp suất tĩnh kinh tế khi mọi vùng đã đủ ấm (`min(t_hats) >= comfort_lo - 1.0`),
   tránh cắt `Q_rh` khi các phòng lớn đang đói nhiệt sáng sớm.
3. Fix D (`update_economic_ilc_v17`):
   Economic KKT-ILC tích lũy thiệt hại năng suất sáng sớm trên ngày đi làm thật (`seen_occ_today`),
   so sánh với chi phí gió tươi nửa giờ của AHU trước khi hạ `precond_heat_rate` / `precond_cool_rate`.
4. Fix E (`optimize_hws_v17`):
   đẩy `t_w_set = max(t_w_set, water_temp_bounds[1])` khi precond lạnh bão hòa (`max_v_20 >= 0.80`).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..v10_energy_mpc.ahu_mpc import _estimate_return_air_temp, plan_ahu_airside
from ..v10_energy_mpc.constants import (
    AIR_CP_VOL,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MAX_DISCHARGE_TEMP_K,
    MAX_RECIRCULATION,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from ..v16_adaptive_gnn_mpc.physics_v16 import optimize_hws_v16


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
