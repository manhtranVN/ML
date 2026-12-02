"""Tối ưu HWS/Boiler an toàn ngày lễ & ngày dịu mát (`v12_physics_opt`).

Tái sử dụng hằng số từ `v10_energy_mpc`, khắc phục 2 điểm thất thoát từ audit simulator thật:
1. Holiday Boiler Charging Gate: không nạp nóng bình Boiler cho cả ngày dài trước khi có người thật (`not seen_occ_today`).
2. Mild-Weather Horizon Cap: giới hạn chân trời nạp bình (`mean_oat < 285.0`) để tránh tồn dư nước nóng cuối buổi ở ngày dịu mát (`denver_7`, `atlanta_2`).
"""

from __future__ import annotations

import math
from typing import Mapping

from ..v10_energy_mpc.constants import (
    BOILER_TANK_CAP_JK,
    BOILER_UA_WK,
    PUMP_EFF,
    PUMP_KV_MAX,
)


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
