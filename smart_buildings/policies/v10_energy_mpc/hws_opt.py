"""Điều phối van VAV, tự nhận dạng Boiler vs ASHP, tối ưu bơm HWS và Cơ chế A (Xả bình cuối ngày).

Trách nhiệm của module này:
- `PlantIdentifier`: phân biệt online xem tòa nhà dùng **Boiler có bình chứa nhiệt**
  (`t_w_sensor` trễ sau `t_w_setpoint`) hay **ASHP bơm nhiệt điện** (`t_w_sensor == setpoint` tức thời).
- `solve_vav_commands`: tính `(d_z, v_z_20, ca_full)` cho từng vùng VAV và tổng nhiệt reheat.
- `optimize_hws_and_pump`:
  + Giữ nguyên nhánh an toàn cho **ASHP**.
  + Với **Boiler có bình chứa (`True`)**: áp dụng thu hoạch nhiệt tồn dư bình chứa như `v8`, đồng thời
    khi bật **Cơ chế A (`hws_drain_enable > 0.5`)**:
    (1) Chỉ nâng `t_w_set` vừa đủ đáp ứng tải (`hws_boiler_v_target`), tránh đốt quá mức lên 350 K.
    (2) Trong cửa sổ `hws_drain_horizon_hr` cuối ngày, so sánh năng lượng hữu ích còn trong bình
        với tổng nhiệt còn cần cho tới `18:55`: nếu bình đủ nhiệt, hạ setpoint về `lo_tw` (310 K)
        để tắt đầu đốt (`Q_burner = 0`), tận dụng toàn bộ nhiệt tồn dư trước khi sang đêm.
"""

import math
from typing import Any, Mapping, Sequence

from .constants import (
    AIR_CP_VOL,
    BOILER_TANK_CAP_JK,
    BOILER_UA_WK,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    MAX_DISCHARGE_TEMP_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    PUMP_EFF,
    PUMP_KV_MAX,
    Q_NOISE_FLOOR_W,
)
from .thermal_id import ZoneThermalModel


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
