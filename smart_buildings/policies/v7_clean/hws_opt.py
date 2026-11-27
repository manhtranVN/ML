"""Điều phối van VAV từng vùng, nhiệt độ nước nóng HWS và áp suất bơm động.

Trách nhiệm của module này:
- Tính độ mở damper gió `d_z` và độ mở van sưởi quy chiếu (tại 20 bar) `v_z_20` cho từng VAV zone,
  bao gồm sưởi bù khi có vùng khác cần sưởi mà gió cấp quá lạnh (tránh overcooling tại damper min 10%).
- Tối ưu nhiệt độ nước cấp HWS (`t_w_set`) an toàn cho cả **Boiler** lẫn **ASHP** (bơm nhiệt):
  giữ nền 310 K tiết kiệm tổn thất, chỉ tăng mượt khi tải vượt ngưỡng `hws_bump_v_thr = 0.65` hoặc sáng lạnh.
- Giảm áp suất bơm nước nóng `target_dp ~ v_max^2` và tự động mở to lại van reheat (`dp_scale`) để
  tiết kiệm điện bơm (tỷ lệ bậc ba theo áp suất) mà không làm hụt nhiệt lượng cấp.
"""

import math
from typing import Any, Mapping, Sequence

from .constants import (
    AIR_CP_VOL,
    DEFAULT_C_W_MAX,
    DESIGN_STATIC_PRESSURE_PA,
    MAX_DISCHARGE_TEMP_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
)
from .thermal_id import ZoneThermalModel


def solve_vav_commands(
    zones: Sequence[ZoneThermalModel],
    plan: Mapping[str, Any],
    t_w_sensor: float,
    any_building_heat: bool,
) -> tuple[list[tuple[float, float, float]], float]:
    """Tính `(d_z, v_z_20, ca_full)` cho các vùng của một AHU và trả về `max_v_20` của AHU đó."""
    p_eff = max(float(plan["p_k"]), MIN_STATIC_PRESSURE_PA)
    flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
    t_sa = float(plan["t_sa_actual"])
    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)

    z_cmds: list[tuple[float, float, float]] = []
    max_v_20 = 0.0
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
        elif any_building_heat and t_sa < t_free_next - 1.0 and t_w_sensor > t_sa + 1.0:
            # Sưởi bù nhẹ để gió cấp mát không kéo tụt nhiệt độ vùng đang giữ ẩm
            b_kw = float(z.theta[0]) / 1000.0
            ca_min = MIN_DAMPER * ca_full
            t_after_min = (t_free_next + b_kw * ca_min * t_sa) / (1.0 + b_kw * ca_min)
            if t_after_min < t_lo_z:
                q_temper = (t_lo_z - t_after_min) * (1000.0 / float(z.theta[0]))
                q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                v_z_20 = min(1.0, max(0.0, q_temper / q_rh_max))

        if v_z_20 > max_v_20:
            max_v_20 = v_z_20
        z_cmds.append((d_z, v_z_20, ca_full))

    return z_cmds, max_v_20


def optimize_hws_and_pump(
    any_building_heat: bool,
    max_v_20: float,
    max_building_heat_err: float,
    regime: str,
    mean_oat: float,
    water_temp_bounds: tuple[float, float],
    water_dp_bounds: tuple[float, float],
    hws_bump_v_thr: float,
) -> tuple[bool, float, float, float]:
    """Tính `(hws_on, t_w_set, target_dp, dp_scale)` an toàn cho cả Boiler lẫn ASHP."""
    lo_tw, hi_tw = water_temp_bounds
    lo_dp, hi_dp = water_dp_bounds
    if not (any_building_heat and max_v_20 > 1e-4):
        return False, lo_tw, lo_dp, 1.0

    if regime == "precond" and max_building_heat_err > 1.5 and mean_oat < 285.0:
        t_w_set = min(hi_tw, 338.0)
    elif max_v_20 > hws_bump_v_thr or max_building_heat_err > 0.8:
        frac = min(
            1.0,
            max(
                (max_v_20 - max(0.25, hws_bump_v_thr - 0.05)) / max(0.95 - hws_bump_v_thr, 0.10),
                max_building_heat_err / 2.5,
            ),
        )
        t_w_set = lo_tw + (hi_tw - lo_tw) * frac
    else:
        t_w_set = lo_tw

    dp_floor = min(hi_dp, max(lo_dp, 0.15))
    target_dp = min(hi_dp, max(dp_floor, hi_dp * (max_v_20 / 0.96) ** 2))
    dp_scale = math.sqrt(max(hi_dp, 1e-6) / max(target_dp, 1e-6))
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
