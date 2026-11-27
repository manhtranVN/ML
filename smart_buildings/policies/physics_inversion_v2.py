"""Adaptive Physics-Inversion HVAC Control Policy (v2).

Combines online per-zone thermal capacitance & disturbance identification with
exact closed-form inversion of AHU/VAV/HWS physics:
1. Learns each zone's effective 5-minute thermal capacitance C_eff [W/K] and
   non-HVAC thermal drift online from observed step responses (`dq / d(dT)`),
   eliminating limit-cycle overshoot across heterogeneous rooms (~400..9,000 W/K).
2. Computes damped dead-beat required thermal power `q_req` per zone, keeping
   AHUs and HWS shut down when satisfied.
3. Solves closed-form AHU supply air temperature setpoint `t_set`, economizer
   breakeven recirculation `r_k`, and minimum feasible static pressure `P_k`
   (holding the 200 Pa floor whenever dampers/SAT can meet load).
4. Caps heating VAV dampers below coil saturation (`d_cap`) and accounts for
   308.15 K discharge air limit, preventing freezing-air coil flooding and
   wasteful reheat rebound.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np

# Physical constants matching smart_control/simulator/vav.py & constants.py
AIR_DENSITY = 1.2  # kg/m^3
AIR_HEAT_CAPACITY = 1006.0  # J/(kg*K)
AIR_CP_VOL = AIR_DENSITY * AIR_HEAT_CAPACITY  # 1207.2 W*s/(m^3*K)
# Default 0.108 m^3/h * sqrt(20 bar) / 3600 * 1000 * 4180 = 560.96 W/K
DEFAULT_C_W_MAX = 561.0

MIN_STATIC_PRESSURE_PA = 200.0
DESIGN_STATIC_PRESSURE_PA = 2000.0
ECON_K_PER_PA = 0.00322
MAX_RECIRCULATION = 0.7
MIN_DAMPER = 0.1
MAX_DISCHARGE_TEMP_K = 308.15

C_EFF_INIT = 1000.0
C_EFF_MIN = 400.0
C_EFF_MAX = 15000.0
Q_NOISE_FLOOR_W = 50.0


def _numeric_suffix(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


class PhysicsInversionPolicy:
    """Zero-shot generalizable adaptive physics-inversion HVAC controller (v2)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])

        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data.get("water_indices", []))
        self.recirculation_indices = list(
            building_meta_data.get("recirculation_indices", [])
        )
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        self.comfort_lo, self.comfort_hi = map(
            float, building_meta_data["comfort_temp_window"]
        )
        self.eco_lo, self.eco_hi = map(float, building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        # Zone temperature observation normalization
        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        if "sample_std" in zt_norm:
            self.zone_temp_std = float(zt_norm["sample_std"])
        else:
            self.zone_temp_std = math.sqrt(float(zt_norm.get("sample_variance", 25.0)))

        # Action normalization bounds lookup
        self.act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.water_temp_bounds = self._find_bounds(
            ("supply_water_temperature_setpoint",), (310.0, 350.0)
        )
        self.water_dp_bounds = self._find_bounds(
            ("differential_pressure_setpoint",), (0.0, 20.0)
        )
        self.damper_bounds = self._find_bounds(
            ("supply_air_damper_percentage_command",), (0.0, 1.0)
        )
        self.reheat_bounds = self._find_bounds(
            ("reheat_valve_percentage_command",), (0.0, 1.0)
        )

        # Common observation field indices
        field_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_now_idx = field_to_idx.get("comfort_mode_now", -1)
        self.comfort_soon_idx = field_to_idx.get("comfort_mode_soon", -1)
        self.num_occupants_idx = field_to_idx.get("num_occupants", -1)
        self.hod_sin_idx = field_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = field_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = field_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = field_to_idx.get("dow_cos_000", -1)
        self.hws_temp_sensor_idx = field_to_idx.get(
            "hws_supply_water_temperature_sensor", -1
        )

        # Build AHU and zone mappings with per-zone online sys-ID state
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1]
            if len(self.pressure_indices) > self.n_ahu
            else None
        )
        self.water_discrete_idx = (
            self.n_discrete - 1 if self.n_discrete > self.n_ahu else -1
        )

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[dict[str, Any]] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                zt_idx = field_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if zt_idx is None:
                    continue
                flow_sp_idx = field_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)
                act = self.zone_action_indices.get(vav_id, {})
                zones.append(
                    {
                        "vav_id": vav_id,
                        "zt_idx": int(zt_idx),
                        "flow_sp_idx": int(flow_sp_idx),
                        "damper_idx": act.get("supply_air_damper_percentage_command"),
                        "reheat_idx": act.get("reheat_valve_percentage_command"),
                        "v_max": 2.0,
                        # Online system ID state
                        "c_eff": C_EFF_INIT,
                        "dt_dist": 0.0,
                        "n_c_updates": 0,
                        "prev_t": None,
                        "prev_dt": None,
                        "prev_q": 0.0,
                        "prev_q2": 0.0,
                    }
                )

            sat_bounds = self._find_bounds(
                (f"{ahu_id}_supply_air_temperature_setpoint", "supply_air_temperature_setpoint"),
                (285.0, 305.0),
            )
            press_bounds = self._find_bounds(
                (f"{ahu_id}_supply_air_static_pressure_setpoint", "supply_air_static_pressure_setpoint"),
                (0.0, 2000.0),
            )
            recirc_bounds = self._find_bounds(
                (f"{ahu_id}_recirculation_percentage_command", "recirculation_percentage_command"),
                (0.0, 1.0),
            )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": (
                        self.pressure_indices[i] if i < len(self.pressure_indices) else None
                    ),
                    "recirc_idx": (
                        self.recirculation_indices[i]
                        if i < len(self.recirculation_indices)
                        else None
                    ),
                    "run_discrete_idx": i if i < self.n_discrete else -1,
                    "oat_idx": field_to_idx.get(
                        f"ahs_{ahu_id}_outside_air_temperature_sensor", -1
                    ),
                    "sat_bounds": sat_bounds,
                    "press_bounds": press_bounds,
                    "recirc_bounds": recirc_bounds,
                    "zones": zones,
                    "guard_active": False,
                }
            )

        # Online state for C-invariant occupancy detection
        self.min_occ_seen: float | None = None

    def _find_bounds(
        self, substrings: tuple[str, ...], default: tuple[float, float]
    ) -> tuple[float, float]:
        for substr in substrings:
            if substr in self.act_norm:
                entry = self.act_norm[substr]
                return (
                    float(entry.get("min_native_value", default[0])),
                    float(entry.get("max_native_value", default[1])),
                )
            for k, entry in self.act_norm.items():
                if substr in k:
                    return (
                        float(entry.get("min_native_value", default[0])),
                        float(entry.get("max_native_value", default[1])),
                    )
        return default

    @staticmethod
    def _normalize_to_action(value: float, lo: float, hi: float) -> float:
        span = hi - lo
        if span <= 1e-9:
            return 0.0
        norm = 2.0 * (value - lo) / span - 1.0
        if norm < -1.0:
            return -1.0
        if norm > 1.0:
            return 1.0
        return float(norm)

    @staticmethod
    def _cyclic_angle(sin_val: float, cos_val: float) -> float:
        angle = math.atan2(sin_val, cos_val)
        if angle < 0.0:
            angle += 2.0 * math.pi
        return angle

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        if self.hod_sin_idx >= 0 and self.hod_cos_idx >= 0:
            s = float(obs[self.hod_sin_idx])
            c = float(obs[self.hod_cos_idx])
            if math.isfinite(s) and math.isfinite(c):
                hour = 24.0 * self._cyclic_angle(s, c) / (2.0 * math.pi)
            else:
                hour = 12.0
        else:
            hour = 12.0

        if self.dow_sin_idx >= 0 and self.dow_cos_idx >= 0:
            s = float(obs[self.dow_sin_idx])
            c = float(obs[self.dow_cos_idx])
            if math.isfinite(s) and math.isfinite(c):
                dow = int(math.floor(7.0 * self._cyclic_angle(s, c) / (2.0 * math.pi))) % 7
            else:
                dow = 0
        else:
            dow = 0

        return hour, dow

    def _detect_occupancy(
        self, obs: np.ndarray, hour: float, dow: int
    ) -> tuple[bool, bool]:
        if self.comfort_now_idx >= 0 and math.isfinite(float(obs[self.comfort_now_idx])):
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            comfort_now = (dow < 5) and (
                self.morning_start_hour <= hour < self.evening_start_hour
            )

        if self.comfort_soon_idx >= 0 and math.isfinite(float(obs[self.comfort_soon_idx])):
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5
        else:
            comfort_soon = False

        has_occupants = False
        if self.num_occupants_idx >= 0:
            occ_val = float(obs[self.num_occupants_idx])
            if math.isfinite(occ_val):
                if self.min_occ_seen is None or occ_val < self.min_occ_seen:
                    self.min_occ_seen = occ_val
                has_occupants = occ_val > (self.min_occ_seen + 1e-4)

        is_occupied = comfort_now or has_occupants
        return is_occupied, comfort_soon

    def _denormalize_temp(self, norm_val: float, fallback: float) -> float:
        if not math.isfinite(norm_val):
            return fallback
        return norm_val * self.zone_temp_std + self.zone_temp_mean

    @staticmethod
    def _update_zone_sysid(z: dict[str, Any], tz: float) -> None:
        if z["prev_t"] is not None:
            dt_obs = tz - z["prev_t"]
            if z["prev_dt"] is not None:
                dq = z["prev_q"] - z["prev_q2"]
                ddt = dt_obs - z["prev_dt"]
                if abs(dq) >= 600.0 and (dq * ddt) > 0.0 and abs(ddt) >= 0.05:
                    c_meas = min(max(dq / ddt, C_EFF_MIN), C_EFF_MAX)
                    lr = 0.40 if z["n_c_updates"] < 5 else 0.15
                    z["c_eff"] = math.exp(
                        (1.0 - lr) * math.log(z["c_eff"]) + lr * math.log(c_meas)
                    )
                    z["n_c_updates"] += 1

            raw_dist = dt_obs - (z["prev_q"] / z["c_eff"])
            alpha_d = 0.45 if abs(z["prev_q"]) < 1.0 else 0.20
            z["dt_dist"] = min(
                max((1.0 - alpha_d) * z["dt_dist"] + alpha_d * raw_dist, -2.0), 2.0
            )
            z["prev_dt"] = dt_obs
        z["prev_t"] = tz

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        hour, dow = self._decode_time(obs)
        is_occupied, comfort_soon = self._detect_occupancy(obs, hour, dow)

        # Hot water temperature sensor (raw Kelvin)
        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)

        # Finite OAT average across AHUs
        oats: list[float] = []
        for ahu in self.ahu_controllers:
            if ahu["oat_idx"] >= 0:
                val = float(obs[ahu["oat_idx"]])
                if math.isfinite(val):
                    oats.append(val)
        mean_oat = float(np.mean(oats)) if oats else 295.0

        # Decode all zone temperatures, update V_max_z and online sys-ID
        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_zone_temps: list[float] = []
        ahu_zone_temps: list[list[float]] = []

        for ahu in self.ahu_controllers:
            ztemps: list[float] = []
            for z in ahu["zones"]:
                tz = self._denormalize_temp(float(obs[z["zt_idx"]]), fallback_temp)
                ztemps.append(tz)
                all_zone_temps.append(tz)
                self._update_zone_sysid(z, tz)

                fidx = z["flow_sp_idx"]
                if fidx >= 0:
                    raw_f = float(obs[fidx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z["v_max"] = min(max(raw_f, 0.05), 10.0)
            ahu_zone_temps.append(ztemps)

        time_to_start = float(self.morning_start_hour) - hour
        early_precond = False
        if (not is_occupied) and (not comfort_soon) and (dow < 5):
            if 1.0 < time_to_start <= 4.0 and all_zone_temps:
                worst_heat_gap = max(0.0, self.comfort_lo - min(all_zone_temps))
                worst_cool_gap = max(0.0, max(all_zone_temps) - self.comfort_hi)
                extra_hr = time_to_start - 1.0
                if worst_heat_gap > 1.8 * extra_hr or worst_cool_gap > 5.0 * extra_hr:
                    early_precond = True

        # Active regime window
        if is_occupied:
            t_lo = self.comfort_lo + 0.30
            t_hi = self.comfort_hi - 0.30
            regime = "occupied"
        elif comfort_soon:
            t_lo = self.comfort_lo + 0.15
            t_hi = self.comfort_hi - 0.15
            regime = "soon"
        elif early_precond:
            t_lo = self.comfort_lo + 0.05
            t_hi = self.comfort_hi - 0.05
            regime = "early"
        else:
            t_lo = self.comfort_lo - 10.0
            t_hi = self.comfort_hi + 8.0
            regime = "unoccupied"

        any_building_heat = False
        max_building_heat_err = 0.0

        # Pass 1: Compute per-zone Q_req and closed-form AHU setpoints (t_set, r_cmd, p_k)
        ahu_plans: list[dict[str, Any]] = []
        for ahu, ztemps in zip(self.ahu_controllers, ahu_zone_temps):
            if not ztemps:
                ahu_plans.append({"on": False})
                continue

            q_reqs: list[float] = []
            if regime == "unoccupied":
                lo_trig = t_lo + 0.8 if ahu["guard_active"] else t_lo
                hi_trig = t_hi - 0.8 if ahu["guard_active"] else t_hi
                for z, tz in zip(ahu["zones"], ztemps):
                    if tz < lo_trig:
                        q_req = 0.65 * z["c_eff"] * (lo_trig - tz)
                    elif tz > hi_trig:
                        q_req = 0.65 * z["c_eff"] * (hi_trig - tz)
                    else:
                        q_req = 0.0
                    if abs(q_req) <= Q_NOISE_FLOOR_W:
                        q_req = 0.0
                    q_reqs.append(q_req)
                ahu["guard_active"] = any(q != 0.0 for q in q_reqs)
            else:
                ahu["guard_active"] = False
                for z, tz in zip(ahu["zones"], ztemps):
                    t_pred = tz + 0.8 * z["dt_dist"]
                    if tz < t_lo or t_pred < t_lo:
                        q_req = z["c_eff"] * max(
                            0.0, 0.65 * (t_lo - tz) - 0.8 * z["dt_dist"]
                        )
                    elif tz > t_hi or t_pred > t_hi:
                        q_req = z["c_eff"] * min(
                            0.0, 0.65 * (t_hi - tz) - 0.8 * z["dt_dist"]
                        )
                    else:
                        q_req = 0.0
                    if abs(q_req) <= Q_NOISE_FLOOR_W:
                        q_req = 0.0
                    q_reqs.append(q_req)

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            if need_heat:
                any_building_heat = True
                max_h_ahu = max((max(0.0, t_lo - tz) for tz in ztemps), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            t_out = mean_oat
            if ahu["oat_idx"] >= 0:
                v = float(obs[ahu["oat_idx"]])
                if math.isfinite(v):
                    t_out = v
            t_ret = float(np.mean(ztemps))

            sat_lo, sat_hi = ahu["sat_bounds"]
            p_lo, p_hi = ahu["press_bounds"]
            p_floor = max(MIN_STATIC_PRESSURE_PA, p_lo)
            flow_ratio_200 = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)

            if need_cool and not need_heat:
                # Pure cooling: closed-form SAT, overcool guard, and economizer breakeven
                t_sa_needed_200 = min(
                    tz - (-q) / max(AIR_CP_VOL * z["v_max"] * flow_ratio_200, 1.0)
                    for z, tz, q in zip(ahu["zones"], ztemps, q_reqs)
                    if q < -Q_NOISE_FLOOR_W
                )
                t_safe_list: list[float] = []
                for z, tz, q in zip(ahu["zones"], ztemps, q_reqs):
                    if q >= -Q_NOISE_FLOOR_W:
                        ca_min_200 = AIR_CP_VOL * MIN_DAMPER * z["v_max"] * flow_ratio_200
                        allow_drop = max(
                            0.0, tz + 0.8 * z["dt_dist"] - (self.comfort_lo + 0.20)
                        )
                        t_safe_z = tz - (allow_drop * z["c_eff"]) / max(ca_min_200, 1.0)
                        t_safe_list.append(t_safe_z)
                t_sa_safe = (
                    max(sat_lo, min(t_hi - 1.2, max(t_safe_list)))
                    if t_safe_list
                    else sat_lo
                )

                if t_out > t_ret:
                    t_set = max(
                        sat_lo, min(t_hi - 1.0, min(t_sa_needed_200, t_sa_safe))
                    )
                    r_cmd = 1.0
                else:
                    t_cand = (
                        max(t_sa_needed_200, t_sa_safe)
                        if t_sa_needed_200 >= t_sa_safe
                        else t_sa_needed_200
                    )
                    t_set = max(sat_lo, min(t_hi - 1.0, t_cand))
                    if (t_ret - t_out) > p_floor * ECON_K_PER_PA:
                        denom = max(t_ret - t_out, 1e-3)
                        r_cmd = min(max((t_set - t_out) / denom, 0.0), 1.0)
                    else:
                        r_cmd = 1.0

                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)

                p_ratio_sq = 0.0
                for z, tz, q in zip(ahu["zones"], ztemps, q_reqs):
                    if q < -Q_NOISE_FLOOR_W:
                        v_req = (-q) / max(
                            AIR_CP_VOL * max(tz - t_sa_actual, 0.5), 1.0
                        )
                        p_ratio_sq = max(
                            p_ratio_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                        )
                p_k = min(max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi)

            elif need_heat and not need_cool:
                # Pure heating: keep chiller off, recirculate unless free outdoor heat
                t_set = sat_hi
                r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)

                p_k = p_floor
                if t_w_sensor > t_sa_actual + 0.5:
                    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
                    ca_sat = (
                        DEFAULT_C_W_MAX
                        * max(t_w_sensor - t_sa_actual, 0.0)
                        / max(t_cap - t_sa_actual, 0.5)
                    )
                    p_ratio_sq = 0.0
                    for z, tz, q in zip(ahu["zones"], ztemps, q_reqs):
                        if q > Q_NOISE_FLOOR_W:
                            if t_sa_actual > tz + 0.5:
                                v_req = q / (AIR_CP_VOL * (t_sa_actual - tz))
                            elif t_cap > tz + 0.2:
                                q_eff = min(q, ca_sat * (t_cap - tz))
                                v_req = q_eff / (AIR_CP_VOL * (t_cap - tz))
                            else:
                                v_req = 0.0
                            p_ratio_sq = max(
                                p_ratio_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                            )
                    p_k = min(
                        max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi
                    )

            else:
                # Mixed heating & cooling
                t_sa_needed_200 = min(
                    tz - (-q) / max(AIR_CP_VOL * z["v_max"] * flow_ratio_200, 1.0)
                    for z, tz, q in zip(ahu["zones"], ztemps, q_reqs)
                    if q < -Q_NOISE_FLOOR_W
                )
                t_set = max(sat_lo, min(t_hi - 1.2, t_sa_needed_200))
                if (t_ret - t_out) > p_floor * ECON_K_PER_PA and t_out < t_ret:
                    denom = max(t_ret - t_out, 1e-3)
                    r_cmd = min(max((t_set - t_out) / denom, 0.0), 1.0)
                else:
                    r_cmd = 1.0
                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)

                p_cool_sq = 0.0
                for z, tz, q in zip(ahu["zones"], ztemps, q_reqs):
                    if q < -Q_NOISE_FLOOR_W:
                        v_req = (-q) / max(
                            AIR_CP_VOL * max(tz - t_sa_actual, 0.5), 1.0
                        )
                        p_cool_sq = max(
                            p_cool_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                        )
                p_cool_req = min(
                    max(DESIGN_STATIC_PRESSURE_PA * p_cool_sq, p_floor), p_hi
                )

                p_heat_req = p_floor
                if t_w_sensor > t_sa_actual + 0.5:
                    t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
                    ca_sat = (
                        DEFAULT_C_W_MAX
                        * max(t_w_sensor - t_sa_actual, 0.0)
                        / max(t_cap - t_sa_actual, 0.5)
                    )
                    p_heat_sq = 0.0
                    for z, tz, q in zip(ahu["zones"], ztemps, q_reqs):
                        if q > Q_NOISE_FLOOR_W:
                            if t_sa_actual > tz + 0.5:
                                v_req = q / (AIR_CP_VOL * (t_sa_actual - tz))
                            elif t_cap > tz + 0.2:
                                q_eff = min(q, ca_sat * (t_cap - tz))
                                v_req = q_eff / (AIR_CP_VOL * (t_cap - tz))
                            else:
                                v_req = 0.0
                            p_heat_sq = max(
                                p_heat_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                            )
                    p_heat_req = min(
                        max(DESIGN_STATIC_PRESSURE_PA * p_heat_sq, p_floor), p_hi
                    )

                p_k = min(max(max(p_cool_req, p_heat_req), p_floor), p_hi)

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "ztemps": ztemps,
                }
            )

        # HWS boiler setpoint & shutdown
        if any_building_heat:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 1
            oat_frac = min(max((288.0 - mean_oat) / 30.0, 0.0), 1.0)
            err_frac = min(max(max_building_heat_err / 2.0, 0.0), 1.0)
            t_w_set = 318.0 + 32.0 * max(oat_frac, err_frac)
            if self.water_temp_idx is not None:
                lo, hi = self.water_temp_bounds
                continuous[self.water_temp_idx] = self._normalize_to_action(
                    t_w_set, lo, hi
                )
            if self.water_pressure_idx is not None:
                lo, hi = self.water_dp_bounds
                continuous[self.water_pressure_idx] = self._normalize_to_action(
                    hi, lo, hi
                )
        else:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        # Pass 2: Zone dampers, reheat valves, and exact prev_q bookkeeping
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds

        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                for z in ahu["zones"]:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = -1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = -1.0
                    z["prev_q2"] = z["prev_q"]
                    z["prev_q"] = 0.0
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1

            sat_lo, sat_hi = ahu["sat_bounds"]
            continuous[ahu["temp_idx"]] = self._normalize_to_action(
                plan["t_set"], sat_lo, sat_hi
            )
            if ahu["pressure_idx"] is not None:
                p_lo, p_hi = ahu["press_bounds"]
                continuous[ahu["pressure_idx"]] = self._normalize_to_action(
                    plan["p_k"], p_lo, p_hi
                )
            if ahu["recirc_idx"] is not None:
                r_lo, r_hi = ahu["recirc_bounds"]
                continuous[ahu["recirc_idx"]] = self._normalize_to_action(
                    plan["r_cmd"], r_lo, r_hi
                )

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]

            for z, tz, q_req in zip(ahu["zones"], plan["ztemps"], plan["q_reqs"]):
                ca_full = AIR_CP_VOL * z["v_max"] * flow_ratio
                d_z = MIN_DAMPER
                v_z = 0.0

                if q_req < -Q_NOISE_FLOOR_W:
                    # Cooling zone
                    d_z = min(
                        1.0,
                        max(
                            MIN_DAMPER,
                            (-q_req) / max(ca_full * max(tz - t_sa, 0.5), 1.0),
                        ),
                    )
                    v_z = 0.0
                elif q_req > Q_NOISE_FLOOR_W:
                    # Heating zone
                    if t_sa > tz + 0.5:
                        d_z = min(
                            1.0,
                            max(MIN_DAMPER, q_req / max(ca_full * (t_sa - tz), 1.0)),
                        )
                        v_z = 0.0
                    elif t_w_sensor > t_sa + 0.5 and t_cap > tz + 0.2:
                        ca_sat = (
                            DEFAULT_C_W_MAX
                            * max(t_w_sensor - t_sa, 0.0)
                            / max(t_cap - t_sa, 0.5)
                        )
                        d_cap = min(
                            1.0,
                            max(MIN_DAMPER, ca_sat / max(ca_full, 1e-6)),
                        )
                        q_max = (d_cap * ca_full) * (t_cap - tz)
                        q_target = min(q_req, q_max)
                        d_z = min(
                            d_cap,
                            max(
                                MIN_DAMPER,
                                q_target / max(ca_full * (t_cap - tz), 1.0),
                            ),
                        )
                        ca_act = d_z * ca_full
                        q_rh_need = q_target + ca_act * (tz - t_sa)
                        q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                        v_z = min(1.0, max(0.0, q_rh_need / q_rh_max))
                    else:
                        d_z = MIN_DAMPER
                        v_z = 0.0
                else:
                    # Neutral zone under active AHU: temper only if HWS ON and cold air threatens t_lo
                    d_z = MIN_DAMPER
                    v_z = 0.0
                    if any_building_heat and t_sa < tz - 1.0 and t_w_sensor > t_sa + 1.0:
                        ca_min = MIN_DAMPER * ca_full
                        t_after_min = (
                            tz + 0.8 * z["dt_dist"] + (ca_min * (t_sa - tz)) / z["c_eff"]
                        )
                        if t_after_min < t_lo:
                            q_temper = (t_lo - t_after_min) * z["c_eff"]
                            q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                            v_z = min(1.0, max(0.0, q_temper / q_rh_max))

                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = self._normalize_to_action(
                        d_z, d_lo, d_hi
                    )
                if z["reheat_idx"] is not None:
                    continuous[z["reheat_idx"]] = self._normalize_to_action(
                        v_z, rh_lo, rh_hi
                    )

                # Record exact predicted thermal power applied to zone
                ca_act = d_z * ca_full
                q_air = ca_act * (t_sa - tz)
                q_reheat = 0.0
                if any_building_heat and v_z > 0.0 and t_w_sensor > t_sa:
                    c_w = v_z * DEFAULT_C_W_MAX
                    eff = min(1.0, c_w / max(ca_act, 1e-6))
                    headroom = max(0.0, MAX_DISCHARGE_TEMP_K - t_sa)
                    eff = min(eff, headroom / (t_w_sensor - t_sa))
                    q_reheat = eff * ca_act * (t_w_sensor - t_sa)

                z["prev_q2"] = z["prev_q"]
                z["prev_q"] = q_air + q_reheat

        continuous = np.nan_to_num(
            continuous, nan=0.0, posinf=1.0, neginf=-1.0
        ).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
