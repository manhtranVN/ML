"""Bộ điều phối chính của chính sách `EnergyOptimalMPCV10Policy` (`v10_energy_mpc`).

Trách nhiệm của module này:
- Tái sử dụng toàn bộ xương sống vật lý bất biến kích thước tòa nhà của `v8_paper_mpc`
  (Huber Kalman-6, `PlantIdentifier` Boiler vs ASHP, Holiday Gate, VAV/AHU/HWS).
- Tích hợp 4 cơ chế nhắm thẳng vào **98.5%–99.3% phần chi phí năng lượng + carbon**:
  1. **Cơ chế A (`hws_opt.py`):** Điều chỉnh sát tải nước nóng + xả nhiệt tồn dư bình Boiler cuối ngày.
  2. **Cơ chế B (`ahu_mpc.py`):** Tích lạnh gió tươi buổi sáng mở rộng (B1) + Pre-cool cơ học trước 12:00 TOU (B2).
  3. **Cơ chế C (`ahu_mpc.py`):** Điều biến xung AHU khi tỷ lệ gió rảnh cao (`f_idle >= pulse_idle_thr`).
  4. **Cơ chế D (`ahu_mpc.py` & `constants.py`):** Giá điện cuối tuần chính xác + cửa sổ KKT Terminal mở rộng.
"""

import math
from typing import Any, Mapping

import numpy as np

from .ahu_mpc import (
    maybe_apply_free_cooling_storage,
    maybe_apply_idle_pulse_modulation,
    maybe_apply_tou_precooling,
    plan_ahu_airside,
    relax_zone_loads_kkt_terminal,
    should_kkt_coast_terminal,
)
from .constants import (
    DEFAULT_V10_PARAMS,
    DESIGN_STATIC_PRESSURE_PA,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
    V10_PARAM_BOUNDS,
    find_bounds,
    fuel_weights,
    normalize_to_action,
    numeric_suffix,
)
from .hws_opt import (
    PlantIdentifier,
    estimate_zone_reheat_watts,
    optimize_hws_and_pump,
    solve_vav_commands,
)
from .schedule import ScheduleTracker, decode_time
from .thermal_id import ZoneThermalModel


class EnergyOptimalMPCV10Policy:
    """Bộ điều khiển Economic MPC tối ưu năng lượng & carbon (`v10_energy_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec

        p = dict(DEFAULT_V10_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V10_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        self.params = p

        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])

        temp_indices = list(building_meta_data["temp_indices"])
        pressure_indices = list(building_meta_data["pressure_indices"])
        water_indices = list(building_meta_data.get("water_indices", []))
        recirc_indices = list(building_meta_data.get("recirculation_indices", []))
        zone_action_indices = building_meta_data["zone_action_indices"]
        ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        field_names = list(building_meta_data["observation_field_names"])

        self.comfort_lo, self.comfort_hi = map(float, building_meta_data["comfort_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        if "sample_std" in zt_norm:
            self.zone_temp_std = float(zt_norm["sample_std"])
        else:
            self.zone_temp_std = math.sqrt(float(zt_norm.get("sample_variance", 25.0)))

        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.water_temp_bounds = find_bounds(act_norm, ("supply_water_temperature_setpoint",), (310.0, 350.0))
        self.water_dp_bounds = find_bounds(act_norm, ("differential_pressure_setpoint",), (0.0, 20.0))
        self.damper_bounds = find_bounds(act_norm, ("supply_air_damper_percentage_command",), (0.0, 1.0))
        self.reheat_bounds = find_bounds(act_norm, ("reheat_valve_percentage_command",), (0.0, 1.0))

        f2i = {name: i for i, name in enumerate(field_names)}
        self.hod_sin_idx = f2i.get("hod_sin_000", -1)
        self.hod_cos_idx = f2i.get("hod_cos_000", -1)
        self.dow_sin_idx = f2i.get("dow_sin_000", -1)
        self.dow_cos_idx = f2i.get("dow_cos_000", -1)
        self.hws_temp_sensor_idx = f2i.get("hws_supply_water_temperature_sensor", -1)
        self.hws_temp_sp_obs_idx = f2i.get("hws_supply_water_temperature_setpoint", -1)

        self.schedule = ScheduleTracker(
            morning_start_hour=self.morning_start_hour,
            evening_start_hour=self.evening_start_hour,
            comfort_now_idx=f2i.get("comfort_mode_now", -1),
            comfort_soon_idx=f2i.get("comfort_mode_soon", -1),
            num_occupants_idx=f2i.get("num_occupants", -1),
        )
        self.plant_id = PlantIdentifier()

        ahu_ids = sorted(ahu_zone_assignments.keys(), key=numeric_suffix)
        self.n_ahu = min(len(temp_indices), len(ahu_ids))

        self.water_temp_idx = water_indices[0] if water_indices else None
        self.water_pressure_idx = pressure_indices[-1] if len(pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1 if self.n_discrete > self.n_ahu else -1

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[ZoneThermalModel] = []
            for room in ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                zt_idx = f2i.get(f"{vav_id}_zone_air_temperature_sensor")
                if zt_idx is None:
                    continue
                act = zone_action_indices.get(vav_id, {})
                zones.append(
                    ZoneThermalModel(
                        {
                            "vav_id": vav_id,
                            "zt_idx": int(zt_idx),
                            "flow_sp_idx": int(f2i.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)),
                            "damper_idx": act.get("supply_air_damper_percentage_command"),
                            "reheat_idx": act.get("reheat_valve_percentage_command"),
                        }
                    )
                )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": temp_indices[i],
                    "pressure_idx": pressure_indices[i] if i < len(pressure_indices) else None,
                    "recirc_idx": recirc_indices[i] if i < len(recirc_indices) else None,
                    "run_discrete_idx": i if i < self.n_discrete else -1,
                    "oat_idx": f2i.get(f"ahs_{ahu_id}_outside_air_temperature_sensor", -1),
                    "flow_sensor_idx": f2i.get(f"ahs_{ahu_id}_supply_air_flowrate_sensor", -1),
                    "sat_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_supply_air_temperature_setpoint", "supply_air_temperature_setpoint"), (285.0, 305.0)
                    ),
                    "press_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_supply_air_static_pressure_setpoint", "supply_air_static_pressure_setpoint"), (0.0, 2000.0)
                    ),
                    "recirc_bounds": find_bounds(
                        act_norm, (f"{ahu_id}_recirculation_percentage_command", "recirculation_percentage_command"), (0.0, 1.0)
                    ),
                    "zones": zones,
                    "guard_active": False,
                    "last_v_dem": 0.0,
                    "observed_flow_ratio": 1.0,
                }
            )

        self.n_total_zones = sum(len(a["zones"]) for a in self.ahu_controllers)
        self.step_idx: int = 0

    def _denormalize_temp(self, norm_val: float, fallback: float) -> float:
        if not math.isfinite(norm_val):
            return fallback
        return norm_val * self.zone_temp_std + self.zone_temp_mean

    def _compute_zone_targets_and_loads(
        self,
        ahu: dict[str, Any],
        z_states: list[tuple[float, float, float, float]],
        t_out: float,
        cm_f: float,
        regime: str,
        lead_hr: float,
        hour: float,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
        """Tính mục tiêu biên `[t_lo_z, t_hi_z]`, `gamma_c_list` và phụ tải nhiệt `q_reqs`."""
        p = self.params
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tts = float(self.morning_start_hour) - hour
        since_open = hour - float(self.morning_start_hour)

        warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
        ig_cool_margin = 0.0
        ig_heat_margin = 0.0
        if regime == "precond" and 0.0 < tts <= 0.26:
            ig_cool_margin = p["ig_pre_cool"] * warm_gate
            ig_heat_margin = 0.15 if t_out < 285.0 else 0.0
        elif regime == "occupied" and 0.0 <= since_open < 0.40:
            ig_cool_margin = 0.50 * p["ig_pre_cool"] * warm_gate * (1.0 - since_open / 0.40)

        t_hats: list[float] = []
        t_free_nexts: list[float] = []
        t_lo_list: list[float] = []
        t_hi_list: list[float] = []
        gamma_c_list: list[float] = []

        for z, (t_hat, t_wall_k, t_slab_k, sigma_z) in zip(ahu["zones"], z_states):
            t_free_next = z.predict_free_next(t_hat, t_wall_k, t_slab_k, t_out, cm_f)
            if regime == "occupied" and 0.0 <= since_open < 0.40 and t_hat > t_mid:
                unlearned_ig = max(0.0, p["ig_drift_jump"] - float(z.theta[5]))
                t_free_next += unlearned_ig * warm_gate * (1.0 - since_open / 0.40)

            if regime == "occupied":
                m_lo_z = min(0.45, max(0.0, p["margin_lo_base"] + p["k_unc_margin"] * sigma_z))
                m_hi_z = min(0.55, max(0.0, p["margin_hi_base"] + p["k_unc_margin"] * sigma_z + ig_cool_margin))
                t_lo_z = self.comfort_lo + m_lo_z
                t_hi_z = self.comfort_hi - m_hi_z
            elif regime == "precond":
                t_lo_z = max(
                    self.comfort_lo - p["unocc_heat_guard"],
                    self.comfort_lo + 0.06 + ig_heat_margin - p["precond_heat_rate"] * lead_hr,
                )
                t_hi_z = min(
                    self.comfort_hi + p["unocc_cool_guard"],
                    self.comfort_hi - 0.06 - ig_cool_margin + p["precond_cool_rate"] * lead_hr,
                )
            else:
                t_lo_z = self.comfort_lo - p["unocc_heat_guard"]
                t_hi_z = self.comfort_hi + p["unocc_cool_guard"]

            t_hats.append(t_hat)
            t_free_nexts.append(t_free_next)
            t_lo_list.append(t_lo_z)
            t_hi_list.append(t_hi_z)
            gamma_c_list.append(p["gamma_cool"])

        q_reqs: list[float] = []
        if regime == "unoccupied":
            hyst = 0.8 if ahu["guard_active"] else 0.0
            for z, t_hat, tl, thi in zip(ahu["zones"], t_hats, t_lo_list, t_hi_list):
                z.int_k = 0.0
                c_eff_z = 1000.0 / float(z.theta[0])
                if t_hat < tl + hyst:
                    q_req = 0.70 * c_eff_z * (tl + hyst - t_hat)
                elif t_hat > thi - hyst:
                    q_req = 0.70 * c_eff_z * (thi - hyst - t_hat)
                else:
                    q_req = 0.0
                q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)
            ahu["guard_active"] = any(q != 0.0 for q in q_reqs)
        else:
            ahu["guard_active"] = False
            for z, t_hat, tf, tl, thi in zip(ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list):
                if t_hat < tl:
                    z.int_k = min(1.5, max(0.0, z.int_k) + p["ki_zone"] * (tl - t_hat))
                elif t_hat > thi:
                    z.int_k = max(-1.5, min(0.0, z.int_k) + p["ki_zone"] * (thi - t_hat))
                else:
                    z.int_k *= 0.7

                c_eff_z = 1000.0 / float(z.theta[0])
                if tf < tl or t_hat < tl:
                    q_req = c_eff_z * max(0.0, p["gamma_heat"] * (tl - tf) + z.int_k)
                elif tf > thi or t_hat > thi:
                    q_req = c_eff_z * min(0.0, p["gamma_cool"] * (thi - tf) + z.int_k)
                else:
                    q_req = 0.0
                q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)

        return t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc tại mỗi bước 5 phút."""
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw = self.schedule.detect_occupancy(
            obs, hour, dow, self.n_total_zones
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)
        t_w_sp_obs: float | None = None
        if self.hws_temp_sp_obs_idx >= 0:
            raw_sp = float(obs[self.hws_temp_sp_obs_idx])
            if math.isfinite(raw_sp):
                t_w_sp_obs = min(max(raw_sp, 285.0), 355.0)
        has_boiler_tank = self.plant_id.update(t_w_sensor, t_w_sp_obs)

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []

        for ahu in self.ahu_controllers:
            if ahu["flow_sensor_idx"] >= 0 and ahu["last_v_dem"] > 0.2:
                f_sens = float(obs[ahu["flow_sensor_idx"]])
                if math.isfinite(f_sens) and f_sens > 0.05:
                    ahu["observed_flow_ratio"] = min(1.0, max(0.25, f_sens / ahu["last_v_dem"]))

            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            ahu_oats.append(t_oa)

            z_states: list[tuple[float, float, float, float]] = []
            for z in ahu["zones"]:
                t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
                if z.flow_sp_idx >= 0:
                    raw_f = float(obs[z.flow_sp_idx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z.v_max = min(max(raw_f, 0.05), 10.0)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)

        regime, lead_hr = self.schedule.select_regime(
            is_occupied,
            comfort_soon,
            hour,
            dow,
            all_t_hat,
            self.comfort_lo,
            self.comfort_hi,
            p,
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, z_states, t_out in zip(self.ahu_controllers, ahu_states, ahu_oats):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"],
                    z_states,
                    q_reqs,
                    t_out,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"],
                ahu["sat_bounds"],
                ahu["press_bounds"],
                t_out,
                t_w_sensor,
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                q_reqs,
                self.comfort_lo,
                self.n_total_zones,
                w_elec,
                w_gas,
            )
            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    gamma_c_list,
                    sol,
                    hour,
                    dow,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["tou_precool_max_k"],
                    p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"],
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    p["gamma_heat"],
                    gamma_c_list,
                    sol,
                    hour,
                    self.evening_start_hour,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_gas,
                    p["pulse_max_k"],
                    p["pulse_idle_thr"],
                    kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied" and should_kkt_coast_terminal(
                ahu["zones"],
                z_states,
                t_out,
                t_w_sensor,
                t_lo_list,
                t_hi_list,
                q_reqs,
                t_mix,
                t_sa_actual,
                p_k,
                r_eff,
                hour,
                self.evening_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_gas,
                p["kkt_term_mult"],
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                continue

            if any(q > Q_NOISE_FLOOR_W for q in q_reqs):
                any_building_heat = True
                max_h_ahu = max((max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0)
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        sum_v_20 = 0.0
        q_rh_tot = 0.0
        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_and_pump(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            mean_oat,
            hour,
            self.evening_start_hour,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
        )
        self.plant_id.prev_tw_cmd = t_w_set

        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = (
                normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = (
                normalize_to_action(target_dp, *self.water_dp_bounds) if hws_on else -1.0
            )

        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(self.water_dp_bounds[1], 1e-6))

        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                ahu["last_v_dem"] = 0.0
                for z in ahu["zones"]:
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = -1.0
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = -1.0
                    z.record_action(0.0, 295.0, 0.0, False, 0.0)
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z.v_max * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu["last_v_dem"] = v_dem
            ahu_flow_ratio = float(ahu["observed_flow_ratio"])

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
