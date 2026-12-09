"""Bộ điều phối chính `UnifiedPhysicsMPCV19Policy` (`v19_unified_physics_mpc`, thuần NumPy).

Kế thừa `MultidayPhysicsMPCV18Policy` (`v18_multiday_physics_mpc`), giữ nguyên toàn bộ bộ nhận dạng
& trọng số `wm16` / `gnn_policy` + M1 (Cold-Soak KKT & ILC Guard) + M4 (Regime-Aware Cooling),
đồng thời áp dụng 3 nâng cấp vật lý đã kiểm chứng:
1. Fix 1 (M3 Revert): Khôi phục `relax_zone_loads_kkt_terminal` & `should_kkt_coast_terminal`
   (`v10`/`v17`), gỡ hoàn toàn hồi quy `+0.12%` trên `fairbanks_1`.
2. Fix 2 (`plan_ahu_airside_v19`): Quét giảm áp suất tĩnh kinh tế đối ngẫu cho chế độ làm mát thuần.
3. Fix 3 (`plan_unified_pulse_v19`): Thống nhất nạp xung & nghỉ (Charge-and-Coast) cho cả
   sưởi ấm (`v18`), sưởi lạnh đa áp suất (`t_out < 273 K`), và làm mát Chiller-ON trời nóng.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ..v10_energy_mpc.ahu_mpc import (
    maybe_apply_free_cooling_storage,
    relax_zone_loads_kkt_terminal,
    should_kkt_coast_terminal,
)
from ..v10_energy_mpc.constants import (
    DESIGN_STATIC_PRESSURE_PA,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
    fuel_weights,
    normalize_to_action,
)
from ..v10_energy_mpc.hws_opt import estimate_zone_reheat_watts
from ..v10_energy_mpc.schedule import decode_time
from ..v16_adaptive_gnn_mpc.physics_v16 import (
    apply_day1_morning_cooling_v16,
    detect_occupancy_bayesian_v16,
    effective_heat_weight_v16,
)
from ..v16_adaptive_gnn_mpc.world_model_v16 import build_wm16_zone_features
from ..v17_ilc_physics_mpc.physics_v17 import (
    optimize_hws_v17,
    solve_vav_commands_v17,
    update_economic_ilc_v17,
)
from ..v18_multiday_physics_mpc.physics_v18 import eval_ahu_multiday_coldsoak_v18
from ..v18_multiday_physics_mpc.policy import (
    DEFAULT_V18_PARAMS,
    V18_PARAM_BOUNDS,
    MultidayPhysicsMPCV18Policy,
)
from .physics_v19 import plan_ahu_airside_v19, plan_unified_pulse_v19

DEFAULT_V19_PARAMS: dict[str, float] = {
    **DEFAULT_V18_PARAMS,
    "v19_heat_pulse_cold_ratio": 0.94,
    "v19_heat_pulse_cold_p_cap_pa": 1200.0,
    "v19_cool_pulse_ratio": 0.95,
    "v19_cool_pulse_p_cap_pa": 900.0,
}

V19_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V18_PARAM_BOUNDS,
    "v19_heat_pulse_cold_ratio": (0.85, 0.98),
    "v19_heat_pulse_cold_p_cap_pa": (250.0, 1500.0),
    "v19_cool_pulse_ratio": (0.85, 0.98),
    "v19_cool_pulse_p_cap_pa": (250.0, 1500.0),
}


class UnifiedPhysicsMPCV19Policy(MultidayPhysicsMPCV18Policy):
    """Bộ điều khiển Vật lý Thống nhất `v19` (M3 Revert + Cooling P-Sweep + Unified Charge-and-Coast)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        merged_params = dict(DEFAULT_V19_PARAMS)
        if params:
            merged_params.update({k: float(v) for k, v in params.items()})
        super().__init__(
            building_meta_data,
            action_spec,
            params=merged_params,
            artifacts=artifacts,
            collect_traces=collect_traces,
        )
        for k in (
            "v19_heat_pulse_cold_ratio",
            "v19_heat_pulse_cold_p_cap_pa",
            "v19_cool_pulse_ratio",
            "v19_cool_pulse_p_cap_pa",
        ):
            self.params[k] = float(merged_params[k])

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw, self.peak_occ_seen, in_holiday_soft_coast = (
            detect_occupancy_bayesian_v16(
                self.schedule, obs, hour, dow, self.n_total_zones, self.peak_occ_seen
            )
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0

        if is_occupied and self.schedule.seen_occ_today:
            self._steps_since_occ = 0
        else:
            self._steps_since_occ += 1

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
        if has_boiler_tank is True:
            self._confirmed_boiler = True
        elif self._confirmed_boiler:
            has_boiler_tank = True
            self.plant_id.has_boiler_tank = True

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
            if self._prev_pred_obs and z.vav_id in self._prev_pred_obs:
                self._last_innovs[z.vav_id] = min(max(t_obs - self._prev_pred_obs[z.vav_id], -2.0), 2.0)
            if z.flow_sp_idx >= 0:
                raw_f = float(obs[z.flow_sp_idx])
                if math.isfinite(raw_f) and raw_f > 0.01:
                    z.v_max = min(max(raw_f, 0.05), 10.0)

        day_id = self.step_idx // 288
        if dow != self._cs_dow or (self._cs_last_hr >= 0.0 and hour < self._cs_last_hr - 12.0):
            self._cs_dow = dow
            self._day_was_multiday_cs = False
            if dow != 0:
                self._ahu_cs_latched = [False] * len(self.ahu_controllers)
        self._cs_last_hr = hour
        if is_occupied:
            self._ahu_cs_latched = [False] * len(self.ahu_controllers)

        bldg_med_gap_k = (self.comfort_lo - float(np.median(list(t_obs_map.values())))) if t_obs_map else 0.0
        cs_med_gap_thr = float(p["v18_cs_med_gap_k"])
        cs_oat_max = float(p["v18_cs_oat_max_k"])
        is_multiday_unocc = (self._steps_since_occ >= 320) and (self.step_idx >= 320)
        if is_multiday_unocc and (dow < 5 and hour < 6.0) and bldg_med_gap_k >= cs_med_gap_thr and mean_oat < cs_oat_max:
            self._day_was_multiday_cs = True

        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)
        default_r_heat = float(p["precond_heat_rate"])
        default_r_cool = float(p["precond_cool_rate"])
        if not self._day_was_multiday_cs:
            update_economic_ilc_v17(
                self.ahu_controllers,
                self.zone_list_global,
                t_obs_map,
                self.comfort_lo,
                self.comfort_hi,
                self.n_total_zones,
                mean_oat,
                w_elec,
                w_heat,
                comfort_mode_raw,
                self.schedule.seen_occ_today,
                self.schedule.cm_steps_today,
                self.step_idx,
                day_id,
                self._ilc_state,
                default_r_heat,
                default_r_cool,
            )

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []
        max_req_hr = 0.0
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
            z_nbr_list: list[float] = []
            for z in ahu["zones"]:
                t_obs = t_obs_map[z.vav_id]
                t_nbr = self._compute_nbr_temp(z, t_obs_map, t_obs)
                st = z.update_and_predict(
                    self.step_idx, t_obs, t_oa, cm_f, t_nbr_now=t_nbr, huber_clip=p["huber_innov_clip"]
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
                rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                req_z = max(
                    max(0.0, self.comfort_lo + 0.08 - st[0]) / max(rh_z, 0.5),
                    max(0.0, st[0] - (self.comfort_hi - 0.08)) / max(rc_z, 0.5),
                )
                if req_z > max_req_hr:
                    max_req_hr = req_z
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

        tts_raw = float(self.morning_start_hour) - hour
        is_pre_weekday = (dow < 5 and 0.0 < tts_raw <= 6.0) or (dow == 6 and hour >= 23.0)
        tts_eff = tts_raw if tts_raw > 0.0 else (tts_raw + 24.0)
        steps_to_open = max(0, int(round(tts_eff * 12.0)))

        ahu_cs_wake: list[bool] = []
        ahu_cs_flags: list[list[bool]] = []
        any_ahu_cs_wake = False
        for ahu_i, (ahu, z_states, t_oa) in enumerate(zip(self.ahu_controllers, ahu_states, ahu_oats)):
            if (not is_occupied) and is_pre_weekday and is_multiday_unocc and 1 <= steps_to_open <= 54:
                wake, fl = eval_ahu_multiday_coldsoak_v18(
                    ahu["zones"],
                    z_states,
                    t_oa,
                    t_w_sensor,
                    has_boiler_tank,
                    self.comfort_lo,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    steps_to_open,
                    already_latched=self._ahu_cs_latched[ahu_i],
                    bldg_med_gap_k=bldg_med_gap_k,
                    med_gap_k=cs_med_gap_thr,
                    oat_max_k=cs_oat_max,
                )
                if wake:
                    self._ahu_cs_latched[ahu_i] = True
            else:
                wake, fl = False, [False] * len(ahu["zones"])
            ahu_cs_wake.append(wake)
            ahu_cs_flags.append(fl)
            if wake:
                any_ahu_cs_wake = True
        if any_ahu_cs_wake and dow < 5 and hour < 6.0:
            self._day_was_multiday_cs = True

        tts = tts_raw
        lag_hr = float(p["precond_lag_hr"])
        any_ilc_active = any(v < default_r_heat - 0.1 for v in self._ilc_r_heat.values()) or any(
            v < default_r_cool - 0.1 for v in self._ilc_r_cool.values()
        )
        max_lead = 3.25 if any_ilc_active else float(p["precond_max_lead_hr"])
        if is_occupied:
            base_regime, lead_hr = "occupied", 0.0
        elif comfort_soon:
            base_regime, lead_hr = "precond", max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
        elif dow < 5 and 1.0 < tts <= max_lead and max_req_hr > (max(1.0, tts - lag_hr) if any_ilc_active else 1.0):
            base_regime, lead_hr = "precond", max(0.0, tts - lag_hr)
        else:
            base_regime, lead_hr = "unoccupied", 0.0
        regime = "precond" if (base_regime == "unoccupied" and any_ahu_cs_wake) else base_regime

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            self.alpha_v16_wm_drift > 0.0
            and mean_oat > 277.5
            and not self.wm16.is_zero
            and regime in ("occupied", "precond")
        )
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        h_global = np.zeros((len(self.zone_list_global), 8), dtype=np.float64)

        rc_hot = float(p["v18_rc_hot"])
        rc_free = float(p["v18_rc_free"])
        ahu_preplans: list[dict[str, Any]] = []
        for ahu_i, (ahu, z_states, z_nbr_list, t_out) in enumerate(
            zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats)
        ):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue
            ahu_regime = "precond" if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else base_regime
            ahu_lead = max(0.0, tts_eff - lag_hr) if (base_regime == "unoccupied" and ahu_cs_wake[ahu_i]) else lead_hr

            orig_rc = p["precond_cool_rate"]
            if ahu_regime == "precond":
                if t_out < self.comfort_hi - 2.5:
                    p["precond_cool_rate"] = rc_free
                elif t_out > self.comfort_hi - 0.5:
                    p["precond_cool_rate"] = rc_hot
            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, ahu_regime, ahu_lead, hour
            )
            p["precond_cool_rate"] = orig_rc

            if ahu_regime == "precond":
                warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                ig_cool_m = (p["ig_pre_cool"] * warm_gate) if (0.0 < tts_eff <= 0.26) else 0.0
                for zi, z in enumerate(ahu["zones"]):
                    rh_z, rc_z = self._ilc_r_heat[z.vav_id], self._ilc_r_cool[z.vav_id]
                    is_c_window = use_c_precond and t_out < 285.0 and 0.0 < tts_eff <= 0.26
                    if ahu_cs_wake[ahu_i] and ahu_cs_flags[ahu_i][zi]:
                        t_lo_list[zi] = max(t_lo_list[zi], self.comfort_lo + 0.06)
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                            q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr
                    elif rh_z < default_r_heat - 0.1 or rc_z < default_r_cool - 0.1 or is_c_window:
                        ig_h = 0.0 if is_c_window else (0.15 if (0.0 < tts_eff <= 0.26 and t_out < 285.0) else 0.0)
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - rh_z * ahu_lead,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_cool_m + rc_z * ahu_lead,
                        )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        if tf < t_lo_list[zi] or t_hats[zi] < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or t_hats[zi] > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_wm and ahu_regime in ("occupied", "precond"):
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if self.alpha_v16_wm_drift > 0.0 and wm_warm_gate > 0.0 and not self.wm16.is_zero:
                    deltas = self.wm16.predict_batch(x_wm_ahu)
                    eff_alpha_wm = self.alpha_v16_wm_drift * wm_warm_gate
                    for zi, (z, th) in enumerate(zip(ahu["zones"], t_hats)):
                        tf = t_free_nexts[zi] + eff_alpha_wm * float(deltas[zi])
                        t_free_nexts[zi] = tf
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            for z in ahu["zones"]:
                ca1, t_sa1, q_rh1, on1 = z.u_prev1
                b_kw = float(z.theta[0]) / 1000.0
                to_z = t_obs_map[z.vav_id]
                q1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                tf_obs = z.predict_free_next(to_z, z.t_wall_prev, z.t_slab_prev, t_out, cm_f)
                self._prev_pred_obs[z.vav_id] = tf_obs + b_kw * 1000.0 * q1_kw

            if need_cool_gnn:
                x_ahu = np.empty((len(ahu["zones"]), 12), dtype=np.float64)
                for zi, (z, st, tf, tl, thi, tnb) in enumerate(
                    zip(ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
                ):
                    th_z, _, _, sig_z = st
                    x_ahu[zi] = [
                        min(max((th_z - t_mid) / 2.0, -3.0), 3.0),
                        min(max((tf - tl) / 2.0, -3.0), 3.0),
                        min(max((thi - tf) / 2.0, -3.0), 3.0),
                        sig_z,
                        z.ext_wall_ratio,
                        math.log(max(z.area_m2, 1.0)) / 4.0,
                        min(max((tnb - th_z) / 2.0, -3.0), 3.0),
                        min(max(float(z.theta[3]) * 20.0, 0.0), 3.0),
                        min(max(float(z.theta[0]), 0.0), 2.5),
                        min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
                        cm_f,
                        tou_now,
                    ]
                h_ahu = self.gnn_policy.zone_encoder.encode(x_ahu)
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None
            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "ahu_regime": ahu_regime,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        cs_p_cap = float(p["v18_cs_p_cap_pa"])
        mild_heat_ratio = float(p["v18_pulse_ratio_thr"])
        cold_heat_ratio = float(p["v19_heat_pulse_cold_ratio"])
        cold_heat_p_cap = float(p["v19_heat_pulse_cold_p_cap_pa"])
        hot_cool_ratio = float(p["v19_cool_pulse_ratio"])
        hot_cool_p_cap = float(p["v19_cool_pulse_p_cap_pa"])

        for ahu_i, (ahu, pre) in enumerate(zip(self.ahu_controllers, ahu_preplans)):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                self._ahu_coast_rem[ahu_i] = 0
                continue
            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]
            ahu_regime = pre["ahu_regime"]

            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                n_a = len(ahu["zones"])
                m_nbr_ahu = np.empty((n_a, 8), dtype=np.float64)
                for zi, z in enumerate(ahu["zones"]):
                    if z.nbr_weights:
                        acc = np.zeros(8, dtype=np.float64)
                        wsum = 0.0
                        for nb_id, wij in z.nbr_weights.items():
                            g_idx = self._vav_to_global_idx.get(nb_id)
                            if g_idx is not None:
                                acc += wij * h_global[g_idx]
                                wsum += wij
                        m_nbr_ahu[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
                    else:
                        m_nbr_ahu[zi] = h_ahu[zi]
                pool_bc = np.broadcast_to(np.mean(h_ahu, axis=0)[:4], (n_a, 4))
                z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
                d_zones = np.tanh(self.gnn_policy.zone_head.forward_raw(z_in)) * 0.20
                for zi, z in enumerate(ahu["zones"]):
                    d_hi = self.alpha_v16_cool_gnn * warm_gnn_gate * float(d_zones[zi, 1])
                    t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                    if q_reqs[zi] <= 0.0:
                        tf, th = t_free_nexts[zi], t_hats[zi]
                        c_eff_z = 1000.0 / float(z.theta[0])
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            apply_day1_morning_cooling_v16(
                ahu["zones"],
                t_hats,
                t_free_nexts,
                t_lo_list,
                t_hi_list,
                gamma_c_list,
                q_reqs,
                t_out,
                ahu_regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
            )
            # Fix 1: dùng bộ KKT terminal chuẩn `v10` để giữ nguyên -0.12% trên `fairbanks_1`
            if ahu_regime == "occupied":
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
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            if ahu_regime != "occupied":
                self._ahu_coast_rem[ahu_i] = 0
            elif self._ahu_coast_rem[ahu_i] > 0:
                safe = all(
                    (
                        tf >= self.comfort_lo + 0.03
                        and th >= self.comfort_lo + 0.03
                        and tf <= self.comfort_hi - 0.03
                        and th <= self.comfort_hi - 0.03
                    )
                    for th, tf in zip(t_hats, t_free_nexts)
                )
                if safe:
                    self._ahu_coast_rem[ahu_i] -= 1
                    ahu_plans.append({"on": False})
                    continue
                self._ahu_coast_rem[ahu_i] = 0

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            # Fix 2: kế hoạch AHU với quét áp suất tĩnh kinh tế đối ngẫu cho làm mát thuần
            sol = plan_ahu_airside_v19(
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
                self.comfort_hi,
                self.n_total_zones,
                w_elec,
                w_heat,
                ahu_regime,
                in_holiday_soft_coast,
            )
            if ahu_cs_wake[ahu_i] and steps_to_open > 4 and sol[5] > cs_p_cap:
                sol = (sol[0], sol[1], sol[2], sol[3], sol[4], cs_p_cap)

            if ahu_regime == "occupied":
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
                    w_heat,
                    p["free_cool_shift_max_k"],
                    p["free_cool_oat_gap_k"],
                )

            # Fix 3: nạp xung thống nhất (sưởi nhẹ + sưởi lạnh đa áp suất + làm mát Chiller-ON nóng)
            hrem = (float(self.evening_start_hour) - 1.0 / 12.0) - hour
            if (
                ahu_regime == "occupied"
                and self.step_idx > 24
                and hrem > kkt_steps / 12.0 + 0.15
                and not in_holiday_soft_coast
            ):
                p_res = plan_unified_pulse_v19(
                    ahu["zones"],
                    z_states,
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    gamma_c_list,
                    q_reqs,
                    sol,
                    ahu["sat_bounds"],
                    ahu["press_bounds"],
                    t_out,
                    t_w_sensor,
                    self.comfort_lo,
                    self.comfort_hi,
                    self.n_total_zones,
                    w_elec,
                    w_heat,
                    p["gamma_heat"],
                    ahu_regime,
                    mild_heat_ratio=mild_heat_ratio,
                    cold_heat_ratio=cold_heat_ratio,
                    cold_heat_p_cap_pa=cold_heat_p_cap,
                    hot_cool_ratio=hot_cool_ratio,
                    hot_cool_p_cap_pa=hot_cool_p_cap,
                )
                if p_res is not None:
                    sol, t_lo_list, t_hi_list, q_reqs, c_rem = p_res
                    self._ahu_coast_rem[ahu_i] = c_rem

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol
            if ahu_regime == "occupied" and should_kkt_coast_terminal(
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
                w_heat,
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
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands_v17(ahu["zones"], plan, t_w_sensor, any_building_heat)
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v17(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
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
            in_holiday_soft_coast,
        )
        self.plant_id.prev_tw_cmd = t_w_set
        if self.water_discrete_idx >= 0:
            discrete[self.water_discrete_idx] = 1 if hws_on else 0
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = normalize_to_action(t_w_set, *self.water_temp_bounds) if hws_on else -1.0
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
        continuous = np.clip(np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
