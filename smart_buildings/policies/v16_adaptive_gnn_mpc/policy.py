"""Bộ điều phối chính `AdaptiveGNNMPCV16Policy` (`v16_adaptive_gnn_mpc`, thuần NumPy).

Kế thừa `GNNRLMPCV13Policy` (`v13_gnn_rl_mpc` / `v12_physics_opt`), hợp nhất:
1. 4 mô-đun vật lý chuẩn xác (`physics_v16.py`):
   - Bayesian Holiday Gate + Soft-Coast (`peak_occ_seen`) bảo vệ tòa nhà 1 người/phòng.
   - Nhánh vật lý ASHP chính xác (`w_elec / COP(T_out)`, `t_w_set = hi_tw`).
   - Quét áp suất tĩnh kinh tế pha `occupied` khi sưởi (`plan_ahu_airside_v16`).
   - Siết bơm HWS (`0.995`, `dp_floor = 0.005`) + Bù tải sáng Ngày 1 (`apply_day1_morning_cooling_v16`).
2. Mô hình thế giới phần dư 1-bước (`SpatialResidualWM1Step` trong `world_model_v16.py`)
   cộng trực tiếp vào `t_free_nexts` theo đúng pha 1 bước.
3. GNN biên làm mát từ `v13` đã sửa 2 lỗi (rào thời tiết ấm `t_out > 291 K` + giữ `gamma_c_list`).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ..v10_energy_mpc.ahu_mpc import (
    maybe_apply_free_cooling_storage,
    maybe_apply_idle_pulse_modulation,
    maybe_apply_tou_precooling,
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
from ..v10_energy_mpc.hws_opt import estimate_zone_reheat_watts, solve_vav_commands
from ..v10_energy_mpc.schedule import decode_time
from ..v12_physics_opt.policy import DEFAULT_V12_PARAMS, V12_PARAM_BOUNDS
from ..v13_gnn_rl_mpc.policy import GNNRLMPCV13Policy
from .physics_v16 import (
    apply_day1_morning_cooling_v16,
    detect_occupancy_bayesian_v16,
    effective_heat_weight_v16,
    optimize_hws_v16,
    plan_ahu_airside_v16,
)
from .world_model_v16 import SpatialResidualWM1Step, build_wm16_zone_features

DEFAULT_V16_PARAMS: dict[str, float] = {
    **DEFAULT_V12_PARAMS,
    "precond_cool_rate": 12.0,
    "hws_dp_floor": 0.005,
}

V16_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **V12_PARAM_BOUNDS,
    "precond_cool_rate": (6.0, 26.0),
    "hws_dp_floor": (0.002, 0.30),
}


class AdaptiveGNNMPCV16Policy(GNNRLMPCV13Policy):
    """Bộ điều khiển Adaptive Physics + 1-Step Spatial World Model + Cooling GNN (`v16`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=None, artifacts=artifacts)
        art = artifacts or {}

        p = dict(DEFAULT_V16_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V16_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        if "precond_cool_rate" in art and art["precond_cool_rate"] is not None:
            lo, hi = V16_PARAM_BOUNDS["precond_cool_rate"]
            p["precond_cool_rate"] = min(max(float(art["precond_cool_rate"]), lo), hi)
        if "hws_dp_floor" in art and art["hws_dp_floor"] is not None:
            lo, hi = V16_PARAM_BOUNDS["hws_dp_floor"]
            p["hws_dp_floor"] = min(max(float(art["hws_dp_floor"]), lo), hi)
        self.params = p

        self.wm16 = SpatialResidualWM1Step.from_dict(art.get("v16_world_model"))
        self.alpha_v16_wm_drift = float(art.get("alpha_v16_wm_drift", 0.0))
        if "alpha_v16_cool_gnn" in art and art["alpha_v16_cool_gnn"] is not None:
            self.alpha_v16_cool_gnn = float(art["alpha_v16_cool_gnn"])
        else:
            self.alpha_v16_cool_gnn = float(self.alpha_zone_cool)

        self.peak_occ_seen: float = 0.0
        self._confirmed_boiler: bool = False
        self._last_innovs: dict[str, float] = {}
        self._prev_pred_obs: dict[str, float] = {}
        self.trace_records: list[dict[str, Any]] | None = [] if collect_traces else None

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        p = self.params
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5
        collecting = self.trace_records is not None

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

        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_nbrs: list[list[float]] = []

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
                    self.step_idx,
                    t_obs,
                    t_oa,
                    cm_f,
                    t_nbr_now=t_nbr,
                    huber_clip=p["huber_innov_clip"],
                )
                z_states.append(st)
                z_nbr_list.append(t_nbr)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)
            ahu_nbrs.append(z_nbr_list)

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
        w_heat = effective_heat_weight_v16(has_boiler_tank, mean_oat, w_elec, w_gas)

        need_cool_gnn = (
            self.alpha_v16_cool_gnn > 0.0
            and regime == "occupied"
            and mean_oat > 297.0
            and not self.gnn_policy.zone_head.is_zero
        )
        need_wm = (
            collecting
            or (
                self.alpha_v16_wm_drift > 0.0
                and mean_oat > 277.5
                and not self.wm16.is_zero
                and regime in ("occupied", "precond")
            )
        )

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        tou_now = ((16.0 if dow >= 5 else (16.0 if (hour < 6.0 or hour >= 19.0) else (18.0 if hour < 12.0 else 20.0))) - 18.0) / 2.0
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)

        ahu_preplans: list[dict[str, Any]] = []
        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            if use_c_precond and regime == "precond" and t_out < 285.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= 0.26:
                    for zi, z in enumerate(ahu["zones"]):
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 - p["precond_heat_rate"] * lead_hr,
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

            x_wm_ahu = None
            t_free_obs_list: list[float] | None = None
            if need_wm:
                x_wm_ahu = build_wm16_zone_features(
                    ahu["zones"], t_obs_map, z_states, z_nbr_list, t_out, cm_f, hour, t_mid, self._last_innovs
                )
                wm_warm_gate = min(1.0, max(0.0, (t_out - 278.0) / 5.0))
                if (
                    self.alpha_v16_wm_drift > 0.0
                    and wm_warm_gate > 0.0
                    and not self.wm16.is_zero
                    and regime in ("occupied", "precond")
                ):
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

                if collecting:
                    t_free_obs_list = []
                    for z, tnb in zip(ahu["zones"], z_nbr_list):
                        assert z.t_wall_prev is not None and z.t_slab_prev is not None
                        t_free_obs_list.append(
                            z.predict_free_next(t_obs_map[z.vav_id], z.t_wall_prev, z.t_slab_prev, t_out, cm_f, t_nbr=tnb)
                        )

            for z in ahu["zones"]:
                assert z.t_wall_prev is not None and z.t_slab_prev is not None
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
                    "x_wm": x_wm_ahu,
                    "t_free_obs": t_free_obs_list,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        for ahu, pre in zip(self.ahu_controllers, ahu_preplans):
            if pre.get("empty"):
                ahu_plans.append({"on": False})
                continue

            t_out = pre["t_out"]
            z_states = pre["z_states"]
            t_hats = pre["t_hats"]
            t_free_nexts = pre["t_free_nexts"]
            t_lo_list = pre["t_lo_list"]
            t_hi_list = pre["t_hi_list"]
            gamma_c_list = pre["gamma_c_list"]
            q_reqs = pre["q_reqs"]

            # GNN biên làm mát từ v13 (đã sửa: rào theo t_out > 297 K + không đè vùng sưởi + giữ gamma_c_list)
            warm_gnn_gate = min(1.0, max(0.0, (t_out - 297.0) / 4.0))
            if need_cool_gnn and warm_gnn_gate > 0.0:
                h_ahu = pre["h_ahu"]
                assert h_ahu is not None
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
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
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
                regime,
                hour,
                self.morning_start_hour,
                self.comfort_lo,
                self.comfort_hi,
                p,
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
                    w_heat,
                    p["kkt_term_mult"],
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside_v16(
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
                w_heat,
                regime,
                in_holiday_soft_coast,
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
                    w_heat,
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
                    w_heat,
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
                    w_heat,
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
            z_cmds, ahu_max_v, ahu_q_rh = solve_vav_commands(
                ahu["zones"], plan, t_w_sensor, any_building_heat
            )
            max_v_20 = max(max_v_20, ahu_max_v)
            sum_v_20 += sum(v for _, v, _ in z_cmds)
            q_rh_tot += ahu_q_rh
            v_z_plans.append(z_cmds)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v16(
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

        step_x_wm: list[np.ndarray] | None = [] if collecting else None
        step_t_obs: list[float] | None = [] if collecting else None
        step_t_free_obs: list[float] | None = [] if collecting else None
        step_q_curr_kw: list[float] | None = [] if collecting else None
        step_q_prev1_kw: list[float] | None = [] if collecting else None
        step_b_z: list[float] | None = [] if collecting else None

        for ahu, pre, plan, z_cmds in zip(self.ahu_controllers, ahu_preplans, ahu_plans, v_z_plans):
            if collecting and not pre.get("empty"):
                for zi, z in enumerate(ahu["zones"]):
                    to_z = float(t_obs_map[z.vav_id])
                    ca1, t_sa1, q_rh1, on1 = z.u_prev1
                    q_prev1_kw = ((ca1 * (t_sa1 - to_z) + q_rh1) / 1000.0) if on1 else 0.0
                    step_t_obs.append(to_z)
                    step_t_free_obs.append(float(pre["t_free_obs"][zi]))
                    step_q_prev1_kw.append(float(q_prev1_kw))
                    step_b_z.append(float(z.theta[0]))
                step_x_wm.append(pre["x_wm"].astype(np.float32))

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
                if collecting and not pre.get("empty"):
                    step_q_curr_kw.extend([0.0] * len(ahu["zones"]))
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
                if collecting:
                    to_z = float(t_obs_map[z.vav_id])
                    step_q_curr_kw.append(float((ca_act * (t_sa - to_z) + q_reheat) / 1000.0))

        if collecting and step_x_wm:
            assert self.trace_records is not None
            self.trace_records.append(
                {
                    "x_wm": np.concatenate(step_x_wm, axis=0),
                    "t_obs": np.asarray(step_t_obs, dtype=np.float32),
                    "t_free_obs": np.asarray(step_t_free_obs, dtype=np.float32),
                    "q_curr_kw": np.asarray(step_q_curr_kw, dtype=np.float32),
                    "q_prev1_kw": np.asarray(step_q_prev1_kw, dtype=np.float32),
                    "b_z": np.asarray(step_b_z, dtype=np.float32),
                }
            )

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
