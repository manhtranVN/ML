"""Bộ điều phối chính `WorldModelMPCV15Policy` (`v15_world_mpc`).

Kế thừa `GNNRLMPCV13Policy`, hợp nhất:
- `GraphResidualWorldModel`: dự đoán sai số `[1-bước, 6-bước]` của Kalman-6.
- `plan_multistep_precond`: mô phỏng tiến `K = 1..15` bước precond có LCB `P[0,0] <= 0.10`.
- `should_multistep_coast`: đánh giá dừng AHU đa bước (KKT terminal + Eco chu kỳ ngắn).
- `GNNWorldMPCPolicy`: 4 đầu GNN + World-Model tinh chỉnh biên vùng, precond, AHU eco và Boiler.

Khi toàn bộ 7 cổng `alpha_v15_* == 0.0` và `collect_traces=False`, chính sách gọi thẳng
`super().get_action(obs)` để bảo đảm **bit-for-bit parity (`0.0 / 0`)** với `v13_gnn_rl_mpc`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ..v10_energy_mpc.ahu_mpc import (
    maybe_apply_free_cooling_storage,
    maybe_apply_idle_pulse_modulation,
    maybe_apply_tou_precooling,
    plan_ahu_airside,
    relax_zone_loads_kkt_terminal,
    should_kkt_coast_terminal,
)
from ..v10_energy_mpc.constants import (
    AIR_CP_VOL,
    CHILLER_COP,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
    WEEKDAY_PRICE_CENTS_KWH,
    WEEKEND_PRICE_CENTS_KWH,
    fuel_weights,
    normalize_to_action,
)
from ..v10_energy_mpc.hws_opt import estimate_zone_reheat_watts, solve_vav_commands
from ..v10_energy_mpc.schedule import decode_time
from ..v12_physics_opt.opt_modules import optimize_hws_v12
from ..v13_gnn_rl_mpc.policy import GNNRLMPCV13Policy, REGIME_TO_ID
from .multi_step_mpc import plan_multistep_precond, should_multistep_coast
from .world_model import (
    GNNWorldMPCPolicy,
    GraphResidualWorldModel,
    build_ahu_eco_features,
    build_plant_features,
    build_wm_ctx_features,
    build_wm_zone_features,
)

V15_ALPHA_KEYS: tuple[str, ...] = (
    "alpha_v15_wm_drift",
    "alpha_v15_ms_precond",
    "alpha_v15_zone_cool",
    "alpha_v15_zone_heat",
    "alpha_v15_eco",
    "alpha_v15_plant_hrem",
    "alpha_v15_plant_tw",
)


class WorldModelMPCV15Policy(GNNRLMPCV13Policy):
    """Chính sách Multi-Building World-Model + Multi-Step MPC + GNN-RL (`v15_world_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        collect_traces: bool = False,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=params, artifacts=artifacts)
        art = artifacts or {}
        self.world_model = GraphResidualWorldModel.from_dict(art.get("v15_world_model"))
        self.v15_gnn = GNNWorldMPCPolicy.from_dict(art.get("v15_gnn_policy"))
        self.v15_alphas: dict[str, float] = {k: float(art.get(k, 0.0)) for k in V15_ALPHA_KEYS}
        self.trace_records: list[dict[str, Any]] | None = [] if collect_traces else None

    def _is_v15_noop(self) -> bool:
        return (self.trace_records is None) and all(v == 0.0 for v in self.v15_alphas.values())

    def _encode_ahu_zones(
        self,
        zones: list[Any],
        z_states: list[tuple[float, float, float, float]],
        t_free_nexts: list[float],
        t_lo_list: list[float],
        t_hi_list: list[float],
        z_nbr_list: list[float],
        t_mid: float,
        t_out: float,
        cm_f: float,
        tou_now: float,
    ) -> np.ndarray:
        x_ahu = np.empty((len(zones), 12), dtype=np.float64)
        for zi, (z, st, tf, tl, thi, tnb) in enumerate(
            zip(zones, z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list)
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
        return self.gnn_policy.zone_encoder.encode(x_ahu)

    def _gather_nbr_messages(self, zones: list[Any], h_ahu: np.ndarray, h_global: np.ndarray) -> np.ndarray:
        n_a = len(zones)
        m_nbr = np.empty((n_a, 8), dtype=np.float64)
        for zi, z in enumerate(zones):
            if z.nbr_weights:
                acc = np.zeros(8, dtype=np.float64)
                wsum = 0.0
                for nb_id, wij in z.nbr_weights.items():
                    g_idx = self._vav_to_global_idx.get(nb_id)
                    if g_idx is not None:
                        acc += wij * h_global[g_idx]
                        wsum += wij
                m_nbr[zi] = (acc / wsum) if wsum > 1e-6 else h_ahu[zi]
            else:
                m_nbr[zi] = h_ahu[zi]
        return m_nbr

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động liên tục & rời rạc mỗi bước 5 phút."""
        if self._is_v15_noop():
            return super().get_action(obs)

        p = self.params
        a15 = self.v15_alphas
        a_wm = a15["alpha_v15_wm_drift"]
        a_ms_pre = a15["alpha_v15_ms_precond"]
        a_zc15 = a15["alpha_v15_zone_cool"]
        a_zh15 = a15["alpha_v15_zone_heat"]
        a_eco15 = a15["alpha_v15_eco"]
        a_phrem15 = a15["alpha_v15_plant_hrem"]
        a_ptw15 = a15["alpha_v15_plant_tw"]
        collecting = self.trace_records is not None

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(p["kkt_max_steps"])))

        hour, dow = decode_time(obs, self.hod_sin_idx, self.hod_cos_idx, self.dow_sin_idx, self.dow_cos_idx)
        is_occupied, comfort_soon, comfort_mode_raw = self.schedule.detect_occupancy(
            obs, hour, dow, self.n_total_zones
        )
        cm_f = 1.0 if comfort_mode_raw else 0.0
        occ_frac, _, _ = self.occ_filter.update(obs, hour, self.evening_start_hour)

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
        d_oat_1h, d_oat_2h, _, d_oat_6h = self.oat_forecaster.update(mean_oat, hour)

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        t_obs_map: dict[str, float] = {}
        for z in self.zone_list_global:
            t_obs = self._denormalize_temp(float(obs[z.zt_idx]), fallback_temp)
            t_obs_map[z.vav_id] = t_obs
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
            is_occupied, comfort_soon, hour, dow, all_t_hat, self.comfort_lo, self.comfort_hi, p
        )
        w_elec, w_gas = fuel_weights(hour, self.n_ahu, dow)

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
        h_idx = int(hour) % 24
        tou_now = (float(ptable[h_idx]) - 18.0) / 2.0
        tou_ahead = (float(ptable[(h_idx + 2) % 24]) - float(ptable[h_idx])) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 4.0, 0.0), 1.0)
        hrem_raw = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)

        d_hrem_mult = 0.0
        if self.alpha_plant_hrem > 0.0 or self.alpha_plant_precond > 0.0:
            p_feat13 = np.array(
                [
                    min(max(d_oat_2h / 6.0, -2.0), 2.0),
                    min(max(d_oat_6h / 8.0, -2.0), 2.0),
                    min(max((mean_oat - 280.0) / 15.0, -2.5), 2.5),
                    (t_w_sensor - 325.0) / 20.0,
                    0.0,
                    min(hrem_raw / 12.0, 1.0),
                    occ_frac,
                    1.0 if has_boiler_tank is True else 0.0,
                    tou_now,
                    REGIME_TO_ID[regime] / 2.0,
                ],
                dtype=np.float64,
            )
            dh13, dl13 = self.gnn_policy.predict_plant(p_feat13)
            d_hrem_mult += self.alpha_plant_hrem * dh13
            if regime == "precond":
                lead_hr = max(0.0, lead_hr + self.alpha_plant_precond * dl13)

        need_wm = (
            (not self.world_model.is_zero)
            and (a_wm > 0.0 or a_ms_pre > 0.0 or a_zc15 > 0.0 or a_zh15 > 0.0 or a_eco15 > 0.0)
        )
        need_v13_gnn = (
            self.alpha_eco > 0.0 or self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0
        ) and regime == "occupied"
        need_v15_gnn = (
            (a_zc15 > 0.0 and regime == "occupied")
            or (a_zh15 > 0.0 and regime == "occupied")
            or (a_ms_pre > 0.0 and regime == "precond")
            or (a_eco15 > 0.0 and regime == "occupied")
        )
        need_enc = need_v13_gnn or need_v15_gnn or collecting

        ahu_preplans: list[dict[str, Any]] = []
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)

        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )
            t_free_k6 = list(t_free_nexts)

            if need_wm or collecting:
                x_wm = build_wm_zone_features(
                    ahu["zones"], z_states, z_nbr_list, t_out, d_oat_1h, d_oat_2h, t_mid, hour, cm_f, occ_frac
                )
                wm_preds = self.world_model.predict_batch(x_wm)
            else:
                x_wm = None
                wm_preds = np.zeros((len(ahu["zones"]), 2), dtype=np.float64)

            if a_wm > 0.0 and not self.world_model.is_zero:
                for zi, z in enumerate(ahu["zones"]):
                    tf = t_free_nexts[zi] + a_wm * float(wm_preds[zi, 0])
                    t_free_nexts[zi] = tf
                    c_eff_z = 1000.0 / float(z.theta[0])
                    th = t_hats[zi]
                    if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                        qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                    elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                        qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                    else:
                        qr = 0.0
                    q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if need_enc:
                h_ahu = self._encode_ahu_zones(
                    ahu["zones"], z_states, t_free_nexts, t_lo_list, t_hi_list, z_nbr_list,
                    t_mid, t_out, cm_f, tou_now,
                )
                for zi, z in enumerate(ahu["zones"]):
                    h_global[self._vav_to_global_idx[z.vav_id]] = h_ahu[zi]
            else:
                h_ahu = None

            ahu_preplans.append(
                {
                    "empty": False,
                    "t_out": t_out,
                    "z_states": z_states,
                    "z_nbr_list": z_nbr_list,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_free_k6": t_free_k6,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "wm_preds": wm_preds,
                    "x_wm": x_wm,
                }
            )

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        inv_z = 0.6 / max(self.n_total_zones, 1)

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
            wm_preds = pre["wm_preds"]

            h_ahu = pre["h_ahu"]
            m_nbr_ahu = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global) if h_ahu is not None else None
            wm_ctx = (
                build_wm_ctx_features(wm_preds, t_hats, t_lo_list, t_hi_list, d_oat_2h, d_oat_6h, tou_now, tou_ahead)
                if (need_v15_gnn or collecting)
                else None
            )

            # Multi-step Preconditioning (Kalman-6 LCB + Boiler ramp + World Model)
            if regime == "precond" and a_ms_pre > 0.0:
                tts = float(self.morning_start_hour) - hour
                if 0.0 < tts <= p["precond_max_lead_hr"] and lead_hr > 0.0:
                    warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                    ig_c = p["ig_pre_cool"] * warm_gate if 0.0 < tts <= 0.26 else 0.0
                    ig_h = 0.15 if (p["m_c_fix_precond_heat"] <= 0.5 and t_out < 285.0 and 0.0 < tts <= 0.26) else 0.0
                    pre_u = (
                        self.v15_gnn.predict_precond(h_ahu, m_nbr_ahu, wm_ctx)
                        if (h_ahu is not None and m_nbr_ahu is not None and wm_ctx is not None)
                        else np.zeros(len(ahu["zones"]), dtype=np.float64)
                    )
                    hr_list, cr_list = plan_multistep_precond(
                        ahu["zones"],
                        z_states,
                        t_out,
                        d_oat_1h,
                        t_w_sensor,
                        float(ahu["sat_bounds"][0]),
                        self.comfort_lo,
                        self.comfort_hi,
                        lead_hr,
                        p["unocc_heat_guard"],
                        p["unocc_cool_guard"],
                        p["precond_heat_rate"],
                        p["precond_cool_rate"],
                        ig_h,
                        ig_c,
                        float(ahu["observed_flow_ratio"]),
                        wm_preds[:, 0],
                        wm_preds[:, 1],
                        pre_u,
                        a_ms_pre,
                    )
                    for zi, z in enumerate(ahu["zones"]):
                        hr_eff = p["precond_heat_rate"] + a_ms_pre * (hr_list[zi] - p["precond_heat_rate"])
                        cr_eff = p["precond_cool_rate"] + a_ms_pre * (cr_list[zi] - p["precond_cool_rate"])
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - hr_eff * lead_hr,
                        )
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_c + cr_eff * lead_hr,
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

            n_a = len(ahu["zones"])
            j_prod_1step = 0.0
            c_ahu_min = 0.0
            need_h_raw = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_c_raw = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

            if need_v13_gnn or a_eco15 > 0.0 or collecting:
                for tf in t_free_nexts:
                    dev = max(0.0, self.comfort_lo - tf, tf - self.comfort_hi)
                    if dev > 0.0:
                        sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                        j_prod_1step += inv_z * sf
                fr_min = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
                v_min = sum(MIN_DAMPER * z.v_max * fr_min for z in ahu["zones"])
                p_fan_min = v_min * MIN_STATIC_PRESSURE_PA * 1.3 / FAN_EFF
                q_oa_min = 0.3 * v_min * AIR_CP_VOL * abs(float(np.mean(t_hats)) - t_out)
                if need_h_raw:
                    c_ahu_min = w_elec * p_fan_min + w_gas * (sum(max(0.0, q) for q in q_reqs) + q_oa_min)
                elif need_c_raw:
                    c_ahu_min = w_elec * (p_fan_min + (sum(max(0.0, -q) for q in q_reqs) + q_oa_min) / CHILLER_COP)

            if need_v13_gnn and h_ahu is not None and m_nbr_ahu is not None:
                n_heat = sum(1 for q in q_reqs if q > Q_NOISE_FLOOR_W)
                n_cool = sum(1 for q in q_reqs if q < -Q_NOISE_FLOOR_W)
                ahu_scalars = [
                    n_heat / max(n_a, 1),
                    n_cool / max(n_a, 1),
                    (n_a - n_heat - n_cool) / max(n_a, 1),
                    min(j_prod_1step * 100.0, 3.0),
                    min(c_ahu_min * 100.0, 3.0),
                    min(max(d_oat_2h / 6.0, -2.0), 2.0),
                    min(max(d_oat_6h / 8.0, -2.0), 2.0),
                    tou_now,
                    tou_ahead,
                    ttc_norm,
                    occ_frac,
                    1.0 if has_boiler_tank is True else 0.0,
                ]
                (eco_h, eco_c), d_zones13 = self.gnn_policy.predict_ahu_and_zones(h_ahu, m_nbr_ahu, ahu_scalars)
                if self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0:
                    for zi, z in enumerate(ahu["zones"]):
                        if self.alpha_zone_heat > 0.0:
                            t_lo_list[zi] = min(
                                max(t_lo_list[zi] + self.alpha_zone_heat * float(d_zones13[zi, 0]), self.comfort_lo - 0.16),
                                self.comfort_hi - 0.50,
                            )
                        if self.alpha_zone_cool > 0.0:
                            t_hi_list[zi] = min(
                                max(t_hi_list[zi] + self.alpha_zone_cool * float(d_zones13[zi, 1]), self.comfort_lo + 0.50),
                                self.comfort_hi + 0.15,
                            )
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                if self.alpha_eco > 0.0 and c_ahu_min > 0.0 and (need_h_raw or need_c_raw):
                    max_dev = max((max(0.0, self.comfort_lo - th, th - self.comfort_hi) for th in t_hats), default=0.0)
                    eco_mult = self.alpha_eco * (eco_h if need_h_raw else eco_c)
                    if max_dev < 0.75 and j_prod_1step < eco_mult * c_ahu_min:
                        ahu_plans.append({"on": False})
                        continue

            if regime == "occupied" and (a_zc15 > 0.0 or a_zh15 > 0.0) and h_ahu is not None and m_nbr_ahu is not None and wm_ctx is not None:
                d_m15 = self.v15_gnn.predict_zone_margins(h_ahu, m_nbr_ahu, wm_ctx)
                for zi, z in enumerate(ahu["zones"]):
                    if a_zh15 > 0.0:
                        t_lo_list[zi] = min(
                            max(t_lo_list[zi] + a_zh15 * float(d_m15[zi, 0]), self.comfort_lo - 0.25),
                            self.comfort_hi - 0.50,
                        )
                    if a_zc15 > 0.0:
                        t_hi_list[zi] = min(
                            max(t_hi_list[zi] + a_zc15 * float(d_m15[zi, 1]), self.comfort_lo + 0.50),
                            self.comfort_hi + 0.20,
                        )
                    c_eff_z = 1000.0 / float(z.theta[0])
                    tf = t_free_nexts[zi]
                    th = t_hats[zi]
                    if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                        qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                    elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                        qr = c_eff_z * min(0.0, gamma_c_list[zi] * (t_hi_list[zi] - tf) + z.int_k)
                    else:
                        qr = 0.0
                    q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

            if regime == "occupied":
                q_reqs = relax_zone_loads_kkt_terminal(
                    ahu["zones"], z_states, q_reqs, t_out, hour, self.evening_start_hour,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                    p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            sol = plan_ahu_airside(
                ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                self.comfort_lo, self.n_total_zones, w_elec, w_gas,
            )

            if regime == "occupied":
                sol, t_hi_list, q_reqs = maybe_apply_free_cooling_storage(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, gamma_c_list, sol, hour,
                    self.comfort_lo, self.n_total_zones, w_elec, w_gas,
                    p["free_cool_shift_max_k"], p["free_cool_oat_gap_k"],
                )
                sol, t_hi_list, q_reqs = maybe_apply_tou_precooling(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, gamma_c_list, sol, hour, dow,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                    p["tou_precool_max_k"], p["tou_precool_start_hr"],
                )
                sol, t_lo_list, t_hi_list, q_reqs = maybe_apply_idle_pulse_modulation(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, p["gamma_heat"], gamma_c_list,
                    sol, hour, self.evening_start_hour, self.comfort_lo, self.comfort_hi,
                    self.n_total_zones, w_elec, w_gas, p["pulse_max_k"], p["pulse_idle_thr"], kkt_steps,
                )

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = sol

            if regime == "occupied":
                if a_eco15 > 0.0:
                    min_marg = min(
                        min(th - self.comfort_lo, self.comfort_hi - th) for th in t_hats
                    )
                    n_h_cur = sum(1 for q in q_reqs if q > Q_NOISE_FLOOR_W)
                    n_c_cur = sum(1 for q in q_reqs if q < -Q_NOISE_FLOOR_W)
                    v_idle_est = sum(MIN_DAMPER * z.v_max for z, q in zip(ahu["zones"], q_reqs) if abs(q) <= Q_NOISE_FLOOR_W)
                    v_tot_est = sum(z.v_max for z in ahu["zones"])
                    x_eco = build_ahu_eco_features(
                        t_out, d_oat_2h, t_w_sensor, float(np.mean(t_hats)), min_marg,
                        float(np.mean([abs(q) / 1000.0 for q in q_reqs])),
                        v_idle_est / max(v_tot_est, 1e-6),
                        n_h_cur / max(n_a, 1), n_c_cur / max(n_a, 1),
                        min(j_prod_1step * 100.0, 3.0), min(c_ahu_min * 100.0, 3.0),
                        min(hrem_raw / 12.0, 1.0), occ_frac, tou_now, tou_ahead,
                        REGIME_TO_ID[regime] / 2.0,
                    )
                    d_eco_m, d_kkt_m = self.v15_gnn.predict_ahu_eco(x_eco)
                    coast = should_multistep_coast(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        wm_preds[:, 0], wm_preds[:, 1],
                        eco_mult_scale=a_eco15 * max(0.0, 0.5 + d_eco_m),
                        kkt_mult_scale=min(1.5, max(0.5, 1.0 + a_eco15 * d_kkt_m)),
                        kkt_term_mult=p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                    )
                else:
                    coast = should_kkt_coast_terminal(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                    )
                if coast:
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

        d_tw_offset = 0.0
        if a_phrem15 > 0.0 or a_ptw15 > 0.0:
            x_plant = build_plant_features(
                d_oat_1h, d_oat_2h, d_oat_6h, mean_oat, t_w_sensor, hrem_raw, occ_frac,
                has_boiler_tank, any_building_heat, q_rh_tot / 1000.0, max_building_heat_err,
                tou_now, tou_ahead, REGIME_TO_ID[regime] / 2.0,
            )
            dh15, dtw15 = self.v15_gnn.predict_plant(x_plant)
            d_hrem_mult += a_phrem15 * dh15
            d_tw_offset = a_ptw15 * dtw15

        eff_evening = float(self.evening_start_hour)
        if d_hrem_mult != 0.0 and regime == "occupied":
            eff_evening = hour + 1.0 / 12.0 + hrem_raw * min(max(1.0 + d_hrem_mult, 0.5), 1.5)

        hws_on, t_w_set, target_dp, dp_scale = optimize_hws_v12(
            any_building_heat,
            max_v_20,
            sum_v_20,
            q_rh_tot,
            max_building_heat_err,
            regime,
            self.schedule.seen_occ_today,
            mean_oat,
            hour,
            int(round(eff_evening)) if d_hrem_mult == 0.0 else eff_evening,
            t_w_sensor,
            has_boiler_tank,
            self.water_temp_bounds,
            self.water_dp_bounds,
            w_elec,
            w_gas,
            p,
        )
        if d_tw_offset != 0.0 and hws_on and has_boiler_tank is True:
            lo_tw, hi_tw = self.water_temp_bounds
            t_w_set = min(max(t_w_set + d_tw_offset, lo_tw), hi_tw)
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

        step_x_wm_ctrl: list[np.ndarray] | None = [] if collecting else None
        step_t_obs: list[float] | None = [] if collecting else None
        step_t_free_k6: list[float] | None = [] if collecting else None
        step_q_ctrl_kw: list[float] | None = [] if collecting else None
        step_b_z: list[float] | None = [] if collecting else None
        step_h_zone: list[np.ndarray] | None = [] if collecting else None
        step_m_nbr: list[np.ndarray] | None = [] if collecting else None
        step_wm_ctx: list[np.ndarray] | None = [] if collecting else None

        for ahu, pre, plan, z_cmds in zip(self.ahu_controllers, ahu_preplans, ahu_plans, v_z_plans):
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
                    step_q_ctrl_kw.extend([0.0] * len(ahu["zones"]))
                    step_x_wm_ctrl.append(pre["x_wm"].astype(np.float32))
            else:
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
                q_kw_ahu: list[float] = []

                for zi, (z, (d_z, v_z_20, ca_full)) in enumerate(zip(ahu["zones"], z_cmds)):
                    v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                    if z.damper_idx is not None:
                        continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                    if z.reheat_idx is not None:
                        continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                    ca_act = d_z * ca_full * ahu_flow_ratio
                    q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                    z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)
                    if collecting:
                        q_kw_ahu.append((ca_act * (t_sa - pre["t_hats"][zi]) + q_reheat) / 1000.0)

                if collecting:
                    step_q_ctrl_kw.extend(q_kw_ahu)
                    step_x_wm_ctrl.append(pre["x_wm"].astype(np.float32))

            if collecting and not pre.get("empty"):
                for zi, z in enumerate(ahu["zones"]):
                    step_t_obs.append(float(t_obs_map[z.vav_id]))
                    step_t_free_k6.append(float(pre["t_free_k6"][zi]))
                    step_b_z.append(float(z.theta[0]))
                h_ahu = pre["h_ahu"]
                m_nbr_ahu = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global)
                wm_ctx_ahu = build_wm_ctx_features(
                    pre["wm_preds"], pre["t_hats"], pre["t_lo_list"], pre["t_hi_list"],
                    d_oat_2h, d_oat_6h, tou_now, tou_ahead,
                )
                step_h_zone.append(h_ahu.astype(np.float32))
                step_m_nbr.append(m_nbr_ahu.astype(np.float32))
                step_wm_ctx.append(wm_ctx_ahu.astype(np.float32))

        if collecting and step_x_wm_ctrl:
            self.trace_records.append(
                {
                    "x_wm_ctrl": np.concatenate(step_x_wm_ctrl, axis=0),
                    "t_obs": np.asarray(step_t_obs, dtype=np.float32),
                    "t_free_k6": np.asarray(step_t_free_k6, dtype=np.float32),
                    "q_ctrl_kw": np.asarray(step_q_ctrl_kw, dtype=np.float32),
                    "b_z": np.asarray(step_b_z, dtype=np.float32),
                    "h_zone": np.concatenate(step_h_zone, axis=0),
                    "m_nbr": np.concatenate(step_m_nbr, axis=0),
                    "wm_ctx": np.concatenate(step_wm_ctx, axis=0),
                    "w_elec": float(w_elec),
                    "w_gas": float(w_gas),
                    "is_occ": 1.0 if is_occupied else 0.0,
                }
            )

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
