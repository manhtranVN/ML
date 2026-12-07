"""Bộ điều phối chính `RLEnergyMPCV14Policy` (`v14_rl_energy_mpc`).

Kế thừa `GNNRLMPCV13Policy` (bao gồm nền `v12_physics_opt`, đồ thị `floor_plan`, Ridge OAT
`[+1h..+6h]`, `OccupancySurvivalFilter` và `HeteroGNNEcoPolicy`), đồng thời bổ sung:
- Tách riêng gia nhiệt / làm mát precond theo công suất nhiệt thực tế (`m4_phys_precond_heat`,
  `m4_phys_precond_cool`) cùng các công tắc vật lý M1–M3 (`DEFAULT_V14_FLAGS` đều tắt = `0.0`).
- Bộ 3 đầu RL-MPC 4 khí hậu `EnergyControlGNNHead` qua 4 cổng tách biệt:
  `alpha_rl_precond`, `alpha_rl_heat`, `alpha_rl_precond_lag`, `alpha_rl_hrem`.

Khi toàn bộ cờ `v14_flags` và cổng `alpha_rl_*` bằng `0.0`, chính sách gọi thẳng
`super().get_action(obs)` để bảo đảm khớp **bit-for-bit (`diff = 0.0 / 0`)** với `v13_gnn_rl_mpc`.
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
from .econ_opt import (
    DEFAULT_V14_FLAGS,
    compute_physics_precond_rates_v14,
    plan_ahu_airside_v14,
    relax_zone_loads_kkt_v14,
    should_eco_shutoff_ahu_v14,
    should_kkt_coast_v14,
)
from .rl_energy_policy import EnergyControlGNNHead


class RLEnergyMPCV14Policy(GNNRLMPCV13Policy):
    """Chính sách RL-MPC tối ưu 99% Energy + Carbon (`v14_rl_energy_mpc`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=params, artifacts=artifacts)
        art = artifacts or {}

        flags = dict(DEFAULT_V14_FLAGS)
        if isinstance(art.get("v14_flags"), Mapping):
            for k, v in art["v14_flags"].items():
                if k in flags:
                    flags[k] = float(v)
        for k in list(flags.keys()):
            if k in art:
                flags[k] = float(art[k])
        self.v14_flags = flags

        self.energy_head = EnergyControlGNNHead.from_dict(art.get("v14_energy_head"))
        self.alpha_rl_precond = float(art.get("alpha_rl_precond", 0.0))
        self.alpha_rl_heat = float(art.get("alpha_rl_heat", 0.0))
        self.alpha_rl_precond_lag = float(art.get("alpha_rl_precond_lag", 0.0))
        self.alpha_rl_hrem = float(art.get("alpha_rl_hrem", 0.0))

    def _is_v14_noop(self) -> bool:
        f = self.v14_flags
        return (
            f["m1_econ_pressure"] <= 0.5
            and f["m2_eco_shutoff"] <= 0.5
            and f["m3_kkt_exact"] <= 0.5
            and f["m4_phys_precond_heat"] <= 0.5
            and f["m4_phys_precond_cool"] <= 0.5
            and self.alpha_rl_precond == 0.0
            and self.alpha_rl_heat == 0.0
            and self.alpha_rl_precond_lag == 0.0
            and self.alpha_rl_hrem == 0.0
        )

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
        """Mã hóa ma trận đặc trưng 12 chiều của một AHU qua `ZoneEncoder` dùng chung."""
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
        """Tổng hợp 1-hop thông điệp đồ thị lân cận bất biến topology."""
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
        if self._is_v14_noop():
            return super().get_action(obs)

        p = self.params
        f = self.v14_flags
        use_m1 = f["m1_econ_pressure"] > 0.5
        use_m2 = f["m2_eco_shutoff"] > 0.5
        use_m3 = f["m3_kkt_exact"] > 0.5
        use_m4_heat = f["m4_phys_precond_heat"] > 0.5
        use_m4_cool = f["m4_phys_precond_cool"] > 0.5
        use_c_precond = p["m_c_fix_precond_heat"] > 0.5

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        kkt_steps = max(1, int(round(f["m3_kkt_max_steps"]))) if use_m3 else max(1, int(round(p["kkt_max_steps"])))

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
        _, d_oat_2h, _, d_oat_6h = self.oat_forecaster.update(mean_oat, hour)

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

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
        h_idx = int(hour) % 24
        tou_now = (float(ptable[h_idx]) - 18.0) / 2.0
        tou_ahead = (float(ptable[(h_idx + 2) % 24]) - float(ptable[h_idx])) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 4.0, 0.0), 1.0)

        hrem_raw = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)
        p_feat = np.array(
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

        d_hrem_mult, d_precond_lag = 0.0, 0.0
        if self.alpha_plant_hrem > 0.0 or self.alpha_plant_precond > 0.0:
            dh13, dl13 = self.gnn_policy.predict_plant(p_feat)
            d_hrem_mult += self.alpha_plant_hrem * dh13
            d_precond_lag += self.alpha_plant_precond * dl13
        if self.alpha_rl_precond_lag > 0.0 or self.alpha_rl_hrem > 0.0:
            dl14, dh14 = self.energy_head.predict_plant(p_feat)
            d_precond_lag += self.alpha_rl_precond_lag * dl14
            d_hrem_mult += self.alpha_rl_hrem * dh14
        if regime == "precond":
            lead_hr = max(0.0, lead_hr + d_precond_lag)

        ahu_preplans: list[dict[str, Any]] = []
        n_glob = len(self.zone_list_global)
        h_global = np.zeros((n_glob, 8), dtype=np.float64)
        need_v13_gnn = (
            self.alpha_eco > 0.0 or self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0
        ) and regime == "occupied"
        need_occ_enc = need_v13_gnn or (self.alpha_rl_heat > 0.0 and regime == "occupied")
        need_precond_enc = (
            self.alpha_rl_precond > 0.0
            and regime == "precond"
            and (0.0 < (float(self.morning_start_hour) - hour) <= p["precond_max_lead_hr"])
        )

        for ahu, z_states, z_nbr_list, t_out in zip(self.ahu_controllers, ahu_states, ahu_nbrs, ahu_oats):
            if not z_states:
                ahu_preplans.append({"empty": True})
                continue

            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = self._compute_zone_targets_and_loads(
                ahu, z_states, t_out, cm_f, regime, lead_hr, hour
            )

            pre_hr_list: list[float] | None = None
            pre_cr_list: list[float] | None = None
            if regime == "precond":
                tts = float(self.morning_start_hour) - hour
                if (use_m4_heat or use_m4_cool or self.alpha_rl_precond > 0.0) and 0.0 < tts <= p["precond_max_lead_hr"]:
                    hr_l, cr_l = compute_physics_precond_rates_v14(
                        ahu["zones"],
                        t_out,
                        t_w_sensor,
                        float(ahu["sat_bounds"][0]),
                        self.comfort_lo,
                        self.comfort_hi,
                        p["precond_heat_rate"],
                        p["precond_cool_rate"],
                        f["m4_max_heat_rate"],
                        f["m4_max_cool_rate"],
                        f["m4_cap_safety"],
                        t_hats=t_hats,
                        t_free_nexts=t_free_nexts,
                        ahu_flow_ratio=float(ahu["observed_flow_ratio"]),
                    )
                    pre_hr_list = hr_l if (use_m4_heat or self.alpha_rl_precond > 0.0) else [p["precond_heat_rate"]] * len(ahu["zones"])
                    pre_cr_list = cr_l if use_m4_cool else None
                elif use_c_precond and t_out < 285.0 and 0.0 < tts <= 0.26:
                    pre_hr_list = [p["precond_heat_rate"]] * len(ahu["zones"])

            if need_occ_enc or need_precond_enc:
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
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "gamma_c_list": gamma_c_list,
                    "q_reqs": q_reqs,
                    "h_ahu": h_ahu,
                    "pre_hr_list": pre_hr_list,
                    "pre_cr_list": pre_cr_list,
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

            if regime == "precond" and (pre["pre_hr_list"] is not None or pre["pre_cr_list"] is not None):
                tts = float(self.morning_start_hour) - hour
                warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
                ig_c = p["ig_pre_cool"] * warm_gate if 0.0 < tts <= 0.26 else 0.0
                ig_h = 0.15 if (not use_c_precond and t_out < 285.0 and 0.0 < tts <= 0.26) else 0.0
                hr_list = pre["pre_hr_list"]
                cr_list = pre["pre_cr_list"]
                if need_precond_enc and hr_list is not None:
                    h_ahu = pre["h_ahu"]
                    m_nbr = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global)
                    pre_ctx = [
                        min(max((t_out - 280.0) / 15.0, -2.5), 2.5),
                        min(max(d_oat_2h / 6.0, -2.0), 2.0),
                        min(max((t_w_sensor - 325.0) / 20.0, -2.0), 2.0),
                        min(max(lead_hr, 0.0), 1.5),
                    ]
                    u_pre = self.energy_head.predict_precond_zones(h_ahu, m_nbr, pre_ctx)
                    hr_list = [
                        min(48.0, max(p["precond_heat_rate"], hr_z * math.exp(self.alpha_rl_precond * float(u_pre[zi]))))
                        for zi, hr_z in enumerate(hr_list)
                    ]
                for zi, z in enumerate(ahu["zones"]):
                    if hr_list is not None:
                        t_lo_list[zi] = max(
                            self.comfort_lo - p["unocc_heat_guard"],
                            self.comfort_lo + 0.06 + ig_h - hr_list[zi] * lead_hr,
                        )
                    if cr_list is not None:
                        t_hi_list[zi] = min(
                            self.comfort_hi + p["unocc_cool_guard"],
                            self.comfort_hi - 0.06 - ig_c + cr_list[zi] * lead_hr,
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

            if need_occ_enc:
                h_ahu = pre["h_ahu"]
                n_a = len(ahu["zones"])
                m_nbr_ahu = self._gather_nbr_messages(ahu["zones"], h_ahu, h_global)

                eco_h, eco_c = 0.0, 0.0
                d_zones = np.zeros((n_a, 2), dtype=np.float64)
                j_prod_1step = 0.0
                c_ahu_min = 0.0
                need_h_raw = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
                need_c_raw = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

                if need_v13_gnn:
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
                    (eco_h, eco_c), d_zones = self.gnn_policy.predict_ahu_and_zones(
                        h_ahu, m_nbr_ahu, ahu_scalars
                    )

                d_heat_v14 = (
                    self.energy_head.predict_heat_zones(h_ahu, m_nbr_ahu)
                    if self.alpha_rl_heat > 0.0
                    else np.zeros(n_a, dtype=np.float64)
                )

                if self.alpha_zone_heat > 0.0 or self.alpha_zone_cool > 0.0 or self.alpha_rl_heat > 0.0:
                    for zi, z in enumerate(ahu["zones"]):
                        if self.alpha_zone_heat > 0.0 or self.alpha_rl_heat > 0.0:
                            d_lo = self.alpha_zone_heat * float(d_zones[zi, 0]) + self.alpha_rl_heat * float(d_heat_v14[zi])
                            t_lo_list[zi] = min(max(t_lo_list[zi] + d_lo, self.comfort_lo - 0.16), self.comfort_hi - 0.50)
                        if self.alpha_zone_cool > 0.0:
                            d_hi = self.alpha_zone_cool * float(d_zones[zi, 1])
                            t_hi_list[zi] = min(max(t_hi_list[zi] + d_hi, self.comfort_lo + 0.50), self.comfort_hi + 0.15)
                        c_eff_z = 1000.0 / float(z.theta[0])
                        tf = t_free_nexts[zi]
                        th = t_hats[zi]
                        if tf < t_lo_list[zi] or th < t_lo_list[zi]:
                            qr = c_eff_z * max(0.0, p["gamma_heat"] * (t_lo_list[zi] - tf) + z.int_k)
                        elif tf > t_hi_list[zi] or th > t_hi_list[zi]:
                            qr = c_eff_z * min(0.0, p["gamma_cool"] * (t_hi_list[zi] - tf) + z.int_k)
                        else:
                            qr = 0.0
                        q_reqs[zi] = 0.0 if abs(qr) <= Q_NOISE_FLOOR_W else qr

                if self.alpha_eco > 0.0 and c_ahu_min > 0.0 and (need_h_raw or need_c_raw):
                    max_dev = max((max(0.0, self.comfort_lo - th, th - self.comfort_hi) for th in t_hats), default=0.0)
                    eco_mult = self.alpha_eco * (eco_h if need_h_raw else eco_c)
                    if max_dev < 0.75 and j_prod_1step < eco_mult * c_ahu_min:
                        ahu_plans.append({"on": False})
                        continue

            if regime == "occupied":
                if use_m3:
                    q_reqs = relax_zone_loads_kkt_v14(
                        ahu["zones"], z_states, q_reqs, t_out, t_w_sensor, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        occ_frac, p["kkt_term_mult"], kkt_max_steps=kkt_steps, max_pred_dev_k=f["m3_max_pred_dev_k"],
                    )
                else:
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

            if use_m1:
                sol = plan_ahu_airside_v14(
                    ahu["zones"], ahu["sat_bounds"], ahu["press_bounds"], t_out, t_w_sensor,
                    t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas, prod_mult=f["m1_prod_mult"],
                )
            else:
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
                coast = (
                    should_kkt_coast_v14(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        occ_frac, p["kkt_term_mult"], kkt_max_steps=kkt_steps, max_pred_dev_k=f["m3_max_pred_dev_k"],
                    )
                    if use_m3
                    else should_kkt_coast_terminal(
                        ahu["zones"], z_states, t_out, t_w_sensor, t_lo_list, t_hi_list, q_reqs,
                        t_mix, t_sa_actual, p_k, r_eff, hour, self.evening_start_hour,
                        self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                        p["kkt_term_mult"], kkt_max_steps=kkt_steps,
                    )
                )
                if coast:
                    ahu_plans.append({"on": False})
                    continue

                if use_m2 and should_eco_shutoff_ahu_v14(
                    ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs,
                    t_out, t_w_sensor, t_mix, t_sa_actual, p_k, r_eff,
                    self.comfort_lo, self.comfort_hi, self.n_total_zones, w_elec, w_gas,
                    f["m2_eco_mult"], f["m2_max_dev_k"],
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

        eff_evening = float(self.evening_start_hour)
        if d_hrem_mult != 0.0 and regime == "occupied":
            hrem_base = max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)
            eff_evening = hour + 1.0 / 12.0 + hrem_base * min(max(1.0 + d_hrem_mult, 0.5), 1.5)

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
