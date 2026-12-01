"""Bộ điều phối chính `WorldModelResidualV11Policy` (`v11_world_model`).

Kế thừa toàn bộ xương sống vật lý `EnergyOptimalMPCV10Policy` (`0.00964`) và bổ sung:
- 3 đầu nơ-ron phần dư bất biến kích thước tòa nhà (`AHUResidualHead`, `PrecondResidualHead`,
  `BoilerResidualHead`) được huấn luyện trên Kaggle GPU thông qua World Model đa vùng + Boiler.
- Công tắc an toàn `alpha_ahu`, `alpha_precond`, `alpha_boiler`: khi tắt toàn bộ (`0.0`),
  suy biến chính xác 100% (`diff=0.0/0`) về `v10_energy_mpc`.
- Bộ ghi quỹ đạo gọn nhẹ bằng NumPy float32 (`record_rollout=True`) kèm nhiễu khám phá phản thực
  (`explore_std > 0`) phục vụ Stage 0 trên Kaggle.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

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
    BOILER_TANK_CAP_JK,
    BOILER_UA_WK,
    CHILLER_COP,
    DESIGN_STATIC_PRESSURE_PA,
    FAN_EFF,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    PUMP_EFF,
    PUMP_KV_MAX,
    Q_NOISE_FLOOR_W,
    fuel_weights,
    normalize_to_action,
)
from ..v10_energy_mpc.hws_opt import (
    estimate_zone_reheat_watts,
    optimize_hws_and_pump,
    solve_vav_commands,
)
from ..v10_energy_mpc.policy import EnergyOptimalMPCV10Policy
from ..v10_energy_mpc.schedule import decode_time
from .models import (
    AHU_SCALES,
    BOILER_SCALES,
    PRECOND_SCALES,
    AHUResidualHead,
    BoilerResidualHead,
    PrecondResidualHead,
    build_ahu_features,
    build_boiler_features,
    build_precond_features,
)

REGIME_TO_ID = {"unoccupied": 0, "precond": 1, "occupied": 2}


class WorldModelResidualV11Policy(EnergyOptimalMPCV10Policy):
    """Chính sách Residual Neural + World Model trên nền `EnergyOptimalMPCV10Policy` (`0.00964`)."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        record_rollout: bool = False,
        explore_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, params=params)
        art = artifacts or {}
        self.ahu_head = AHUResidualHead.from_dict(art.get("ahu_head"))
        self.precond_head = PrecondResidualHead.from_dict(art.get("precond_head"))
        self.boiler_head = BoilerResidualHead.from_dict(art.get("boiler_head"))

        self.alpha_ahu = float(art.get("alpha_ahu", 1.0 if art.get("ahu_head") else 0.0))
        self.alpha_precond = float(art.get("alpha_precond", 1.0 if art.get("precond_head") else 0.0))
        self.alpha_boiler = float(art.get("alpha_boiler", 1.0 if art.get("boiler_head") else 0.0))

        self.record_rollout = bool(record_rollout)
        self.explore_std = max(0.0, float(explore_std))
        self.rng = np.random.default_rng(seed)
        self.oat_hist: list[float] = []

        # Bộ đệm gọn cho Stage 0 collection
        self.step_records: list[dict[str, Any]] = []
        self._pending_step: dict[str, Any] | None = None

    def _sample_explore(self, scales: np.ndarray) -> np.ndarray:
        if self.explore_std <= 0.0:
            return np.zeros_like(scales)
        return np.clip(self.rng.normal(0.0, self.explore_std, size=scales.shape), -1.0, 1.0) * scales

    def _compute_zone_targets_and_loads_res(
        self,
        ahu: dict[str, Any],
        z_states: list[tuple[float, float, float, float]],
        t_out: float,
        cm_f: float,
        regime: str,
        lead_hr: float,
        hour: float,
        d_m_lo: float,
        d_m_hi: float,
        rate_mult: float,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
        """Phiên bản mở rộng của `_compute_zone_targets_and_loads` áp dụng phần dư có giới hạn an toàn."""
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

        h_rate = max(4.0, p["precond_heat_rate"] * rate_mult)
        c_rate = max(4.0, p["precond_cool_rate"] * rate_mult)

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
                m_lo_z = min(0.45, max(0.0, p["margin_lo_base"] + p["k_unc_margin"] * sigma_z + d_m_lo))
                m_hi_z = min(0.55, max(0.0, p["margin_hi_base"] + p["k_unc_margin"] * sigma_z + ig_cool_margin + d_m_hi))
                t_lo_z = self.comfort_lo + m_lo_z
                t_hi_z = self.comfort_hi - m_hi_z
            elif regime == "precond":
                t_lo_z = max(
                    self.comfort_lo - p["unocc_heat_guard"],
                    self.comfort_lo + 0.06 + ig_heat_margin - h_rate * lead_hr,
                )
                t_hi_z = min(
                    self.comfort_hi + p["unocc_cool_guard"],
                    self.comfort_hi - 0.06 - ig_cool_margin + c_rate * lead_hr,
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
        """Tính vector hành động; bit-identical với `v10` khi tất cả cổng tắt và không ghi dữ liệu."""
        if (
            self.alpha_ahu == 0.0
            and self.alpha_precond == 0.0
            and self.alpha_boiler == 0.0
            and not self.record_rollout
            and self.explore_std == 0.0
        ):
            return super().get_action(obs)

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
        if len(self.oat_hist) >= 6:
            d_oat_step = (mean_oat - self.oat_hist[-6]) / 6.0
        elif len(self.oat_hist) >= 1:
            d_oat_step = (mean_oat - self.oat_hist[0]) / float(len(self.oat_hist))
        else:
            d_oat_step = 0.0
        self.oat_hist.append(mean_oat)
        if len(self.oat_hist) > 12:
            self.oat_hist.pop(0)

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_oats: list[float] = []
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_raw_t_obs: list[list[float]] = []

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
            z_obs_raw: list[float] = []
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
                z_obs_raw.append(t_obs)
                all_t_hat.append(st[0])
            ahu_states.append(z_states)
            ahu_raw_t_obs.append(z_obs_raw)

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
        tts = float(self.morning_start_hour) - hour

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        ahu_logs: list[dict[str, Any]] = []

        for ahu, z_states, t_out, z_obs_raw in zip(self.ahu_controllers, ahu_states, ahu_oats, ahu_raw_t_obs):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            # 1) Precond Residual Head
            d_lag_hr = 0.0
            rate_mult = 1.0
            pre_feat = None
            pre_res = np.zeros(2, dtype=np.float64)
            if regime == "precond":
                need_pre_feat = (
                    (self.alpha_precond != 0.0 and not self.precond_head.is_zero)
                    or self.explore_std > 0.0
                    or self.record_rollout
                )
                if need_pre_feat:
                    pre_feat = build_precond_features(
                        ahu["zones"],
                        z_states,
                        t_out,
                        t_w_sensor,
                        has_boiler_tank,
                        hour,
                        self.morning_start_hour,
                        self.comfort_lo,
                        self.comfort_hi,
                    )
                    if self.alpha_precond != 0.0 and not self.precond_head.is_zero:
                        pre_res = self.alpha_precond * self.precond_head.predict(pre_feat)
                    pre_res = np.clip(
                        pre_res + self._sample_explore(PRECOND_SCALES),
                        -1.5 * PRECOND_SCALES,
                        1.5 * PRECOND_SCALES,
                    )
                    d_lag_hr = float(pre_res[0])
                    rate_mult = 1.0 + float(pre_res[1])

            lead_eff = max(0.0, lead_hr - d_lag_hr) if regime == "precond" else lead_hr

            # Lưu z.int_k trước khi tính tải cơ sở để không cập nhật tích phân 2 lần trong cùng bước
            saved_int_k = [z.int_k for z in ahu["zones"]] if regime == "occupied" else None
            t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = (
                self._compute_zone_targets_and_loads_res(
                    ahu, z_states, t_out, cm_f, regime, lead_eff, hour, 0.0, 0.0, rate_mult
                )
            )

            # 2) Occupied AHU Residual Head (DeepSets)
            d_m_lo = d_m_hi = d_t_set = d_kkt_mult = 0.0
            ahu_feat = None
            ahu_res = np.zeros(4, dtype=np.float64)
            if regime == "occupied":
                need_ahu_feat = (
                    (self.alpha_ahu != 0.0 and not self.ahu_head.is_zero)
                    or self.explore_std > 0.0
                    or self.record_rollout
                )
                if need_ahu_feat:
                    ahu_feat = build_ahu_features(
                        t_hats,
                        t_free_nexts,
                        t_lo_list,
                        t_hi_list,
                        q_reqs,
                        t_out,
                        d_oat_step,
                        hour,
                        dow,
                        self.comfort_lo,
                        self.comfort_hi,
                        self.evening_start_hour,
                    )
                    if self.alpha_ahu != 0.0 and not self.ahu_head.is_zero:
                        ahu_res = self.alpha_ahu * self.ahu_head.predict(ahu_feat)
                    ahu_res = np.clip(
                        ahu_res + self._sample_explore(AHU_SCALES),
                        -1.5 * AHU_SCALES,
                        1.5 * AHU_SCALES,
                    )
                    d_m_lo, d_m_hi, d_t_set, d_kkt_mult = map(float, ahu_res)
                    if abs(d_m_lo) > 1e-7 or abs(d_m_hi) > 1e-7:
                        if saved_int_k is not None:
                            for z, ik in zip(ahu["zones"], saved_int_k):
                                z.int_k = ik
                        t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_c_list, q_reqs = (
                            self._compute_zone_targets_and_loads_res(
                                ahu, z_states, t_out, cm_f, regime, lead_eff, hour, d_m_lo, d_m_hi, rate_mult
                            )
                        )

            kkt_mult_eff = max(0.0, min(1.80, p["kkt_term_mult"] + d_kkt_mult))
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
                    kkt_mult_eff,
                    kkt_max_steps=kkt_steps,
                )

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                if self.record_rollout:
                    ahu_logs.append(
                        {
                            "ahu_on": False,
                            "ahu_feat": ahu_feat,
                            "ahu_res": ahu_res.astype(np.float32),
                            "pre_feat": pre_feat,
                            "pre_res": pre_res.astype(np.float32),
                            "t_out": float(t_out),
                            "d_oat": float(d_oat_step),
                            "z_obs_raw": z_obs_raw,
                            "z_states": z_states,
                            "t_free_nexts": t_free_nexts,
                            "zones": ahu["zones"],
                            "ca_acts": [0.0] * len(z_states),
                            "t_sa": float(t_out),
                            "q_rhs": [0.0] * len(z_states),
                            "ec_ahu": 0.0,
                        }
                    )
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
            if regime == "occupied" and abs(d_t_set) > 1e-7:
                sat_lo, sat_hi = ahu["sat_bounds"]
                t_set = min(sat_hi, max(sat_lo, t_set + d_t_set))
                t_sa_actual = min(t_mix, t_set)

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
                kkt_mult_eff,
                kkt_max_steps=kkt_steps,
            ):
                ahu_plans.append({"on": False})
                if self.record_rollout:
                    ahu_logs.append(
                        {
                            "ahu_on": False,
                            "ahu_feat": ahu_feat,
                            "ahu_res": ahu_res.astype(np.float32),
                            "pre_feat": pre_feat,
                            "pre_res": pre_res.astype(np.float32),
                            "t_out": float(t_out),
                            "d_oat": float(d_oat_step),
                            "z_obs_raw": z_obs_raw,
                            "z_states": z_states,
                            "t_free_nexts": t_free_nexts,
                            "zones": ahu["zones"],
                            "ca_acts": [0.0] * len(z_states),
                            "t_sa": float(t_out),
                            "q_rhs": [0.0] * len(z_states),
                            "ec_ahu": 0.0,
                        }
                    )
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
                    "r_eff": r_eff,
                    "t_mix": t_mix,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                    "ahu_feat": ahu_feat,
                    "ahu_res": ahu_res.astype(np.float32),
                    "pre_feat": pre_feat,
                    "pre_res": pre_res.astype(np.float32),
                    "t_out": float(t_out),
                    "z_obs_raw": z_obs_raw,
                    "z_states": z_states,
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

        hws_on, t_w_set_base, target_dp, dp_scale = optimize_hws_and_pump(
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

        # 3) Boiler Residual Head (chỉ kích hoạt khi HWS bật + có bồn Boiler + trời lạnh)
        t_w_set = t_w_set_base
        boiler_feat = None
        boiler_res = np.zeros(1, dtype=np.float64)
        if hws_on and has_boiler_tank is True and mean_oat < 285.0:
            need_blr = (
                (self.alpha_boiler != 0.0 and not self.boiler_head.is_zero)
                or self.explore_std > 0.0
                or self.record_rollout
            )
            if need_blr:
                boiler_feat = build_boiler_features(
                    t_w_sensor,
                    mean_oat,
                    max_v_20,
                    sum_v_20,
                    q_rh_tot,
                    max_building_heat_err,
                    hour,
                    dow,
                    self.evening_start_hour,
                    regime,
                    w_elec,
                    w_gas,
                )
                if self.alpha_boiler != 0.0 and not self.boiler_head.is_zero:
                    boiler_res = self.alpha_boiler * self.boiler_head.predict(boiler_feat)
                boiler_res = np.clip(
                    boiler_res + self._sample_explore(BOILER_SCALES),
                    -1.5 * BOILER_SCALES,
                    1.5 * BOILER_SCALES,
                )
                lo_tw, hi_tw = self.water_temp_bounds
                t_w_set = min(hi_tw, max(lo_tw, t_w_set_base + float(boiler_res[0])))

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

        q_rh_actual_tot = 0.0
        ec_ahu_tot = 0.0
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

            ca_list: list[float] = []
            qrh_list: list[float] = []
            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z.damper_idx is not None:
                    continuous[z.damper_idx] = normalize_to_action(d_z, d_lo, d_hi)
                if z.reheat_idx is not None:
                    continuous[z.reheat_idx] = normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = estimate_zone_reheat_watts(hws_on, v_z, dp_flow_ratio, ca_act, t_w_sensor, t_sa)
                z.record_action(ca_act, t_sa, q_reheat, True, d_z * z.v_max * flow_ratio * ahu_flow_ratio)
                q_rh_actual_tot += q_reheat
                ca_list.append(ca_act)
                qrh_list.append(q_reheat)

            v_act = v_dem * ahu_flow_ratio
            ec_ahu = w_elec * (
                v_act * AIR_CP_VOL * max(0.0, float(plan["t_mix"]) - t_sa) / CHILLER_COP
                + v_act * p_eff * (2.0 - float(plan["r_eff"])) / FAN_EFF
            )
            ec_ahu_tot += ec_ahu
            if self.record_rollout:
                ahu_logs.append(
                    {
                        "ahu_on": True,
                        "ahu_feat": plan["ahu_feat"],
                        "ahu_res": plan["ahu_res"],
                        "pre_feat": plan["pre_feat"],
                        "pre_res": plan["pre_res"],
                        "t_out": plan["t_out"],
                        "d_oat": float(d_oat_step),
                        "z_obs_raw": plan["z_obs_raw"],
                        "z_states": plan["z_states"],
                        "t_free_nexts": plan["t_free_nexts"],
                        "zones": ahu["zones"],
                        "ca_acts": ca_list,
                        "t_sa": float(t_sa),
                        "q_rhs": qrh_list,
                        "ec_ahu": float(ec_ahu),
                    }
                )

        if self.record_rollout:
            # Ước lượng phần tiêu thụ vật lý HWS (Boiler/ASHP + bơm) để World Model học phần dư
            ec_hws = 0.0
            if hws_on:
                p_pump = (sum_v_20 * PUMP_KV_MAX * math.sqrt(max(target_dp, 0.0)) / 3600.0) * max(target_dp, 0.0) * 1e5 / PUMP_EFF
                if has_boiler_tank is True:
                    loss = BOILER_UA_WK * max(0.0, t_w_sensor - mean_oat)
                    q_burn = max(0.0, BOILER_TANK_CAP_JK * (t_w_set - t_w_sensor) / 300.0 + q_rh_actual_tot + loss)
                    ec_hws = w_elec * p_pump + w_gas * q_burn
                else:
                    ec_hws = w_elec * (p_pump + q_rh_actual_tot / 3.0)
            self._pending_step = {
                "step_idx": self.step_idx,
                "hour": float(hour),
                "dow": int(dow),
                "regime_id": REGIME_TO_ID.get(regime, 0),
                "cm_f": float(cm_f),
                "mean_oat": float(mean_oat),
                "t_w_sensor": float(t_w_sensor),
                "t_w_set_base": float(t_w_set_base),
                "t_w_set": float(t_w_set),
                "hws_on": bool(hws_on),
                "has_boiler": bool(has_boiler_tank is True),
                "q_rh_tot": float(q_rh_actual_tot),
                "max_v_20": float(max_v_20),
                "sum_v_20": float(sum_v_20),
                "w_elec": float(w_elec),
                "w_gas": float(w_gas),
                "ec_phys_est": float(ec_ahu_tot + ec_hws),
                "boiler_feat": boiler_feat,
                "boiler_res": boiler_res.astype(np.float32),
                "ahu_logs": ahu_logs,
            }

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def attach_step_outcome(
        self,
        w_prod: float,
        w_eng: float,
        w_carb: float,
        next_obs: np.ndarray,
    ) -> None:
        """Gắn nhãn thực tế của bước kế tiếp sau `env.step()` vào `step_records`."""
        if not self.record_rollout or self._pending_step is None:
            return
        rec = self._pending_step
        self._pending_step = None

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        for a_log in rec["ahu_logs"]:
            next_temps = [
                self._denormalize_temp(float(next_obs[z.zt_idx]), fallback_temp)
                for z in a_log["zones"]
            ]
            a_log["next_temps"] = next_temps
            # Giải phóng tham chiếu object ZoneThermalModel thành snapshot float gọn
            a_log["thetas"] = [z.theta.astype(np.float32) for z in a_log["zones"]]
            del a_log["zones"]

        next_tw = rec["t_w_sensor"]
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(next_obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                next_tw = min(max(raw_tw, 285.0), 355.0)

        rec["w_prod"] = float(w_prod)
        rec["w_eng"] = float(w_eng)
        rec["w_carb"] = float(w_carb)
        rec["next_tw"] = float(next_tw)
        self.step_records.append(rec)
