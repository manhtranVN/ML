"""Bộ điều phối chính của nhánh ML/DL `PCNNDPCPolicy` (`v9_pcnn_dpc`).

Trách nhiệm của module này:
- Tái sử dụng toàn bộ lõi vật lý đã được kiểm chứng của `v8_paper_mpc` (0.00965, Top 120)
  nên không sao chép mã nguồn dư thừa.
- Kết hợp 2 mô hình ML/DL từ các bài báo uy tín:
  1. `PCNNThermalResidual` (Di Natale et al., 2022): dự đoán phần dư phi tuyến của Kalman-6
     mà bảo toàn 100% dấu vật lý ở mọi điểm ngoại suy.
  2. `DPCControlHead` (Drgoňa et al., 2021 / Chen et al., 2020): tinh chỉnh tường minh biên
     nhiệt độ & hệ số khuếch đại từ đầu vào TOU/quán tính nhiệt tường-sàn.
- Khi chưa nạp `artifacts` (`w_pcnn = w_dpc = 0.0`), suy biến chính xác 100% về `v8_paper_mpc`.
"""

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..v8_paper_mpc.ahu_mpc import (
    maybe_apply_free_cooling_storage,
    plan_ahu_airside,
    relax_zone_loads_kkt_terminal,
    should_kkt_coast_terminal,
)
from ..v8_paper_mpc.constants import (
    DEFAULT_V8_PARAMS,
    DESIGN_STATIC_PRESSURE_PA,
    MIN_STATIC_PRESSURE_PA,
    Q_NOISE_FLOOR_W,
    WEEKDAY_PRICE_CENTS_KWH,
    fuel_weights,
    normalize_to_action,
)
from ..v8_paper_mpc.hws_opt import (
    estimate_zone_reheat_watts,
    optimize_hws_and_pump,
    solve_vav_commands,
)
from ..v8_paper_mpc.policy import PaperEconomicMPCV8Policy
from ..v8_paper_mpc.schedule import decode_time
from .dpc_controller import DPCControlHead
from .pcnn_model import PCNNThermalResidual


def load_v9_artifacts(path: Path | str) -> dict[str, Any]:
    """Đọc file JSON chứa trọng số `pcnn_weights`, `dpc_weights`, `w_pcnn`, `w_dpc`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class PCNNDPCPolicy(PaperEconomicMPCV8Policy):
    """Nhánh ML/DL kết hợp PCNN (Di Natale 2022) + DPC (Drgoňa 2021) trên nền v8."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        artifacts: Mapping[str, Any] | None = None,
        record_rollout: bool = False,
    ) -> None:
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, params=params)
        art = artifacts or {}
        self.pcnn = PCNNThermalResidual.from_dict(art.get("pcnn_weights"))
        self.dpc = DPCControlHead.from_dict(art.get("dpc_weights"))
        self.w_pcnn = float(art.get("w_pcnn", 1.0 if art.get("pcnn_weights") else 0.0))
        self.w_dpc = float(art.get("w_dpc", 1.0 if art.get("dpc_weights") else 0.0))

        self.oat_hist: list[float] = []
        self.record_rollout = bool(record_rollout)
        self.rollout_records: list[dict[str, Any]] = []
        self._pending_zone_obs: dict[str, dict[str, Any]] = {}

    def _build_pcnn_and_dpc_features(
        self,
        z: Any,
        t_hat: float,
        t_wall_k: float,
        t_slab_k: float,
        sigma_z: float,
        t_out: float,
        cm_f: float,
        hour: float,
        d_oat_step: float,
    ) -> tuple[list[float], list[float], list[float]]:
        """Tạo 3 vector đặc trưng chuẩn hóa cho PCNN (`u`, `c`) và DPC (`z_dpc`)."""
        hod_rad = 2.0 * math.pi * (hour / 24.0)
        sin_h, cos_h = math.sin(hod_rad), math.cos(hod_rad)
        since_open = hour - float(self.morning_start_hour)
        is_pre_open = (
            1.0
            if (float(self.morning_start_hour) - 0.50 <= hour < float(self.morning_start_hour))
            else 0.0
        )
        post_open_decay = (
            max(0.0, 1.0 - since_open / 0.50) if (cm_f > 0.5 and 0.0 <= since_open < 0.50) else 0.0
        )

        u = [
            (t_out - t_hat) / 20.0,
            (t_wall_k - t_hat) / 5.0,
            (t_slab_k - t_hat) / 5.0,
        ]
        c = [sin_h, cos_h, cm_f, is_pre_open, post_open_decay, d_oat_step]

        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        h_idx = int(hour) % 24
        tou_now = (float(WEEKDAY_PRICE_CENTS_KWH[h_idx]) - 18.0) / 2.0
        tou_ahead_diff = (
            float(WEEKDAY_PRICE_CENTS_KWH[(h_idx + 2) % 24]) - float(WEEKDAY_PRICE_CENTS_KWH[h_idx])
        ) / 4.0
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 2.0, 0.0), 1.0)
        free_cool_avail = min(max((t_hat - t_out) / 10.0, -1.0), 1.0)

        z_dpc = [
            (t_hat - t_mid) / 2.0,
            u[0],
            u[1],
            u[2],
            sigma_z,
            float(z.theta[0]),
            tou_now,
            tou_ahead_diff,
            ttc_norm,
            free_cool_avail,
        ]
        return u, c, z_dpc

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Tính vector hành động kết hợp V8 Physics + PCNN residual + DPC head."""
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params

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
            raw_obs_list: list[float] = []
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
                raw_obs_list.append(t_obs)
                all_t_hat.append(st[0])

                # Ghi nhận dữ liệu huấn luyện (PCNN supervised target + DPC rollout context)
                if self.record_rollout and z.vav_id in self._pending_zone_obs:
                    prev = self._pending_zone_obs[z.vav_id]
                    ca_prev, t_sa_prev, q_rh_prev, on_prev = z.u_prev1
                    t_lin_1step = prev["t_free_lin"]
                    if on_prev:
                        b_kw = float(z.theta[0]) / 1000.0
                        t_lin_1step = (prev["t_obs"] + prev["lin_drift"] + b_kw * (ca_prev * t_sa_prev + q_rh_prev)) / (
                            1.0 + b_kw * ca_prev
                        )
                    prev["t_obs_next"] = t_obs
                    prev["t_lin_pred"] = t_lin_1step
                    self.rollout_records.append(prev)
            ahu_states.append(z_states)
            ahu_raw_t_obs.append(raw_obs_list)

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
        w_elec, w_gas = fuel_weights(hour, self.n_ahu)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []
        tts = float(self.morning_start_hour) - hour
        since_open = hour - float(self.morning_start_hour)
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)

        for ahu, z_states, raw_obs_list, t_out in zip(
            self.ahu_controllers, ahu_states, ahu_raw_t_obs, ahu_oats
        ):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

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
            gamma_h_list: list[float] = []
            gamma_c_list: list[float] = []

            for z, t_obs_now, (t_hat, t_wall_k, t_slab_k, sigma_z) in zip(
                ahu["zones"], raw_obs_list, z_states
            ):
                u_feat, c_feat, z_dpc = self._build_pcnn_and_dpc_features(
                    z, t_hat, t_wall_k, t_slab_k, sigma_z, t_out, cm_f, hour, d_oat_step
                )
                t_free_lin = z.predict_free_next(t_hat, t_wall_k, t_slab_k, t_out, cm_f)

                if self.record_rollout:
                    th = z.theta
                    lin_drift_obs = (
                        float(th[1]) * (float(z.t_wall_prev or t_obs_now) - t_obs_now)
                        + float(th[2]) * (float(z.t_slab_prev or t_obs_now) - t_obs_now)
                        + float(th[3]) * (t_out - t_obs_now)
                        + float(th[4])
                        + float(th[5]) * cm_f
                    )
                    self._pending_zone_obs[z.vav_id] = {
                        "u": u_feat,
                        "c": c_feat,
                        "z_dpc": z_dpc,
                        "t_obs": t_obs_now,
                        "t_wall": float(z.t_wall_prev or t_obs_now),
                        "t_slab": float(z.t_slab_prev or t_obs_now),
                        "t_free_lin": t_free_lin,
                        "lin_drift": lin_drift_obs,
                        "theta": [float(v) for v in th],
                        "t_out": t_out,
                        "cm_f": cm_f,
                        "hour": hour,
                        "regime": regime,
                        "comfort_lo": self.comfort_lo,
                        "comfort_hi": self.comfort_hi,
                        "w_elec": w_elec,
                        "w_gas": w_gas,
                    }

                t_free_next = t_free_lin
                if self.w_pcnn > 0.0 and not self.pcnn.is_zero:
                    t_free_next += self.w_pcnn * self.pcnn.predict(u_feat, c_feat)
                if regime == "occupied" and 0.0 <= since_open < 0.40 and t_hat > t_mid:
                    unlearned_ig = max(0.0, p["ig_drift_jump"] - float(z.theta[5]))
                    t_free_next += unlearned_ig * warm_gate * (1.0 - since_open / 0.40)

                if regime == "occupied":
                    dm_lo, dm_hi, d_gam = (
                        self.dpc.predict(z_dpc)
                        if (self.w_dpc > 0.0 and not self.dpc.is_zero)
                        else (0.0, 0.0, 0.0)
                    )
                    m_lo_z = min(
                        0.45, max(0.005, p["margin_lo_base"] + p["k_unc_margin"] * sigma_z + self.w_dpc * dm_lo)
                    )
                    m_hi_z = min(
                        0.55,
                        max(
                            0.005,
                            p["margin_hi_base"] + p["k_unc_margin"] * sigma_z + ig_cool_margin + self.w_dpc * dm_hi,
                        ),
                    )
                    t_lo_z = self.comfort_lo + m_lo_z
                    t_hi_z = self.comfort_hi - m_hi_z
                    if t_hi_z < t_lo_z + 0.30:
                        t_hi_z = t_lo_z + 0.30
                    gam_h = min(1.00, max(0.80, p["gamma_heat"] + self.w_dpc * d_gam))
                    gam_c = min(1.00, max(0.80, p["gamma_cool"] + self.w_dpc * d_gam))
                elif regime == "precond":
                    t_lo_z = max(
                        self.comfort_lo - p["unocc_heat_guard"],
                        self.comfort_lo + 0.06 + ig_heat_margin - p["precond_heat_rate"] * lead_hr,
                    )
                    t_hi_z = min(
                        self.comfort_hi + p["unocc_cool_guard"],
                        self.comfort_hi - 0.06 - ig_cool_margin + p["precond_cool_rate"] * lead_hr,
                    )
                    gam_h, gam_c = p["gamma_heat"], p["gamma_cool"]
                else:
                    t_lo_z = self.comfort_lo - p["unocc_heat_guard"]
                    t_hi_z = self.comfort_hi + p["unocc_cool_guard"]
                    gam_h, gam_c = p["gamma_heat"], p["gamma_cool"]

                t_hats.append(t_hat)
                t_free_nexts.append(t_free_next)
                t_lo_list.append(t_lo_z)
                t_hi_list.append(t_hi_z)
                gamma_h_list.append(gam_h)
                gamma_c_list.append(gam_c)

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
                for z, t_hat, tf, tl, thi, gh, gc in zip(
                    ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_h_list, gamma_c_list
                ):
                    if t_hat < tl:
                        z.int_k = min(1.5, max(0.0, z.int_k) + p["ki_zone"] * (tl - t_hat))
                    elif t_hat > thi:
                        z.int_k = max(-1.5, min(0.0, z.int_k) + p["ki_zone"] * (thi - t_hat))
                    else:
                        z.int_k *= 0.7

                    c_eff_z = 1000.0 / float(z.theta[0])
                    if tf < tl or t_hat < tl:
                        q_req = c_eff_z * max(0.0, gh * (tl - tf) + z.int_k)
                    elif tf > thi or t_hat > thi:
                        q_req = c_eff_z * min(0.0, gc * (thi - tf) + z.int_k)
                    else:
                        q_req = 0.0
                    q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)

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
