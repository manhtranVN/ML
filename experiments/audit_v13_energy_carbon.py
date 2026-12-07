"""Kiểm toán chi tiết tiêu thụ năng lượng & phát thải carbon theo thiết bị và chế độ của `v13_gnn_rl_mpc`.

Chỉ chạy trên 4 kịch bản `train_data/` (TUYỆT ĐỐI KHÔNG đọc `val_data/`) để định lượng
chính xác nguồn gốc 99% `w_eng_loss + w_carb_loss` còn lại nhằm định hướng `v14`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
from smart_buildings.policies.v13_gnn_rl_mpc import GNNRLMPCV13Policy
from smart_buildings.smart_control.proto import smart_control_building_pb2
from smart_buildings.smart_control.simulator import air_handler as air_handler_py
from smart_buildings.smart_control.simulator import constants as sim_const
from smart_buildings.smart_control.simulator import smart_device
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
OUT_JSON = ROOT / "results" / "audit_v13_energy_carbon.json"

AUDIT_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin"),
]

STEPS_PER_EPISODE = 1440  # 5 ngày = 1440 bước x 5 phút


def _decode_time_from_obs(meta: dict[str, Any], obs: np.ndarray) -> tuple[float, int]:
    names = {n: i for i, n in enumerate(meta["observation_field_names"])}
    hs, hc = names.get("hod_sin_000", -1), names.get("hod_cos_000", -1)
    ds, dc = names.get("dow_sin_000", -1), names.get("dow_cos_000", -1)
    if hs >= 0 and hc >= 0:
        ang = math.atan2(float(obs[hs]), float(obs[hc]))
        if ang < 0.0:
            ang += 2.0 * math.pi
        hour = 24.0 * ang / (2.0 * math.pi)
    else:
        hour = 12.0
    if ds >= 0 and dc >= 0:
        ang = math.atan2(float(obs[ds]), float(obs[dc]))
        if ang < 0.0:
            ang += 2.0 * math.pi
        dow = int(round(7.0 * ang / (2.0 * math.pi))) % 7
    else:
        dow = 0
    return hour, dow


def _classify_bucket(hour: float, dow: int, comfort_mode: bool, occ: float, any_ahu_on: bool, hws_on: bool) -> str:
    if comfort_mode:
        if occ <= 1e-4:
            return "occ_zero_people"
        if hour < 9.0:
            return "occ_06_09"
        if hour < 12.0:
            return "occ_09_12"
        if hour < 17.0:
            return "occ_12_17_peak"
        return "occ_17_19_term"
    if (dow < 5) and (0.0 <= 6.0 - hour <= 3.0) and (any_ahu_on or hws_on):
        return "precond"
    return "unocc_night_wknd"


def _audit_scenario_worker(task: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    name, cfg_rel, weights = task
    assert "val_data" not in cfg_rel.lower(), f"FORBIDDEN val_data access: {cfg_rel}"
    t0 = time.perf_counter()

    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = GNNRLMPCV13Policy(meta, spec, artifacts=weights)
    tr = SimulationTracker(env, capture_snapshots=False)

    obs, _ = env.reset()
    sim = env.building.simulator
    hvac = sim._hvac
    rf = env.reward_function
    pw, ew, cw = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    elec_model = rf._electricity_energy_cost
    gas_model = rf._natural_gas_energy_cost
    max_elec_rate = float(rf._max_electricity_rate)
    max_gas_rate = float(rf._max_natural_gas_rate)
    dt_sec = float(sim.time_step_sec)

    ahus = list(hvac.air_handler.ahus) if isinstance(hvac.air_handler, air_handler_py.AirHandlerSystem) else [hvac.air_handler]
    hws = hvac.hot_water_system
    heat_source = hws._heat_source
    is_boiler = hws.heat_source_device_type == smart_control_building_pb2.DeviceInfo.DeviceType.BLR
    vavs_by_ahu: dict[str, list[Any]] = {a.device_id(): [] for a in ahus}
    for v in hvac.vavs.values():
        vavs_by_ahu.setdefault(v.air_handler.device_id(), []).append(v)

    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])
    step_count = 0

    # Thiết bị tích lũy (w_eng_loss + w_carb_loss per step, chia STEPS_PER_EPISODE ở cuối)
    dev_keys = (
        "ahu_intake_fan",
        "ahu_exhaust_fan",
        "ahu_chiller",
        "hws_pump",
        "boiler_gas",
        "ashp_elec",
    )
    dev_eng = {k: 0.0 for k in dev_keys}
    dev_carb = {k: 0.0 for k in dev_keys}
    dev_kwh = {k: 0.0 for k in dev_keys}

    # Chi tiết Boiler (Watt-hours hoặc mean Watts)
    boiler_coil_w_sum = 0.0
    boiler_loss_w_sum = 0.0
    boiler_burner_w_sum = 0.0
    boiler_off_ec_sum = 0.0
    boiler_off_steps = 0
    tank_temps: list[float] = []
    tank_1855_temps: list[float] = []
    tank_0600_temps: list[float] = []

    # Chi tiết chế độ thời gian
    buckets: dict[str, dict[str, float]] = {}

    def _add_bucket(bname: str, pl: float, el: float, cl: float) -> None:
        b = buckets.setdefault(bname, {"steps": 0.0, "prod": 0.0, "eng": 0.0, "carb": 0.0})
        b["steps"] += 1.0
        b["prod"] += pl
        b["eng"] += el
        b["carb"] += cl

    # Chi tiết lãng phí vật lý
    ahu_on_steps = 0
    ahu_total_steps = 0
    p_gt_205_steps = 0
    p_on_vals: list[float] = []
    p_gt_205_excess_fan_w_sum = 0.0
    p_gt_205_excess_oa_w_sum = 0.0
    p_gt_205_n_high_damper: list[tuple[int, int]] = []

    vent_oa_active_w_sum = 0.0
    vent_oa_idle_w_sum = 0.0
    vent_oa_active_ec_sum = 0.0
    vent_oa_idle_ec_sum = 0.0

    simul_cool_heat_steps = 0
    simul_chiller_w_sum = 0.0
    simul_coil_w_sum = 0.0
    tempering_reheat_w_sum = 0.0
    tempering_reheat_ec_sum = 0.0

    # Biên deadband lúc có người
    occ_heat_margin_k: list[float] = []
    occ_cool_margin_k: list[float] = []
    occ_zone_steps = 0
    occ_exc_steps = 0

    tot_prod_loss = 0.0
    tot_eng_loss = 0.0
    tot_carb_loss = 0.0
    max_attr_rel_err = 0.0

    for step_idx in range(STEPS_PER_EPISODE):
        hour_pre, dow_pre = _decode_time_from_obs(meta, obs)
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
        rc = tr.reward_components[-1]
        step_count += 1

        p_loss = -pw * float(rc["normalized_productivity_regret"])
        e_loss = ew * float(rc["normalized_energy_cost"])
        c_loss = cw * float(rc["normalized_carbon_emission"])
        tot_prod_loss += p_loss
        tot_eng_loss += e_loss
        tot_carb_loss += c_loss

        ts_end = sim.current_timestamp
        ts_start = ts_end
        ts_stop = ts_start + pd.Timedelta(dt_sec, unit="s")

        # Hệ số quy đổi chính xác từ $ và kgCO2 về w_eng_loss / w_carb_loss tại bước này
        max_elec_cost = float(elec_model.cost(ts_start, ts_stop, max_elec_rate))
        max_gas_cost = float(gas_model.cost(ts_start, ts_stop, max_gas_rate))
        denom_cost = max(max_elec_cost + max_gas_cost, 1e-18)

        max_elec_c = float(elec_model.carbon(ts_start, ts_stop, max_elec_rate))
        max_gas_c = float(gas_model.carbon(ts_start, ts_stop, max_gas_rate))
        denom_carb = max(max_elec_c + max_gas_c, 1e-18)

        # Điện & gas từng thiết bị (W) tại reward timestamp giống hệt sim.reward_info()
        avg_temps = sim.building.get_zone_average_temps()
        recirc_temps = sim._recirculation_temps(avg_temps)
        amb_temp = float(sim.weather_controller.get_current_temp(ts_start))

        intake_w = float(hvac.air_handler.compute_intake_fan_energy_rate())
        exhaust_w = float(hvac.air_handler.compute_exhaust_fan_energy_rate())
        recirc_in = recirc_temps if isinstance(hvac.air_handler, air_handler_py.AirHandlerSystem) else recirc_temps[ahus[0].device_id()]
        chiller_w = abs(float(hvac.air_handler.compute_cooling_electrical_energy_rate(recirc_in, amb_temp)))
        pump_w = abs(float(hws.compute_pump_power()))

        if is_boiler:
            boiler_w = max(0.0, float(hws.compute_thermal_energy_rate(hws.return_water_temperature_sensor, amb_temp)))
            ashp_w = 0.0
        else:
            boiler_w = 0.0
            ashp_w = abs(float(hws.compute_thermal_energy_rate(hws.return_water_temperature_sensor, amb_temp)))

        dev_watts = {
            "ahu_intake_fan": intake_w,
            "ahu_exhaust_fan": exhaust_w,
            "ahu_chiller": chiller_w,
            "hws_pump": pump_w,
            "boiler_gas": boiler_w,
            "ashp_elec": ashp_w,
        }

        step_e_sum = 0.0
        step_c_sum = 0.0
        for dk, w_val in dev_watts.items():
            if w_val <= 0.0:
                continue
            model = gas_model if dk == "boiler_gas" else elec_model
            u_cost = float(model.cost(ts_start, ts_stop, w_val))
            u_carb = float(model.carbon(ts_start, ts_stop, w_val))
            el = ew * u_cost / denom_cost
            cl = cw * u_carb / denom_carb
            dev_eng[dk] += el
            dev_carb[dk] += cl
            dev_kwh[dk] += w_val * (dt_sec / 3600.0) / 1000.0
            step_e_sum += el
            step_c_sum += cl

        rel_err = abs((step_e_sum + step_c_sum) - (e_loss + c_loss)) / max(e_loss + c_loss, 1e-12)
        if (e_loss + c_loss) > 1e-7 and rel_err > max_attr_rel_err:
            max_attr_rel_err = rel_err

        # Chia tỷ lệ điện / USD để quy đổi trực tiếp Watt nhiệt sang tác động MAE!
        # Với làm mát Chiller: chi phí biên của 1W tải gió tươi lạnh qua AHU là (chiller_W / Q_cool_W) -> 1/COP điện
        elec_unit_ec = (
            ew * float(elec_model.cost(ts_start, ts_stop, 1.0)) / denom_cost
            + cw * float(elec_model.carbon(ts_start, ts_stop, 1.0)) / denom_carb
        )
        gas_unit_ec = (
            ew * float(gas_model.cost(ts_start, ts_stop, 1.0)) / denom_cost
            + cw * float(gas_model.carbon(ts_start, ts_stop, 1.0)) / denom_carb
        )

        # Kiểm tra Boiler chi tiết
        t_w_now = float(hws.supply_water_temperature_sensor)
        hws_on_now = hws.run_command == smart_device.RunStatus.ON
        if is_boiler:
            tank_temps.append(t_w_now)
            if dow_pre < 5 and abs(hour_pre - 6.0) < 0.05:
                tank_0600_temps.append(t_w_now)
            if dow_pre < 5 and abs(hour_pre - (19.0 - 1.0 / 12.0)) < 0.05:
                tank_1855_temps.append(t_w_now)

            total_coil_step_w = 0.0
            for a in ahus:
                t_ret_a = recirc_temps.get(a.device_id(), amb_temp)
                t_sa_a = float(a.get_supply_air_temp(t_ret_a, amb_temp))
                for v in vavs_by_ahu[a.device_id()]:
                    total_coil_step_w += max(0.0, float(v.compute_reheat_energy_rate(t_sa_a, t_w_now)))
            loss_w = float(heat_source.compute_thermal_dissipation_rate(t_w_now, amb_temp)) if hasattr(heat_source, "compute_thermal_dissipation_rate") else 0.0
            boiler_coil_w_sum += total_coil_step_w
            boiler_loss_w_sum += loss_w
            boiler_burner_w_sum += boiler_w
            if not hws_on_now:
                boiler_off_steps += 1
                boiler_off_ec_sum += boiler_w * gas_unit_ec

        # Kiểm tra từng AHU (quạt, áp suất, gió tươi rảnh vs hoạt động, đồng thời Cool + Reheat)
        any_ahu_on = False
        for a in ahus:
            ahu_total_steps += 1
            if a.run_command != smart_device.RunStatus.ON:
                continue
            any_ahu_on = True
            ahu_on_steps += 1
            p_st = float(a.supply_air_static_pressure_setpoint)
            p_on_vals.append(p_st)
            t_ret_a = float(recirc_temps.get(a.device_id(), amb_temp))
            t_sa_a = float(a.get_supply_air_temp(t_ret_a, amb_temp))
            recirc_a = float(a.recirculation)
            vlist = vavs_by_ahu[a.device_id()]

            ahu_chill_th_w = max(0.0, -float(a.compute_thermal_energy_rate(t_ret_a, amb_temp)))
            ahu_coil_th_w = 0.0

            n_hi_damp = 0
            v_idle_tot = 0.0
            for v in vlist:
                d_v = float(v.damper_setting)
                r_v = float(v.reheat_valve_setting)
                fl_v = float(v.flow_rate_demand)
                if d_v > 0.85:
                    n_hi_damp += 1
                is_idle = (d_v <= 0.105) and (r_v <= 0.005)
                q_rh_v = max(0.0, float(v.compute_reheat_energy_rate(t_sa_a, t_w_now)))
                ahu_coil_th_w += q_rh_v

                # Tải nhiệt từ gió tươi ngoài trời (tốn nhiệt hoặc tốn điện làm mát tùy mùa)
                oa_flow_v = (1.0 - recirc_a) * fl_v
                oa_heat_need_w = oa_flow_v * sim_const.AIR_DENSITY * sim_const.AIR_HEAT_CAPACITY * max(0.0, t_ret_a - amb_temp)
                oa_cool_need_w = oa_flow_v * sim_const.AIR_DENSITY * sim_const.AIR_HEAT_CAPACITY * max(0.0, amb_temp - t_ret_a)
                # Gió ngoài trời mát khi tòa cần sưởi vẫn làm lạnh trực tiếp qua AHU (t_sa <= t_ret) -> tốn gas reheat!
                if is_idle:
                    v_idle_tot += fl_v
                    vent_oa_idle_w_sum += oa_heat_need_w + oa_cool_need_w
                    vent_oa_idle_ec_sum += oa_heat_need_w * gas_unit_ec + (oa_cool_need_w / max(float(a._cooling_cop), 1.0)) * elec_unit_ec
                else:
                    vent_oa_active_w_sum += oa_heat_need_w + oa_cool_need_w
                    vent_oa_active_ec_sum += oa_heat_need_w * gas_unit_ec + (oa_cool_need_w / max(float(a._cooling_cop), 1.0)) * elec_unit_ec

                # Reheat dùng chỉ để hâm gió cấp lạnh T_sa < T_zone (tempering)
                zt_v = float(v.zone_air_temperature)
                if q_rh_v > 10.0 and t_sa_a < zt_v:
                    temp_w = min(q_rh_v, fl_v * sim_const.AIR_DENSITY * sim_const.AIR_HEAT_CAPACITY * max(0.0, zt_v - t_sa_a))
                    tempering_reheat_w_sum += temp_w
                    tempering_reheat_ec_sum += temp_w * gas_unit_ec

            if p_st > 205.0:
                p_gt_205_steps += 1
                p_gt_205_n_high_damper.append((n_hi_damp, len(vlist)))
                v_at_200 = v_idle_tot * math.sqrt(200.0 / max(p_st, 200.0))
                v_ex_idle = max(0.0, v_idle_tot - v_at_200)
                ex_oa_w = (1.0 - recirc_a) * v_ex_idle * sim_const.AIR_DENSITY * sim_const.AIR_HEAT_CAPACITY * abs(t_ret_a - amb_temp)
                p_gt_205_excess_oa_w_sum += ex_oa_w
                # Ước lượng thêm công quạt tĩnh ở các vùng idle + tăng P trên vùng còn lại
                ex_fan_w = (float(a.air_flow_rate) * (p_st - 200.0) * (2.0 - recirc_a)) / max(float(a.fan_efficiency), 0.1)
                p_gt_205_excess_fan_w_sum += ex_fan_w

            if ahu_chill_th_w > 100.0 and ahu_coil_th_w > 100.0:
                simul_cool_heat_steps += 1
                simul_chiller_w_sum += ahu_chill_th_w
                simul_coil_w_sum += ahu_coil_th_w

        # Kiểm toán biên deadband & chế độ
        cm_now = bool(hvac.is_comfort_mode(sim.current_timestamp - pd.Timedelta(dt_sec, unit="s")))
        occ_now = float(rc["total_occupancy"])
        bname = _classify_bucket(hour_pre, dow_pre, cm_now, occ_now, any_ahu_on, hws_on_now)
        _add_bucket(bname, p_loss, e_loss, c_loss)

        if cm_now and occ_now > 1e-4:
            for v in hvac.vavs.values():
                zt = float(v.zone_air_temperature)
                occ_zone_steps += 1
                if zt < comfort_lo - 1e-6 or zt > comfort_hi + 1e-6:
                    occ_exc_steps += 1
                if amb_temp < comfort_lo:
                    occ_heat_margin_k.append(zt - comfort_lo)
                else:
                    occ_cool_margin_k.append(comfort_hi - zt)

        if term or trunc:
            break

    n_inv = 1.0 / max(step_count, 1)
    tot_mae = (tot_prod_loss + tot_eng_loss + tot_carb_loss) * n_inv

    # Tính năng lượng tồn bình Boiler cuối tập & lúc 18:55 chưa xả hết
    cap_jk = sim_const.WATER_HEAT_CAPACITY * sim_const.WATER_DENSITY * float(getattr(heat_source, "_water_capacity", 1.5)) if is_boiler else 0.0
    mean_1855_tw = float(np.mean(tank_1855_temps)) if tank_1855_temps else (tank_temps[-1] if tank_temps else 310.0)
    end_tw = tank_temps[-1] if tank_temps else 310.0

    del env, meta, spec, pol, tr, obs
    gc.collect()

    return {
        "scenario": name,
        "steps": step_count,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mae_zero": tot_mae,
        "w_prod_loss": tot_prod_loss * n_inv,
        "w_eng_loss": tot_eng_loss * n_inv,
        "w_carb_loss": tot_carb_loss * n_inv,
        "max_attr_rel_err": max_attr_rel_err,
        "devices": {
            dk: {
                "eng_mae": dev_eng[dk] * n_inv,
                "carb_mae": dev_carb[dk] * n_inv,
                "ec_mae": (dev_eng[dk] + dev_carb[dk]) * n_inv,
                "share_pct": ((dev_eng[dk] + dev_carb[dk]) * n_inv / max(tot_mae, 1e-12)) * 100.0,
                "kwh_total": dev_kwh[dk],
            }
            for dk in dev_keys
        },
        "buckets": {
            bk: {
                "steps": int(bv["steps"]),
                "mae_contrib": (bv["prod"] + bv["eng"] + bv["carb"]) * n_inv,
                "prod_contrib": bv["prod"] * n_inv,
                "ec_contrib": (bv["eng"] + bv["carb"]) * n_inv,
                "share_pct": ((bv["eng"] + bv["carb"] + bv["prod"]) * n_inv / max(tot_mae, 1e-12)) * 100.0,
            }
            for bk, bv in buckets.items()
        },
        "boiler_detail": {
            "is_boiler": is_boiler,
            "mean_burner_kw": (boiler_burner_w_sum * n_inv) / 1000.0,
            "mean_coil_reheat_kw": (boiler_coil_w_sum * n_inv) / 1000.0,
            "mean_tank_loss_kw": (boiler_loss_w_sum * n_inv) / 1000.0,
            "burner_while_hws_off_steps": boiler_off_steps,
            "burner_while_hws_off_ec_mae": boiler_off_ec_sum * n_inv,
            "tank_temp_min": min(tank_temps) if tank_temps else None,
            "tank_temp_mean": float(np.mean(tank_temps)) if tank_temps else None,
            "tank_temp_max": max(tank_temps) if tank_temps else None,
            "tank_temp_0600_mean": float(np.mean(tank_0600_temps)) if tank_0600_temps else None,
            "tank_temp_1855_mean": mean_1855_tw if is_boiler else None,
            "tank_temp_end": end_tw if is_boiler else None,
            "tank_cap_kwh_per_k": cap_jk / 3.6e6,
        },
        "waste_audit": {
            "ahu_on_frac_pct": 100.0 * ahu_on_steps / max(ahu_total_steps, 1),
            "p_gt_205_frac_of_on_pct": 100.0 * p_gt_205_steps / max(ahu_on_steps, 1),
            "p_on_mean_pa": float(np.mean(p_on_vals)) if p_on_vals else 0.0,
            "p_on_max_pa": max(p_on_vals) if p_on_vals else 0.0,
            "p_gt_205_mean_excess_fan_kw": (p_gt_205_excess_fan_w_sum / max(ahu_on_steps, 1)) / 1000.0,
            "p_gt_205_mean_excess_oa_kw": (p_gt_205_excess_oa_w_sum / max(ahu_on_steps, 1)) / 1000.0,
            "p_gt_205_mean_high_damper_ratio": (
                float(np.mean([h / max(t, 1) for h, t in p_gt_205_n_high_damper])) if p_gt_205_n_high_damper else 0.0
            ),
            "vent_oa_idle_mean_kw": (vent_oa_idle_w_sum / max(step_count * len(ahus), 1)) / 1000.0,
            "vent_oa_idle_ec_mae": vent_oa_idle_ec_sum * n_inv,
            "vent_oa_active_mean_kw": (vent_oa_active_w_sum / max(step_count * len(ahus), 1)) / 1000.0,
            "vent_oa_active_ec_mae": vent_oa_active_ec_sum * n_inv,
            "simul_cool_heat_ahu_steps": simul_cool_heat_steps,
            "simul_chiller_mean_kw": (simul_chiller_w_sum / max(step_count * len(ahus), 1)) / 1000.0,
            "simul_coil_mean_kw": (simul_coil_w_sum / max(step_count * len(ahus), 1)) / 1000.0,
            "tempering_reheat_mean_kw": (tempering_reheat_w_sum * n_inv) / 1000.0,
            "tempering_reheat_ec_mae": tempering_reheat_ec_sum * n_inv,
            "occ_heat_margin_mean_k": float(np.mean(occ_heat_margin_k)) if occ_heat_margin_k else None,
            "occ_heat_margin_p25_k": float(np.percentile(occ_heat_margin_k, 25)) if occ_heat_margin_k else None,
            "occ_cool_margin_mean_k": float(np.mean(occ_cool_margin_k)) if occ_cool_margin_k else None,
            "occ_cool_margin_p25_k": float(np.percentile(occ_cool_margin_k, 25)) if occ_cool_margin_k else None,
            "occ_exc_zone_pct": 100.0 * occ_exc_steps / max(occ_zone_steps, 1),
        },
    }


def main() -> None:
    weights = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    # In các tên field quan sát duy nhất (rút gọn VAV) trên 1 kịch bản
    sample_gin = ROOT / AUDIT_SCENARIOS[0][1]
    env0 = load_hybrid_environment(str(sample_gin))
    env0._metrics_path = None
    meta0 = create_building_meta_data(env0, sample_gin.parent)
    non_vav_fields = [f for f in meta0["observation_field_names"] if not f.startswith("VAV_")]
    vav_suffixes = sorted({f.split("_", 2)[-1] for f in meta0["observation_field_names"] if f.startswith("VAV_")})
    del env0, meta0
    gc.collect()

    print("=== Observation Fields ===", flush=True)
    print(f"Non-VAV ({len(non_vav_fields)}): {non_vav_fields}", flush=True)
    print(f"VAV suffixes: {vav_suffixes}\n", flush=True)

    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_audit_scenario_worker, [(nm, cfg, weights) for nm, cfg in AUDIT_SCENARIOS]))

    print("=== 1. DEVICE-LEVEL ATTRIBUTION (Exact MAE = prod + eng + carb) ===", flush=True)
    for r in results:
        print(
            f"\n[{r['scenario']}] MAE={r['mae_zero']:.6f} "
            f"(prod={r['w_prod_loss']:.6f}, eng={r['w_eng_loss']:.6f}, carb={r['w_carb_loss']:.6f}) "
            f"| attr_err={r['max_attr_rel_err']:.2e}",
            flush=True,
        )
        for dk, dv in r["devices"].items():
            if dv["ec_mae"] > 1e-7:
                print(
                    f"  - {dk:16s}: ec_mae={dv['ec_mae']:.6f} ({dv['share_pct']:5.1f}%) "
                    f"[eng={dv['eng_mae']:.6f}, carb={dv['carb_mae']:.6f}, kWh={dv['kwh_total']:8.1f}]",
                    flush=True,
                )

    print("\n=== 2. TIME-OF-DAY / REGIME ATTRIBUTION ===", flush=True)
    for r in results:
        print(f"\n[{r['scenario']}]", flush=True)
        for bk, bv in sorted(r["buckets"].items(), key=lambda x: -x[1]["mae_contrib"]):
            print(
                f"  - {bk:18s}: steps={bv['steps']:4d} | mae_c={bv['mae_contrib']:.6f} ({bv['share_pct']:5.1f}%) "
                f"[prod={bv['prod_contrib']:.6f}, ec={bv['ec_contrib']:.6f}]",
                flush=True,
            )

    print("\n=== 3. PHYSICAL WASTE & LEVERAGE AUDIT ===", flush=True)
    for r in results:
        bd = r["boiler_detail"]
        wa = r["waste_audit"]
        print(f"\n[{r['scenario']}]", flush=True)
        if bd["is_boiler"]:
            print(
                f"  Boiler : burner={bd['mean_burner_kw']:.2f}kW | coil={bd['mean_coil_reheat_kw']:.2f}kW "
                f"| tank_loss={bd['mean_tank_loss_kw']:.2f}kW | off_burner_ec={bd['burner_while_hws_off_ec_mae']:.6f} ({bd['burner_while_hws_off_steps']}st)",
                flush=True,
            )
            print(
                f"  Tank T : min={bd['tank_temp_min']:.2f} mean={bd['tank_temp_mean']:.2f} max={bd['tank_temp_max']:.2f} "
                f"| 06:00={bd['tank_temp_0600_mean']} | 18:55={bd['tank_temp_1855_mean']:.2f} | end={bd['tank_temp_end']:.2f}",
                flush=True,
            )
        print(
            f"  AHU/P  : ON={wa['ahu_on_frac_pct']:.1f}% | P>205Pa={wa['p_gt_205_frac_of_on_pct']:.1f}% "
            f"(mean={wa['p_on_mean_pa']:.0f}Pa, max={wa['p_on_max_pa']:.0f}Pa, hi_damp={wa['p_gt_205_mean_high_damper_ratio']*100:.1f}%) "
            f"| ex_fan={wa['p_gt_205_mean_excess_fan_kw']:.2f}kW ex_OA={wa['p_gt_205_mean_excess_oa_kw']:.2f}kW",
            flush=True,
        )
        print(
            f"  OA Tax : idle_OA={wa['vent_oa_idle_mean_kw']:.2f}kW (ec={wa['vent_oa_idle_ec_mae']:.6f}) "
            f"| active_OA={wa['vent_oa_active_mean_kw']:.2f}kW (ec={wa['vent_oa_active_ec_mae']:.6f})",
            flush=True,
        )
        print(
            f"  Coupled: simul_cool+heat={wa['simul_cool_heat_ahu_steps']} | chill={wa['simul_chiller_mean_kw']:.2f}kW coil={wa['simul_coil_mean_kw']:.2f}kW "
            f"| tempering_rh={wa['tempering_reheat_mean_kw']:.2f}kW (ec={wa['tempering_reheat_ec_mae']:.6f})",
            flush=True,
        )
        print(
            f"  Margin : heat_margin={wa['occ_heat_margin_mean_k']} (p25={wa['occ_heat_margin_p25_k']}) "
            f"| cool_margin={wa['occ_cool_margin_mean_k']} (p25={wa['occ_cool_margin_p25_k']}) "
            f"| occ_exc={wa['occ_exc_zone_pct']:.2f}%",
            flush=True,
        )

    mean_mae = float(np.mean([r["mae_zero"] for r in results]))
    print(f"\n=== Check-2 Mean MAE={mean_mae:.6f} | Done in {time.perf_counter()-t0:.1f}s ===", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "non_vav_fields": non_vav_fields,
                "vav_suffixes": vav_suffixes,
                "check2_mean_mae": mean_mae,
                "scenarios": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
