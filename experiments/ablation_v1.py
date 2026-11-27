"""Controlled 1-change-at-a-time ablation on PIDWaterResetPolicy (building_train_8, 576 steps)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

# Verified 576-step pid_water baseline reference on building_train_8 (from benchmark_v1).
PID_WATER_REF = {
    "fairbanks_8": {
        "total_reward": -21.602,
        "mae_zero": 0.037503,
        "prod_regret": -20.41,
        "energy_cost": 17.40,
        "carbon_emission": 29.38,
    },
    "phoenix_4": {
        "total_reward": -64.820,
        "mae_zero": 0.112535,
        "prod_regret": -63.77,
        "energy_cost": 92.78,
        "carbon_emission": 40.00,
    },
    "singapore_7": {
        "total_reward": -52.658,
        "mae_zero": 0.091421,
        "prod_regret": -53.79,
        "energy_cost": 69.51,
        "carbon_emission": 32.42,
    },
}


class AblationA_HwsOffCool(PIDWaterResetPolicy):
    """A: Turn HWS discrete + pump + boiler OFF when no zone needs reheat."""

    name = "A_hws_off_cool"

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        action = super().get_action(obs)
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        any_reheat = False
        for ctrl in self.ahu_controllers:
            if disc[ctrl["run_discrete_idx"]] == 1:
                if cont[ctrl["temp_idx"]] > 0.0:
                    any_reheat = True
                    break
                for _, _, act_idx in ctrl["zones"]:
                    r_idx = act_idx.get("reheat_valve_percentage_command")
                    if r_idx is not None and cont[r_idx] > -0.999:
                        any_reheat = True
                        break
            if any_reheat:
                break

        if not any_reheat:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 0
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = -1.0
            if self.water_temp_idx is not None:
                cont[self.water_temp_idx] = -1.0

        return action


class AblationB_AntiOvercool(PIDWaterResetPolicy):
    """B: Guard against overcooling cold zones in cooling AHUs + damper floor for cold zones."""

    name = "B_anti_overcool"

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        action = super().get_action(obs)
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        hour, day = self._get_hour_and_day(obs)
        is_work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        low, _high = self.comfort_temp_window if is_work else self.eco_temp_window

        for ctrl in self.ahu_controllers:
            if disc[ctrl["run_discrete_idx"]] != 1:
                continue
            u_raw = float(cont[ctrl["temp_idx"]])
            if u_raw >= 0.0:
                continue

            zone_temps = [
                self._denormalize_zone_temp(float(obs[z_idx]))
                for _, z_idx, _ in ctrl["zones"]
            ]
            if not zone_temps:
                continue
            min_t = min(zone_temps)

            if min_t < low + 2.0:
                alpha = float(np.clip((low + 2.0 - min_t) / 2.0, 0.0, 1.0))
                sat_floor = -1.0 + 0.8 * alpha
                cont[ctrl["temp_idx"]] = np.float32(max(u_raw, sat_floor))

            if min_t < low + 0.5 and ctrl["pressure_idx"] is not None:
                p_cap = 1.0 - 1.2 * float(np.clip((low + 0.5 - min_t) / 2.0, 0.0, 1.0))
                cont[ctrl["pressure_idx"]] = np.float32(
                    min(float(cont[ctrl["pressure_idx"]]), p_cap)
                )

            for (_, z_idx, act_idx), t_z in zip(ctrl["zones"], zone_temps):
                if t_z < low:
                    d_idx = act_idx.get("supply_air_damper_percentage_command")
                    if d_idx is not None:
                        cont[d_idx] = np.float32(-1.0)

        return action


class AblationC_PrecondEco(PIDWaterResetPolicy):
    """C: Precondition during comfort_mode_soon (pressure<= -0.2) + tighten weekday eco_hi when hot."""

    name = "C_precond_eco"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        names = list(self.field_names)
        self._cn_idx = names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        self._cs_idx = names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        self._oat_indices = [
            ctrl["oat_idx"] for ctrl in self.ahu_controllers if ctrl.get("oat_idx") is not None
        ]

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        c_now = bool(obs[self._cn_idx] > 0.5) if self._cn_idx is not None else False
        c_soon = bool(obs[self._cs_idx] > 0.5) if self._cs_idx is not None else False
        is_precond = (not c_now) and c_soon

        saved_eco = self.eco_temp_window
        try:
            if is_precond:
                self.eco_temp_window = self.comfort_temp_window
            elif not c_now:
                _hour, day = self._get_hour_and_day(obs)
                if day < 5 and self._oat_indices:
                    oats = [float(obs[i]) for i in self._oat_indices if np.isfinite(obs[i])]
                    if oats and float(np.mean(oats)) > self.comfort_temp_window[1]:
                        self.eco_temp_window = (
                            saved_eco[0],
                            self.comfort_temp_window[1] + 0.2,
                        )
            action = super().get_action(obs)
        finally:
            self.eco_temp_window = saved_eco

        if is_precond:
            cont = action["continuous_action"]
            disc = action["discrete_action"]
            for ctrl in self.ahu_controllers:
                if disc[ctrl["run_discrete_idx"]] == 1 and ctrl["pressure_idx"] is not None:
                    cont[ctrl["pressure_idx"]] = np.float32(
                        min(float(cont[ctrl["pressure_idx"]]), -0.2)
                    )

        return action


class AblationD_G36FanSat(PIDWaterResetPolicy):
    """D: Damper-first (full_k=1.2), P ~ |u|^1.5, SAT=+1 when heating, proportional water pressure."""

    name = "D_g36_fan_sat"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("zone_damper_full_k", 1.2)
        super().__init__(*args, **kwargs)

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        action = super().get_action(obs)
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        any_heating = False
        for ctrl in self.ahu_controllers:
            if disc[ctrl["run_discrete_idx"]] != 1:
                continue
            u = float(cont[ctrl["temp_idx"]])
            if ctrl["pressure_idx"] is not None:
                cont[ctrl["pressure_idx"]] = np.float32(
                    np.clip(2.0 * (abs(u) ** 1.5) - 1.0, -1.0, 1.0)
                )
            if u > 0.0:
                any_heating = True
                cont[ctrl["temp_idx"]] = np.float32(1.0)

        if any_heating and self.water_temp_idx is not None and self.water_pressure_idx is not None:
            wt_norm = float(cont[self.water_temp_idx])
            wp_frac = float(np.clip(max((wt_norm + 1.0) * 0.5, 0.25), 0.25, 1.0))
            cont[self.water_pressure_idx] = np.float32(2.0 * wp_frac - 1.0)

        return action


CANDIDATES = {
    "A_hws_off_cool": AblationA_HwsOffCool,
    "B_anti_overcool": AblationB_AntiOvercool,
    "C_precond_eco": AblationC_PrecondEco,
    "D_g36_fan_sat": AblationD_G36FanSat,
}

WEATHERS = ["fairbanks_8", "phoenix_4", "singapore_7"]


def _eval_one(task: tuple[str, str, int]) -> dict[str, Any]:
    weather, policy_key, num_steps = task
    cfg = (
        PROJECT_ROOT
        / "smart_buildings"
        / "training_scenarios"
        / "building_train_8"
        / weather
        / "config.gin"
    )
    env = load_hybrid_environment(cfg)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, cfg.parent)
    spec = env.action_spec()
    policy = CANDIDATES[policy_key](meta, spec)

    t0 = time.perf_counter()
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(num_steps):
        raw = policy.get_action(obs)
        act = validate_action(raw, spec)
        obs, _, terminated, truncated, _ = tracker.step(act)
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - t0

    total_reward = float(np.sum(tracker.rewards))
    n = len(tracker.rewards)
    prod = float(sum(r.get("normalized_productivity_regret", 0.0) for r in tracker.reward_components))
    energy = float(sum(r.get("normalized_energy_cost", 0.0) for r in tracker.reward_components))
    carbon = float(sum(r.get("normalized_carbon_emission", 0.0) for r in tracker.reward_components))

    del env, tracker, policy
    gc.collect()

    return {
        "weather": weather,
        "policy": policy_key,
        "steps": n,
        "total_reward": total_reward,
        "mae_zero": abs(total_reward / max(n, 1)),
        "prod_regret": prod,
        "energy_cost": energy,
        "carbon_emission": carbon,
        "elapsed_s": elapsed,
    }


def main() -> None:
    num_steps = 576
    tasks = [(w, k, num_steps) for k in CANDIDATES for w in WEATHERS]
    print(f"=== Ablation Study ({len(tasks)} runs, max_workers=2, {num_steps} steps) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(_eval_one, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            rows.append(res)
            pw_mae = PID_WATER_REF[res["weather"]]["mae_zero"]
            gain = 100.0 * (pw_mae - res["mae_zero"]) / pw_mae
            print(
                f"  done {res['policy']:16s} | {res['weather']:11s} | "
                f"mae={res['mae_zero']:.6f} ({gain:+6.2f}%) | "
                f"prod={res['prod_regret']:6.2f} E={res['energy_cost']:6.2f} C={res['carbon_emission']:5.2f} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    wall = time.perf_counter() - t0
    by_p: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_p.setdefault(r["policy"], {})[r["weather"]] = r

    pw_mean = float(np.mean([PID_WATER_REF[w]["mae_zero"] for w in WEATHERS]))
    print("\n=== Ablation Summary vs pid_water (building_train_8, 576 steps) ===")
    print(
        f"{'policy':16s} | {'mean MAE':>10s} | {'gain %':>7s} | "
        + " | ".join(f"{w[:4]} (gain%)" for w in WEATHERS)
    )
    print("-" * 86)
    print(
        f"{'pid_water (ref)':16s} | {pw_mean:10.6f} |   +0.00% | "
        + " | ".join(f"{PID_WATER_REF[w]['mae_zero']:.5f} (ref)" for w in WEATHERS)
    )
    for k in CANDIDATES:
        maes = [by_p[k][w]["mae_zero"] for w in WEATHERS]
        m = float(np.mean(maes))
        g = 100.0 * (pw_mean - m) / pw_mean
        per_w = " | ".join(
            f"{by_p[k][w]['mae_zero']:.5f} ({100*(PID_WATER_REF[w]['mae_zero']-by_p[k][w]['mae_zero'])/PID_WATER_REF[w]['mae_zero']:+5.1f}%)"
            for w in WEATHERS
        )
        print(f"{k:16s} | {m:10.6f} | {g:+6.2f}% | {per_w}")

    out_dir = PROJECT_ROOT / "results" / "ablation_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {
                "wall_seconds": wall,
                "pid_water_ref": PID_WATER_REF,
                "pid_water_mean_mae": pw_mean,
                "runs": rows,
            },
            f,
            indent=2,
        )
    print(f"\nSaved to {out_dir / 'summary.json'} (wall={wall:.1f}s)")


if __name__ == "__main__":
    main()
