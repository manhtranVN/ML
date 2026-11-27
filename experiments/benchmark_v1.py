"""Multi-building safety check, building_train_8 benchmark, and building_train_1 cross-building transfer check."""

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
from smart_buildings.policies.adaptive_hvac_v1 import AdaptiveHVACPolicy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

POLICY_CLASSES = {
    "pid_water": PIDWaterResetPolicy,
    "adaptive_v1": AdaptiveHVACPolicy,
}

SAFETY_SCENARIOS = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "phoenix_6"),
    ("building_train_8", "singapore_7"),
]

# Verified 576-step pid_water baseline on building_train_8 (Sun 06:00 -> Tue 06:00).
PID_WATER_TRAIN8_REF = {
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

TRAIN8_WEATHERS = ["fairbanks_8", "phoenix_4", "singapore_7"]
TRANSFER_SCENARIOS = [
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "singapore_8"),
]


def run_safety_checks(steps: int = 5) -> None:
    print("=== Multi-Building Safety & Speed Check ===", flush=True)
    for building, weather in SAFETY_SCENARIOS:
        cfg = (
            PROJECT_ROOT
            / "smart_buildings"
            / "training_scenarios"
            / building
            / weather
            / "config.gin"
        )
        env = load_hybrid_environment(cfg)
        env._metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, cfg.parent)
        spec = env.action_spec()
        policy = AdaptiveHVACPolicy(meta, spec)
        obs, _ = env.reset()

        policy_times_ms: list[float] = []
        for step_idx in range(steps):
            t0 = time.perf_counter()
            raw = policy.get_action(obs)
            policy_times_ms.append((time.perf_counter() - t0) * 1000.0)

            act = validate_action(raw, spec)
            cont = act["continuous_action"]
            disc = act["discrete_action"]
            assert cont.dtype == np.float32, f"Bad continuous dtype: {cont.dtype}"
            assert disc.dtype == np.int32, f"Bad discrete dtype: {disc.dtype}"
            assert np.all(np.isfinite(cont)), f"Non-finite action at step {step_idx}"
            assert np.all((cont >= -1.0) & (cont <= 1.0)), "Continuous out of [-1, 1]"
            assert np.all((disc == 0) | (disc == 1)), "Discrete out of {0, 1}"

            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break

        print(
            f"  [PASS] {building}/{weather:12s} | "
            f"AHUs={len(meta['ahu_zone_assignments'])} zones={len(meta['zone_temp_indices'])} "
            f"obs={len(obs)} act=({len(disc)},{len(cont)}) | "
            f"get_action={np.mean(policy_times_ms):.3f} ms/step",
            flush=True,
        )
        del env, policy
        gc.collect()


def _eval_one(task: tuple[str, str, str, int]) -> dict[str, Any]:
    building, weather, policy_key, num_steps = task
    cfg = (
        PROJECT_ROOT
        / "smart_buildings"
        / "training_scenarios"
        / building
        / weather
        / "config.gin"
    )
    env = load_hybrid_environment(cfg)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, cfg.parent)
    spec = env.action_spec()
    policy = POLICY_CLASSES[policy_key](meta, spec)

    t_start = time.perf_counter()
    tracker.reset()
    obs = tracker.last_obs
    policy_ms: list[float] = []
    for _ in range(num_steps):
        tp0 = time.perf_counter()
        raw = policy.get_action(obs)
        policy_ms.append((time.perf_counter() - tp0) * 1000.0)
        act = validate_action(raw, spec)
        obs, _, terminated, truncated, _ = tracker.step(act)
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - t_start

    rewards = tracker.rewards
    total_reward = float(np.sum(rewards))
    n = len(rewards)
    prod = float(sum(r.get("normalized_productivity_regret", 0.0) for r in tracker.reward_components))
    energy = float(sum(r.get("normalized_energy_cost", 0.0) for r in tracker.reward_components))
    carbon = float(sum(r.get("normalized_carbon_emission", 0.0) for r in tracker.reward_components))
    avg_occ = float(np.mean(tracker.occupancy)) if tracker.occupancy else 0.0
    mean_pol_ms = float(np.mean(policy_ms))

    del env, tracker, policy
    gc.collect()

    return {
        "building": building,
        "weather": weather,
        "scenario": f"{building}/{weather}",
        "policy": policy_key,
        "steps": n,
        "total_reward": total_reward,
        "mae_zero": abs(total_reward / max(n, 1)),
        "prod_regret": prod,
        "energy_cost": energy,
        "carbon_emission": carbon,
        "avg_occ": avg_occ,
        "elapsed_s": elapsed,
        "policy_ms": mean_pol_ms,
    }


def main() -> None:
    run_safety_checks(steps=5)

    num_steps = 576
    tasks = [("building_train_8", w, "adaptive_v1", num_steps) for w in TRAIN8_WEATHERS]
    tasks += [
        (b, w, p, num_steps)
        for b, w in TRANSFER_SCENARIOS
        for p in ("pid_water", "adaptive_v1")
    ]

    print(
        f"\n=== Parallel Verification ({len(tasks)} runs, max_workers=2, {num_steps} steps) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(_eval_one, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            rows.append(res)
            print(
                f"  done {res['scenario']:28s} {res['policy']:12s} | "
                f"reward={res['total_reward']:8.3f} mae={res['mae_zero']:.6f} "
                f"({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    wall = time.perf_counter() - t0
    by_sc: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], {})[r["policy"]] = r

    print("\n=== 1. building_train_8 (576 steps) vs pid_water ===")
    hdr = (
        f"{'weather':12s} | {'pid_water MAE':>13s} | {'adapt_v1 MAE':>12s} | "
        f"{'gain %':>7s} | {'prod (pw->v1)':>17s} | {'energy (pw->v1)':>17s} | {'carbon (pw->v1)':>17s}"
    )
    print(hdr)
    print("-" * len(hdr))
    t8_pw_maes, t8_v1_maes = [], []
    for w in TRAIN8_WEATHERS:
        pw = PID_WATER_TRAIN8_REF[w]
        v1 = by_sc[f"building_train_8/{w}"]["adaptive_v1"]
        t8_pw_maes.append(pw["mae_zero"])
        t8_v1_maes.append(v1["mae_zero"])
        gain = 100.0 * (pw["mae_zero"] - v1["mae_zero"]) / pw["mae_zero"]
        print(
            f"{w:12s} | {pw['mae_zero']:13.6f} | {v1['mae_zero']:12.6f} | "
            f"{gain:+6.2f}% | "
            f"{pw['prod_regret']:7.2f}->{v1['prod_regret']:7.2f} | "
            f"{pw['energy_cost']:7.2f}->{v1['energy_cost']:7.2f} | "
            f"{pw['carbon_emission']:7.2f}->{v1['carbon_emission']:7.2f}"
        )
    t8_pw_avg = float(np.mean(t8_pw_maes))
    t8_v1_avg = float(np.mean(t8_v1_maes))
    t8_gain = 100.0 * (t8_pw_avg - t8_v1_avg) / t8_pw_avg
    print("-" * len(hdr))
    print(f"{'TRAIN_8 AVG':12s} | {t8_pw_avg:13.6f} | {t8_v1_avg:12.6f} | {t8_gain:+6.2f}%")

    print("\n=== 2. Cross-Building Transfer Check: building_train_1 (576 steps) ===")
    print(hdr)
    print("-" * len(hdr))
    t1_pw_maes, t1_v1_maes = [], []
    for b, w in TRANSFER_SCENARIOS:
        sc = f"{b}/{w}"
        pw = by_sc[sc]["pid_water"]
        v1 = by_sc[sc]["adaptive_v1"]
        t1_pw_maes.append(pw["mae_zero"])
        t1_v1_maes.append(v1["mae_zero"])
        gain = 100.0 * (pw["mae_zero"] - v1["mae_zero"]) / pw["mae_zero"]
        print(
            f"{w:12s} | {pw['mae_zero']:13.6f} | {v1['mae_zero']:12.6f} | "
            f"{gain:+6.2f}% | "
            f"{pw['prod_regret']:7.2f}->{v1['prod_regret']:7.2f} | "
            f"{pw['energy_cost']:7.2f}->{v1['energy_cost']:7.2f} | "
            f"{pw['carbon_emission']:7.2f}->{v1['carbon_emission']:7.2f}"
        )
    t1_pw_avg = float(np.mean(t1_pw_maes))
    t1_v1_avg = float(np.mean(t1_v1_maes))
    t1_gain = 100.0 * (t1_pw_avg - t1_v1_avg) / t1_pw_avg
    print("-" * len(hdr))
    print(f"{'TRAIN_1 AVG':12s} | {t1_pw_avg:13.6f} | {t1_v1_avg:12.6f} | {t1_gain:+6.2f}% | wall={wall:.1f}s")

    out_dir = PROJECT_ROOT / "results" / "benchmark_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {
                "num_steps": num_steps,
                "wall_seconds": wall,
                "train8_pid_water_mean_mae": t8_pw_avg,
                "train8_adaptive_v1_mean_mae": t8_v1_avg,
                "train8_gain_pct": t8_gain,
                "train1_pid_water_mean_mae": t1_pw_avg,
                "train1_adaptive_v1_mean_mae": t1_v1_avg,
                "train1_gain_pct": t1_gain,
                "train8_pid_water_ref": PID_WATER_TRAIN8_REF,
                "runs": rows,
            },
            f,
            indent=2,
        )
    print(f"Saved results to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
