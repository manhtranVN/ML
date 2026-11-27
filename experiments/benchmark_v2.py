"""Benchmark & Verification Suite for PhysicsInversionPolicy (v2).

Checks:
  1: Multi-building safety & speed check (5 steps sequential across 3 training
     buildings + unseen 104-zone building_0501).
  2: 5-day (1440-step) killer comparison on highest-loss scenarios vs saved
     pid_water and adaptive_v1 baselines from results/diagnose_gap/summary.json.
  3: Zero-shot unseen generalization check (576 steps = 48h Sun+Mon) comparing
     adaptive_v1 vs physics_v2 across val_data buildings (building_0502,
     building_0504, building_0501/singapore_2).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.adaptive_hvac_v1 import AdaptiveHVACPolicy
from smart_buildings.policies.physics_inversion_v2 import PhysicsInversionPolicy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
DIAGNOSE_SUMMARY_PATH = ROOT / "results" / "diagnose_gap" / "summary.json"
VAL_MANIFEST_PATH = ROOT / "val_data" / "val_set.json"
OUT_PATH = ROOT / "results" / "benchmark_v2" / "summary.json"

CHECK1_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_2/phoenix_6", "smart_buildings/training_scenarios/building_train_2/phoenix_6/config.gin"),
    ("building_train_8/singapore_7", "smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin"),
    ("building_0501/singapore_2", "val_data/scenarios/building_0501/singapore_2/config.gin"),
]

CHECK2_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
]


def _make_policy(policy_name: str, meta: dict[str, Any], action_spec: Any) -> Any:
    if policy_name == "physics_v2":
        return PhysicsInversionPolicy(meta, action_spec)
    if policy_name == "adaptive_v1":
        return AdaptiveHVACPolicy(meta, action_spec)
    raise ValueError(f"Unknown policy: {policy_name}")


def run_check1_safety(num_steps: int = 5) -> list[dict[str, Any]]:
    print("\n=== CHECK 1: Multi-Building Safety & Speed Check ===")
    results: list[dict[str, Any]] = []
    for scenario_name, cfg_rel in CHECK1_SCENARIOS:
        cfg_path = str(ROOT / cfg_rel)
        env = load_hybrid_environment(cfg_path)
        meta_dir = ROOT / "results" / "benchmark_v2" / "_meta_tmp"
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta = create_building_meta_data(env, meta_dir)
        spec = env.action_spec()
        policy = PhysicsInversionPolicy(meta, spec)

        obs, _ = env.reset()
        step_times_ms: list[float] = []
        for _ in range(num_steps):
            t0 = time.perf_counter()
            raw_action = policy.get_action(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)

            # Strict contract validation
            cont = raw_action["continuous_action"]
            disc = raw_action["discrete_action"]
            assert isinstance(cont, np.ndarray) and cont.dtype == np.float32, (
                f"{scenario_name}: continuous_action dtype {type(cont)} / {getattr(cont, 'dtype', None)}"
            )
            assert isinstance(disc, np.ndarray) and disc.dtype == np.int32, (
                f"{scenario_name}: discrete_action dtype {type(disc)} / {getattr(disc, 'dtype', None)}"
            )
            assert tuple(cont.shape) == tuple(spec["continuous_action"].shape), (
                f"{scenario_name}: continuous shape {cont.shape} != {spec['continuous_action'].shape}"
            )
            assert tuple(disc.shape) == tuple(spec["discrete_action"].shape), (
                f"{scenario_name}: discrete shape {disc.shape} != {spec['discrete_action'].shape}"
            )
            assert np.all(np.isfinite(cont)), f"{scenario_name}: non-finite continuous action"
            assert np.all((cont >= -1.0) & (cont <= 1.0)), f"{scenario_name}: continuous out of [-1, 1]"
            assert np.all((disc == 0) | (disc == 1)), f"{scenario_name}: discrete not in {{0, 1}}"
            assert dt_ms < 60_000.0, f"{scenario_name}: step time {dt_ms:.1f} ms exceeded 60s"

            validated = validate_action(raw_action, spec)
            obs, _, terminated, truncated, _ = env.step(validated)
            if terminated or truncated:
                break

        row = {
            "scenario": scenario_name,
            "n_zones": len(meta.get("zone_temp_indices", [])),
            "n_continuous": int(meta["n_continuous_action"]),
            "n_discrete": int(meta["n_discrete_action"]),
            "steps_run": len(step_times_ms),
            "mean_ms_per_step": float(np.mean(step_times_ms)),
            "max_ms_per_step": float(np.max(step_times_ms)),
            "passed": True,
        }
        results.append(row)
        print(
            f"  [PASS] {scenario_name:30s} | zones={row['n_zones']:3d} "
            f"act=({row['n_discrete']},{row['n_continuous']:3d}) | "
            f"mean={row['mean_ms_per_step']:.3f} ms/step max={row['max_ms_per_step']:.3f} ms/step",
            flush=True,
        )
        del env, meta, policy, obs
        gc.collect()
    return results


def _run_episode_worker(task: tuple[str, str, str, int]) -> dict[str, Any]:
    scenario_name, cfg_rel, policy_name, num_steps = task
    cfg_path = str(ROOT / cfg_rel)
    env = load_hybrid_environment(cfg_path)
    meta_dir = ROOT / "results" / "benchmark_v2" / "_meta_tmp" / f"{os.getpid()}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = create_building_meta_data(env, meta_dir)
    spec = env.action_spec()
    policy = _make_policy(policy_name, meta, spec)
    tracker = SimulationTracker(env, capture_snapshots=False)

    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])
    obs, _ = env.reset()
    t_start = time.perf_counter()
    pressures_when_on: list[float] = []

    for _ in range(num_steps):
        raw_action = policy.get_action(obs)
        action = validate_action(raw_action, spec)
        obs, _, terminated, truncated, _ = tracker.step(action)
        for ahu in tracker.ahus:
            if int(ahu.run_command) == 1:
                pressures_when_on.append(float(ahu.supply_air_static_pressure_setpoint))
        if terminated or truncated:
            break

    elapsed_s = time.perf_counter() - t_start
    steps_actual = len(tracker.rewards)
    total_reward = float(sum(tracker.rewards))
    mae_zero = -total_reward / max(steps_actual, 1)

    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)

    w_prod = 0.0
    w_eng = 0.0
    w_carb = 0.0
    elec_usd = 0.0
    gas_usd = 0.0
    occ_steps = 0
    unocc_steps = 0
    occ_loss = 0.0
    unocc_loss = 0.0
    gt0 = 0
    gt1 = 0
    gt2 = 0
    gt5 = 0
    worst_cold = float("inf")
    worst_hot = float("-inf")
    ahu_on_steps = 0
    hws_on_steps = 0

    hws = env.building.simulator._hvac._hot_water_system
    del hws  # check not needed mid-loop; track directly via obs/discrete? Check via reward/ahu log:

    for step_idx, (rc, ztemps, rew, ahu_row) in enumerate(
        zip(tracker.reward_components, tracker.zone_temps, tracker.rewards, tracker.ahu_log)
    ):
        wp = -pw * float(rc["normalized_productivity_regret"])
        we = ew * float(rc["normalized_energy_cost"])
        wc = cw * float(rc["normalized_carbon_emission"])
        w_prod += wp
        w_eng += we
        w_carb += wc
        elec_usd += float(rc["electricity_energy_cost"])
        gas_usd += float(rc["natural_gas_energy_cost"])
        loss = -float(rew)
        if any(cmd == 1 for cmd in ahu_row["ahu_run_cmds"]):
            ahu_on_steps += 1
        if float(rc["total_occupancy"]) > 0.0:
            occ_steps += 1
            occ_loss += loss
            if ztemps:
                zmin = float(min(ztemps))
                zmax = float(max(ztemps))
                worst_cold = min(worst_cold, zmin)
                worst_hot = max(worst_hot, zmax)
                max_dev = max(0.0, comfort_lo - zmin, zmax - comfort_hi)
                if max_dev > 0.0:
                    gt0 += 1
                if max_dev > 1.0:
                    gt1 += 1
                if max_dev > 2.0:
                    gt2 += 1
                if max_dev > 5.0:
                    gt5 += 1
        else:
            unocc_steps += 1
            unocc_loss += loss

    out = {
        "scenario": scenario_name,
        "policy": policy_name,
        "steps": steps_actual,
        "elapsed_s": elapsed_s,
        "total_reward": total_reward,
        "mae_zero": mae_zero,
        "w_prod_loss": w_prod,
        "w_eng_loss": w_eng,
        "w_carb_loss": w_carb,
        "elec_usd": elec_usd,
        "gas_usd": gas_usd,
        "occ_steps": occ_steps,
        "unocc_steps": unocc_steps,
        "occ_loss": occ_loss,
        "unocc_loss": unocc_loss,
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt1_pct": (100.0 * gt1 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt2_pct": (100.0 * gt2 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt5_pct": (100.0 * gt5 / occ_steps) if occ_steps > 0 else 0.0,
        "worst_cold_k": worst_cold if occ_steps > 0 else None,
        "worst_hot_k": worst_hot if occ_steps > 0 else None,
        "ahu_on_pct": 100.0 * ahu_on_steps / max(steps_actual, 1),
        "mean_p_pa_when_on": float(np.mean(pressures_when_on)) if pressures_when_on else 0.0,
    }
    del env, meta, policy, tracker, obs
    gc.collect()
    return out


def _run_tasks(tasks: list[tuple[str, str, str, int]], max_workers: int) -> list[dict[str, Any]]:
    if not tasks:
        return []
    if max_workers <= 1 or len(tasks) == 1:
        return [_run_episode_worker(t) for t in tasks]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_run_episode_worker, tasks):
            results.append(res)
    return results


def run_check2_killer(num_steps: int = 1440, max_workers: int = 2) -> dict[str, Any]:
    print(f"\n=== CHECK 2: 5-Day ({num_steps}-step) Highest-Loss Scenarios ===", flush=True)
    diag = json.loads(DIAGNOSE_SUMMARY_PATH.read_text(encoding="utf-8"))
    baseline_map = {(r["scenario"], r["policy"]): r for r in diag["runs"]}

    tasks = [(s, cfg, "physics_v2", num_steps) for s, cfg in CHECK2_SCENARIOS]
    v2_runs = _run_tasks(tasks, max_workers=max_workers)
    v2_map = {r["scenario"]: r for r in v2_runs}

    comparisons: list[dict[str, Any]] = []
    for scenario_name, _ in CHECK2_SCENARIOS:
        b_pid = baseline_map[(scenario_name, "pid_water")]
        b_v1 = baseline_map[(scenario_name, "adaptive_v1")]
        v2 = v2_map[scenario_name]
        gain_vs_pid = 100.0 * (b_pid["mae_zero"] - v2["mae_zero"]) / b_pid["mae_zero"]
        gain_vs_v1 = 100.0 * (b_v1["mae_zero"] - v2["mae_zero"]) / b_v1["mae_zero"]

        print(f"\n--- {scenario_name} ({num_steps} steps, wall={v2['elapsed_s']:.1f}s) ---")
        for label, r in [("pid_water", b_pid), ("adaptive_v1", b_v1), ("physics_v2", v2)]:
            t_range = (
                f"[{r['worst_cold_k']:.1f}, {r['worst_hot_k']:.1f}]"
                if r.get("worst_cold_k") is not None
                else "[N/A]"
            )
            print(
                f"  {label:11s} | MAE={r['mae_zero']:.5f} (rew={r['total_reward']:7.1f}) | "
                f"wProd={r['w_prod_loss']:6.1f} wEng={r['w_eng_loss']:5.1f} wCarb={r['w_carb_loss']:5.1f} | "
                f"elec=${r['elec_usd']:6.0f} gas=${r['gas_usd']:6.0f} | "
                f"Occ={r['occ_loss']:5.1f} Unocc={r['unocc_loss']:5.1f} | "
                f">0K={r['exc_gt0_pct']:5.1f}% >2K={r['exc_gt2_pct']:5.1f}% >5K={r['exc_gt5_pct']:5.1f}% | "
                f"T_occ={t_range} P={r['mean_p_pa_when_on']:.0f}Pa"
            )
        print(f"  >> Gain vs pid_water: {gain_vs_pid:+.2f}% | Gain vs adaptive_v1: {gain_vs_v1:+.2f}%", flush=True)
        comparisons.append(
            {
                "scenario": scenario_name,
                "pid_water": b_pid,
                "adaptive_v1": b_v1,
                "physics_v2": v2,
                "gain_vs_pid_pct": gain_vs_pid,
                "gain_vs_v1_pct": gain_vs_v1,
            }
        )

    mean_pid = float(np.mean([c["pid_water"]["mae_zero"] for c in comparisons]))
    mean_v1 = float(np.mean([c["adaptive_v1"]["mae_zero"] for c in comparisons]))
    mean_v2 = float(np.mean([c["physics_v2"]["mae_zero"] for c in comparisons]))
    overall_vs_v1 = 100.0 * (mean_v1 - mean_v2) / mean_v1
    print(
        f"\n  OVERALL CHECK 2 Mean MAE: pid_water={mean_pid:.5f} | "
        f"adaptive_v1={mean_v1:.5f} | physics_v2={mean_v2:.5f} ({overall_vs_v1:+.2f}% vs v1)",
        flush=True,
    )
    return {
        "num_steps": num_steps,
        "mean_mae_pid_water": mean_pid,
        "mean_mae_adaptive_v1": mean_v1,
        "mean_mae_physics_v2": mean_v2,
        "overall_gain_vs_v1_pct": overall_vs_v1,
        "scenarios": comparisons,
    }


def run_check3_val(num_steps: int = 576, max_workers: int = 2) -> dict[str, Any]:
    print(f"\n=== CHECK 3: Zero-Shot Unseen Validation ({num_steps} steps = 48h Sun+Mon) ===", flush=True)
    manifest = json.loads(VAL_MANIFEST_PATH.read_text(encoding="utf-8"))
    val_entries = [
        e
        for e in manifest["scenarios"]
        if e["building"] in ("building_0502", "building_0504")
        or e["scenario"] == "building_0501/singapore_2"
    ]

    normal_tasks: list[tuple[str, str, str, int]] = []
    big_tasks: list[tuple[str, str, str, int]] = []
    for e in val_entries:
        for pol in ("adaptive_v1", "physics_v2"):
            t = (e["scenario"], e["config_gin"], pol, num_steps)
            if e["building"] == "building_0501":
                big_tasks.append(t)
            else:
                normal_tasks.append(t)

    runs = _run_tasks(normal_tasks, max_workers=max_workers)
    runs.extend(_run_tasks(big_tasks, max_workers=1))

    by_key = {(r["scenario"], r["policy"]): r for r in runs}
    comparisons: list[dict[str, Any]] = []
    for e in val_entries:
        sc = e["scenario"]
        r1 = by_key[(sc, "adaptive_v1")]
        r2 = by_key[(sc, "physics_v2")]
        gain = 100.0 * (r1["mae_zero"] - r2["mae_zero"]) / r1["mae_zero"]
        print(
            f"  {sc:28s} ({e['num_zones']:3d}z) | "
            f"v1={r1['mae_zero']:.5f} (Prod={r1['w_prod_loss']:5.1f}, EC={r1['w_eng_loss']+r1['w_carb_loss']:5.1f}) | "
            f"v2={r2['mae_zero']:.5f} (Prod={r2['w_prod_loss']:5.1f}, EC={r2['w_eng_loss']+r2['w_carb_loss']:5.1f}) | "
            f"{gain:+.2f}%",
            flush=True,
        )
        comparisons.append(
            {
                "scenario": sc,
                "num_zones": e["num_zones"],
                "adaptive_v1": r1,
                "physics_v2": r2,
                "gain_vs_v1_pct": gain,
            }
        )

    mean_v1 = float(np.mean([c["adaptive_v1"]["mae_zero"] for c in comparisons]))
    mean_v2 = float(np.mean([c["physics_v2"]["mae_zero"] for c in comparisons]))
    overall_gain = 100.0 * (mean_v1 - mean_v2) / mean_v1
    print(
        f"\n  OVERALL CHECK 3 Val Mean MAE: adaptive_v1={mean_v1:.5f} | "
        f"physics_v2={mean_v2:.5f} ({overall_gain:+.2f}% vs v1)",
        flush=True,
    )
    return {
        "num_steps": num_steps,
        "mean_mae_adaptive_v1": mean_v1,
        "mean_mae_physics_v2": mean_v2,
        "overall_gain_vs_v1_pct": overall_gain,
        "scenarios": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps-killer", type=int, default=1440)
    parser.add_argument("--steps-val", type=int, default=576)
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            summary = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}

    t0 = time.perf_counter()
    if 1 in args.checks:
        summary["check1_safety"] = run_check1_safety()
    if 2 in args.checks:
        summary["check2_killer_5d"] = run_check2_killer(
            num_steps=args.steps_killer, max_workers=args.workers
        )
    if 3 in args.checks:
        summary["check3_val_unseen"] = run_check3_val(
            num_steps=args.steps_val, max_workers=args.workers
        )
    summary["last_wall_seconds"] = time.perf_counter() - t0
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {OUT_PATH} (wall={summary['last_wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
