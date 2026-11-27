"""Benchmark & Ablation Suite for ResidualPhysicsRLSPolicy (v3).

Evaluates v3 variants cleanly against saved baselines (pid_water, adaptive_v1,
physics_v2) from results/benchmark_v2/summary.json across:
  Check 1: Multi-building safety, contract, & speed check (5 steps).
  Check 2: 5-day (1440-step) killer comparison on highest-loss scenarios.
  Check 3: Zero-shot unseen validation (576 steps = 48h Sun+Mon) on val_data/.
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
from smart_buildings.policies.residual_physics_v3 import (
    DEFAULT_V3_PARAMS,
    ResidualPhysicsRLSPolicy,
    load_v3_artifacts,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
V2_SUMMARY_PATH = ROOT / "results" / "benchmark_v2" / "summary.json"
VAL_MANIFEST_PATH = ROOT / "val_data" / "val_set.json"
OUT_PATH = ROOT / "results" / "benchmark_v3" / "summary.json"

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
    if policy_name == "v3_rls_smith":
        return ResidualPhysicsRLSPolicy(meta, action_spec, params=DEFAULT_V3_PARAMS, forecaster_weights=None)
    if policy_name == "v3_rls_mlp":
        _, fc = load_v3_artifacts(ROOT / "models")
        if fc is None:
            raise FileNotFoundError("models/v3_forecaster.json missing for v3_rls_mlp")
        p = dict(DEFAULT_V3_PARAMS)
        p["w_ml_drift"] = 0.5
        return ResidualPhysicsRLSPolicy(meta, action_spec, params=p, forecaster_weights=fc)
    if policy_name == "v3_ml_residual":
        params, fc = load_v3_artifacts(ROOT / "models")
        if params is None or fc is None:
            raise FileNotFoundError("models/v3_policy_params.json or v3_forecaster.json missing")
        return ResidualPhysicsRLSPolicy(meta, action_spec, params=params, forecaster_weights=fc)
    raise ValueError(f"Unknown policy: {policy_name}")


def run_check1_safety(policies: list[str], num_steps: int = 5) -> dict[str, list[dict[str, Any]]]:
    print("\n=== CHECK 1: Multi-Building Safety & Speed Check ===")
    out: dict[str, list[dict[str, Any]]] = {}
    for pol_name in policies:
        rows: list[dict[str, Any]] = []
        for scenario_name, cfg_rel in CHECK1_SCENARIOS:
            env = load_hybrid_environment(str(ROOT / cfg_rel))
            meta_dir = ROOT / "results" / "benchmark_v3" / "_meta_tmp"
            meta_dir.mkdir(parents=True, exist_ok=True)
            meta = create_building_meta_data(env, meta_dir)
            spec = env.action_spec()
            policy = _make_policy(pol_name, meta, spec)

            obs, _ = env.reset()
            step_times_ms: list[float] = []
            for _ in range(num_steps):
                t0 = time.perf_counter()
                raw_action = policy.get_action(obs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                step_times_ms.append(dt_ms)

                cont = raw_action["continuous_action"]
                disc = raw_action["discrete_action"]
                assert isinstance(cont, np.ndarray) and cont.dtype == np.float32
                assert isinstance(disc, np.ndarray) and disc.dtype == np.int32
                assert tuple(cont.shape) == tuple(spec["continuous_action"].shape)
                assert tuple(disc.shape) == tuple(spec["discrete_action"].shape)
                assert np.all(np.isfinite(cont))
                assert np.all((cont >= -1.0) & (cont <= 1.0))
                assert np.all((disc == 0) | (disc == 1))
                assert dt_ms < 60_000.0

                validated = validate_action(raw_action, spec)
                obs, _, terminated, truncated, _ = env.step(validated)
                if terminated or truncated:
                    break

            row = {
                "scenario": scenario_name,
                "policy": pol_name,
                "n_zones": len(meta.get("zone_temp_indices", [])),
                "n_continuous": int(meta["n_continuous_action"]),
                "n_discrete": int(meta["n_discrete_action"]),
                "steps_run": len(step_times_ms),
                "mean_ms_per_step": float(np.mean(step_times_ms)),
                "max_ms_per_step": float(np.max(step_times_ms)),
                "passed": True,
            }
            rows.append(row)
            print(
                f"  [PASS] {pol_name:14s} | {scenario_name:28s} ({row['n_zones']:3d}z) | "
                f"mean={row['mean_ms_per_step']:.3f} ms/step max={row['max_ms_per_step']:.3f} ms/step",
                flush=True,
            )
            del env, meta, policy, obs
            gc.collect()
        out[pol_name] = rows
    return out


def _run_episode_worker(task: tuple[str, str, str, int]) -> dict[str, Any]:
    scenario_name, cfg_rel, policy_name, num_steps = task
    env = load_hybrid_environment(str(ROOT / cfg_rel))
    meta_dir = ROOT / "results" / "benchmark_v3" / "_meta_tmp" / f"{os.getpid()}"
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

    for rc, ztemps, rew, ahu_row in zip(
        tracker.reward_components, tracker.zone_temps, tracker.rewards, tracker.ahu_log
    ):
        w_prod += -pw * float(rc["normalized_productivity_regret"])
        w_eng += ew * float(rc["normalized_energy_cost"])
        w_carb += cw * float(rc["normalized_carbon_emission"])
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


def _load_v2_baselines() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    v2 = json.loads(V2_SUMMARY_PATH.read_text(encoding="utf-8"))
    k2: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in v2["check2_killer_5d"]["scenarios"]:
        sc = entry["scenario"]
        for pol in ("pid_water", "adaptive_v1", "physics_v2"):
            k2[(sc, pol)] = entry[pol]

    k3: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in v2["check3_val_unseen"]["scenarios"]:
        sc = entry["scenario"]
        for pol in ("adaptive_v1", "physics_v2"):
            k3[(sc, pol)] = entry[pol]
    return k2, k3


def run_check2_killer(
    policies: list[str], existing: dict[str, Any] | None, num_steps: int = 1440, max_workers: int = 2
) -> dict[str, Any]:
    print(f"\n=== CHECK 2: 5-Day ({num_steps}-step) Highest-Loss Scenarios ===", flush=True)
    v2_k2, _ = _load_v2_baselines()

    run_map: dict[tuple[str, str], dict[str, Any]] = {}
    if existing and "runs_by_key" in existing:
        for key_str, val in existing["runs_by_key"].items():
            sc, pol = key_str.split("::")
            run_map[(sc, pol)] = val

    tasks = [
        (sc, cfg, pol, num_steps)
        for pol in policies
        for sc, cfg in CHECK2_SCENARIOS
    ]
    for r in _run_tasks(tasks, max_workers=max_workers):
        run_map[(r["scenario"], r["policy"])] = r

    all_v3_pols = sorted({pol for _, pol in run_map.keys()})
    comparisons: list[dict[str, Any]] = []
    for sc, _ in CHECK2_SCENARIOS:
        row: dict[str, Any] = {
            "scenario": sc,
            "pid_water": v2_k2[(sc, "pid_water")],
            "adaptive_v1": v2_k2[(sc, "adaptive_v1")],
            "physics_v2": v2_k2[(sc, "physics_v2")],
        }
        print(f"\n--- {sc} ({num_steps} steps) ---")
        ordered = [
            ("pid_water", row["pid_water"]),
            ("adaptive_v1", row["adaptive_v1"]),
            ("physics_v2", row["physics_v2"]),
        ]
        for pol in all_v3_pols:
            if (sc, pol) in run_map:
                row[pol] = run_map[(sc, pol)]
                ordered.append((pol, row[pol]))

        v2_mae = row["physics_v2"]["mae_zero"]
        for label, r in ordered:
            t_range = (
                f"[{r['worst_cold_k']:.1f}, {r['worst_hot_k']:.1f}]"
                if r.get("worst_cold_k") is not None
                else "[N/A]"
            )
            gain_v2 = 100.0 * (v2_mae - r["mae_zero"]) / v2_mae
            print(
                f"  {label:14s} | MAE={r['mae_zero']:.5f} ({gain_v2:+6.2f}% vs v2) | "
                f"wProd={r['w_prod_loss']:5.1f} wEng={r['w_eng_loss']:5.1f} wCarb={r['w_carb_loss']:5.1f} | "
                f"elec=${r['elec_usd']:5.0f} gas=${r['gas_usd']:5.0f} | "
                f">0K={r['exc_gt0_pct']:5.1f}% >2K={r['exc_gt2_pct']:5.1f}% >5K={r['exc_gt5_pct']:5.1f}% | "
                f"T_occ={t_range} P={r['mean_p_pa_when_on']:.0f}Pa",
                flush=True,
            )
        comparisons.append(row)

    mean_maes: dict[str, float] = {
        pol: float(np.mean([c[pol]["mae_zero"] for c in comparisons]))
        for pol in ["pid_water", "adaptive_v1", "physics_v2"] + [
            p for p in all_v3_pols if all(p in c for c in comparisons)
        ]
    }
    print("\n  OVERALL CHECK 2 Mean MAE:", " | ".join(f"{k}={v:.5f}" for k, v in mean_maes.items()), flush=True)
    return {
        "num_steps": num_steps,
        "mean_maes": mean_maes,
        "runs_by_key": {f"{sc}::{pol}": val for (sc, pol), val in run_map.items()},
        "scenarios": comparisons,
    }


def run_check3_val(
    policies: list[str], existing: dict[str, Any] | None, num_steps: int = 576, max_workers: int = 2
) -> dict[str, Any]:
    print(f"\n=== CHECK 3: Zero-Shot Unseen Validation ({num_steps} steps = 48h Sun+Mon) ===", flush=True)
    _, v2_k3 = _load_v2_baselines()
    manifest = json.loads(VAL_MANIFEST_PATH.read_text(encoding="utf-8"))
    val_entries = [
        e
        for e in manifest["scenarios"]
        if e["building"] in ("building_0502", "building_0504")
        or e["scenario"] == "building_0501/singapore_2"
    ]

    run_map: dict[tuple[str, str], dict[str, Any]] = {}
    if existing and "runs_by_key" in existing:
        for key_str, val in existing["runs_by_key"].items():
            sc, pol = key_str.split("::")
            run_map[(sc, pol)] = val

    normal_tasks: list[tuple[str, str, str, int]] = []
    big_tasks: list[tuple[str, str, str, int]] = []
    for e in val_entries:
        for pol in policies:
            t = (e["scenario"], e["config_gin"], pol, num_steps)
            if e["building"] == "building_0501":
                big_tasks.append(t)
            else:
                normal_tasks.append(t)

    for r in _run_tasks(normal_tasks, max_workers=max_workers):
        run_map[(r["scenario"], r["policy"])] = r
    for r in _run_tasks(big_tasks, max_workers=1):
        run_map[(r["scenario"], r["policy"])] = r

    all_v3_pols = sorted({pol for _, pol in run_map.keys()})
    comparisons: list[dict[str, Any]] = []
    for e in val_entries:
        sc = e["scenario"]
        r1 = v2_k3[(sc, "adaptive_v1")]
        r2 = v2_k3[(sc, "physics_v2")]
        row: dict[str, Any] = {
            "scenario": sc,
            "num_zones": e["num_zones"],
            "adaptive_v1": r1,
            "physics_v2": r2,
        }
        parts = [f"v1={r1['mae_zero']:.5f}", f"v2={r2['mae_zero']:.5f}"]
        for pol in all_v3_pols:
            if (sc, pol) in run_map:
                rp = run_map[(sc, pol)]
                row[pol] = rp
                gain_v2 = 100.0 * (r2["mae_zero"] - rp["mae_zero"]) / r2["mae_zero"]
                parts.append(
                    f"{pol}={rp['mae_zero']:.5f}({gain_v2:+.1f}% vs v2, Prod={rp['w_prod_loss']:.1f}, EC={rp['w_eng_loss']+rp['w_carb_loss']:.1f})"
                )
        print(f"  {sc:28s} ({e['num_zones']:3d}z) | " + " | ".join(parts), flush=True)
        comparisons.append(row)

    mean_maes: dict[str, float] = {
        pol: float(np.mean([c[pol]["mae_zero"] for c in comparisons]))
        for pol in ["adaptive_v1", "physics_v2"] + [
            p for p in all_v3_pols if all(p in c for c in comparisons)
        ]
    }
    print("\n  OVERALL CHECK 3 Val Mean MAE:", " | ".join(f"{k}={v:.5f}" for k, v in mean_maes.items()), flush=True)
    return {
        "num_steps": num_steps,
        "mean_maes": mean_maes,
        "runs_by_key": {f"{sc}::{pol}": val for (sc, pol), val in run_map.items()},
        "scenarios": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["v3_rls_smith", "v3_ml_residual"],
        choices=["v3_rls_smith", "v3_rls_mlp", "v3_ml_residual"],
    )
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
        c1 = summary.get("check1_safety", {})
        c1.update(run_check1_safety(args.policies))
        summary["check1_safety"] = c1
    if 2 in args.checks:
        summary["check2_killer_5d"] = run_check2_killer(
            args.policies, summary.get("check2_killer_5d"), num_steps=args.steps_killer, max_workers=args.workers
        )
    if 3 in args.checks:
        summary["check3_val_unseen"] = run_check3_val(
            args.policies, summary.get("check3_val_unseen"), num_steps=args.steps_val, max_workers=args.workers
        )
    summary["last_wall_seconds"] = time.perf_counter() - t0
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {OUT_PATH} (wall={summary['last_wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
