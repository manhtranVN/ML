"""Benchmark, AST Purity, and Bit-for-Bit Parity Suite for EconomicMPCV6Policy (v6).

Evaluates `v5_physics` vs `v6_physics` (or optional `v6_artifacts` via `--artifacts`):
  Check 0: AST purity of `submissions/kaggle_submit_v6_loader.py` & 200-step
           bit-for-bit parity (`max_cont_diff == 0.0`, `max_disc_diff == 0`).
  Check 1: Multi-building contract safety & latency (< 15 ms/step on 104 zones).
  Check 2: Full 5-day (1440-step) killer comparison on the 3 official Check-2
           scenarios (`fairbanks_1`, `phoenix_4`, `singapore_4`) + `denver_7`.
  Check 3: All 9 unseen `val_data/` scenarios (576 steps = 48h each, incl. minneapolis).
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import gc
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.economic_mpc_v5 import (
    DEFAULT_V5_PARAMS,
    EconomicMPCNeuralPolicy,
)
from smart_buildings.policies.economic_mpc_v6 import (
    DEFAULT_V6_PARAMS,
    EconomicMPCV6Policy,
    load_v6_artifacts,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
VAL_MANIFEST_PATH = ROOT / "val_data" / "val_set.json"
LOADER_PATH = ROOT / "submissions" / "kaggle_submit_v6_loader.py"
DEFAULT_OUT_PATH = ROOT / "results" / "benchmark_v6" / "summary.json"

ALLOWED_LOADER_IMPORTS = frozenset(
    {
        "__future__",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "typing",
        "numpy",
        "kaggle_evaluation",
    }
)

CHECK0_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
]

CHECK1_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_2/phoenix_6", "smart_buildings/training_scenarios/building_train_2/phoenix_6/config.gin"),
    ("building_train_8/singapore_7", "smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin"),
    ("building_0501/singapore_2", "val_data/scenarios/building_0501/singapore_2/config.gin"),
]

CHECK2_OFFICIAL_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
]

CHECK2_DIAG_SCENARIOS = [
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin"),
]


def _worker_init(repo_root_str: str) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.chdir(repo_root_str)


def _make_policy(
    policy_name: str,
    meta: dict[str, Any],
    action_spec: Any,
    artifacts_path: str | None = None,
) -> Any:
    if policy_name == "v5_physics":
        p = dict(DEFAULT_V5_PARAMS)
        p["w_ml_drift"] = 0.0
        p["w_ml_med"] = 0.0
        p["w_ml_long"] = 0.0
        return EconomicMPCNeuralPolicy(meta, action_spec, params=p)
    if policy_name == "v6_physics":
        p = dict(DEFAULT_V6_PARAMS)
        p["w_ml_drift"] = 0.0
        p["w_ml_med"] = 0.0
        p["w_ml_long"] = 0.0
        return EconomicMPCV6Policy(meta, action_spec, params=p)
    if policy_name == "v6_artifacts":
        if not artifacts_path:
            raise ValueError("--artifacts must be supplied for v6_artifacts")
        return EconomicMPCV6Policy.from_artifacts(
            meta, action_spec, artifacts=load_v6_artifacts(artifacts_path)
        )
    raise ValueError(f"Unknown policy: {policy_name}")


def _load_loader_core_class() -> type[Any]:
    """Import `_EconomicMPCV6Core` from `kaggle_submit_v6_loader.py` with mocked Kaggle runner."""
    saved_ke = sys.modules.get("kaggle_evaluation")
    saved_si = sys.modules.get("kaggle_evaluation.smart_buildings_inference_server")
    saved_mod = sys.modules.get("_kaggle_submit_v6_loader_parity")

    fake_ke = types.ModuleType("kaggle_evaluation")
    fake_si = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")

    class _DummyPolicy:
        def __init__(self, building_meta_data: Any, action_spec: Any) -> None:
            pass

    class _DummyServer:
        def __init__(self, policy_cls: Any) -> None:
            self.policy_cls = policy_cls

        def run(self) -> None:
            return None

    fake_si.Policy = _DummyPolicy  # type: ignore[attr-defined]
    fake_si.SmartBuildingsInferenceServer = _DummyServer  # type: ignore[attr-defined]
    fake_ke.smart_buildings_inference_server = fake_si  # type: ignore[attr-defined]

    sys.modules["kaggle_evaluation"] = fake_ke
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = fake_si
    try:
        spec = importlib.util.spec_from_file_location("_kaggle_submit_v6_loader_parity", LOADER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kaggle_submit_v6_loader_parity"] = mod
        spec.loader.exec_module(mod)
        return mod._EconomicMPCV6Core
    finally:
        if saved_mod is None:
            sys.modules.pop("_kaggle_submit_v6_loader_parity", None)
        else:
            sys.modules["_kaggle_submit_v6_loader_parity"] = saved_mod
        if saved_ke is None:
            sys.modules.pop("kaggle_evaluation", None)
        else:
            sys.modules["kaggle_evaluation"] = saved_ke
        if saved_si is None:
            sys.modules.pop("kaggle_evaluation.smart_buildings_inference_server", None)
        else:
            sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = saved_si


def run_check0_purity_and_parity(num_steps: int = 200) -> dict[str, Any]:
    print("\n=== CHECK 0: Kaggle Loader AST Purity & Bit-for-Bit Parity ===", flush=True)
    src = LOADER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(LOADER_PATH))

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])

    forbidden = sorted(imports - ALLOWED_LOADER_IMPORTS)
    assert not forbidden, f"Forbidden imports in {LOADER_PATH}: {forbidden}"
    print(f"  [PASS] AST Purity | imports={sorted(imports)} | forbidden=[]", flush=True)

    core_cls = _load_loader_core_class()
    parity_rows: list[dict[str, Any]] = []
    for scenario_name, cfg_rel in CHECK0_SCENARIOS:
        gin_path = ROOT / cfg_rel
        env = load_hybrid_environment(str(gin_path))
        env._metrics_path = None
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()

        pol_ref = EconomicMPCV6Policy(meta, spec)
        pol_ldr = core_cls(meta, spec)

        obs, _ = env.reset()
        max_cont_diff = 0.0
        max_disc_diff = 0
        steps_checked = 0
        for _ in range(num_steps):
            act_ref = pol_ref.get_action(obs)
            act_ldr = pol_ldr.get_action(obs)
            cdiff = float(np.max(np.abs(act_ref["continuous_action"] - act_ldr["continuous_action"])))
            ddiff = int(np.max(np.abs(act_ref["discrete_action"] - act_ldr["discrete_action"])))
            max_cont_diff = max(max_cont_diff, cdiff)
            max_disc_diff = max(max_disc_diff, ddiff)
            steps_checked += 1

            obs, _, terminated, truncated, _ = env.step(validate_action(act_ref, spec))
            if terminated or truncated:
                break

        assert max_cont_diff == 0.0, f"{scenario_name} parity cont diff={max_cont_diff}"
        assert max_disc_diff == 0, f"{scenario_name} parity disc diff={max_disc_diff}"
        row = {
            "scenario": scenario_name,
            "steps_checked": steps_checked,
            "max_cont_diff": max_cont_diff,
            "max_disc_diff": max_disc_diff,
            "passed": True,
        }
        parity_rows.append(row)
        print(
            f"  [PASS] Parity     | {scenario_name:28s} ({steps_checked} steps) | "
            f"max_cont_diff={max_cont_diff} max_disc_diff={max_disc_diff}",
            flush=True,
        )
        del env, meta, pol_ref, pol_ldr, obs
        gc.collect()

    return {
        "ast_purity_passed": True,
        "imports": sorted(imports),
        "parity": parity_rows,
    }


def run_check1_safety(
    policies: list[str], num_steps: int = 5, artifacts_path: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    print("\n=== CHECK 1: Multi-Building Contract Safety & Step Latency ===", flush=True)
    out: dict[str, list[dict[str, Any]]] = {}
    for pol_name in policies:
        rows: list[dict[str, Any]] = []
        for scenario_name, cfg_rel in CHECK1_SCENARIOS:
            gin_path = ROOT / cfg_rel
            env = load_hybrid_environment(str(gin_path))
            env._metrics_path = None
            meta = create_building_meta_data(env, gin_path.parent)
            spec = env.action_spec()
            policy = _make_policy(pol_name, meta, spec, artifacts_path)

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

                validated = validate_action(raw_action, spec)
                obs, _, terminated, truncated, _ = env.step(validated)
                if terminated or truncated:
                    break

            mean_ms = float(np.mean(step_times_ms))
            assert mean_ms < 15.0, f"{pol_name} on {scenario_name} mean_ms={mean_ms:.2f} >= 15.0"
            row = {
                "scenario": scenario_name,
                "policy": pol_name,
                "n_zones": len(meta.get("zone_temp_indices", [])),
                "n_continuous": int(meta["n_continuous_action"]),
                "n_discrete": int(meta["n_discrete_action"]),
                "steps_run": len(step_times_ms),
                "mean_ms_per_step": mean_ms,
                "max_ms_per_step": float(np.max(step_times_ms)),
                "passed": True,
            }
            rows.append(row)
            print(
                f"  [PASS] {pol_name:12s} | {scenario_name:28s} ({row['n_zones']:3d}z) | "
                f"mean={row['mean_ms_per_step']:.3f}ms max={row['max_ms_per_step']:.3f}ms",
                flush=True,
            )
            del env, meta, policy, obs
            gc.collect()
        out[pol_name] = rows
    return out


def _run_episode_worker(
    task: tuple[str, str, str, int, str | None],
) -> dict[str, Any]:
    scenario_name, cfg_rel, policy_name, num_steps, artifacts_path = task
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = _make_policy(policy_name, meta, spec, artifacts_path)
    tracker = SimulationTracker(env, capture_snapshots=False)

    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])
    obs, _ = env.reset()
    t_start = time.perf_counter()
    step_ms: list[float] = []
    for _ in range(num_steps):
        ts = time.perf_counter()
        raw_action = policy.get_action(obs)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        action = validate_action(raw_action, spec)
        obs, _, terminated, truncated, _ = tracker.step(action)
        if terminated or truncated:
            break

    elapsed_s = time.perf_counter() - t_start
    steps_actual = len(tracker.rewards)
    total_reward = float(sum(tracker.rewards))
    mae_zero = -total_reward / max(steps_actual, 1)

    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)
    w_prod = w_eng = w_carb = elec_usd = gas_usd = 0.0
    occ_steps = gt0 = gt2 = 0
    for rc, ztemps in zip(tracker.reward_components, tracker.zone_temps):
        w_prod += -pw * float(rc["normalized_productivity_regret"])
        w_eng += ew * float(rc["normalized_energy_cost"])
        w_carb += cw * float(rc["normalized_carbon_emission"])
        elec_usd += float(rc["electricity_energy_cost"])
        gas_usd += float(rc["natural_gas_energy_cost"])
        if float(rc["total_occupancy"]) > 0.0 and ztemps:
            occ_steps += 1
            max_dev = max(0.0, comfort_lo - float(min(ztemps)), float(max(ztemps)) - comfort_hi)
            if max_dev > 0.0:
                gt0 += 1
            if max_dev > 2.0:
                gt2 += 1

    out = {
        "scenario": scenario_name,
        "policy": policy_name,
        "steps": steps_actual,
        "elapsed_s": elapsed_s,
        "mean_ms": float(np.mean(step_ms)) if step_ms else 0.0,
        "max_ms": float(np.max(step_ms)) if step_ms else 0.0,
        "mae_zero": mae_zero,
        "w_prod_loss": w_prod / max(steps_actual, 1),
        "w_eng_loss": w_eng / max(steps_actual, 1),
        "w_carb_loss": w_carb / max(steps_actual, 1),
        "elec_usd": elec_usd,
        "gas_usd": gas_usd,
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt2_pct": (100.0 * gt2 / occ_steps) if occ_steps > 0 else 0.0,
    }
    del env, meta, policy, tracker, obs
    gc.collect()
    return out


def _run_tasks(
    tasks: list[tuple[str, str, str, int, str | None]], max_workers: int
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    if max_workers <= 1 or len(tasks) == 1:
        results: list[dict[str, Any]] = []
        for idx, t in enumerate(tasks, 1):
            r = _run_episode_worker(t)
            results.append(r)
            print(
                f"    [{idx:2d}/{len(tasks):2d}] {r['scenario']:28s} | {r['policy']:11s} | "
                f"MAE={r['mae_zero']:.5f} | {r['elapsed_s']:.1f}s",
                flush=True,
            )
        return results
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(str(ROOT),),
    ) as pool:
        return list(pool.map(_run_episode_worker, tasks))


def run_check2_killer(
    policies: list[str], num_steps: int, max_workers: int, artifacts_path: str | None
) -> dict[str, Any]:
    all_scenarios = CHECK2_OFFICIAL_SCENARIOS + CHECK2_DIAG_SCENARIOS
    print(f"\n=== CHECK 2: Full 5-Day ({num_steps}-step) Killer Suite (+denver_7 diag) ===", flush=True)
    tasks = [
        (sc, cfg, pol, num_steps, artifacts_path)
        for sc, cfg in all_scenarios
        for pol in policies
    ]
    rows = _run_tasks(tasks, max_workers=max_workers)
    by_key = {(r["scenario"], r["policy"]): r for r in rows}

    for sc, _ in all_scenarios:
        tag = " [shoulder diag]" if any(sc == d[0] for d in CHECK2_DIAG_SCENARIOS) else ""
        print(f"\n--- {sc}{tag} ---", flush=True)
        base_mae = by_key.get((sc, "v5_physics"), {}).get("mae_zero")
        for pol in policies:
            r = by_key[(sc, pol)]
            gain = (
                f" ({100.0 * (r['mae_zero'] / base_mae - 1.0):+6.2f}% vs v5)"
                if (base_mae and pol != "v5_physics")
                else ""
            )
            print(
                f"  {pol:12s} | MAE={r['mae_zero']:.5f}{gain:20s} | "
                f"prod={r['w_prod_loss']:.5f} eng+carb={r['w_eng_loss']+r['w_carb_loss']:.5f} | "
                f"elec=${r['elec_usd']:5.0f} gas=${r['gas_usd']:5.0f} | "
                f">0K={r['exc_gt0_pct']:4.1f}% | {r['mean_ms']:.2f}ms/step",
                flush=True,
            )

    mean_official_3 = {
        pol: float(np.mean([by_key[(sc, pol)]["mae_zero"] for sc, _ in CHECK2_OFFICIAL_SCENARIOS]))
        for pol in policies
    }
    mean_all_4 = {
        pol: float(np.mean([by_key[(sc, pol)]["mae_zero"] for sc, _ in all_scenarios]))
        for pol in policies
    }
    print(
        "\n  CHECK 2 OFFICIAL-3 MEAN MAE:",
        " | ".join(f"{k}={v:.5f}" for k, v in mean_official_3.items()),
        flush=True,
    )
    print(
        "  CHECK 2 ALL-4 MEAN MAE     :",
        " | ".join(f"{k}={v:.5f}" for k, v in mean_all_4.items()),
        flush=True,
    )
    return {
        "num_steps": num_steps,
        "mean_maes_official_3": mean_official_3,
        "mean_maes_all_4": mean_all_4,
        "runs_by_key": {f"{sc}::{pol}": val for (sc, pol), val in by_key.items()},
    }


def run_check3_val(
    policies: list[str],
    num_steps: int,
    max_workers: int,
    artifacts_path: str | None,
) -> dict[str, Any]:
    print(f"\n=== CHECK 3: All 9 Unseen val_data Scenarios ({num_steps} steps = 48h, workers={max_workers}) ===", flush=True)
    manifest = json.loads(VAL_MANIFEST_PATH.read_text(encoding="utf-8"))
    val_entries = manifest["scenarios"]

    normal_tasks: list[tuple[str, str, str, int, str | None]] = []
    big_tasks: list[tuple[str, str, str, int, str | None]] = []
    for e in val_entries:
        for pol in policies:
            t = (e["scenario"], e["config_gin"], pol, num_steps, artifacts_path)
            if int(e["num_zones"]) >= 90:
                big_tasks.append(t)
            else:
                normal_tasks.append(t)

    rows = _run_tasks(normal_tasks, max_workers=max_workers) + _run_tasks(
        big_tasks, max_workers=1
    )
    by_key = {(r["scenario"], r["policy"]): r for r in rows}

    for e in val_entries:
        sc = e["scenario"]
        base_mae = by_key.get((sc, "v5_physics"), {}).get("mae_zero")
        parts = []
        for pol in policies:
            r = by_key[(sc, pol)]
            gain = (
                f" ({100.0 * (r['mae_zero'] / base_mae - 1.0):+.2f}%)"
                if (base_mae and pol != "v5_physics")
                else ""
            )
            parts.append(f"{pol}={r['mae_zero']:.5f}{gain}")
        print(f"  {sc:28s} ({e['num_zones']:3d}z) | " + " | ".join(parts), flush=True)

    mean_maes = {
        pol: float(np.mean([by_key[(e["scenario"], pol)]["mae_zero"] for e in val_entries]))
        for pol in policies
    }
    print("\n  CHECK 3 MEAN MAE:", " | ".join(f"{k}={v:.5f}" for k, v in mean_maes.items()), flush=True)
    return {
        "num_steps": num_steps,
        "mean_maes": mean_maes,
        "runs_by_key": {f"{sc}::{pol}": val for (sc, pol), val in by_key.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["v5_physics", "v6_physics"],
        choices=["v5_physics", "v6_physics", "v6_artifacts"],
    )
    parser.add_argument("--checks", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--val-workers",
        type=int,
        default=1,
        help="Worker count for large-grid val_data scenarios (default=1 to prevent OOM).",
    )
    parser.add_argument("--steps-parity", type=int, default=200)
    parser.add_argument("--steps-killer", type=int, default=1440)
    parser.add_argument("--steps-val", type=int, default=576)
    parser.add_argument("--artifacts", type=str, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    t0 = time.perf_counter()

    def _flush_summary() -> None:
        summary["wall_seconds"] = time.perf_counter() - t0
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if 0 in args.checks:
        summary["check0_purity_parity"] = run_check0_purity_and_parity(
            num_steps=args.steps_parity
        )
        _flush_summary()
    if 1 in args.checks:
        summary["check1_safety"] = run_check1_safety(
            args.policies, num_steps=5, artifacts_path=args.artifacts
        )
        _flush_summary()
    if 2 in args.checks:
        summary["check2_killer_5d"] = run_check2_killer(
            args.policies,
            num_steps=args.steps_killer,
            max_workers=args.workers,
            artifacts_path=args.artifacts,
        )
        _flush_summary()
    if 3 in args.checks:
        summary["check3_val_unseen"] = run_check3_val(
            args.policies,
            num_steps=args.steps_val,
            max_workers=args.val_workers,
            artifacts_path=args.artifacts,
        )
        _flush_summary()
    _flush_summary()
    print(f"\nSaved v6 benchmark summary -> {out_path} ({summary['wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
