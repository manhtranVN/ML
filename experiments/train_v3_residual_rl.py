"""Stage B: Direct Residual Policy Optimization (Powell / Coordinate RL) for v3.

Optimizes the 12 dimensionless policy/residual parameters of
ResidualPhysicsRLSPolicy (with Stage-A MLP forecaster weights loaded) strictly
on 4 non-Check-2, non-val training scenarios over 480-step episodes (Sunday
06:00 -> Monday 22:00, covering weekend guard, Monday preconditioning, full
occupied day, and evening coasting). Enforces a strict evaluation cap (<= 28
total evaluations) and saves both history and best parameters.
"""

from __future__ import annotations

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
from scipy.optimize import minimize

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.residual_physics_v3 import (
    DEFAULT_V3_PARAMS,
    ResidualPhysicsRLSPolicy,
    V3_PARAM_BOUNDS,
    V3_PARAM_NAMES,
)

ROOT = Path(__file__).resolve().parent.parent
FC_PATH = ROOT / "models" / "v3_forecaster.json"
OUT_PARAMS_PATH = ROOT / "models" / "v3_policy_params.json"
OUT_HISTORY_PATH = ROOT / "results" / "train_v3" / "rl_history.json"

RL_TRAIN_SCENARIOS = [
    "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin",
    "smart_buildings/training_scenarios/building_train_4/denver_2/config.gin",
    "smart_buildings/training_scenarios/building_train_1/phoenix_5/config.gin",
    "smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin",
]

OPT_ORDER = [
    "unocc_heat_guard",
    "margin_hi_base",
    "margin_lo_base",
    "precond_heat_rate",
    "precond_cool_rate",
    "w_ml_drift",
    "coast_hours",
    "k_unc_margin",
    "gamma_heat",
    "gamma_cool",
    "ki_zone",
    "hws_base_temp",
]

EPISODE_STEPS = 480


def _eval_worker(args: tuple[str, dict[str, float], dict[str, Any], int]) -> float:
    cfg_rel, params, fc_weights, num_steps = args
    env = load_hybrid_environment(str(ROOT / cfg_rel))
    meta_dir = ROOT / "results" / "train_v3" / "_meta_tmp" / f"{os.getpid()}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = create_building_meta_data(env, meta_dir)
    spec = env.action_spec()
    policy = ResidualPhysicsRLSPolicy(
        meta, spec, params=params, forecaster_weights=fc_weights
    )
    obs, _ = env.reset()
    total_rew = 0.0
    steps = 0
    for _ in range(num_steps):
        act = validate_action(policy.get_action(obs), spec)
        obs, rew, term, trunc, _ = env.step(act)
        total_rew += float(rew)
        steps += 1
        if term or trunc:
            break
    del env, meta, policy, obs
    gc.collect()
    return -total_rew / max(steps, 1)


def _encode(params: dict[str, float]) -> np.ndarray:
    z = np.zeros(len(V3_PARAM_NAMES), dtype=np.float64)
    for i, name in enumerate(V3_PARAM_NAMES):
        lo, hi = V3_PARAM_BOUNDS[name]
        z[i] = min(max((params[name] - lo) / (hi - lo), 0.0), 1.0)
    return z


def _decode(z: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, name in enumerate(V3_PARAM_NAMES):
        lo, hi = V3_PARAM_BOUNDS[name]
        v = min(max(float(z[i]), 0.0), 1.0)
        out[name] = lo + v * (hi - lo)
    return out


def main() -> None:
    if not FC_PATH.exists():
        raise FileNotFoundError(f"Stage-A forecaster missing at {FC_PATH}. Run train_v3_forecaster.py first.")
    fc_weights = json.loads(FC_PATH.read_text(encoding="utf-8"))

    t_global = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_score = float("inf")
    best_params: dict[str, float] = dict(DEFAULT_V3_PARAMS)
    eval_counter = 0

    def evaluate_params(params: dict[str, float], label: str = "opt") -> float:
        nonlocal eval_counter, best_score, best_params
        t0 = time.perf_counter()
        tasks = [(cfg, params, fc_weights, EPISODE_STEPS) for cfg in RL_TRAIN_SCENARIOS]
        with ProcessPoolExecutor(max_workers=2) as pool:
            maes = list(pool.map(_eval_worker, tasks))
        mean_mae = float(np.mean(maes))
        eval_counter += 1
        dt = time.perf_counter() - t0
        rec = {
            "eval": eval_counter,
            "label": label,
            "mean_mae": mean_mae,
            "per_scenario_mae": {
                cfg.split("/")[2] + "/" + cfg.split("/")[3]: float(m)
                for cfg, m in zip(RL_TRAIN_SCENARIOS, maes)
            },
            "params": dict(params),
            "elapsed_s": dt,
        }
        history.append(rec)
        if mean_mae < best_score:
            best_score = mean_mae
            best_params = dict(params)
        print(
            f"  [eval {eval_counter:2d} | {label:12s}] mean_mae={mean_mae:.5f} (best={best_score:.5f}, {dt:.1f}s)",
            flush=True,
        )
        return mean_mae

    print("=== Stage B: Evaluating Baselines on 4 RL Training Scenarios ===", flush=True)
    p0_noml = dict(DEFAULT_V3_PARAMS)
    p0_noml["w_ml_drift"] = 0.0
    mae_noml = evaluate_params(p0_noml, label="psi0_noml")

    p0_ml = dict(DEFAULT_V3_PARAMS)
    p0_ml["w_ml_drift"] = 0.5
    mae_ml0 = evaluate_params(p0_ml, label="psi0_ml0.5")

    z0 = _encode(best_params)
    # Prioritized direction matrix so highest-leverage residual knobs tune first
    name_to_idx = {n: i for i, n in enumerate(V3_PARAM_NAMES)}
    direc = np.zeros((len(V3_PARAM_NAMES), len(V3_PARAM_NAMES)), dtype=np.float64)
    for row_i, pname in enumerate(OPT_ORDER):
        direc[row_i, name_to_idx[pname]] = 1.0

    max_opt_evals = 26  # 2 baselines + 26 = 28 hard ceiling

    class _BudgetExhausted(Exception):
        pass

    def obj(z: np.ndarray) -> float:
        if eval_counter >= 2 + max_opt_evals:
            raise _BudgetExhausted()
        return evaluate_params(_decode(z), label="powell")

    print("=== Running Bounded Powell Residual Optimization (budget <= 28 total evals) ===", flush=True)
    try:
        minimize(
            obj,
            z0,
            method="Powell",
            bounds=[(0.0, 1.0)] * len(V3_PARAM_NAMES),
            options={"maxfev": max_opt_evals, "xtol": 0.05, "ftol": 1e-4, "direc": direc},
        )
    except _BudgetExhausted:
        print("  Reached hard evaluation budget cap cleanly.", flush=True)

    OUT_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    param_payload = {
        "best_params": best_params,
        "best_train_mean_mae": best_score,
        "baseline_noml_mae": mae_noml,
        "baseline_ml05_mae": mae_ml0,
        "total_evals": eval_counter,
        "train_scenarios": RL_TRAIN_SCENARIOS,
        "episode_steps": EPISODE_STEPS,
    }
    OUT_PARAMS_PATH.write_text(json.dumps(param_payload, indent=2), encoding="utf-8")
    OUT_HISTORY_PATH.write_text(
        json.dumps({"history": history, "wall_seconds": time.perf_counter() - t_global}, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved best Stage-B params (MAE {mae_noml:.5f} -> {best_score:.5f}) -> {OUT_PARAMS_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
