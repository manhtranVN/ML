"""Exact Kaggle Port of v3 2-Stage ML Training Workflow (Forecaster + Powell Residual RL).

Ports `experiments/train_v3_forecaster.py` + `experiments/train_v3_residual_rl.py`
onto Kaggle CPU (4 cores / 30 GB RAM, Accelerator=None) using a single persistent
`spawn` ProcessPoolExecutor so Numba JIT compiles only once per worker across:
  - Stage A: 12-feature Thermal-Drift Forecaster CV (mlp_12_a2, mlp_16_a5, ridge_100, huber_10)
  - Stage B: 12-parameter Bounded Powell Residual Policy Optimization with per-eval checkpoints
  - Optional Check-2 Post-Train Eval + training curve PNG + baked `kaggle_submit_v3_baked.py`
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
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import multiprocessing
from pathlib import Path
import pprint
import py_compile
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO_ROOT = SCRIPT_PATH.parents[1]
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

from smart_buildings.evaluate import (  # noqa: E402
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.residual_physics_v3 import (  # noqa: E402
    DEFAULT_V3_PARAMS,
    ResidualPhysicsRLSPolicy,
    V3_PARAM_BOUNDS,
    V3_PARAM_NAMES,
)

# Exact scenario splits & features from experiments/train_v3_forecaster.py
TRAIN_SCENARIOS = [
    "smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin",
    "smart_buildings/training_scenarios/building_train_4/denver_2/config.gin",
    "smart_buildings/training_scenarios/building_train_1/phoenix_5/config.gin",
    "smart_buildings/training_scenarios/building_train_4/singapore_3/config.gin",
]

VAL_SCENARIOS = [
    "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin",
    "smart_buildings/training_scenarios/building_train_7/denver_5/config.gin",
]

FEATURE_NAMES = [
    "(t_out - t_hat)/20",
    "((t_out - t_hat)/20)^2",
    "d_oat_step",
    "sin(hod)",
    "cos(hod)",
    "is_weekday",
    "is_occupied",
    "comfort_soon",
    "tts_norm",
    "ttc_norm",
    "(t_wall - t_hat)/5",
    "d_z_kalman",
]

# Exact RL training scenarios & optimization order from experiments/train_v3_residual_rl.py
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

CHECK2_SCENARIOS = [
    "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin",
    "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin",
    "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin",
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
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    os.chdir(repo_root_str)


def _collect_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    cfg_rel, repo_root_str, num_steps = args
    t0 = time.perf_counter()
    gin_path = Path(repo_root_str) / cfg_rel
    env = load_hybrid_environment(gin_path)
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = ResidualPhysicsRLSPolicy(
        meta, spec, params=DEFAULT_V3_PARAMS, forecaster_weights=None, record_trace=True
    )

    obs, _ = env.reset()
    for _ in range(num_steps):
        act = validate_action(policy.get_action(obs), spec)
        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            break

    by_zone: dict[str, list[tuple[int, list[float], float]]] = defaultdict(list)
    for step_idx, vav_id, feat, d_z in policy.trace_buffer:
        by_zone[vav_id].append((step_idx, feat, d_z))

    x_list: list[list[float]] = []
    y_list: list[float] = []
    for seq in by_zone.values():
        seq.sort(key=lambda item: item[0])
        n = len(seq)
        for i in range(6, n - 6):
            _, feat_i, d_i = seq[i]
            d_future = [seq[j][2] for j in range(i + 1, i + 7)]
            y_shift = float(np.clip(np.mean(d_future) - d_i, -0.8, 0.8))
            x_list.append(feat_i)
            y_list.append(y_shift)

    elapsed = time.perf_counter() - t0
    del env, meta, policy, obs
    gc.collect()
    return {
        "cfg": cfg_rel,
        "elapsed_s": float(elapsed),
        "X": np.asarray(x_list, dtype=np.float32) if x_list else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32),
        "y": np.asarray(y_list, dtype=np.float32) if y_list else np.zeros((0,), dtype=np.float32),
    }


def _eval_worker(
    args: tuple[str, str, dict[str, float], dict[str, Any] | None, int],
) -> dict[str, Any]:
    cfg_rel, repo_root_str, params, fc_weights, num_steps = args
    gin_path = Path(repo_root_str) / cfg_rel
    env = load_hybrid_environment(gin_path)
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = ResidualPhysicsRLSPolicy(
        meta, spec, params=params, forecaster_weights=fc_weights
    )
    obs, _ = env.reset()
    total_rew = 0.0
    steps = 0
    step_ms: list[float] = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        act = validate_action(raw, spec)
        obs, rew, term, trunc, _ = env.step(act)
        total_rew += float(rew)
        steps += 1
        if term or trunc:
            break
    del env, meta, policy, obs
    gc.collect()
    return {
        "cfg": cfg_rel,
        "mae": float(-total_rew / max(steps, 1)),
        "steps": int(steps),
        "mean_ms": float(np.mean(step_ms)) if step_ms else 0.0,
        "max_ms": float(np.max(step_ms)) if step_ms else 0.0,
    }


def _build_candidate(name: str):
    if name == "mlp_12_a2":
        return MLPRegressor(
            hidden_layer_sizes=(12,),
            activation="tanh",
            alpha=2.0,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        )
    if name == "mlp_16_a5":
        return MLPRegressor(
            hidden_layer_sizes=(16,),
            activation="tanh",
            alpha=5.0,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        )
    if name == "ridge_100":
        return Ridge(alpha=100.0)
    if name == "huber_10":
        return HuberRegressor(alpha=10.0, max_iter=300)
    raise ValueError(name)


def _encode(params: Mapping[str, float]) -> np.ndarray:
    z = np.zeros(len(V3_PARAM_NAMES), dtype=np.float64)
    for i, name in enumerate(V3_PARAM_NAMES):
        lo, hi = V3_PARAM_BOUNDS[name]
        z[i] = min(max((float(params[name]) - lo) / (hi - lo), 0.0), 1.0)
    return z


def _decode(z: Sequence[float] | np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, name in enumerate(V3_PARAM_NAMES):
        lo, hi = V3_PARAM_BOUNDS[name]
        v = min(max(float(z[i]), 0.0), 1.0)
        out[name] = lo + v * (hi - lo)
    return out


def run_stage_a(
    pool: ProcessPoolExecutor,
    repo_root: Path,
    out_dir: Path,
    stage_a_steps: int,
    scratch_dir: Path | None = None,
) -> dict[str, Any]:
    """Exact v3 Stage A: Collect trajectories & CV-select thermal-drift forecaster."""
    t0 = time.perf_counter()
    all_cfgs = TRAIN_SCENARIOS + VAL_SCENARIOS
    work_dir = scratch_dir if scratch_dir is not None else out_dir
    cache_path = work_dir / "cache" / "v3_forecaster_data.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    by_cfg: dict[str, dict[str, np.ndarray]] = {}
    cache_hit = False
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        cached_steps = int(npz["__steps__"][0]) if "__steps__" in npz else -1
        if cached_steps == stage_a_steps and all(
            f"X__{c}" in npz and f"y__{c}" in npz for c in all_cfgs
        ):
            by_cfg = {c: {"X": npz[f"X__{c}"], "y": npz[f"y__{c}"]} for c in all_cfgs}
            cache_hit = True
            print(f"=== Stage A: Loaded cached rollouts ({stage_a_steps} steps) from {cache_path} ===", flush=True)

    if not cache_hit:
        print(
            f"=== Stage A: Collecting {stage_a_steps}-step rollouts (4 train + 2 unseen-building val) ===",
            flush=True,
        )
        tasks = [(cfg, str(repo_root), stage_a_steps) for cfg in all_cfgs]
        save_dict: dict[str, Any] = {"__steps__": np.array([stage_a_steps], dtype=np.int32)}
        for res in pool.map(_collect_worker, tasks):
            split_tag = "TRAIN" if res["cfg"] in TRAIN_SCENARIOS else "VAL  "
            sc_short = res["cfg"].split("/")[2] + "/" + res["cfg"].split("/")[3]
            print(
                f"  [{split_tag}] {sc_short:30s} | n={len(res['y']):6d} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
            by_cfg[res["cfg"]] = {"X": res["X"], "y": res["y"]}
            save_dict[f"X__{res['cfg']}"] = res["X"]
            save_dict[f"y__{res['cfg']}"] = res["y"]
        np.savez_compressed(cache_path, **save_dict)
        print(f"  Cached rollouts -> {cache_path}", flush=True)

    X_tr = np.concatenate([by_cfg[c]["X"] for c in TRAIN_SCENARIOS], axis=0)
    y_tr = np.concatenate([by_cfg[c]["y"] for c in TRAIN_SCENARIOS], axis=0)
    X_va = np.concatenate([by_cfg[c]["X"] for c in VAL_SCENARIOS], axis=0)
    y_va = np.concatenate([by_cfg[c]["y"] for c in VAL_SCENARIOS], axis=0)

    scaler_cv = StandardScaler()
    X_tr_s = scaler_cv.fit_transform(X_tr)
    X_va_s = scaler_cv.transform(X_va)
    zero_val_mae = float(mean_absolute_error(y_va, np.zeros_like(y_va)))
    zero_val_rmse = float(math.sqrt(mean_squared_error(y_va, np.zeros_like(y_va))))

    candidates: list[dict[str, Any]] = []
    for cname in ("mlp_12_a2", "mlp_16_a5", "ridge_100", "huber_10"):
        model = _build_candidate(cname)
        model.fit(X_tr_s, y_tr)
        pred_tr = np.clip(model.predict(X_tr_s), -0.40, 0.40)
        pred_va = np.clip(model.predict(X_va_s), -0.40, 0.40)
        tr_r2 = float(r2_score(y_tr, pred_tr))
        va_r2 = float(r2_score(y_va, pred_va))
        va_mae = float(mean_absolute_error(y_va, pred_va))
        va_rmse = float(math.sqrt(mean_squared_error(y_va, pred_va)))
        print(
            f"  [CV] {cname:10s} | Train R2={tr_r2:+.4f} | Unseen-Bldg Val R2={va_r2:+.4f} "
            f"RMSE={va_rmse:.4f} (zero={zero_val_rmse:.4f}) MAE={va_mae:.4f} (zero={zero_val_mae:.4f})",
            flush=True,
        )
        candidates.append(
            {
                "name": cname,
                "train_r2": tr_r2,
                "cv_val_r2": va_r2,
                "cv_val_rmse": va_rmse,
                "cv_val_mae": va_mae,
            }
        )

    best = max(candidates, key=lambda c: c["cv_val_r2"])
    cv_gate_passed = bool(best["cv_val_r2"] > 0.15 and best["cv_val_rmse"] < zero_val_rmse)
    print(
        f"  Selected winner: {best['name']} (cv_val_r2={best['cv_val_r2']:+.4f}, "
        f"cv_val_rmse={best['cv_val_rmse']:.4f} vs zero={zero_val_rmse:.4f}, gate={cv_gate_passed})",
        flush=True,
    )
    if not cv_gate_passed:
        if stage_a_steps >= 288:
            raise RuntimeError(
                f"Cross-building validation failed threshold: cv_val_r2={best['cv_val_r2']:.4f}, "
                f"cv_val_rmse={best['cv_val_rmse']:.4f} >= zero={zero_val_rmse:.4f}"
            )
        print(
            f"  [WARN] Smoke test stage_a_steps={stage_a_steps} < 288; skipping strict CV gate exception.",
            flush=True,
        )

    # Refit winning architecture on all 6 scenarios
    X_all = np.concatenate([X_tr, X_va], axis=0)
    y_all = np.concatenate([y_tr, y_va], axis=0)
    scaler_full = StandardScaler()
    X_all_s = scaler_full.fit_transform(X_all)
    final_model = _build_candidate(best["name"])
    final_model.fit(X_all_s, y_all)
    pred_all = np.clip(final_model.predict(X_all_s), -0.40, 0.40)
    full_r2 = float(r2_score(y_all, pred_all))
    full_mae = float(mean_absolute_error(y_all, pred_all))
    full_rmse = float(math.sqrt(mean_squared_error(y_all, pred_all)))

    if best["name"] in ("ridge_100", "huber_10"):
        model_type = "ridge"
        W1: list[list[float]] = []
        b1: list[float] = []
        W2 = [float(v) for v in np.asarray(final_model.coef_).reshape(-1)]
        b2 = float(np.asarray(final_model.intercept_).reshape(-1)[0])
        arch = f"12 -> 1 ({best['name']})"
    else:
        model_type = "mlp"
        W1 = [[float(x) for x in row] for row in final_model.coefs_[0]]
        b1 = [float(v) for v in final_model.intercepts_[0]]
        W2 = [float(v) for v in np.asarray(final_model.coefs_[1]).reshape(-1)]
        b2 = float(np.asarray(final_model.intercepts_[1]).reshape(-1)[0])
        arch = f"12 -> {len(b1)}(tanh) -> 1 ({best['name']})"

    payload = {
        "model_type": model_type,
        "winner_name": best["name"],
        "architecture": arch,
        "feature_names": FEATURE_NAMES,
        "x_mean": [float(v) for v in scaler_full.mean_],
        "x_scale": [float(v) for v in scaler_full.scale_],
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "cv_candidates": candidates,
        "metrics": {
            "n_train_cv": int(len(y_tr)),
            "n_val_cv": int(len(y_va)),
            "n_all": int(len(y_all)),
            "cv_val_r2": best["cv_val_r2"],
            "cv_val_rmse": best["cv_val_rmse"],
            "zero_val_rmse": zero_val_rmse,
            "cv_val_mae": best["cv_val_mae"],
            "zero_val_mae": zero_val_mae,
            "full_r2": full_r2,
            "full_rmse": full_rmse,
            "full_mae": full_mae,
            "cv_gate_passed": cv_gate_passed,
        },
        "train_scenarios": TRAIN_SCENARIOS,
        "val_scenarios": VAL_SCENARIOS,
        "wall_seconds": float(time.perf_counter() - t0),
    }
    fc_path = out_dir / "v3_forecaster.json"
    fc_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  Saved Stage-A forecaster ({arch}) -> {fc_path}", flush=True)
    return payload


def run_stage_b(
    pool: ProcessPoolExecutor,
    repo_root: Path,
    out_dir: Path,
    fc_weights: dict[str, Any],
    rl_steps: int,
    max_rl_evals: int,
    max_stage_b_minutes: float,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    """Exact v3 Stage B: Bounded Powell optimization over the 12 dimensionless params."""
    t_global = time.perf_counter()
    deadline = t_global + max(10.0, float(max_stage_b_minutes) * 60.0)
    params_path = out_dir / "v3_policy_params.json"
    hist_path = out_dir / "v3_rl_history.json"

    history: list[dict[str, Any]] = []
    best_score = float("inf")
    best_params: dict[str, float] = dict(DEFAULT_V3_PARAMS)
    eval_counter = 0
    baseline_noml = float("inf")
    baseline_ml05 = float("inf")

    def _write_ckpt() -> None:
        param_payload = {
            "best_params": best_params,
            "best_train_mean_mae": best_score,
            "baseline_noml_mae": baseline_noml,
            "baseline_ml05_mae": baseline_ml05,
            "total_evals": eval_counter,
            "train_scenarios": RL_TRAIN_SCENARIOS,
            "episode_steps": rl_steps,
        }
        params_path.write_text(json.dumps(param_payload, indent=2), encoding="utf-8")
        hist_path.write_text(
            json.dumps(
                {"history": history, "wall_seconds": float(time.perf_counter() - t_global)},
                indent=2,
            ),
            encoding="utf-8",
        )

    def evaluate_params(params: dict[str, float], label: str = "opt") -> float:
        nonlocal eval_counter, best_score, best_params
        t0 = time.perf_counter()
        tasks = [
            (cfg, str(repo_root), params, fc_weights, rl_steps)
            for cfg in RL_TRAIN_SCENARIOS
        ]
        results = list(pool.map(_eval_worker, tasks))
        maes = [r["mae"] for r in results]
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
            "elapsed_s": float(dt),
        }
        history.append(rec)
        if mean_mae < best_score:
            best_score = mean_mae
            best_params = dict(params)
        _write_ckpt()
        print(
            f"  [eval {eval_counter:3d}/{max_rl_evals} | {label:10s}] mean_mae={mean_mae:.5f} (best={best_score:.5f}, {dt:.1f}s)",
            flush=True,
        )
        return mean_mae

    print(
        f"=== Stage B: v3 Powell Residual RL ({len(RL_TRAIN_SCENARIOS)} scenarios x {rl_steps} steps, "
        f"max_evals={max_rl_evals}, cap={max_stage_b_minutes:.1f}m) ===",
        flush=True,
    )
    p0_noml = dict(DEFAULT_V3_PARAMS)
    p0_noml["w_ml_drift"] = 0.0
    baseline_noml = evaluate_params(p0_noml, label="psi0_noml")

    if eval_counter < max_rl_evals and time.perf_counter() < deadline:
        p0_ml = dict(DEFAULT_V3_PARAMS)
        p0_ml["w_ml_drift"] = 0.5
        baseline_ml05 = evaluate_params(p0_ml, label="psi0_ml0.5")

    max_opt_evals = max(0, max_rl_evals - eval_counter)
    if max_opt_evals > 0 and time.perf_counter() < deadline:
        z0 = _encode(best_params)
        name_to_idx = {n: i for i, n in enumerate(V3_PARAM_NAMES)}
        direc = np.zeros((len(V3_PARAM_NAMES), len(V3_PARAM_NAMES)), dtype=np.float64)
        for row_i, pname in enumerate(OPT_ORDER):
            direc[row_i, name_to_idx[pname]] = 1.0

        class _BudgetExhausted(Exception):
            pass

        def obj(z: np.ndarray) -> float:
            if eval_counter >= max_rl_evals or time.perf_counter() >= deadline:
                raise _BudgetExhausted()
            return evaluate_params(_decode(z), label="powell")

        try:
            minimize(
                obj,
                z0,
                method="Powell",
                bounds=[(0.0, 1.0)] * len(V3_PARAM_NAMES),
                options={
                    "maxfev": max_opt_evals,
                    "xtol": 0.05,
                    "ftol": 1e-4,
                    "direc": direc,
                },
            )
        except _BudgetExhausted:
            print("  Reached evaluation or time budget cap cleanly.", flush=True)

    _write_ckpt()
    print(
        f"  Saved Stage-B params (MAE {baseline_noml:.5f} -> {best_score:.5f}) -> {params_path}",
        flush=True,
    )
    final_params_payload = json.loads(params_path.read_text(encoding="utf-8"))
    final_hist_payload = json.loads(hist_path.read_text(encoding="utf-8"))
    return best_params, final_params_payload, final_hist_payload


def run_check2_eval(
    pool: ProcessPoolExecutor,
    repo_root: Path,
    out_dir: Path,
    best_params: dict[str, float],
    fc_weights: dict[str, Any],
    check2_steps: int,
) -> dict[str, Any]:
    """Compare v3_physics_default vs v3_kaggle_trained on Check-2 scenarios."""
    print(
        f"=== Post-Train Check-2 Eval ({len(CHECK2_SCENARIOS)} scenarios x {check2_steps} steps) ===",
        flush=True,
    )
    p_def = dict(DEFAULT_V3_PARAMS)
    p_def["w_ml_drift"] = 0.0

    tasks = [
        (cfg, str(repo_root), p_def, None, check2_steps) for cfg in CHECK2_SCENARIOS
    ] + [
        (cfg, str(repo_root), best_params, fc_weights, check2_steps)
        for cfg in CHECK2_SCENARIOS
    ]
    raw = list(pool.map(_eval_worker, tasks))
    n = len(CHECK2_SCENARIOS)
    def_rows, tr_rows = raw[:n], raw[n:]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "mean_mae": float(np.mean([r["mae"] for r in rows])),
            "mean_ms_per_step": float(np.mean([r["mean_ms"] for r in rows])),
            "max_ms_per_step": float(np.max([r["max_ms"] for r in rows])),
            "per_scenario": {
                r["cfg"].split("/")[2] + "/" + r["cfg"].split("/")[3]: {
                    "mae": r["mae"],
                    "mean_ms": r["mean_ms"],
                    "max_ms": r["max_ms"],
                }
                for r in rows
            },
        }

    summary = {
        "check2_steps": int(check2_steps),
        "v3_physics_default": _agg(def_rows),
        "v3_kaggle_trained": _agg(tr_rows),
    }
    print(
        f"  [Check-2] v3_physics_default={summary['v3_physics_default']['mean_mae']:.5f} | "
        f"v3_kaggle_trained={summary['v3_kaggle_trained']['mean_mae']:.5f}",
        flush=True,
    )
    (out_dir / "v3_check2_eval.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _render_training_plot(
    out_dir: Path, fc_payload: Mapping[str, Any], hist_payload: Mapping[str, Any]
) -> None:
    """Save 2-panel Stage-A CV and Stage-B Powell optimization chart."""
    cands = fc_payload["cv_candidates"]
    names = [c["name"] for c in cands]
    r2s = [c["cv_val_r2"] for c in cands]
    colors = [
        "#2563eb" if n == fc_payload["winner_name"] else "#94a3b8" for n in names
    ]

    hist = hist_payload["history"]
    evals = [r["eval"] for r in hist]
    maes = [r["mean_mae"] for r in hist]
    running_best = []
    cur_best = float("inf")
    for m in maes:
        cur_best = min(cur_best, m)
        running_best.append(cur_best)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(range(len(names)), r2s, color=colors)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax1.set_title("v3 Stage-A Unseen-Building Val R2")
    ax1.set_ylabel("CV Val R2")

    ax2.plot(evals, maes, marker="o", markersize=3, color="#64748b", label="Eval MAE")
    ax2.plot(evals, running_best, linewidth=2, color="#16a34a", label="Best Elite")
    ax2.set_title("v3 Stage-B Bounded Powell RL")
    ax2.set_xlabel("Evaluation #")
    ax2.set_ylabel("Mean Train MAE")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "v3_training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bake_submission(
    template_path: Path,
    best_params: Mapping[str, float],
    fc_payload: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Inject trained v3 params & compact forecaster weights cleanly into standalone script."""
    if not template_path.is_file():
        raise FileNotFoundError(f"v3 submission template missing: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    begin_marker = "# <<<BEGIN_V3_ARTIFACTS>>>"
    end_marker = "# <<<END_V3_ARTIFACTS>>>"
    if begin_marker not in text or end_marker not in text:
        raise ValueError(f"Missing artifact markers in {template_path}")

    pre, rest = text.split(begin_marker, 1)
    _, post = rest.split(end_marker, 1)

    compact_fc = {
        "model_type": fc_payload["model_type"],
        "winner_name": fc_payload["winner_name"],
        "architecture": fc_payload["architecture"],
        "feature_names": fc_payload["feature_names"],
        "x_mean": fc_payload["x_mean"],
        "x_scale": fc_payload["x_scale"],
        "W1": fc_payload["W1"],
        "b1": fc_payload["b1"],
        "W2": fc_payload["W2"],
        "b2": fc_payload["b2"],
    }
    params_clean = {k: float(v) for k, v in best_params.items()}
    body = (
        "_POLICY_PARAMS: dict[str, float] = "
        + pprint.pformat(params_clean, indent=2, width=100, sort_dicts=False)
        + "\n\n_FORECASTER_WEIGHTS: dict[str, Any] = "
        + pprint.pformat(compact_fc, indent=2, width=100, sort_dicts=False)
    )
    out_text = f"{pre}{begin_marker}\n{body}\n{end_marker}{post}"
    out_path.write_text(out_text, encoding="utf-8")
    py_compile.compile(str(out_path), doraise=True)
    print(f"  Baked standalone v3 submission -> {out_path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--stage-a-steps", type=int, default=576)
    parser.add_argument("--rl-steps", type=int, default=480)
    parser.add_argument("--max-rl-evals", type=int, default=120)
    parser.add_argument("--max-stage-b-minutes", type=float, default=90.0)
    parser.add_argument("--run-check2-eval", action="store_true")
    parser.add_argument("--check2-steps", type=int, default=576)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "results" / "v3_kaggle_train",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Directory for temporary rollout cache; defaults to --out-dir.",
    )
    parser.add_argument("--submit-template", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    t0 = time.perf_counter()
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = (
        args.scratch_dir.resolve() if args.scratch_dir is not None else out_dir
    )
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)

    workers = (
        max(1, int(args.workers))
        if args.workers is not None
        else min(4, max(1, os.cpu_count() or 1))
    )
    submit_template = (
        args.submit_template.resolve()
        if args.submit_template is not None
        else (repo_root / "submissions" / "kaggle_submit_v3_loader.py")
    )

    print(
        f"========================================================================\n"
        f"Smart Buildings v3 Exact Kaggle Training | workers={workers}\n"
        f"stage_a_steps={args.stage_a_steps} | rl_steps={args.rl_steps} | "
        f"max_rl_evals={args.max_rl_evals} | cap={args.max_stage_b_minutes:.1f}m\n"
        f"repo_root={repo_root}\n"
        f"out_dir={out_dir}\n"
        f"scratch_dir={scratch_dir}\n"
        f"========================================================================",
        flush=True,
    )

    spawn_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=spawn_ctx,
        initializer=_worker_init,
        initargs=(str(repo_root),),
    ) as pool:
        fc_payload = run_stage_a(
            pool,
            repo_root,
            out_dir,
            int(args.stage_a_steps),
            scratch_dir=scratch_dir,
        )
        best_params, _, hist_payload = run_stage_b(
            pool,
            repo_root,
            out_dir,
            fc_payload,
            int(args.rl_steps),
            int(args.max_rl_evals),
            float(args.max_stage_b_minutes),
        )
        if args.run_check2_eval:
            run_check2_eval(
                pool, repo_root, out_dir, best_params, fc_payload, int(args.check2_steps)
            )

    _render_training_plot(out_dir, fc_payload, hist_payload)
    baked_path = out_dir / "kaggle_submit_v3_baked.py"
    _bake_submission(submit_template, best_params, fc_payload, baked_path)

    total_wall = time.perf_counter() - t0
    print(f"\nCompleted exact v3 Kaggle training in {total_wall:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
