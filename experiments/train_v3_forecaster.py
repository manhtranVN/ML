"""Stage A: Train Size-Invariant Thermal-Drift Forecaster with Cross-Building CV.

Collects 576-step trajectories strictly from 6 non-Check-2, non-val training
scenarios using ResidualPhysicsRLSPolicy(record_trace=True):
  - Train split (4 buildings): building_train_2/fairbanks_2, building_train_4/denver_2,
    building_train_1/phoenix_5, building_train_4/singapore_3
  - Unseen-building Val split (2 buildings): building_train_8/atlanta_1,
    building_train_7/denver_5

Compares mlp_12_a2, mlp_16_a5, ridge_100, and huber_10 strictly on the
cross-building validation split, picks the highest unseen-building val R^2
candidate (requiring cv_val_r2 > 0.15 and cv_val_rmse < zero_val_rmse), refits on
all 6 scenarios, and exports pure-NumPy weights to models/v3_forecaster.json.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.residual_physics_v3 import (
    DEFAULT_V3_PARAMS,
    ResidualPhysicsRLSPolicy,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_MODEL_PATH = ROOT / "models" / "v3_forecaster.json"
CACHE_PATH = ROOT / "results" / "train_v3" / "forecaster_data.npz"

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


def _collect_worker(args: tuple[str, int]) -> dict[str, Any]:
    cfg_rel, num_steps = args
    t0 = time.perf_counter()
    env = load_hybrid_environment(str(ROOT / cfg_rel))
    meta_dir = ROOT / "results" / "train_v3" / "_meta_tmp" / f"{os.getpid()}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = create_building_meta_data(env, meta_dir)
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
        "elapsed_s": elapsed,
        "X": np.asarray(x_list, dtype=np.float32),
        "y": np.asarray(y_list, dtype=np.float32),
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


def _load_or_collect(all_cfgs: list[str]) -> dict[str, dict[str, np.ndarray]]:
    if CACHE_PATH.exists():
        npz = np.load(CACHE_PATH)
        if all(f"X__{c}" in npz and f"y__{c}" in npz for c in all_cfgs):
            print(f"Loaded cached rollouts from {CACHE_PATH}", flush=True)
            return {c: {"X": npz[f"X__{c}"], "y": npz[f"y__{c}"]} for c in all_cfgs}

    print("=== Stage A: Collecting 576-step rollouts (4 train + 2 unseen-building val) ===", flush=True)
    tasks = [(cfg, 576) for cfg in all_cfgs]
    by_cfg: dict[str, dict[str, np.ndarray]] = {}
    save_dict: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for res in pool.map(_collect_worker, tasks):
            split_tag = "TRAIN" if res["cfg"] in TRAIN_SCENARIOS else "VAL  "
            print(
                f"  [{split_tag}] {res['cfg']:66s} | n={len(res['y']):6d} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
            by_cfg[res["cfg"]] = {"X": res["X"], "y": res["y"]}
            save_dict[f"X__{res['cfg']}"] = res["X"]
            save_dict[f"y__{res['cfg']}"] = res["y"]

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **save_dict)
    print(f"Cached rollouts -> {CACHE_PATH}", flush=True)
    return by_cfg


def main() -> None:
    t0 = time.perf_counter()
    all_cfgs = TRAIN_SCENARIOS + VAL_SCENARIOS
    by_cfg = _load_or_collect(all_cfgs)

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
    print(
        f"Selected winner: {best['name']} (cv_val_r2={best['cv_val_r2']:+.4f}, "
        f"cv_val_rmse={best['cv_val_rmse']:.4f} vs zero={zero_val_rmse:.4f})",
        flush=True,
    )
    if best["cv_val_r2"] <= 0.15 or best["cv_val_rmse"] >= zero_val_rmse:
        raise RuntimeError(
            f"Cross-building validation failed threshold: cv_val_r2={best['cv_val_r2']:.4f}, "
            f"cv_val_rmse={best['cv_val_rmse']:.4f} >= zero={zero_val_rmse:.4f}"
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

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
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
        },
        "train_scenarios": TRAIN_SCENARIOS,
        "val_scenarios": VAL_SCENARIOS,
        "wall_seconds": time.perf_counter() - t0,
    }
    OUT_MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Stage-A forecaster ({arch}) -> {OUT_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()
