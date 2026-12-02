"""Huấn luyện & kiểm định Stage 1 + Stage 2 RL-MPC cho `v13_gnn_rl_mpc` (ZERO `val_data/` leakage).

Quy trình 3 bước dựa trên 4 bài báo:
1. Stage 1A (`DiurnalOATForecaster`, CHESCA 2023 + Wang & Dong 2024):
   Huấn luyện Ridge đa chân trời `[+1h, +2h, +4h, +6h]` chỉ trên 5 trạm thời tiết huấn luyện
   (`atlanta, denver, fairbanks, phoenix, singapore` — TUYỆT ĐỐI KHÔNG ĐỌC `minneapolis.csv`).
2. Stage 1B (`GeomThermalPriorMLP` + Graph Kalman-7, Yang & Drgoňa 2024):
   Học ánh xạ hình học phòng (`floor_plan`/`zone_map`) -> tiên nghiệm `[b_z, c_out, a_nbr]`,
   sau đó kiểm định đối đầu trên tòa chưa từng thấy `building_train_7` để bật/tắt `use_graph_kalman`.
3. Stage 2 (`HeteroGNNEcoPolicy` RL-MPC, Gros & Zanon 2020 + HVAC-GRACE 2025):
   Tối ưu vòng kín trực tiếp trên simulator thật bằng Antithetic OpenAI-ES (tránh hoàn toàn
   surrogate mismatch), rồi chọn lọc từng đầu (`EcoSwitchHead`, `ZoneTargetGNNHead`, `PlantForecastHead`)
   qua cổng kiểm chứng holdout độc lập `building_train_7`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
from smart_buildings.policies.v13_gnn_rl_mpc import GNNRLMPCV13Policy
from smart_buildings.policies.v13_gnn_rl_mpc.forecaster import (
    OAT_FEAT_DIM,
    OAT_HORIZONS,
    extract_oat_features,
)
from smart_buildings.policies.v13_gnn_rl_mpc.models import HeteroGNNEcoPolicy
from smart_buildings.policies.v13_gnn_rl_mpc.thermal_gnn import GeomThermalPriorMLP
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"

TRAIN_WEATHER_CSVS = [
    ROOT / "smart_buildings" / "weather" / "csv" / f"{st}.csv"
    for st in ("atlanta", "denver", "fairbanks", "phoenix", "singapore")
]

# Các kịch bản chuẩn trên `building_train_8` (lưới nhỏ ~123k ô, đủ ngày thường Jan/Jun/Aug/Oct)
GRAPH_DATA_SCENARIOS = [
    ("building_train_8/atlanta_1", "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin", 456),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin", 456),
    ("building_train_8/fairbanks_8", "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin", 456),
    ("building_train_8/denver_6", "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin", 456),
]

FAST_TRAIN_SCENARIOS = [
    ("building_train_8/atlanta_1", "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
]

KAGGLE_TRAIN_SCENARIOS = [
    ("building_train_8/atlanta_1", "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_8/fairbanks_8", "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin"),
    ("building_train_8/denver_6", "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin"),
]

HOLDOUT_B7_SCENARIOS = [
    ("building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin"),
    ("building_train_7/denver_5", "smart_buildings/training_scenarios/building_train_7/denver_5/config.gin"),
    ("building_train_7/phoenix_3", "smart_buildings/training_scenarios/building_train_7/phoenix_3/config.gin"),
]

WINTER_BOILER_GUARD_SCENARIO = (
    "building_train_1/fairbanks_1",
    "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin",
)


# ==============================================================================
# Tạo Environment mới mỗi rollout để đảm bảo Common Random Numbers (0% nhiễu RNG) & sạch RAM
# ==============================================================================
def _make_fresh_env(cfg_rel: str) -> tuple[Any, dict[str, Any], Any]:
    gin_path = ROOT / cfg_rel
    assert "val_data" not in str(gin_path).lower(), "FORBIDDEN: val_data access!"
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    return env, meta, spec


def _eval_episode_worker(task: tuple[str, int, dict[str, Any]]) -> dict[str, float]:
    cfg_rel, steps, artifacts = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = GNNRLMPCV13Policy(meta, spec, artifacts=artifacts)
    tr = SimulationTracker(env, capture_snapshots=False)
    obs, _ = env.reset()
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
        if term or trunc:
            break
    rc = tr.reward_components
    pw, ew, cw = tr.productivity_weight, tr.energy_weight, tr.carbon_weight
    p_loss = float(np.mean([-pw * r["normalized_productivity_regret"] for r in rc]))
    e_loss = float(np.mean([ew * r["normalized_energy_cost"] for r in rc]))
    c_loss = float(np.mean([cw * r["normalized_carbon_emission"] for r in rc]))
    del env, meta, spec, pol, tr, obs
    gc.collect()
    return {"mae": p_loss + e_loss + c_loss, "prod": p_loss, "eng": e_loss, "carb": c_loss}


# ==============================================================================
# Stage 1A: Supervised Ridge Multi-Horizon OAT Forecaster
# ==============================================================================
def _load_5min_weather_series(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Đọc CSV theo giờ và nội suy tuyến tính về lưới 5 phút khớp ReplayWeatherController."""
    assert "minneapolis" not in csv_path.name.lower(), "FORBIDDEN: unseen minneapolis station!"
    temps_k: list[float] = []
    hours_val: list[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_str = row["Time"]
            hh = int(t_str[9:11]) + int(t_str[11:13]) / 60.0
            temps_k.append(float(row["TempC"]) + 273.15)
            hours_val.append(hh)
    t_hr = np.asarray(temps_k, dtype=np.float64)
    n_hr = len(t_hr)
    t_5m = np.interp(np.arange(0.0, n_hr - 1.0 + 1e-9, 1.0 / 12.0), np.arange(n_hr, dtype=np.float64), t_hr)
    h_5m = (np.arange(len(t_5m), dtype=np.float64) / 12.0 + hours_val[0]) % 24.0
    return t_5m, h_5m


def train_stage1a_oat_forecaster() -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== STAGE 1A: Training DiurnalOATForecaster on 5 Train Stations ===", flush=True)
    horizons = (12, 24, 48, 72)
    max_h = max(horizons)
    x_tr_l, y_tr_l, x_va_l, y_va_l = [], [], [], []

    for csv_p in TRAIN_WEATHER_CSVS:
        temps, hours = _load_5min_weather_series(csv_p)
        n = len(temps)
        xs_st, ys_st = [], []
        for idx in range(288, n - max_h, 6):
            hist = temps[idx - 287 : idx + 1].tolist()
            feat = extract_oat_features(hist, float(hours[idx]))
            tgt = [temps[idx + h] - temps[idx] for h in horizons]
            xs_st.append(feat)
            ys_st.append(tgt)
        xs_arr = np.asarray(xs_st, dtype=np.float64)
        ys_arr = np.asarray(ys_st, dtype=np.float64)
        n_s = int(0.80 * len(xs_arr))
        x_tr_l.append(xs_arr[:n_s])
        y_tr_l.append(ys_arr[:n_s])
        x_va_l.append(xs_arr[n_s:])
        y_va_l.append(ys_arr[n_s:])

    x_tr = np.concatenate(x_tr_l, axis=0)
    y_tr = np.concatenate(y_tr_l, axis=0)
    x_va = np.concatenate(x_va_l, axis=0)
    y_va = np.concatenate(y_va_l, axis=0)

    reg = 25.0 * np.eye(OAT_FEAT_DIM, dtype=np.float64)
    reg[0, 0] = 1e-4
    w_mat = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
    pred_va = np.clip(x_va @ w_mat, -12.0, 12.0)

    rmse_model = [float(np.sqrt(np.mean((pred_va[:, j] - y_va[:, j]) ** 2))) for j in range(OAT_HORIZONS)]
    rmse_pers = [float(np.sqrt(np.mean(y_va[:, j] ** 2))) for j in range(OAT_HORIZONS)]
    metrics = {
        "n_train": int(len(x_tr)),
        "n_val": int(len(x_va)),
        "horizons_steps": list(horizons),
        "val_rmse_model": rmse_model,
        "val_rmse_persistence": rmse_pers,
    }
    print(
        f"  [PASS] OAT Val RMSE (1h/2h/4h/6h): Model={[round(x, 3) for x in rmse_model]} "
        f"vs Persistence={[round(x, 3) for x in rmse_pers]}",
        flush=True,
    )
    return {"W": w_mat.tolist()}, metrics


# ==============================================================================
# Stage 1B: GeomThermalPriorMLP & Graph Kalman-7 Ablation
# ==============================================================================
def _collect_kalman7_priors_worker(task: tuple[str, int]) -> list[tuple[list[float], list[float]]]:
    cfg_rel, steps = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = GNNRLMPCV13Policy(meta, spec, artifacts={"use_graph_kalman": True})
    obs, _ = env.reset()
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = env.step(validate_action(act, spec))
        if term or trunc:
            break
    rows: list[tuple[list[float], list[float]]] = []
    for z in pol.zone_list_global:
        feat = [
            math.log(max(z.area_m2, 1.0)) / 4.0 - 0.8,
            min(max(z.ext_wall_ratio, 0.0), 1.0),
            min(max(float(z.nbr_degree), 0.0), 8.0) / 6.0,
            math.log(min(max(z.area_rel, 0.1), 5.0)),
            math.log(min(max(z.v_max, 0.1), 10.0)),
        ]
        t0 = math.log(min(max(float(z.theta[0]), 0.08), 1.60) / 0.40) / 0.8
        t1 = math.log(min(max(float(z.theta[3]), 0.002), 0.10) / 0.015) / 1.2
        t2 = (min(max(float(z.theta[6]), 0.005), 0.20) - 0.04) / 0.08
        rows.append((feat, [min(max(t0, -0.95), 0.95), min(max(t1, -0.95), 0.95), min(max(t2, -0.95), 0.95)]))
    del env, meta, spec, pol, obs
    gc.collect()
    return rows


def train_stage1b_geom_and_graph_ablation(pool: ProcessPoolExecutor) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    print("\n=== STAGE 1B: Training GeomThermalPriorMLP & Graph Kalman-7 Holdout Gate ===", flush=True)
    futures = [pool.submit(_collect_kalman7_priors_worker, (cfg, st)) for _, cfg, st in GRAPH_DATA_SCENARIOS]
    all_rows = [r for fut in futures for r in fut.result()]
    x_arr = np.asarray([r[0] for r in all_rows], dtype=np.float64)
    y_arr = np.asarray([r[1] for r in all_rows], dtype=np.float64)

    mlp_dict = GeomThermalPriorMLP.init_zero(seed=13)
    W1 = np.asarray(mlp_dict["W1"], dtype=np.float64)
    b1 = np.asarray(mlp_dict["b1"], dtype=np.float64)
    W2 = np.asarray(mlp_dict["W2"], dtype=np.float64)
    b2 = np.asarray(mlp_dict["b2"], dtype=np.float64)
    params = [W1, b1, W2, b2]
    m_arr = [np.zeros_like(p) for p in params]
    v_arr = [np.zeros_like(p) for p in params]
    lr, b1_a, b2_a, eps = 0.015, 0.9, 0.999, 1e-8
    n_tot = float(len(x_arr))

    for step_ep in range(1, 351):
        z1 = x_arr @ params[0] + params[1]
        h1 = np.tanh(z1)
        out = np.tanh(h1 @ params[2] + params[3])
        err = (out - y_arr) * (2.0 / n_tot)
        d_out = err * (1.0 - out * out)
        gW2 = h1.T @ d_out + 1e-3 * params[2]
        gb2 = np.sum(d_out, axis=0)
        dh1 = d_out @ params[2].T
        dz1 = dh1 * (1.0 - h1 * h1)
        gW1 = x_arr.T @ dz1 + 1e-3 * params[0]
        gb1 = np.sum(dz1, axis=0)
        for idx_p, (p_m, g_m) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
            m_arr[idx_p] = b1_a * m_arr[idx_p] + (1.0 - b1_a) * g_m
            v_arr[idx_p] = b2_a * v_arr[idx_p] + (1.0 - b2_a) * (g_m * g_m)
            m_hat = m_arr[idx_p] / (1.0 - b1_a**step_ep)
            v_hat = v_arr[idx_p] / (1.0 - b2_a**step_ep)
            p_m -= lr * m_hat / (np.sqrt(v_hat) + eps)

    prior_weights = {
        "W1": params[0].tolist(),
        "b1": params[1].tolist(),
        "W2": params[2].tolist(),
        "b2": params[3].tolist(),
    }

    b7_k6_f = [pool.submit(_eval_episode_worker, (cfg, 576, {"use_graph_kalman": False})) for _, cfg in HOLDOUT_B7_SCENARIOS]
    b7_k7_f = [
        pool.submit(_eval_episode_worker, (cfg, 576, {"use_graph_kalman": True, "geom_prior": prior_weights}))
        for _, cfg in HOLDOUT_B7_SCENARIOS
    ]
    k6_res = [f.result() for f in b7_k6_f]
    k7_res = [f.result() for f in b7_k7_f]
    mean_k6 = float(np.mean([r["mae"] for r in k6_res]))
    mean_k7 = float(np.mean([r["mae"] for r in k7_res]))
    rel_diff = float(np.mean([(r7["mae"] - r6["mae"]) / max(r6["mae"], 1e-8) for r6, r7 in zip(k6_res, k7_res)]))
    use_gk7 = (mean_k7 < mean_k6) and (rel_diff < 0.0)

    print(
        f"  [Holdout b7] Kalman-6={mean_k6:.6f} vs Graph-Kalman-7={mean_k7:.6f} "
        f"(rel={rel_diff*100:+.3f}%) -> use_graph_kalman={use_gk7}",
        flush=True,
    )
    info = {
        "n_zones_fit": int(len(x_arr)),
        "b7_kalman6_mean": mean_k6,
        "b7_graph_kalman7_mean": mean_k7,
        "b7_rel_diff_pct": rel_diff * 100.0,
        "use_graph_kalman": use_gk7,
    }
    return prior_weights, use_gk7, info


# ==============================================================================
# Stage 2: Joint Closed-Loop RL-MPC bằng Antithetic OpenAI-ES
# ==============================================================================
def _eval_policy_mean_rel(
    pool: ProcessPoolExecutor,
    scenarios: list[tuple[str, str]],
    steps: int,
    base_results: dict[str, dict[str, float]],
    artifacts: dict[str, Any],
) -> tuple[float, dict[str, dict[str, float]]]:
    futs = [(nm, pool.submit(_eval_episode_worker, (cfg, steps, artifacts))) for nm, cfg in scenarios]
    res = {nm: fut.result() for nm, fut in futs}
    rels = []
    prod_pen = 0.0
    for nm, r in res.items():
        b = base_results[nm]
        rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
        if r["prod"] - b["prod"] > 0.00018:
            prod_pen += 5.0 * (r["prod"] - b["prod"] - 0.00018)
    score = float(np.mean(rels)) + prod_pen
    return score, res


def _get_joint_vec(gnn_pol: HeteroGNNEcoPolicy, include_l1: bool) -> np.ndarray:
    return np.concatenate(
        [
            gnn_pol.eco_head.get_flat(include_l1=include_l1),
            gnn_pol.zone_head.get_flat(include_l1=include_l1),
            gnn_pol.plant_head.get_flat(include_l1=include_l1),
        ]
    )


def _set_joint_vec(gnn_pol: HeteroGNNEcoPolicy, vec: np.ndarray, include_l1: bool) -> None:
    n1 = gnn_pol.eco_head.n_trainable(include_l1)
    n2 = gnn_pol.zone_head.n_trainable(include_l1)
    gnn_pol.eco_head.set_flat(vec[:n1], include_l1=include_l1)
    gnn_pol.zone_head.set_flat(vec[n1 : n1 + n2], include_l1=include_l1)
    gnn_pol.plant_head.set_flat(vec[n1 + n2 :], include_l1=include_l1)


def _es_optimize_joint(
    pool: ProcessPoolExecutor,
    gnn_pol: HeteroGNNEcoPolicy,
    include_l1: bool,
    base_artifacts: dict[str, Any],
    train_scenarios: list[tuple[str, str]],
    train_steps: int,
    base_train_res: dict[str, dict[str, float]],
    n_gens: int,
    n_pairs: int,
    sigma: float,
    lr: float,
    l2_coef: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    theta = _get_joint_vec(gnn_pol, include_l1=include_l1)
    dim = len(theta)
    m_adam = np.zeros(dim, dtype=np.float64)
    v_adam = np.zeros(dim, dtype=np.float64)

    best_theta = theta.copy()
    best_rel = 0.0
    print(f"\n=== STAGE 2: Joint Closed-Loop RL-MPC ES (dim={dim}, gens={n_gens}, pairs={n_pairs}, steps={train_steps}) ===", flush=True)

    for gen in range(1, n_gens + 1):
        noises = rng.normal(0.0, 1.0, size=(n_pairs, dim))
        cand_thetas = []
        cand_futs = []
        for k_i in range(n_pairs):
            for sgn in (1.0, -1.0):
                th_cand = theta + sgn * sigma * noises[k_i]
                cand_thetas.append(th_cand)
                _set_joint_vec(gnn_pol, th_cand, include_l1=include_l1)
                art = json.loads(json.dumps(base_artifacts))
                art.update({"alpha_eco": 1.0, "alpha_zone": 1.0, "alpha_plant": 1.0})
                art["gnn_policy"] = gnn_pol.to_dict()
                futs = [(nm, pool.submit(_eval_episode_worker, (cfg, train_steps, art))) for nm, cfg in train_scenarios]
                cand_futs.append(futs)

        losses = np.zeros(2 * n_pairs, dtype=np.float64)
        for ci, futs in enumerate(cand_futs):
            rels = []
            ppen = 0.0
            for nm, fut in futs:
                r = fut.result()
                b = base_train_res[nm]
                rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
                if r["prod"] - b["prod"] > 0.00018:
                    ppen += 5.0 * (r["prod"] - b["prod"] - 0.00018)
            raw_rel = float(np.mean(rels)) + ppen
            losses[ci] = raw_rel + l2_coef * float(np.mean(cand_thetas[ci] ** 2))
            if raw_rel < best_rel:
                best_rel = raw_rel
                best_theta = cand_thetas[ci].copy()

        ranks = np.argsort(np.argsort(-losses))
        shaped = (ranks.astype(np.float64) / max(len(losses) - 1, 1)) - 0.5
        grad = np.zeros(dim, dtype=np.float64)
        for ci in range(n_pairs):
            grad += (shaped[2 * ci] - shaped[2 * ci + 1]) * noises[ci]
        grad /= (2.0 * n_pairs * sigma)

        m_adam = 0.8 * m_adam + 0.2 * grad
        v_adam = 0.99 * v_adam + 0.01 * (grad * grad)
        mh = m_adam / (1.0 - 0.8**gen)
        vh = v_adam / (1.0 - 0.99**gen)
        theta = theta + lr * mh / (np.sqrt(vh) + 1e-8)

        _set_joint_vec(gnn_pol, theta, include_l1=include_l1)
        art_eval = json.loads(json.dumps(base_artifacts))
        art_eval.update({"alpha_eco": 1.0, "alpha_zone": 1.0, "alpha_plant": 1.0})
        art_eval["gnn_policy"] = gnn_pol.to_dict()
        mean_rel, _ = _eval_policy_mean_rel(pool, train_scenarios, train_steps, base_train_res, art_eval)
        if mean_rel < best_rel:
            best_rel = mean_rel
            best_theta = theta.copy()
        print(
            f"  gen {gen:02d}/{n_gens} | center_rel={mean_rel*100:+.3f}% | best_rel={best_rel*100:+.3f}%",
            flush=True,
        )

    _set_joint_vec(gnn_pol, best_theta, include_l1=include_l1)
    return best_theta, best_rel


def _calibrate_holdout_gates(
    pool: ProcessPoolExecutor,
    base_artifacts: dict[str, Any],
    base_b7_res: dict[str, dict[str, float]],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Chọn lọc từng cổng vật lý tách biệt trên unseen `building_train_7` (chống hồi quy lạnh)."""
    print("\n=== Unseen Holdout Gate & Causal Ablation on building_train_7 (Decoupled Channels) ===", flush=True)
    selected: dict[str, float] = {
        "alpha_eco": 0.0,
        "alpha_zone_cool": 0.0,
        "alpha_zone_heat": 0.0,
        "alpha_plant_precond": 0.0,
        "alpha_plant_hrem": 0.0,
    }
    ablation_log: dict[str, Any] = {}
    cur_best_rel = 0.0
    base_fb7 = base_b7_res["building_train_7/fairbanks_7"]["mae"]
    base_fb7_ec = (
        base_b7_res["building_train_7/fairbanks_7"]["eng"]
        + base_b7_res["building_train_7/fairbanks_7"]["carb"]
    )
    base_fb1_mae: float | None = None

    for flag in (
        "alpha_eco",
        "alpha_zone_cool",
        "alpha_zone_heat",
        "alpha_plant_precond",
        "alpha_plant_hrem",
    ):
        best_a = 0.0
        per_a: dict[str, Any] = {}
        heating_channel = flag in ("alpha_zone_heat", "alpha_plant_precond", "alpha_plant_hrem")
        winter_guard_channel = flag in ("alpha_plant_precond", "alpha_plant_hrem")
        for a_val in (0.5, 1.0):
            art_test = json.loads(json.dumps(base_artifacts))
            art_test.update({"alpha_zone": 0.0, "alpha_plant": 0.0})
            art_test.update(selected)
            art_test[flag] = a_val
            rel_b7, res_b7 = _eval_policy_mean_rel(pool, HOLDOUT_B7_SCENARIOS, 576, base_b7_res, art_test)
            mean_mae = float(np.mean([r["mae"] for r in res_b7.values()]))
            fb7_rel = (res_b7["building_train_7/fairbanks_7"]["mae"] - base_fb7) / max(base_fb7, 1e-8)
            fb7_ec = (
                res_b7["building_train_7/fairbanks_7"]["eng"]
                + res_b7["building_train_7/fairbanks_7"]["carb"]
            )
            fb7_ec_rel = (fb7_ec - base_fb7_ec) / max(base_fb7_ec, 1e-8)
            per_a[str(a_val)] = {
                "rel_pct": rel_b7 * 100.0,
                "fb7_rel_pct": fb7_rel * 100.0,
                "fb7_ec_rel_pct": fb7_ec_rel * 100.0,
                "mean_mae": mean_mae,
                "scenarios": res_b7,
            }
            print(
                f"  Gate {flag:20s}={a_val}: b7_rel={rel_b7*100:+.3f}% | "
                f"fb7_rel={fb7_rel*100:+.3f}% | fb7_ec={fb7_ec_rel*100:+.3f}% (mean={mean_mae:.6f})",
                flush=True,
            )
            passed_b7 = (
                rel_b7 < cur_best_rel - 1e-4
                and fb7_rel <= 0.0005
                and (not heating_channel or fb7_ec_rel <= 0.0002)
            )
            if passed_b7 and winter_guard_channel:
                if base_fb1_mae is None:
                    art_base = json.loads(json.dumps(base_artifacts))
                    art_base.update(
                        {
                            "alpha_eco": 0.0,
                            "alpha_zone": 0.0,
                            "alpha_zone_heat": 0.0,
                            "alpha_zone_cool": 0.0,
                            "alpha_plant": 0.0,
                            "alpha_plant_hrem": 0.0,
                            "alpha_plant_precond": 0.0,
                        }
                    )
                    base_fb1_mae = pool.submit(
                        _eval_episode_worker, (WINTER_BOILER_GUARD_SCENARIO[1], 1440, art_base)
                    ).result()["mae"]
                cand_fb1_mae = pool.submit(
                    _eval_episode_worker, (WINTER_BOILER_GUARD_SCENARIO[1], 1440, art_test)
                ).result()["mae"]
                per_a[str(a_val)]["fb1_5d_base_mae"] = base_fb1_mae
                per_a[str(a_val)]["fb1_5d_mae"] = cand_fb1_mae
                print(
                    f"    [Winter Boiler Guard 5d {WINTER_BOILER_GUARD_SCENARIO[0]}] "
                    f"cand={cand_fb1_mae:.6f} vs base={base_fb1_mae:.6f}",
                    flush=True,
                )
                if cand_fb1_mae > base_fb1_mae + 1e-6:
                    per_a[str(a_val)]["rejected_by_winter_boiler_guard"] = True
                    passed_b7 = False
            if passed_b7:
                cur_best_rel = rel_b7
                best_a = a_val
        selected[flag] = best_a
        ablation_log[flag] = {"chosen": best_a, "trials": per_a}
    return selected, ablation_log


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Stage 1-2 for v13_gnn_rl_mpc (zero val_data leakage).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=("local", "kaggle"), default="local")
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--n-gens", type=int, default=None)
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--full-l1", action="store_true")
    ap.add_argument("--recalibrate-gates-only", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    if args.recalibrate_gates_only:
        assert args.out.is_file(), f"Missing existing weights: {args.out}"
        base_artifacts = json.loads(args.out.read_text(encoding="utf-8"))
        with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
            base_k6 = {
                "oat_forecaster": base_artifacts.get("oat_forecaster"),
                "geom_prior": base_artifacts.get("geom_prior"),
                "gnn_policy": base_artifacts.get("gnn_policy"),
                "use_graph_kalman": False,
                "alpha_eco": 0.0,
                "alpha_zone": 0.0,
                "alpha_zone_heat": 0.0,
                "alpha_zone_cool": 0.0,
                "alpha_plant": 0.0,
                "alpha_plant_hrem": 0.0,
                "alpha_plant_precond": 0.0,
            }
            base_k7 = dict(base_k6, use_graph_kalman=True)
            b7_k6_f = [(nm, pool.submit(_eval_episode_worker, (cfg, 576, base_k6))) for nm, cfg in HOLDOUT_B7_SCENARIOS]
            b7_k7_f = [(nm, pool.submit(_eval_episode_worker, (cfg, 576, base_k7))) for nm, cfg in HOLDOUT_B7_SCENARIOS]
            k6_res = {nm: fut.result() for nm, fut in b7_k6_f}
            k7_res = {nm: fut.result() for nm, fut in b7_k7_f}
            mean_k6 = float(np.mean([r["mae"] for r in k6_res.values()]))
            mean_k7 = float(np.mean([r["mae"] for r in k7_res.values()]))
            rel_k7 = float(np.mean([(k7_res[nm]["mae"] - k6_res[nm]["mae"]) / max(k6_res[nm]["mae"], 1e-8) for nm in k6_res]))
            use_gk7_crn = (mean_k7 < mean_k6) and (rel_k7 < 0.0)
            print(
                f"  [CRN Holdout b7] Kalman-6={mean_k6:.6f} vs Graph-Kalman-7={mean_k7:.6f} "
                f"(rel={rel_k7*100:+.3f}%) -> use_graph_kalman={use_gk7_crn}",
                flush=True,
            )
            base_artifacts["use_graph_kalman"] = use_gk7_crn
            base_b7_res = k7_res if use_gk7_crn else k6_res
            for nm, r in base_b7_res.items():
                print(f"  Hold base | {nm:28s}: MAE={r['mae']:.6f}", flush=True)
            selected, ablation_log = _calibrate_holdout_gates(pool, base_artifacts, base_b7_res)

        base_artifacts.update({"alpha_zone": 0.0, "alpha_plant": 0.0, **selected})
        meta_block = base_artifacts.setdefault("metadata", {})
        meta_block.setdefault("stage1b_graph", {})["crn_b7_kalman6_mean"] = mean_k6
        meta_block["stage1b_graph"]["crn_b7_graph_kalman7_mean"] = mean_k7
        meta_block["stage1b_graph"]["use_graph_kalman"] = use_gk7_crn
        meta_block["holdout_b7_gate"] = ablation_log
        meta_block["selected_gates"] = {"use_graph_kalman": use_gk7_crn, **selected}
        args.out.write_text(json.dumps(base_artifacts, indent=2), encoding="utf-8")
        print(f"\n[DONE] Recalibrated gates in {time.perf_counter() - t_start:.1f}s -> gk7={use_gk7_crn}, {selected}")
        return

    train_scenarios = KAGGLE_TRAIN_SCENARIOS if args.mode == "kaggle" else FAST_TRAIN_SCENARIOS
    n_gens = args.n_gens if args.n_gens is not None else (10 if args.mode == "kaggle" else 3)
    n_pairs = args.n_pairs if args.n_pairs is not None else (6 if args.mode == "kaggle" else 3)
    steps = args.steps if args.steps is not None else (576 if args.mode == "kaggle" else 456)

    oat_weights, oat_metrics = train_stage1a_oat_forecaster()

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        prior_weights, use_gk7, s1b_metrics = train_stage1b_geom_and_graph_ablation(pool)

        base_artifacts = {
            "oat_forecaster": oat_weights,
            "geom_prior": prior_weights,
            "gnn_policy": HeteroGNNEcoPolicy().to_dict(),
            "use_graph_kalman": use_gk7,
            "alpha_eco": 0.0,
            "alpha_zone": 0.0,
            "alpha_zone_heat": 0.0,
            "alpha_zone_cool": 0.0,
            "alpha_plant": 0.0,
            "alpha_plant_hrem": 0.0,
            "alpha_plant_precond": 0.0,
        }
        print("\n=== Computing Baseline on Train Scenarios & Unseen building_train_7 ===", flush=True)
        tr_futs = [(nm, pool.submit(_eval_episode_worker, (cfg, steps, base_artifacts))) for nm, cfg in train_scenarios]
        b7_futs = [(nm, pool.submit(_eval_episode_worker, (cfg, 576, base_artifacts))) for nm, cfg in HOLDOUT_B7_SCENARIOS]
        base_train_res = {nm: fut.result() for nm, fut in tr_futs}
        base_b7_res = {nm: fut.result() for nm, fut in b7_futs}
        for nm, r in base_train_res.items():
            print(f"  Train base | {nm:28s}: MAE={r['mae']:.6f}", flush=True)
        for nm, r in base_b7_res.items():
            print(f"  Hold  base | {nm:28s}: MAE={r['mae']:.6f}", flush=True)

        gnn_pol = HeteroGNNEcoPolicy(base_artifacts["gnn_policy"])
        include_l1 = bool(args.full_l1 or args.mode == "kaggle")
        _, best_train_rel = _es_optimize_joint(
            pool, gnn_pol, include_l1, base_artifacts,
            train_scenarios, steps, base_train_res,
            n_gens=n_gens, n_pairs=n_pairs, sigma=0.10, lr=0.08, l2_coef=5e-5, seed=2026,
        )
        base_artifacts["gnn_policy"] = gnn_pol.to_dict()

        selected, ablation_log = _calibrate_holdout_gates(pool, base_artifacts, base_b7_res)

    base_artifacts.update(selected)
    base_artifacts["metadata"] = {
        "mode": args.mode,
        "train_elapsed_s": time.perf_counter() - t_start,
        "stage1a_oat": oat_metrics,
        "stage1b_graph": s1b_metrics,
        "stage2_best_train_rel_pct": best_train_rel * 100.0,
        "holdout_b7_gate": ablation_log,
        "selected_gates": {"use_graph_kalman": use_gk7, **selected},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(base_artifacts, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved v13 weights to {args.out} in {time.perf_counter() - t_start:.1f}s")
    print(f"Selected gates: use_graph_kalman={use_gk7}, {selected}")


if __name__ == "__main__":
    main()
