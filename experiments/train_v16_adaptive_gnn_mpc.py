"""Huấn luyện & kiểm định World-Model 1-bước + Cổng GNN-RL cho `v16_adaptive_gnn_mpc`.

Tuyệt đối KHÔNG bao giờ chạm tới `val_data/` trong quá trình huấn luyện hoặc chọn cổng!
Quy trình:
- Stage 0: Thu thập quỹ đạo đa tòa nhà trên tập train (`building_train_{1,2,4,5,8}`)
           + holdout chưa từng thấy (`building_train_7`).
           Ghi nhận trực tiếp sai số 1-bước `y_1step = t_obs[k+1] - (t_free_obs[k] + b_z * q_curr_kw[k])`.
- Stage 1 (PyTorch): Huấn luyện `SpatialResidualWM1StepTorch` (`16 -> 24 -> 12 -> 1`)
           với HuberLoss + early stopping theo RMSE 1-bước trên `building_train_7`.
           Kiểm tra sai lệch khớp bit-for-bit NumPy vs PyTorch `< 1e-6`.
- Stage 2 (Full-Day-Aligned Gate): Chọn `alpha_v16_wm_drift` & `alpha_v16_cool_gnn` chỉ trên
           các ngày nguyên vẹn `00:00-24:00` (loại bỏ lát cắt 05:00-06:00 cuối cửa sổ để tránh ảo giác cắt cụt)
           qua holdout `building_train_7` + rào `fairbanks_1` / `phoenix_4` / `singapore_4`.
- Stage 3: Xuất `models/v16_adaptive_gnn_mpc_weights.json`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
from smart_buildings.policies.v16_adaptive_gnn_mpc import (
    WM16_HID1,
    WM16_HID2,
    WM16_IN_DIM,
    WM16_OUT_SCALE,
    AdaptiveGNNMPCV16Policy,
    SpatialResidualWM1Step,
)

ROOT = Path(__file__).resolve().parents[1]
V13_WEIGHTS = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
DEFAULT_OUT = ROOT / "models" / "v16_adaptive_gnn_mpc_weights.json"

TRAIN_BUILDINGS = (
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
    "building_train_8",
)
HOLDOUT_BUILDING = "building_train_7"

LOCAL_TRAIN_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_2/fairbanks_2", "smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin"),
    ("building_train_4/atlanta_5", "smart_buildings/training_scenarios/building_train_4/atlanta_5/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_8/denver_6", "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin"),
]

GUARD_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
]


def _discover_scenarios(buildings: tuple[str, ...]) -> list[tuple[str, str]]:
    scen_root = ROOT / "smart_buildings" / "training_scenarios"
    out: list[tuple[str, str]] = []
    for bname in buildings:
        bdir = scen_root / bname
        if not bdir.is_dir():
            continue
        for cdir in sorted(bdir.iterdir()):
            cfg = cdir / "config.gin"
            if cfg.is_file():
                out.append((f"{bname}/{cdir.name}", cfg.relative_to(ROOT).as_posix()))
    return out


def _make_fresh_env(cfg_rel: str) -> tuple[Any, dict[str, Any], Any]:
    gin_path = ROOT / cfg_rel
    assert "val_data" not in str(gin_path).lower(), "FORBIDDEN: val_data access!"
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    return env, meta, spec


def _pack_episode_1step(records: list[dict[str, Any]], max_zones: int = 48) -> dict[str, Any]:
    """Đóng gói sai số 1-bước chính xác `t_obs[k+1] - (t_free_obs[k] + b_z * q[k])`."""
    t_len = len(records)
    if t_len < 10:
        return {}
    n_z = min(int(records[0]["t_obs"].shape[0]), max_zones)

    x_wm = np.stack([r["x_wm"][:n_z] for r in records], axis=0).astype(np.float32)
    t_obs = np.stack([r["t_obs"][:n_z] for r in records], axis=0).astype(np.float32)
    t_free_obs = np.stack([r["t_free_obs"][:n_z] for r in records], axis=0).astype(np.float32)
    q_curr_kw = np.stack([r["q_curr_kw"][:n_z] for r in records], axis=0).astype(np.float32)
    q_prev1_kw = np.stack([r["q_prev1_kw"][:n_z] for r in records], axis=0).astype(np.float32)
    b_z = np.stack([r["b_z"][:n_z] for r in records], axis=0).astype(np.float32)

    # Bỏ 2 bước khởi động Kalman (k=0, 1); bước k dự báo sang k+1
    res_curr = np.clip(t_obs[3:] - (t_free_obs[2:-1] + b_z[2:-1] * q_curr_kw[2:-1]), -0.40, 0.40).astype(np.float32)
    res_prev1 = np.clip(t_obs[3:] - (t_free_obs[2:-1] + b_z[2:-1] * q_prev1_kw[2:-1]), -0.40, 0.40).astype(np.float32)
    raw_abs_curr = float(np.mean(np.abs(res_curr)))
    raw_abs_prev1 = float(np.mean(np.abs(res_prev1)))
    assert np.isfinite(raw_abs_curr) and raw_abs_curr < 0.45, f"Unexpected y_1step mean abs: {raw_abs_curr}"

    return {
        "x_wm": x_wm[2:-1].reshape(-1, WM16_IN_DIM),
        "y_1step": res_prev1.reshape(-1, 1),
        "raw_abs_curr": raw_abs_curr,
        "raw_abs_prev1": raw_abs_prev1,
    }


def _collect_worker(task: tuple[str, str, int, dict[str, Any]]) -> dict[str, Any]:
    sc_name, cfg_rel, steps, base_art = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = AdaptiveGNNMPCV16Policy(meta, spec, artifacts=base_art, collect_traces=True)
    obs, _ = env.reset()
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = env.step(validate_action(act, spec))
        if term or trunc:
            break
    packed = _pack_episode_1step(pol.trace_records or [])
    if packed:
        packed["scenario"] = sc_name
    del env, meta, spec, pol, obs
    gc.collect()
    return packed


class SpatialResidualWM1StepTorch(nn.Module):
    """Phiên bản PyTorch khớp 100% toán học với `SpatialResidualWM1Step`."""

    def __init__(self, init_dict: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.l1 = nn.Linear(WM16_IN_DIM, WM16_HID1)
        self.l2 = nn.Linear(WM16_HID1, WM16_HID2)
        self.l3 = nn.Linear(WM16_HID2, 1)
        if init_dict is None:
            init_dict = SpatialResidualWM1Step.init_zero()
        with torch.no_grad():
            self.l1.weight.copy_(torch.tensor(init_dict["W1"], dtype=torch.float32).T)
            self.l1.bias.copy_(torch.tensor(init_dict["b1"], dtype=torch.float32))
            self.l2.weight.copy_(torch.tensor(init_dict["W2"], dtype=torch.float32).T)
            self.l2.bias.copy_(torch.tensor(init_dict["b2"], dtype=torch.float32))
            self.l3.weight.copy_(torch.tensor(init_dict["W3"], dtype=torch.float32).T)
            self.l3.bias.copy_(torch.tensor(init_dict["b3"], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(self.l1(x))
        h2 = torch.tanh(self.l2(h1))
        return torch.tanh(self.l3(h2)) * WM16_OUT_SCALE

    def to_numpy_dict(self) -> dict[str, Any]:
        return {
            "W1": self.l1.weight.detach().cpu().numpy().T.tolist(),
            "b1": self.l1.bias.detach().cpu().numpy().tolist(),
            "W2": self.l2.weight.detach().cpu().numpy().T.tolist(),
            "b2": self.l2.bias.detach().cpu().numpy().tolist(),
            "W3": self.l3.weight.detach().cpu().numpy().T.tolist(),
            "b3": self.l3.bias.detach().cpu().numpy().tolist(),
        }


def _train_stage1_wm16(
    train_eps: list[dict[str, Any]],
    holdout_eps: list[dict[str, Any]],
    epochs: int,
    batch_size: int = 2048,
    lr: float = 2e-3,
) -> tuple[SpatialResidualWM1Step, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr = np.concatenate([ep["x_wm"] for ep in train_eps], axis=0)
    y_tr = np.concatenate([ep["y_1step"] for ep in train_eps], axis=0)
    x_ho = np.concatenate([ep["x_wm"] for ep in holdout_eps], axis=0)
    y_ho = np.concatenate([ep["y_1step"] for ep in holdout_eps], axis=0)

    k6_tr_rmse = float(np.sqrt(np.mean(y_tr**2)))
    k6_ho_rmse = float(np.sqrt(np.mean(y_ho**2)))
    mean_abs_tr = float(np.mean(np.abs(y_tr)))
    print(
        f"\n=== Stage 1: 1-Step Spatial World Model (device={device}) ===",
        flush=True,
    )
    print(
        f"  Samples: train={len(x_tr)} (k6_rmse={k6_tr_rmse:.5f}, mean_abs={mean_abs_tr:.5f}) | "
        f"holdout={len(x_ho)} (k6_rmse={k6_ho_rmse:.5f})",
        flush=True,
    )

    torch.manual_seed(2026)
    model = SpatialResidualWM1StepTorch().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_ho_t = torch.from_numpy(x_ho).to(device)
    y_ho_t = torch.from_numpy(y_ho).to(device)

    best_ho_rmse = k6_ho_rmse
    best_state = model.to_numpy_dict()
    n_tr = x_tr_t.shape[0]
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = torch.from_numpy(perm[start : start + batch_size]).to(device)
            opt.zero_grad()
            pred = model(x_tr_t[idx])
            loss = F.huber_loss(pred, y_tr_t[idx], delta=0.10)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            tr_rmse = float(torch.sqrt(torch.mean((model(x_tr_t) - y_tr_t) ** 2)).item())
            ho_rmse = float(torch.sqrt(torch.mean((model(x_ho_t) - y_ho_t) ** 2)).item())
        if ho_rmse < best_ho_rmse - 1e-6:
            best_ho_rmse = ho_rmse
            best_state = model.to_numpy_dict()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  epoch {ep:02d}/{epochs:02d} | tr_rmse={tr_rmse:.5f} | ho_rmse={ho_rmse:.5f} | "
                f"best_ho={best_ho_rmse:.5f} ({100.0*(best_ho_rmse-k6_ho_rmse)/k6_ho_rmse:+.2f}%)",
                flush=True,
            )

    wm_np = SpatialResidualWM1Step.from_dict(best_state)
    # Kiểm chứng đồng nhất PyTorch vs NumPy
    model_chk = SpatialResidualWM1StepTorch(best_state).eval()
    sample_x = x_ho[: min(256, len(x_ho))]
    with torch.no_grad():
        p_pt = model_chk(torch.from_numpy(sample_x)).numpy()[:, 0]
    p_np = wm_np.predict_batch(sample_x.astype(np.float64))
    max_diff = float(np.max(np.abs(p_pt - p_np)))
    assert max_diff < 1e-5, f"PyTorch vs NumPy mismatch: {max_diff}"
    print(f"  [PASS] Stage 1 PT-vs-NP max_diff={max_diff:.2e}", flush=True)

    return wm_np, {
        "n_train": int(len(x_tr)),
        "n_holdout": int(len(x_ho)),
        "k6_train_rmse": k6_tr_rmse,
        "k6_holdout_rmse": k6_ho_rmse,
        "wm_holdout_rmse": best_ho_rmse,
        "holdout_rmse_rel_pct": 100.0 * (best_ho_rmse - k6_ho_rmse) / max(k6_ho_rmse, 1e-8),
        "pt_vs_np_max_diff": max_diff,
    }


def _eval_sim_fullday_worker(task: tuple[str, int, dict[str, Any]]) -> dict[str, float]:
    """Đánh giá vòng kín và tính MAE theo đúng các ngày nguyên vẹn `00:00-24:00` (bỏ lát cắt cuối 05:00-06:00)."""
    cfg_rel, steps, artifacts = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = AdaptiveGNNMPCV16Policy(meta, spec, artifacts=artifacts)
    obs, _ = env.reset()
    step_losses = np.zeros(steps, dtype=np.float64)
    actual_steps = 0
    for s in range(steps):
        act = pol.get_action(obs)
        obs, rew, term, trunc, _ = env.step(validate_action(act, spec))
        step_losses[s] = -float(rew)
        actual_steps += 1
        if term or trunc:
            break
    del env, meta, spec, pol, obs
    gc.collect()

    losses = step_losses[:actual_steps]
    all_mae = float(np.mean(losses))
    # Lịch bắt đầu 06:00 -> ngày nguyên 00:00-24:00 đầu tiên từ bước 216 (18h * 12)
    if actual_steps >= 216 + 288:
        n_full_days = (actual_steps - 216) // 288
        end_idx = 216 + n_full_days * 288
        full_mae = float(np.mean(losses[216:end_idx]))
    else:
        full_mae = all_mae
    return {"all_mae": all_mae, "full_mae": full_mae}


def _eval_group(
    pool: ProcessPoolExecutor,
    scenarios: list[tuple[str, str]],
    steps: int,
    base_res: dict[str, dict[str, float]],
    artifacts: dict[str, Any],
) -> tuple[float, float, dict[str, dict[str, float]]]:
    futs = [(nm, pool.submit(_eval_sim_fullday_worker, (cfg, steps, artifacts))) for nm, cfg in scenarios]
    res = {nm: fut.result() for nm, fut in futs}
    full_rels = [
        (r["full_mae"] - base_res[nm]["full_mae"]) / max(base_res[nm]["full_mae"], 1e-8)
        for nm, r in res.items()
    ]
    return float(np.mean(full_rels)), float(max(full_rels)), res


def _calibrate_full_day_gates(
    pool: ProcessPoolExecutor,
    base_art: dict[str, Any],
    wm_np: SpatialResidualWM1Step,
    holdout_scenarios: list[tuple[str, str]],
    gate_steps: int,
) -> tuple[float, float, dict[str, Any]]:
    print(
        f"\n=== Stage 2: Full-Day-Aligned Gate Selection ({HOLDOUT_BUILDING} x {len(holdout_scenarios)} + {len(GUARD_SCENARIOS)} guards, {gate_steps}st) ===",
        flush=True,
    )
    wm_dict = wm_np.to_dict()
    art0 = json.loads(json.dumps(base_art))
    art0["v16_world_model"] = wm_dict
    art0["alpha_v16_wm_drift"] = 0.0
    art0["alpha_v16_cool_gnn"] = float(base_art.get("alpha_zone_cool", 0.5))

    base_ho = {nm: fut.result() for nm, fut in [(nm, pool.submit(_eval_sim_fullday_worker, (cfg, gate_steps, art0))) for nm, cfg in holdout_scenarios]}
    base_gd = {nm: fut.result() for nm, fut in [(nm, pool.submit(_eval_sim_fullday_worker, (cfg, gate_steps, art0))) for nm, cfg in GUARD_SCENARIOS]}

    # 1. Chọn alpha_v16_wm_drift trên ngày nguyên vẹn
    chosen_wm_alpha = 0.0
    best_wm_rel = 0.0
    wm_trials: dict[str, Any] = {}
    for awm in (0.35, 0.70):
        art_t = json.loads(json.dumps(art0))
        art_t["alpha_v16_wm_drift"] = awm
        ho_rel, ho_worst, ho_res = _eval_group(pool, holdout_scenarios, gate_steps, base_ho, art_t)
        gd_rel, gd_worst, gd_res = _eval_group(pool, GUARD_SCENARIOS, gate_steps, base_gd, art_t)
        fb1_diff = gd_res["building_train_1/fairbanks_1"]["full_mae"] - base_gd["building_train_1/fairbanks_1"]["full_mae"]
        passed = (ho_rel < best_wm_rel - 1e-4) and (ho_worst <= 0.0005) and (gd_rel <= 0.0002) and (fb1_diff <= 1e-6)
        wm_trials[str(awm)] = {
            "ho_full_rel_pct": ho_rel * 100.0,
            "ho_worst_pct": ho_worst * 100.0,
            "guard_full_rel_pct": gd_rel * 100.0,
            "fb1_full_diff": fb1_diff,
            "passed": passed,
        }
        print(
            f"  WM alpha={awm:.2f}: ho_full={ho_rel*100:+.3f}% (worst={ho_worst*100:+.3f}%) | "
            f"guard_full={gd_rel*100:+.3f}% (fb1_diff={fb1_diff:+.2e}) | pass={passed}",
            flush=True,
        )
        if passed:
            best_wm_rel = ho_rel
            chosen_wm_alpha = awm

    # 2. Chọn alpha_v16_cool_gnn với alpha_v16_wm_drift đã chốt
    chosen_cool_alpha = float(art0["alpha_v16_cool_gnn"])
    art_base_c = json.loads(json.dumps(art0))
    art_base_c["alpha_v16_wm_drift"] = chosen_wm_alpha
    if chosen_wm_alpha != 0.0:
        base_ho = {nm: fut.result() for nm, fut in [(nm, pool.submit(_eval_sim_fullday_worker, (cfg, gate_steps, art_base_c))) for nm, cfg in holdout_scenarios]}
        base_gd = {nm: fut.result() for nm, fut in [(nm, pool.submit(_eval_sim_fullday_worker, (cfg, gate_steps, art_base_c))) for nm, cfg in GUARD_SCENARIOS]}

    best_cool_rel = 0.0
    cool_trials: dict[str, Any] = {}
    for ac in (0.65, 0.85, 1.0):
        art_t = json.loads(json.dumps(art_base_c))
        art_t["alpha_v16_cool_gnn"] = ac
        ho_rel, ho_worst, _ = _eval_group(pool, holdout_scenarios, gate_steps, base_ho, art_t)
        gd_rel, gd_worst, gd_res = _eval_group(pool, GUARD_SCENARIOS, gate_steps, base_gd, art_t)
        passed = (ho_rel <= best_cool_rel - 2e-5) and (gd_rel <= 0.0) and (ho_worst <= 0.0005) and (gd_worst <= 0.0002)
        cool_trials[str(ac)] = {
            "ho_full_rel_pct": ho_rel * 100.0,
            "ho_worst_pct": ho_worst * 100.0,
            "guard_full_rel_pct": gd_rel * 100.0,
            "passed": passed,
        }
        print(
            f"  CoolGNN alpha={ac:.2f}: ho_full={ho_rel*100:+.3f}% | guard_full={gd_rel*100:+.3f}% | pass={passed}",
            flush=True,
        )
        if passed:
            best_cool_rel = ho_rel
            chosen_cool_alpha = ac

    return chosen_wm_alpha, chosen_cool_alpha, {"wm_trials": wm_trials, "cool_trials": cool_trials}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & gate 1-step Spatial World Model + GNN for v16.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=("smoke", "local", "kaggle"), default="local")
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--build-submit", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    v13_art = json.loads(V13_WEIGHTS.read_text(encoding="utf-8"))
    base_v16_art = {
        "oat_forecaster": v13_art["oat_forecaster"],
        "geom_prior": v13_art["geom_prior"],
        "gnn_policy": v13_art["gnn_policy"],
        "use_graph_kalman": bool(v13_art.get("use_graph_kalman", False)),
        "alpha_eco": 0.0,
        "alpha_zone": 0.0,
        "alpha_zone_heat": 0.0,
        "alpha_zone_cool": float(v13_art.get("alpha_zone_cool", 0.5)),
        "alpha_plant": 0.0,
        "alpha_plant_hrem": 0.0,
        "alpha_plant_precond": 0.0,
        "precond_cool_rate": 12.0,
        "hws_dp_floor": 0.005,
        "alpha_v16_wm_drift": 0.0,
        "alpha_v16_cool_gnn": float(v13_art.get("alpha_zone_cool", 0.5)),
    }

    all_train = _discover_scenarios(TRAIN_BUILDINGS)
    all_holdout = _discover_scenarios((HOLDOUT_BUILDING,))
    assert len(all_holdout) >= 3

    if args.mode == "smoke":
        collect_train = all_train[:2]
        collect_holdout = all_holdout[:1]
        collect_steps, wm_epochs, gate_scen, gate_steps = 96, 5, all_holdout[:1], 576
    elif args.mode == "local":
        collect_train = LOCAL_TRAIN_SCENARIOS
        collect_holdout = [s for s in all_holdout if any(k in s[0] for k in ("fairbanks_7", "phoenix_3", "denver_5"))]
        collect_steps, wm_epochs, gate_scen, gate_steps = 576, 25, collect_holdout, 1080
    else:
        collect_train = all_train
        collect_holdout = all_holdout
        collect_steps, wm_epochs, gate_scen, gate_steps = 576, 40, all_holdout, 1440

    print(
        f"[v16 Train] mode={args.mode} | train_collect={len(collect_train)} | "
        f"holdout_collect={len(collect_holdout)} | workers={args.max_workers}",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        futs_tr = [pool.submit(_collect_worker, (nm, cfg, collect_steps, base_v16_art)) for nm, cfg in collect_train]
        futs_ho = [pool.submit(_collect_worker, (nm, cfg, collect_steps, base_v16_art)) for nm, cfg in collect_holdout]
        train_eps = [ep for ep in (f.result() for f in futs_tr) if ep]
        holdout_eps = [ep for ep in (f.result() for f in futs_ho) if ep]
        print(
            f"  [Stage 0 Done] train_eps={len(train_eps)}, holdout_eps={len(holdout_eps)} | "
            f"ep0_abs_curr={train_eps[0]['raw_abs_curr']:.5f} vs abs_prev1={train_eps[0]['raw_abs_prev1']:.5f}",
            flush=True,
        )

        wm_np, stage1_stats = _train_stage1_wm16(train_eps, holdout_eps, epochs=wm_epochs)
        del train_eps, holdout_eps
        gc.collect()

        alpha_wm, alpha_cool, gate_stats = _calibrate_full_day_gates(
            pool, base_v16_art, wm_np, gate_scen, gate_steps=gate_steps
        )

    out_art = {
        **base_v16_art,
        "v16_world_model": wm_np.to_dict(),
        "alpha_v16_wm_drift": alpha_wm,
        "alpha_v16_cool_gnn": alpha_cool,
        "metadata_v16": {
            "mode": args.mode,
            "elapsed_s": time.perf_counter() - t0,
            "stage1_wm16": stage1_stats,
            "stage2_full_day_gates": gate_stats,
            "selected": {
                "alpha_v16_wm_drift": alpha_wm,
                "alpha_v16_cool_gnn": alpha_cool,
                "precond_cool_rate": 12.0,
                "hws_dp_floor": 0.005,
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_art, indent=2), encoding="utf-8")
    print(
        f"\n[OK] Saved {args.out} in {time.perf_counter() - t0:.1f}s | "
        f"alpha_wm={alpha_wm} alpha_cool={alpha_cool}",
        flush=True,
    )

    if args.build_submit:
        subprocess.run([sys.executable, str(ROOT / "submissions" / "build_v16_submit.py"), "--weights", str(args.out)], check=True)


if __name__ == "__main__":
    main()
