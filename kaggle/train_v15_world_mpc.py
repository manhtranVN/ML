"""Huấn luyện trên GPU Kaggle: Multi-Building Graph Residual World-Model + DPC + RL-MPC (`v15_world_mpc`).

Quy trình 5 giai đoạn (KHÔNG BAO GIỜ chạm tới `val_data/`):
- Stage 0: Thu thập quỹ đạo đa tòa nhà trên 25 kịch bản train (`building_train_{1,2,4,5,8}`)
           + 5 kịch bản holdout chưa từng thấy (`building_train_7`).
- Stage 1 (PyTorch GPU): Huấn luyện `GraphResidualWorldModelTorch` (`18 -> 32 -> 16 -> 2`) dự đoán
           sai số đa bước `[delta_1step, delta_6step]` của bộ lọc Kalman-6.
- Stage 2 (PyTorch GPU): Huấn luyện Differentiable Multi-Step MPC (`H = 12` bước) cho
           4 đầu điều khiển `GNNWorldMPCPolicyTorch` trực tiếp trên hàm tổn thất thực tế.
- Stage 3 (Simulator thật): Tinh chỉnh vòng kín Antithetic ES (103 tham số lớp cuối) trên 6 cặp
           building x climate, sau đó lọc từng cổng `alpha_v15_*` trên unseen `building_train_7`
           (5 khí hậu) + rào chắn 5 ngày Boiler (`fairbanks_1`).
- Stage 4: Xuất `models/v15_world_mpc_weights.json` (thuần NumPy) và tùy chọn `--build-submit`.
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

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # Local CPU .venv không bắt buộc có PyTorch khi chạy --mode smoke
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
from smart_buildings.policies.v15_world_mpc import (
    GNN_ECO_HID,
    GNN_ECO_IN,
    GNN_PLANT_HID,
    GNN_PLANT_IN,
    GNN_PRE_HID,
    GNN_ZONE_HID,
    GNN_ZONE_IN,
    V15_ALPHA_KEYS,
    WM_HID1,
    WM_HID2,
    WM_IN_DIM,
    WM_OUT_DIM,
    WM_SCALES,
    GNNWorldMPCPolicy,
    GraphResidualWorldModel,
    WorldModelMPCV15Policy,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
V13_WEIGHTS = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
DEFAULT_OUT = ROOT / "models" / "v15_world_mpc_weights.json"

TRAIN_BUILDINGS = (
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
    "building_train_8",
)
HOLDOUT_BUILDING = "building_train_7"

ES_TRAIN_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_2/fairbanks_2", "smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin"),
    ("building_train_4/atlanta_5", "smart_buildings/training_scenarios/building_train_4/atlanta_5/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_8/denver_6", "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin"),
]

WINTER_BOILER_GUARD = (
    "building_train_1/fairbanks_1",
    "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin",
)

ES_ACTIVE_GATES = {
    "alpha_v15_wm_drift": 1.0,
    "alpha_v15_ms_precond": 1.0,
    "alpha_v15_zone_cool": 1.0,
    "alpha_v15_zone_heat": 1.0,
    "alpha_v15_eco": 1.0,
    "alpha_v15_plant_hrem": 1.0,
    "alpha_v15_plant_tw": 1.0,
}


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
                rel = cfg.relative_to(ROOT).as_posix()
                out.append((f"{bname}/{cdir.name}", rel))
    return out


def _make_fresh_env(cfg_rel: str) -> tuple[Any, dict[str, Any], Any]:
    gin_path = ROOT / cfg_rel
    assert "val_data" not in str(gin_path).lower(), "FORBIDDEN: val_data access!"
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    return env, meta, spec


# ==============================================================================
# Stage 0: Thu thập quỹ đạo đa tòa nhà (song song)
# ==============================================================================
def _pack_episode_traces(
    records: list[dict[str, Any]],
    c_lo: float,
    c_hi: float,
    max_zones: int = 40,
) -> dict[str, Any]:
    """Đóng gói quỹ đạo thô thành mảng `float32` gọn cho PyTorch GPU Stage 1 & Stage 2."""
    t_len = len(records)
    if t_len < 10:
        return {}
    n_z_full = int(records[0]["t_obs"].shape[0])
    n_z = min(n_z_full, max_zones)

    x_wm = np.stack([r["x_wm_ctrl"][:n_z] for r in records], axis=0).astype(np.float32)
    t_obs = np.stack([r["t_obs"][:n_z] for r in records], axis=0).astype(np.float32)
    t_free_k6 = np.stack([r["t_free_k6"][:n_z] for r in records], axis=0).astype(np.float32)
    q_ctrl_kw = np.stack([r["q_ctrl_kw"][:n_z] for r in records], axis=0).astype(np.float32)
    b_z = np.stack([r["b_z"][:n_z] for r in records], axis=0).astype(np.float32)
    h_zone = np.stack([r["h_zone"][:n_z] for r in records], axis=0).astype(np.float32)
    m_nbr = np.stack([r["m_nbr"][:n_z] for r in records], axis=0).astype(np.float32)
    wm_ctx = np.stack([r["wm_ctx"][:n_z] for r in records], axis=0).astype(np.float32)
    w_elec = np.asarray([r["w_elec"] for r in records], dtype=np.float32)
    w_gas = np.asarray([r["w_gas"] for r in records], dtype=np.float32)
    is_occ = np.asarray([r["is_occ"] for r in records], dtype=np.float32)

    # Bỏ 2 bước khởi động Kalman-6 (k=0,1) và căn đúng trễ Smith 2 bước:
    # t_free_k6[k] dự báo từ t_hat[k] (~ t_obs[k+1]) sang t_obs[k+2], b_z đơn vị K/kW, q_ctrl_kw đơn vị kW.
    n_valid = t_len - 4
    lin_next = t_free_k6[2:-2] + b_z[2:-2] * q_ctrl_kw[2:-2]
    res_1 = np.clip(t_obs[4:] - lin_next, -0.50, 0.50).astype(np.float32)

    res_6 = np.zeros((n_valid, n_z), dtype=np.float32)
    csum = np.cumsum(res_1, axis=0)
    for t_i in range(n_valid):
        end_i = min(n_valid - 1, t_i + 5)
        base_v = csum[t_i - 1] if t_i > 0 else 0.0
        scale = 6.0 / float(end_i - t_i + 1)
        res_6[t_i] = np.clip((csum[end_i] - base_v) * scale, -1.50, 1.50)

    return {
        "x_wm": x_wm[2:-2],
        "y_res": np.stack([res_1, res_6], axis=-1),
        "t_obs": t_obs[2:-2],
        "t_free_k6": t_free_k6[2:-2],
        "q_ctrl_kw": q_ctrl_kw[2:-2],
        "b_z": b_z[2:-2],
        "h_zone": h_zone[2:-2],
        "m_nbr": m_nbr[2:-2],
        "wm_ctx": wm_ctx[2:-2],
        "w_elec": w_elec[2:-2],
        "w_gas": w_gas[2:-2],
        "is_occ": is_occ[2:-2],
        "n_zones_total": float(n_z_full),
        "c_lo": float(c_lo),
        "c_hi": float(c_hi),
    }


def _collect_episode_worker(task: tuple[str, str, int, dict[str, Any]]) -> dict[str, Any]:
    sc_name, cfg_rel, steps, base_art = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    c_lo, c_hi = map(float, meta["comfort_temp_window"])
    pol = WorldModelMPCV15Policy(meta, spec, artifacts=base_art, collect_traces=True)
    obs, _ = env.reset()
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = env.step(validate_action(act, spec))
        if term or trunc:
            break
    packed = _pack_episode_traces(pol.trace_records or [], c_lo, c_hi)
    if packed:
        packed["scenario"] = sc_name
    del env, meta, spec, pol, obs
    gc.collect()
    return packed


# ==============================================================================
# Stage 1 & Stage 2: Mạng PyTorch GPU khớp bit-for-bit với thuần NumPy
# ==============================================================================
if HAS_TORCH:

    class GraphResidualWorldModelTorch(nn.Module):
        """Phiên bản PyTorch của `GraphResidualWorldModel` (`18 -> 32 -> 16 -> 2`)."""

        def __init__(self, init_dict: dict[str, Any] | None = None) -> None:
            super().__init__()
            self.l1 = nn.Linear(WM_IN_DIM, WM_HID1)
            self.l2 = nn.Linear(WM_HID1, WM_HID2)
            self.l3 = nn.Linear(WM_HID2, WM_OUT_DIM)
            self.register_buffer("scales", torch.tensor(WM_SCALES, dtype=torch.float32))
            if init_dict is None:
                init_dict = GraphResidualWorldModel.init_zero()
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
            return torch.tanh(self.l3(h2)) * self.scales

        def to_numpy_dict(self) -> dict[str, Any]:
            return {
                "W1": self.l1.weight.detach().cpu().numpy().T.tolist(),
                "b1": self.l1.bias.detach().cpu().numpy().tolist(),
                "W2": self.l2.weight.detach().cpu().numpy().T.tolist(),
                "b2": self.l2.bias.detach().cpu().numpy().tolist(),
                "W3": self.l3.weight.detach().cpu().numpy().T.tolist(),
                "b3": self.l3.bias.detach().cpu().numpy().tolist(),
            }

    class _Head2LayerTorch(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, scales: list[float], init_w: dict[str, Any]) -> None:
            super().__init__()
            self.l1 = nn.Linear(in_dim, hid_dim)
            self.l2 = nn.Linear(hid_dim, len(scales))
            self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
            with torch.no_grad():
                self.l1.weight.copy_(torch.tensor(init_w["W1"], dtype=torch.float32).T)
                self.l1.bias.copy_(torch.tensor(init_w["b1"], dtype=torch.float32))
                self.l2.weight.copy_(torch.tensor(init_w["W2"], dtype=torch.float32).T)
                self.l2.bias.copy_(torch.tensor(init_w["b2"], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.l1(x))
            return torch.tanh(self.l2(h)) * self.scales

        def to_numpy_dict(self) -> dict[str, Any]:
            return {
                "W1": self.l1.weight.detach().cpu().numpy().T.tolist(),
                "b1": self.l1.bias.detach().cpu().numpy().tolist(),
                "W2": self.l2.weight.detach().cpu().numpy().T.tolist(),
                "b2": self.l2.bias.detach().cpu().numpy().tolist(),
            }

    class GNNWorldMPCPolicyTorch(nn.Module):
        """Cặp song sinh PyTorch của `GNNWorldMPCPolicy` để huấn luyện DPC trên GPU."""

        def __init__(self, base_policy: GNNWorldMPCPolicy) -> None:
            super().__init__()
            w = base_policy.to_dict()
            self.zone_margin_head = _Head2LayerTorch(GNN_ZONE_IN, GNN_ZONE_HID, [0.40, 0.40], w["zone_margin_head"])
            self.precond_head = _Head2LayerTorch(GNN_ZONE_IN, GNN_PRE_HID, [0.60], w["precond_head"])
            self.ahu_eco_head = _Head2LayerTorch(GNN_ECO_IN, GNN_ECO_HID, [0.80, 0.80], w["ahu_eco_head"])
            self.plant_head = _Head2LayerTorch(GNN_PLANT_IN, GNN_PLANT_HID, [0.50, 8.0], w["plant_head"])

        def to_numpy_dict(self) -> dict[str, Any]:
            return {
                "zone_margin_head": self.zone_margin_head.to_numpy_dict(),
                "precond_head": self.precond_head.to_numpy_dict(),
                "ahu_eco_head": self.ahu_eco_head.to_numpy_dict(),
                "plant_head": self.plant_head.to_numpy_dict(),
            }


def _train_stage1_world_model(
    train_eps: list[dict[str, Any]],
    holdout_eps: list[dict[str, Any]],
    epochs: int,
) -> tuple[GraphResidualWorldModel, dict[str, Any]]:
    x_tr = np.concatenate([ep["x_wm"].reshape(-1, WM_IN_DIM) for ep in train_eps], axis=0)
    y_tr = np.concatenate([ep["y_res"].reshape(-1, WM_OUT_DIM) for ep in train_eps], axis=0)
    x_ho = np.concatenate([ep["x_wm"].reshape(-1, WM_IN_DIM) for ep in holdout_eps], axis=0)
    y_ho = np.concatenate([ep["y_res"].reshape(-1, WM_OUT_DIM) for ep in holdout_eps], axis=0)

    k6_rmse1 = float(np.sqrt(np.mean(y_ho[:, 0] ** 2)))
    k6_rmse6 = float(np.sqrt(np.mean(y_ho[:, 1] ** 2)))

    if not HAS_TORCH:
        wm_np = GraphResidualWorldModel()
        stats = {
            "torch_available": False,
            "n_train_samples": int(x_tr.shape[0]),
            "n_holdout_samples": int(x_ho.shape[0]),
            "kalman6_holdout_rmse_1step": k6_rmse1,
            "kalman6_holdout_rmse_6step": k6_rmse6,
            "wm_holdout_rmse_1step": k6_rmse1,
            "wm_holdout_rmse_6step": k6_rmse6,
        }
        print(f"  [Stage 1 Fallback NumPy] torch absent; k6 holdout RMSE1={k6_rmse1:.4f}, RMSE6={k6_rmse6:.4f}", flush=True)
        return wm_np, stats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphResidualWorldModelTorch().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    n_tot = int(xt.shape[0])
    bs = 4096

    for ep_i in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tot)
        tot_loss = 0.0
        n_b = 0
        for s_i in range(0, n_tot, bs):
            idx = perm[s_i : s_i + bs]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            pred = model(xb)
            loss = F.smooth_l1_loss(pred[:, 0], yb[:, 0], beta=0.10) + 0.5 * F.smooth_l1_loss(
                pred[:, 1], yb[:, 1], beta=0.30
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep_i == 1 or ep_i == epochs or ep_i % 10 == 0:
            print(f"  [Stage 1 WM {device}] epoch {ep_i:02d}/{epochs} | loss={tot_loss / max(n_b, 1):.5f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred_ho = model(torch.from_numpy(x_ho).to(device)).cpu().numpy()
    wm_np = GraphResidualWorldModel.from_dict(model.to_numpy_dict())
    np_ho = wm_np.predict_batch(x_ho.astype(np.float64))
    parity_err = float(np.max(np.abs(pred_ho - np_ho)))
    assert parity_err < 1e-4, f"Stage 1 Torch-vs-NumPy parity mismatch: {parity_err}"

    wm_rmse1 = float(np.sqrt(np.mean((y_ho[:, 0] - pred_ho[:, 0]) ** 2)))
    wm_rmse6 = float(np.sqrt(np.mean((y_ho[:, 1] - pred_ho[:, 1]) ** 2)))
    stats = {
        "torch_available": True,
        "device": str(device),
        "n_train_samples": int(x_tr.shape[0]),
        "n_holdout_samples": int(x_ho.shape[0]),
        "kalman6_holdout_rmse_1step": k6_rmse1,
        "kalman6_holdout_rmse_6step": k6_rmse6,
        "wm_holdout_rmse_1step": wm_rmse1,
        "wm_holdout_rmse_6step": wm_rmse6,
        "torch_numpy_max_diff": parity_err,
    }
    print(
        f"  [Stage 1 Result] K6->WM holdout RMSE1: {k6_rmse1:.4f}->{wm_rmse1:.4f} | "
        f"RMSE6: {k6_rmse6:.4f}->{wm_rmse6:.4f} | parity={parity_err:.2e}",
        flush=True,
    )
    return wm_np, stats


def _train_stage2_dpc(
    train_eps: list[dict[str, Any]],
    wm_np: GraphResidualWorldModel,
    epochs: int,
    horizon: int = 12,
) -> tuple[GNNWorldMPCPolicy, dict[str, Any]]:
    policy_np = GNNWorldMPCPolicy()
    if not HAS_TORCH:
        print("  [Stage 2 Fallback NumPy] torch absent; keeping zero-init GNNWorldMPCPolicy for Stage 3 ES.", flush=True)
        return policy_np, {"torch_available": False, "dpc_epochs": 0}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm_torch = GraphResidualWorldModelTorch(wm_np.to_dict()).to(device)
    for p_m in wm_torch.parameters():
        p_m.requires_grad_(False)
    wm_torch.eval()

    pol_torch = GNNWorldMPCPolicyTorch(policy_np).to(device)
    opt = torch.optim.AdamW(pol_torch.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    z_max = 40
    g_list: list[np.ndarray] = []
    tf_list: list[np.ndarray] = []
    bz_list: list[np.ndarray] = []
    qr_list: list[np.ndarray] = []
    wm1_list: list[np.ndarray] = []
    zm_list: list[np.ndarray] = []
    we_list: list[np.ndarray] = []
    wg_list: list[np.ndarray] = []
    occ_list: list[np.ndarray] = []
    meta_list: list[np.ndarray] = []
    sample_gnn_np: np.ndarray | None = None

    # Cắt các cửa sổ liên tiếp `horizon` bước từ các kịch bản train và đệm về `z_max=40` để batch trên GPU
    for ep in train_eps:
        t_len = int(ep["t_obs"].shape[0])
        n_z = int(ep["t_obs"].shape[1])
        if t_len <= horizon + 1 or n_z == 0:
            continue
        c_lo = float(ep["c_lo"])
        c_hi = float(ep["c_hi"])
        n_tot_z = max(float(ep["n_zones_total"]), 1.0)
        with torch.no_grad():
            wm_res = wm_torch(torch.from_numpy(ep["x_wm"].reshape(-1, WM_IN_DIM)).to(device)).cpu().numpy()
        wm_res = wm_res.reshape(t_len, n_z, 2)

        z_mask = np.zeros((z_max,), dtype=np.float32)
        z_mask[:n_z] = 1.0

        for s_i in range(0, t_len - horizon, 4):
            sl = slice(s_i, s_i + horizon)
            gnn_raw = np.concatenate([ep["h_zone"][sl], ep["m_nbr"][sl], ep["wm_ctx"][sl]], axis=-1).astype(np.float32)
            if sample_gnn_np is None:
                sample_gnn_np = gnn_raw[0].astype(np.float64)

            g_pad = np.zeros((horizon, z_max, GNN_ZONE_IN), dtype=np.float32)
            g_pad[:, :n_z, :] = gnn_raw

            tf_pad = np.full((horizon, z_max), c_lo, dtype=np.float32)
            tf_pad[:, :n_z] = ep["t_free_k6"][sl]

            bz_pad = np.ones((horizon, z_max), dtype=np.float32)
            bz_pad[:, :n_z] = ep["b_z"][sl]

            qr_pad = np.zeros((horizon, z_max), dtype=np.float32)
            qr_pad[:, :n_z] = ep["q_ctrl_kw"][sl]

            wm1_pad = np.zeros((horizon, z_max), dtype=np.float32)
            wm1_pad[:, :n_z] = wm_res[sl, :, 0].astype(np.float32)

            g_list.append(g_pad)
            tf_list.append(tf_pad)
            bz_list.append(bz_pad)
            qr_list.append(qr_pad)
            wm1_list.append(wm1_pad)
            zm_list.append(z_mask)
            we_list.append(ep["w_elec"][sl].astype(np.float32))
            wg_list.append(ep["w_gas"][sl].astype(np.float32))
            occ_list.append(ep["is_occ"][sl].astype(np.float32))
            meta_list.append(np.array([c_lo, c_hi, n_tot_z], dtype=np.float32))

    if not g_list or sample_gnn_np is None:
        return policy_np, {"torch_available": True, "device": str(device), "n_windows": 0}

    g_all = torch.from_numpy(np.stack(g_list, axis=0))
    tf_all = torch.from_numpy(np.stack(tf_list, axis=0))
    bz_all = torch.from_numpy(np.stack(bz_list, axis=0))
    qr_all = torch.from_numpy(np.stack(qr_list, axis=0))
    wm1_all = torch.from_numpy(np.stack(wm1_list, axis=0))
    zm_all = torch.from_numpy(np.stack(zm_list, axis=0))
    we_all = torch.from_numpy(np.stack(we_list, axis=0))
    wg_all = torch.from_numpy(np.stack(wg_list, axis=0))
    occ_all = torch.from_numpy(np.stack(occ_list, axis=0))
    meta_all = torch.from_numpy(np.stack(meta_list, axis=0))

    n_win = int(g_all.shape[0])
    bs = 256
    last_loss = 0.0
    for ep_i in range(1, epochs + 1):
        pol_torch.train()
        perm = torch.randperm(n_win)
        acc_loss = 0.0
        n_batches = 0
        for s_i in range(0, n_win, bs):
            idx = perm[s_i : s_i + bs]
            g_b = g_all[idx].to(device)
            tf_b = tf_all[idx].to(device)
            bz_b = bz_all[idx].to(device)
            qr_b = qr_all[idx].to(device)
            wm1_b = wm1_all[idx].to(device)
            zm_b = zm_all[idx].to(device)
            we_b = we_all[idx].to(device)
            wg_b = wg_all[idx].to(device)
            occ_b = occ_all[idx].to(device)
            meta_b = meta_all[idx].to(device)

            cur_b = int(g_b.shape[0])
            c_lo_b = meta_b[:, 0:1]
            c_hi_b = meta_b[:, 1:2]
            inv_z_b = 0.6 / torch.clamp(meta_b[:, 2], min=1.0)

            t_delta = torch.zeros((cur_b, z_max), device=device, dtype=torch.float32)
            loss_batch = torch.zeros(cur_b, device=device, dtype=torch.float32)
            reg_batch = torch.tensor(0.0, device=device, dtype=torch.float32)
            zm_denom = torch.clamp(zm_b.sum(), min=1.0)

            for h_i in range(horizon):
                dm = pol_torch.zone_margin_head(g_b[:, h_i])
                t_lo_eff = c_lo_b + torch.clamp(dm[:, :, 0], -0.25, 0.25)
                t_hi_eff = c_hi_b + torch.clamp(dm[:, :, 1], -0.20, 0.20)
                occ_mask = (occ_b[:, h_i : h_i + 1] > 0.5).to(torch.float32) * zm_b

                t_f_cur = tf_b[:, h_i] + wm1_b[:, h_i] + 0.75 * t_delta
                bz_cur = torch.clamp(bz_b[:, h_i], min=0.05)
                c_eff_kw = 1.0 / bz_cur

                q_h_kw = occ_mask * c_eff_kw * F.relu(t_lo_eff - t_f_cur)
                q_c_kw = occ_mask * c_eff_kw * F.relu(t_f_cur - t_hi_eff)
                q_net_kw = torch.clamp(q_h_kw - q_c_kw, -25.0, 25.0)
                q_h_act = F.relu(q_net_kw)
                q_c_act = F.relu(-q_net_kw)

                t_next = t_f_cur + bz_cur * q_net_kw
                t_rec_next = tf_b[:, h_i] + wm1_b[:, h_i] + bz_cur * qr_b[:, h_i]
                t_delta = torch.clamp(t_next - t_rec_next, -3.0, 3.0) * zm_b

                dev = F.relu(torch.maximum(c_lo_b - t_next, t_next - c_hi_b)) * occ_mask
                sf = torch.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
                prod_loss = inv_z_b * sf.sum(dim=-1)
                ec_loss = (
                    we_b[:, h_i] * (q_c_act.sum(dim=-1) / 3.5 + 0.04 * (q_h_act.sum(dim=-1) + q_c_act.sum(dim=-1)))
                    + wg_b[:, h_i] * q_h_act.sum(dim=-1)
                ) * 1000.0
                loss_batch = loss_batch + prod_loss + ec_loss
                reg_batch = reg_batch + ((dm ** 2) * zm_b.unsqueeze(-1)).sum() / zm_denom

            loss = (loss_batch / float(horizon)).mean() + 2e-4 * (reg_batch / float(horizon))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol_torch.parameters(), 1.0)
            opt.step()
            acc_loss += float(loss.item())
            n_batches += 1

        sched.step()
        last_loss = acc_loss / max(n_batches, 1)
        if ep_i == 1 or ep_i == epochs or ep_i % 5 == 0:
            print(f"  [Stage 2 DPC {device}] epoch {ep_i:02d}/{epochs} | loss={last_loss:.6f}", flush=True)

    pol_np = GNNWorldMPCPolicy.from_dict(pol_torch.to_numpy_dict())
    # Kiểm chứng đồng nhất PyTorch vs NumPy trên lát cắt thực chưa đệm
    with torch.no_grad():
        t_out_dm = pol_torch.zone_margin_head(torch.from_numpy(sample_gnn_np.astype(np.float32)).to(device)).cpu().numpy()
    np_out_dm = pol_np.predict_zone_margins(sample_gnn_np[:, :8], sample_gnn_np[:, 8:16], sample_gnn_np[:, 16:24])
    dpc_parity = float(np.max(np.abs(t_out_dm - np_out_dm)))
    assert dpc_parity < 1e-4, f"Stage 2 Torch-vs-NumPy parity mismatch: {dpc_parity}"

    return pol_np, {
        "torch_available": True,
        "device": str(device),
        "n_windows": n_win,
        "dpc_epochs": epochs,
        "final_loss": last_loss,
        "torch_numpy_max_diff": dpc_parity,
    }


# ==============================================================================
# Stage 3: Antithetic OpenAI-ES trên Simulator thật + Holdout Gate building_train_7
# ==============================================================================
def _eval_sim_worker(task: tuple[str, int, dict[str, Any]]) -> dict[str, float]:
    cfg_rel, steps, artifacts = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = WorldModelMPCV15Policy(meta, spec, artifacts=artifacts)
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


def _eval_rel_pool(
    pool: ProcessPoolExecutor,
    scenarios: list[tuple[str, str]],
    steps: int,
    base_res: dict[str, dict[str, float]],
    artifacts: dict[str, Any],
) -> tuple[float, float, dict[str, dict[str, float]]]:
    futs = [(nm, pool.submit(_eval_sim_worker, (cfg, steps, artifacts))) for nm, cfg in scenarios]
    res = {nm: fut.result() for nm, fut in futs}
    rels = []
    prod_pen = 0.0
    for nm, r in res.items():
        b = base_res[nm]
        rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
        if r["prod"] - b["prod"] > 0.00008:
            prod_pen += 5.0 * (r["prod"] - b["prod"] - 0.00008)
    return float(np.mean(rels)) + prod_pen, float(max(rels)), res


def _select_es_gates_and_init(
    pool: ProcessPoolExecutor,
    v13_art: dict[str, Any],
    wm_np: GraphResidualWorldModel,
    pol_np: GNNWorldMPCPolicy,
    es_scen: list[tuple[str, str]],
    es_steps: int,
    base_es_res: dict[str, dict[str, float]],
) -> tuple[GNNWorldMPCPolicy, dict[str, float], float, dict[str, Any]]:
    """Kiểm tra an toàn Stage 2.5 trên simulator thật trước khi chạy ES."""
    print(f"\n=== Stage 2.5 Simulator Pre-Check ({len(es_scen)} scenarios x {es_steps}st) ===", flush=True)
    es_gates: dict[str, float] = {k: 1.0 for k in V15_ALPHA_KEYS}
    zero_pol = GNNWorldMPCPolicy()
    wm_dict = wm_np.to_dict()
    gate_checks: dict[str, Any] = {}

    for gk in ("alpha_v15_wm_drift", "alpha_v15_ms_precond", "alpha_v15_eco"):
        chosen_lvl = 0.0
        trials_g: dict[str, float] = {}
        for lvl in (1.0, 0.5):
            art_g = json.loads(json.dumps(v13_art))
            art_g["v15_world_model"] = wm_dict
            art_g["v15_gnn_policy"] = zero_pol.to_dict()
            for ak in V15_ALPHA_KEYS:
                art_g[ak] = lvl if ak == gk else 0.0
            rel_g, _, _ = _eval_rel_pool(pool, es_scen, es_steps, base_es_res, art_g)
            trials_g[str(lvl)] = rel_g * 100.0
            if rel_g <= 0.0005:
                chosen_lvl = lvl
                break
        es_gates[gk] = chosen_lvl
        gate_checks[gk] = {"chosen": chosen_lvl, "trials_rel_pct": trials_g}
        print(f"  Precheck {gk:22s}: chosen={chosen_lvl:.2f} | trials={trials_g}", flush=True)

    art_zero = json.loads(json.dumps(v13_art))
    art_zero["v15_world_model"] = wm_dict
    art_zero["v15_gnn_policy"] = zero_pol.to_dict()
    art_zero.update(es_gates)
    zero_rel, _, _ = _eval_rel_pool(pool, es_scen, es_steps, base_es_res, art_zero)

    art_dpc = json.loads(json.dumps(v13_art))
    art_dpc["v15_world_model"] = wm_dict
    art_dpc["v15_gnn_policy"] = pol_np.to_dict()
    art_dpc.update(es_gates)
    dpc_rel, _, _ = _eval_rel_pool(pool, es_scen, es_steps, base_es_res, art_dpc)

    use_dpc = dpc_rel < zero_rel - 1e-5
    chosen_pol = pol_np if use_dpc else zero_pol
    init_rel = dpc_rel if use_dpc else zero_rel
    precheck_info = {
        "es_gates_used": es_gates,
        "gate_checks": gate_checks,
        "zero_init_rel_pct": zero_rel * 100.0,
        "dpc_init_rel_pct": dpc_rel * 100.0,
        "kept_dpc_init": use_dpc,
        "chosen_init_rel_pct": init_rel * 100.0,
    }
    print(
        f"  [Stage 2.5 Result] zero_rel={zero_rel*100:+.3f}% | dpc_rel={dpc_rel*100:+.3f}% | "
        f"kept_dpc={use_dpc} | init_rel={init_rel*100:+.3f}%",
        flush=True,
    )
    return chosen_pol, es_gates, init_rel, precheck_info


def _es_finetune_v15(
    pool: ProcessPoolExecutor,
    pol_head: GNNWorldMPCPolicy,
    base_artifacts: dict[str, Any],
    es_gates: dict[str, float],
    init_rel: float,
    train_scenarios: list[tuple[str, str]],
    train_steps: int,
    base_res: dict[str, dict[str, float]],
    n_gens: int,
    n_pairs: int,
    sigma: float = 0.06,
    lr: float = 0.05,
    l2_coef: float = 5e-5,
    seed: int = 2026,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    theta = pol_head.get_flat(include_l1=False)
    dim = len(theta)
    m_ad = np.zeros(dim, dtype=np.float64)
    v_ad = np.zeros(dim, dtype=np.float64)
    best_theta = theta.copy()
    best_rel = float(init_rel)
    print(f"\n=== Stage 3 Multi-Building ES (dim={dim}, gens={n_gens}, pairs={n_pairs}, steps={train_steps}) ===", flush=True)
    print(f"  gen 00/{n_gens:02d} | init_rel={init_rel*100:+.3f}%", flush=True)

    for gen in range(1, n_gens + 1):
        noises = rng.normal(0.0, 1.0, size=(n_pairs, dim))
        cands: list[np.ndarray] = []
        futs_all: list[list[tuple[str, Any]]] = []
        for k_i in range(n_pairs):
            for sgn in (1.0, -1.0):
                th_c = theta + sgn * sigma * noises[k_i]
                cands.append(th_c)
                pol_head.set_flat(th_c, include_l1=False)
                art = json.loads(json.dumps(base_artifacts))
                art.update(es_gates)
                art["v15_gnn_policy"] = pol_head.to_dict()
                futs_all.append([(nm, pool.submit(_eval_sim_worker, (cfg, train_steps, art))) for nm, cfg in train_scenarios])

        losses = np.zeros(2 * n_pairs, dtype=np.float64)
        for ci, futs in enumerate(futs_all):
            rels = []
            ppen = 0.0
            for nm, fut in futs:
                r = fut.result()
                b = base_res[nm]
                rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
                if r["prod"] - b["prod"] > 0.00008:
                    ppen += 5.0 * (r["prod"] - b["prod"] - 0.00008)
            raw_rel = float(np.mean(rels)) + ppen
            losses[ci] = raw_rel + l2_coef * float(np.mean(cands[ci] ** 2))
            if raw_rel < best_rel:
                best_rel = raw_rel
                best_theta = cands[ci].copy()

        ranks = np.argsort(np.argsort(-losses))
        shaped = (ranks.astype(np.float64) / max(len(losses) - 1, 1)) - 0.5
        grad = np.zeros(dim, dtype=np.float64)
        for ci in range(n_pairs):
            grad += (shaped[2 * ci] - shaped[2 * ci + 1]) * noises[ci]
        grad /= (2.0 * n_pairs * sigma)

        m_ad = 0.8 * m_ad + 0.2 * grad
        v_ad = 0.99 * v_ad + 0.01 * (grad * grad)
        theta = theta + lr * (m_ad / (1.0 - 0.8**gen)) / (np.sqrt(v_ad / (1.0 - 0.99**gen)) + 1e-8)

        pol_head.set_flat(theta, include_l1=False)
        art_c = json.loads(json.dumps(base_artifacts))
        art_c.update(es_gates)
        art_c["v15_gnn_policy"] = pol_head.to_dict()
        c_rel, _, _ = _eval_rel_pool(pool, train_scenarios, train_steps, base_res, art_c)
        if c_rel < best_rel:
            best_rel = c_rel
            best_theta = theta.copy()
        print(f"  gen {gen:02d}/{n_gens:02d} | center_rel={c_rel*100:+.3f}% | best_rel={best_rel*100:+.3f}%", flush=True)

    pol_head.set_flat(best_theta, include_l1=False)
    return best_theta, best_rel


def _calibrate_holdout_gates(
    pool: ProcessPoolExecutor,
    base_artifacts: dict[str, Any],
    holdout_scenarios: list[tuple[str, str]],
    holdout_steps: int,
    base_b7_res: dict[str, dict[str, float]],
    guard_steps: int,
    alpha_grid: tuple[float, ...] = (0.50, 1.0),
) -> tuple[dict[str, float], dict[str, Any]]:
    print(f"\n=== Unseen-Building Holdout Gate ({HOLDOUT_BUILDING}, {len(holdout_scenarios)} climates x {holdout_steps}st) ===", flush=True)
    selected: dict[str, float] = {k: 0.0 for k in V15_ALPHA_KEYS}
    ablation: dict[str, Any] = {}
    cur_best_rel = 0.0
    base_fb1_mae: float | None = None

    for key in V15_ALPHA_KEYS:
        best_a = 0.0
        trials: dict[str, Any] = {}
        for a_val in alpha_grid:
            art_t = json.loads(json.dumps(base_artifacts))
            art_t.update(selected)
            art_t[key] = a_val
            rel_b7, worst_rel, res_b7 = _eval_rel_pool(pool, holdout_scenarios, holdout_steps, base_b7_res, art_t)
            mean_mae = float(np.mean([r["mae"] for r in res_b7.values()]))
            trials[str(a_val)] = {
                "rel_pct": rel_b7 * 100.0,
                "worst_rel_pct": worst_rel * 100.0,
                "mean_mae": mean_mae,
                "scenarios": res_b7,
            }
            print(
                f"  Gate {key:22s}={a_val:.2f}: b7_rel={rel_b7*100:+.3f}% | worst={worst_rel*100:+.3f}% (mean={mean_mae:.6f})",
                flush=True,
            )
            passed = (rel_b7 < cur_best_rel - 5e-5) and (worst_rel <= 0.0010)
            if passed and key in ("alpha_v15_wm_drift", "alpha_v15_ms_precond", "alpha_v15_zone_heat", "alpha_v15_plant_tw"):
                if base_fb1_mae is None:
                    art_b = json.loads(json.dumps(base_artifacts))
                    art_b.update({k: 0.0 for k in V15_ALPHA_KEYS})
                    base_fb1_mae = pool.submit(_eval_sim_worker, (WINTER_BOILER_GUARD[1], guard_steps, art_b)).result()["mae"]
                cand_fb1_mae = pool.submit(_eval_sim_worker, (WINTER_BOILER_GUARD[1], guard_steps, art_t)).result()["mae"]
                trials[str(a_val)]["fb1_base_mae"] = base_fb1_mae
                trials[str(a_val)]["fb1_mae"] = cand_fb1_mae
                if cand_fb1_mae > base_fb1_mae + 1e-6:
                    trials[str(a_val)]["rejected_by_winter_boiler_guard"] = True
                    passed = False
            if passed:
                cur_best_rel = rel_b7
                best_a = a_val
        selected[key] = best_a
        ablation[key] = {"chosen": best_a, "trials": trials}
    return selected, ablation


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Multi-Building World-Model + DPC + ES (v15_world_mpc).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=("smoke", "local", "kaggle"), default="smoke")
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--build-submit", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    v13_art = json.loads(V13_WEIGHTS.read_text(encoding="utf-8"))
    all_train = _discover_scenarios(TRAIN_BUILDINGS)
    all_holdout = _discover_scenarios((HOLDOUT_BUILDING,))

    if args.mode == "smoke":
        collect_train = [s for s in all_train if s[0] in ("building_train_1/fairbanks_1", "building_train_8/phoenix_4")]
        collect_holdout = all_holdout[:2]
        collect_steps, wm_epochs, dpc_epochs = 72, 5, 3
        es_scen, es_gens, es_pairs, es_steps = ES_TRAIN_SCENARIOS[:2], 1, 1, 72
        gate_scen, gate_steps, guard_steps, alpha_grid = all_holdout[:2], 72, 72, (0.50, 1.0)
    elif args.mode == "local":
        collect_train = ES_TRAIN_SCENARIOS
        collect_holdout = all_holdout[:3]
        collect_steps, wm_epochs, dpc_epochs = 576, 15, 10
        es_scen, es_gens, es_pairs, es_steps = ES_TRAIN_SCENARIOS, 3, 2, 384
        gate_scen, gate_steps, guard_steps, alpha_grid = all_holdout[:3], 576, 1440, (0.50, 1.0)
    else:
        collect_train = all_train
        collect_holdout = all_holdout
        collect_steps, wm_epochs, dpc_epochs = 576, 40, 25
        es_scen, es_gens, es_pairs, es_steps = ES_TRAIN_SCENARIOS, 6, 4, 432
        gate_scen, gate_steps, guard_steps, alpha_grid = all_holdout, 576, 1440, (0.50, 1.0)

    print(
        f"[v15 Train] mode={args.mode} | torch={HAS_TORCH} | train_collect={len(collect_train)} | "
        f"holdout_collect={len(collect_holdout)} | workers={args.max_workers}",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        # Stage 0: Collect traces
        futs_tr = [pool.submit(_collect_episode_worker, (nm, cfg, collect_steps, v13_art)) for nm, cfg in collect_train]
        futs_ho = [pool.submit(_collect_episode_worker, (nm, cfg, collect_steps, v13_art)) for nm, cfg in collect_holdout]
        train_eps = [f.result() for f in futs_tr if f]
        train_eps = [ep for ep in train_eps if ep]
        holdout_eps = [f.result() for f in futs_ho if f]
        holdout_eps = [ep for ep in holdout_eps if ep]
        print(f"  [Stage 0 Done] train_eps={len(train_eps)}, holdout_eps={len(holdout_eps)}", flush=True)

        # Stage 1 & Stage 2: GPU World-Model + Differentiable DPC
        wm_np, st1_stats = _train_stage1_world_model(train_eps, holdout_eps, epochs=wm_epochs)
        pol_np, st2_stats = _train_stage2_dpc(train_eps, wm_np, epochs=dpc_epochs)
        del train_eps, holdout_eps
        gc.collect()

        # Stage 2.5 & Stage 3: Baseline v13 + Precheck + ES Fine-Tuning + Holdout Gate
        base_es_futs = [(nm, pool.submit(_eval_sim_worker, (cfg, es_steps, v13_art))) for nm, cfg in es_scen]
        base_es_res = {nm: fut.result() for nm, fut in base_es_futs}
        base_b7_futs = [(nm, pool.submit(_eval_sim_worker, (cfg, gate_steps, v13_art))) for nm, cfg in gate_scen]
        base_b7_res = {nm: fut.result() for nm, fut in base_b7_futs}

        pol_np, es_gates, init_es_rel, precheck_info = _select_es_gates_and_init(
            pool, v13_art, wm_np, pol_np, es_scen, es_steps, base_es_res
        )

        art_stage2 = json.loads(json.dumps(v13_art))
        art_stage2["v15_world_model"] = wm_np.to_dict()
        art_stage2["v15_gnn_policy"] = pol_np.to_dict()

        _, best_es_rel = _es_finetune_v15(
            pool, pol_np, art_stage2, es_gates, init_es_rel, es_scen, es_steps, base_es_res, n_gens=es_gens, n_pairs=es_pairs
        )
        art_stage3 = json.loads(json.dumps(v13_art))
        art_stage3["v15_world_model"] = wm_np.to_dict()
        art_stage3["v15_gnn_policy"] = pol_np.to_dict()

        selected_alphas, gate_ablation = _calibrate_holdout_gates(
            pool, art_stage3, gate_scen, gate_steps, base_b7_res, guard_steps=guard_steps, alpha_grid=alpha_grid
        )

    out_art = json.loads(json.dumps(v13_art))
    out_art["v15_world_model"] = wm_np.to_dict()
    out_art["v15_gnn_policy"] = pol_np.to_dict()
    out_art.update(selected_alphas)
    out_art["metadata_v15"] = {
        "mode": args.mode,
        "elapsed_s": time.perf_counter() - t0,
        "stage1_wm": st1_stats,
        "stage2_dpc": st2_stats,
        "stage2_5_precheck": precheck_info,
        "es_gates_used": es_gates,
        "stage3_best_es_rel_pct": best_es_rel * 100.0,
        "selected_v15_alphas": selected_alphas,
        "holdout_b7_gate": gate_ablation,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_art, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {args.out} in {time.perf_counter() - t0:.1f}s | alphas={selected_alphas}", flush=True)

    if args.build_submit:
        subprocess.run([sys.executable, str(ROOT / "submissions" / "build_v15_submit.py"), "--weights", str(args.out)], check=True)


if __name__ == "__main__":
    main()
