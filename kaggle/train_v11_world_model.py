"""Huấn luyện trên GPU Kaggle: Multi-Zone + Boiler World Model & Residual Policy (`v11_world_model`).

Quy trình 4 giai đoạn (không bao giờ đụng tới `val_data/`):
- Stage 0: Thu thập quỹ đạo chuẩn (`v10`) + nhiễu phản thực (`explore_std=0.50`) trên
           25 kịch bản `building_train_{1,2,4,5,8}` và 5 kịch bản holdout `building_train_7`.
- Stage 1 (PyTorch GPU): Huấn luyện 3 World Model:
           (1) `ZoneWorldModelTorch` (nhiệt độ từng vùng đa biến + nhánh softplus đơn điệu),
           (2) `BoilerWorldModelTorch` (cân bằng năng lượng bồn Boiler + phần dư),
           (3) `BuildingEnergyWorldModelTorch` (chi phí điện + gas + carbon trực tiếp).
- Stage 2 (PyTorch GPU): Lan truyền ngược `torch.autograd` qua chân trời `H = 12` bước (1 giờ)
           cho 3 đầu residual (`AHUResidualHead`, `PrecondResidualHead`, `BoilerResidualHead`).
- Stage 3 (Simulator thật): Kiểm chứng trên tòa nhà chưa từng thấy `building_train_7` và hiệu chỉnh
           cổng an toàn `alpha_ahu, alpha_precond, alpha_boiler` (mặc định tắt 0.0 nếu không thắng `v10`).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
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
from smart_buildings.policies.v10_energy_mpc import EnergyOptimalMPCV10Policy
from smart_buildings.policies.v10_energy_mpc.constants import (
    BOILER_TANK_CAP_JK,
    BOILER_UA_WK,
    CHILLER_COP,
)
from smart_buildings.policies.v11_world_model.models import (
    AHU_FEAT_DIM,
    AHU_HID_DIM,
    AHU_SCALES,
    BOILER_FEAT_DIM,
    BOILER_HID_DIM,
    BOILER_SCALES,
    PRECOND_FEAT_DIM,
    PRECOND_HID_DIM,
    PRECOND_SCALES,
    TinyMLPHead,
)
from smart_buildings.policies.v11_world_model.policy import WorldModelResidualV11Policy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 12


# ==============================================================================
# Stage 0: Thu thập quỹ đạo gọn bằng NumPy float32 (tiết kiệm RAM trên Kaggle)
# ==============================================================================
def _pack_episode(records: list[dict[str, Any]], n_total_zones: int, c_lo: float, c_hi: float) -> dict[str, Any]:
    """Chuyển danh sách record bước thành mảng `float32` gọn cho GPU."""
    t_len = len(records)
    if t_len == 0:
        return {}

    max_z_ep = max((len(a["z_states"]) for r in records for a in r["ahu_logs"]), default=1)
    max_z_ep = min(max_z_ep, 32)
    n_ahu = max((len(r["ahu_logs"]) for r in records), default=1)

    bld_tw = np.zeros(t_len, dtype=np.float32)
    bld_tw_next = np.zeros(t_len, dtype=np.float32)
    bld_tw_set_base = np.zeros(t_len, dtype=np.float32)
    bld_tw_set = np.zeros(t_len, dtype=np.float32)
    bld_oat = np.zeros(t_len, dtype=np.float32)
    bld_qrh = np.zeros(t_len, dtype=np.float32)
    bld_hws_on = np.zeros(t_len, dtype=np.float32)
    bld_has_boiler = np.zeros(t_len, dtype=np.float32)
    bld_ec_true = np.zeros(t_len, dtype=np.float32)
    bld_ec_phys = np.zeros(t_len, dtype=np.float32)
    bld_prod_true = np.zeros(t_len, dtype=np.float32)
    bld_we = np.zeros(t_len, dtype=np.float32)
    bld_wg = np.zeros(t_len, dtype=np.float32)
    bld_reg = np.zeros(t_len, dtype=np.int64)
    bld_cm = np.zeros(t_len, dtype=np.float32)
    bld_feat = np.zeros((t_len, BOILER_FEAT_DIM), dtype=np.float32)
    bld_res = np.zeros((t_len, 1), dtype=np.float32)

    ahu_feat = np.zeros((t_len, n_ahu, AHU_FEAT_DIM), dtype=np.float32)
    ahu_res = np.zeros((t_len, n_ahu, 4), dtype=np.float32)
    pre_feat = np.zeros((t_len, n_ahu, PRECOND_FEAT_DIM), dtype=np.float32)
    pre_res = np.zeros((t_len, n_ahu, 2), dtype=np.float32)
    ahu_ec = np.zeros((t_len, n_ahu), dtype=np.float32)
    ahu_oat = np.zeros((t_len, n_ahu), dtype=np.float32)
    ahu_doat = np.zeros((t_len, n_ahu), dtype=np.float32)
    ahu_hour_sin = np.zeros(t_len, dtype=np.float32)
    ahu_hour_cos = np.zeros(t_len, dtype=np.float32)

    # Trạng thái từng vùng cho AHU đầu tiên / tất cả AHU: đóng gói tối đa max_z_ep vùng mỗi AHU
    z_obs = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_next = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_wall = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_slab = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_theta = np.zeros((t_len, n_ahu, max_z_ep, 6), dtype=np.float32)
    z_qctrl = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_ca = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_tlin = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)
    z_mask = np.zeros((t_len, n_ahu, max_z_ep), dtype=np.float32)

    for ti, r in enumerate(records):
        bld_tw[ti] = r["t_w_sensor"]
        bld_tw_next[ti] = r["next_tw"]
        bld_tw_set_base[ti] = r["t_w_set_base"]
        bld_tw_set[ti] = r["t_w_set"]
        bld_oat[ti] = r["mean_oat"]
        bld_qrh[ti] = r["q_rh_tot"]
        bld_hws_on[ti] = 1.0 if r["hws_on"] else 0.0
        bld_has_boiler[ti] = 1.0 if r["has_boiler"] else 0.0
        bld_ec_true[ti] = r["w_eng"] + r["w_carb"]
        bld_ec_phys[ti] = r["ec_phys_est"]
        bld_prod_true[ti] = r["w_prod"]
        bld_we[ti] = r["w_elec"]
        bld_wg[ti] = r["w_gas"]
        bld_reg[ti] = r["regime_id"]
        bld_cm[ti] = r["cm_f"]
        hr_rad = 2.0 * math.pi * (r["hour"] / 24.0)
        ahu_hour_sin[ti] = math.sin(hr_rad)
        ahu_hour_cos[ti] = math.cos(hr_rad)
        if r["boiler_feat"] is not None:
            bld_feat[ti] = r["boiler_feat"]
        bld_res[ti] = r["boiler_res"]

        for ai, a in enumerate(r["ahu_logs"][:n_ahu]):
            if a["ahu_feat"] is not None:
                ahu_feat[ti, ai] = a["ahu_feat"]
            ahu_res[ti, ai] = a["ahu_res"]
            if a["pre_feat"] is not None:
                pre_feat[ti, ai] = a["pre_feat"]
            pre_res[ti, ai] = a["pre_res"]
            ahu_ec[ti, ai] = a["ec_ahu"]
            ahu_oat[ti, ai] = a["t_out"]
            ahu_doat[ti, ai] = a["d_oat"]

            nz_a = min(len(a["z_states"]), max_z_ep)
            for zi in range(nz_a):
                t_obs_z = a["z_obs_raw"][zi]
                _, tw_z, ts_z, _ = a["z_states"][zi]
                th_z = a["thetas"][zi]
                ca_z = a["ca_acts"][zi]
                tsa_z = a["t_sa"]
                qrh_z = a["q_rhs"][zi]
                t_nxt_z = a["next_temps"][zi]

                q_kw = (ca_z * (tsa_z - t_obs_z) + qrh_z) / 1000.0 if a["ahu_on"] else 0.0
                t_lin = (
                    t_obs_z
                    + float(th_z[1]) * (tw_z - t_obs_z)
                    + float(th_z[2]) * (ts_z - t_obs_z)
                    + float(th_z[3]) * (a["t_out"] - t_obs_z)
                    + float(th_z[4])
                    + float(th_z[5]) * r["cm_f"]
                    + float(th_z[0]) * q_kw
                )

                z_obs[ti, ai, zi] = t_obs_z
                z_next[ti, ai, zi] = t_nxt_z
                z_wall[ti, ai, zi] = tw_z
                z_slab[ti, ai, zi] = ts_z
                z_theta[ti, ai, zi] = th_z
                z_qctrl[ti, ai, zi] = q_kw
                z_ca[ti, ai, zi] = ca_z / 1000.0
                z_tlin[ti, ai, zi] = t_lin
                z_mask[ti, ai, zi] = 1.0

    return {
        "n_zones": float(max(n_total_zones, 1)),
        "c_lo": float(c_lo),
        "c_hi": float(c_hi),
        "bld_tw": bld_tw,
        "bld_tw_next": bld_tw_next,
        "bld_tw_set_base": bld_tw_set_base,
        "bld_tw_set": bld_tw_set,
        "bld_oat": bld_oat,
        "bld_qrh": bld_qrh,
        "bld_hws_on": bld_hws_on,
        "bld_has_boiler": bld_has_boiler,
        "bld_ec_true": bld_ec_true,
        "bld_ec_phys": bld_ec_phys,
        "bld_prod_true": bld_prod_true,
        "bld_we": bld_we,
        "bld_wg": bld_wg,
        "bld_reg": bld_reg,
        "bld_cm": bld_cm,
        "bld_feat": bld_feat,
        "bld_res": bld_res,
        "ahu_feat": ahu_feat,
        "ahu_res": ahu_res,
        "pre_feat": pre_feat,
        "pre_res": pre_res,
        "ahu_ec": ahu_ec,
        "ahu_oat": ahu_oat,
        "ahu_doat": ahu_doat,
        "ahu_hour_sin": ahu_hour_sin,
        "ahu_hour_cos": ahu_hour_cos,
        "z_obs": z_obs,
        "z_next": z_next,
        "z_wall": z_wall,
        "z_slab": z_slab,
        "z_theta": z_theta,
        "z_qctrl": z_qctrl,
        "z_ca": z_ca,
        "z_tlin": z_tlin,
        "z_mask": z_mask,
    }


def _collect_worker(task: tuple[str, int, float, int]) -> dict[str, Any]:
    cfg_str, steps, explore_std, seed = task
    cfg_path = Path(cfg_str)
    env = load_hybrid_environment(str(cfg_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, cfg_path.parent)
    spec = env.action_spec()
    c_lo, c_hi = map(float, meta["comfort_temp_window"])
    pol = WorldModelResidualV11Policy(
        meta, spec, record_rollout=True, explore_std=explore_std, seed=seed
    )
    tracker = SimulationTracker(env, capture_snapshots=False)
    obs, _ = env.reset()
    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = tracker.step(validate_action(act, spec))
        rc = tracker.reward_components[-1]
        pol.attach_step_outcome(
            w_prod=-pw * float(rc["normalized_productivity_regret"]),
            w_eng=ew * float(rc["normalized_energy_cost"]),
            w_carb=cw * float(rc["normalized_carbon_emission"]),
            next_obs=obs,
        )
        if term or trunc:
            break
    packed = _pack_episode(pol.step_records, pol.n_total_zones, c_lo, c_hi)
    packed["scenario"] = f"{cfg_path.parents[1].name}/{cfg_path.parent.name}"
    del env, meta, pol, tracker, obs
    gc.collect()
    return packed


# ==============================================================================
# Stage 1 & Stage 2: Các kiến trúc PyTorch GPU (World Model + Residual Heads)
# ==============================================================================
class ZoneWorldModelTorch(nn.Module):
    """Mô hình nhiệt từng vùng: nhánh vật lý softplus đơn điệu + phần dư ngữ cảnh."""

    def __init__(self) -> None:
        super().__init__()
        self.V1 = nn.Parameter(torch.randn(5, 16) * 0.25 - 0.5)
        self.b1 = nn.Parameter(torch.zeros(16))
        self.V2 = nn.Parameter(torch.randn(16, 1) * 0.2 - 0.5)
        self.alpha_raw = nn.Parameter(torch.tensor(-2.0))
        self.ctx_net = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.ctx_net[-1].weight)
        nn.init.zeros_(self.ctx_net[-1].bias)

    def forward(self, u_mono: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        w1 = F.softplus(self.V1)
        w2 = F.softplus(self.V2)
        alpha = 0.35 * F.softplus(self.alpha_raw)
        h_m = torch.tanh(u_mono @ w1 + self.b1) - torch.tanh(self.b1)
        f_mono = alpha * (h_m @ w2).squeeze(-1)
        f_ctx = 0.40 * torch.tanh(self.ctx_net(ctx).squeeze(-1))
        return torch.clamp(f_mono + f_ctx, -0.80, 0.80)


class BoilerWorldModelTorch(nn.Module):
    """Mô hình cân bằng năng lượng bồn Boiler + phần dư học từ dữ liệu thật."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        t_w: torch.Tensor,
        t_w_set: torch.Tensor,
        mean_oat: torch.Tensor,
        q_rh_tot: torch.Tensor,
        hws_on: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss = BOILER_UA_WK * torch.clamp(t_w - mean_oat, min=0.0)
        needed = BOILER_TANK_CAP_JK * (t_w_set - t_w) / 300.0 + q_rh_tot + loss
        max_rate = torch.clamp(q_rh_tot, min=0.0) + loss + BOILER_TANK_CAP_JK * 1.5 / 60.0
        q_burner = hws_on * torch.clamp(needed, min=torch.zeros_like(max_rate), max=max_rate)
        t_w_phys = t_w + (q_burner - hws_on * q_rh_tot - loss) * 300.0 / BOILER_TANK_CAP_JK
        x = torch.stack(
            [
                (t_w - 310.0) / 40.0,
                (t_w_set - t_w) / 20.0,
                (mean_oat - 280.0) / 15.0,
                torch.clamp(q_rh_tot / 1e5, -2.0, 2.0),
                q_burner / 1e5,
                hws_on,
            ],
            dim=-1,
        )
        res = 1.5 * torch.tanh(self.net(x).squeeze(-1))
        return t_w_phys + res, q_burner


class BuildingEnergyWorldModelTorch(nn.Module):
    """World Model dự đoán chi phí thực `w_eng + w_carb` từ ước lượng vật lý + phần dư điều khiển."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(14, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ec_phys: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        delta = 0.03 * torch.tanh(self.net(x).squeeze(-1))
        return torch.clamp(ec_phys + delta, min=0.0)


class ResidualHeadTorch(nn.Module):
    """Cặp song sinh PyTorch khớp bit-for-bit với `TinyMLPHead` trong `models.py`."""

    def __init__(self, in_dim: int, hid_dim: int, scales: np.ndarray, seed: int = 42) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.l1 = nn.Linear(in_dim, hid_dim)
        self.l2 = nn.Linear(hid_dim, len(scales))
        with torch.no_grad():
            self.l1.weight.copy_(torch.tensor(rng.normal(0.0, 0.25, size=(in_dim, hid_dim)).T, dtype=torch.float32))
            self.l1.bias.zero_()
            self.l2.weight.zero_()
            self.l2.bias.zero_()
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.l2(torch.tanh(self.l1(x)))) * self.scales

    def export_numpy_dict(self) -> dict[str, Any]:
        return {
            "W1": self.l1.weight.detach().cpu().numpy().T.tolist(),
            "b1": self.l1.bias.detach().cpu().numpy().tolist(),
            "W2": self.l2.weight.detach().cpu().numpy().T.tolist(),
            "b2": self.l2.bias.detach().cpu().numpy().tolist(),
        }


# ==============================================================================
# Stage 1 & 2 Training Helpers
# ==============================================================================
def _build_zone_dataset(episodes: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, ...]:
    u_list, ctx_list, y_list = [], [], []
    for ep in episodes:
        mask = ep["z_mask"] > 0.5
        if not np.any(mask):
            continue
        t_obs = ep["z_obs"][mask]
        tw = ep["z_wall"][mask]
        ts = ep["z_slab"][mask]
        q_kw = ep["z_qctrl"][mask]
        ca_kw = ep["z_ca"][mask]
        r_true = np.clip(ep["z_next"][mask] - ep["z_tlin"][mask], -0.8, 0.8)

        # Broadcast AHU & building context
        t_len, n_ahu, max_z = ep["z_mask"].shape
        oat = np.broadcast_to(ep["ahu_oat"][:, :, None], (t_len, n_ahu, max_z))[mask]
        doat = np.broadcast_to(ep["ahu_doat"][:, :, None], (t_len, n_ahu, max_z))[mask]
        cm = np.broadcast_to(ep["bld_cm"][:, None, None], (t_len, n_ahu, max_z))[mask]
        hs = np.broadcast_to(ep["ahu_hour_sin"][:, None, None], (t_len, n_ahu, max_z))[mask]
        hc = np.broadcast_to(ep["ahu_hour_cos"][:, None, None], (t_len, n_ahu, max_z))[mask]
        reg = np.broadcast_to(ep["bld_reg"][:, None, None], (t_len, n_ahu, max_z))[mask].astype(np.float32)

        # Mean AHU neighbor temperature deviation (đa vùng coupling)
        z_cnt = np.maximum(np.sum(ep["z_mask"], axis=-1, keepdims=True), 1.0)
        t_ahu_mean = np.sum(ep["z_obs"] * ep["z_mask"], axis=-1, keepdims=True) / z_cnt
        t_nbr_diff = np.broadcast_to(t_ahu_mean, (t_len, n_ahu, max_z))[mask] - t_obs

        u_arr = np.stack(
            [
                np.clip((oat - t_obs) / 20.0, -2.5, 2.5),
                np.clip((tw - t_obs) / 5.0, -3.0, 3.0),
                np.clip((ts - t_obs) / 5.0, -3.0, 3.0),
                np.clip(q_kw / 10.0, -3.0, 3.0),
                np.clip(t_nbr_diff / 5.0, -3.0, 3.0),
            ],
            axis=-1,
        ).astype(np.float32)
        ctx_arr = np.stack(
            [hs, hc, cm, np.clip(doat, -1.0, 1.0), reg / 2.0, np.clip(ca_kw, 0.0, 2.0), ep["z_theta"][mask][:, 0]],
            axis=-1,
        ).astype(np.float32)
        u_list.append(u_arr)
        ctx_list.append(ctx_arr)
        y_list.append(r_true.astype(np.float32))

    u_t = torch.from_numpy(np.concatenate(u_list, axis=0)).to(device)
    c_t = torch.from_numpy(np.concatenate(ctx_list, axis=0)).to(device)
    y_t = torch.from_numpy(np.concatenate(y_list, axis=0)).to(device)
    return u_t, c_t, y_t


def _build_boiler_dataset(episodes: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, ...]:
    tw, tws, oat, qrh, hon, nxt = [], [], [], [], [], []
    for ep in episodes:
        m = ep["bld_has_boiler"] > 0.5
        if not np.any(m):
            continue
        tw.append(ep["bld_tw"][m])
        tws.append(ep["bld_tw_set"][m])
        oat.append(ep["bld_oat"][m])
        qrh.append(ep["bld_qrh"][m])
        hon.append(ep["bld_hws_on"][m])
        nxt.append(ep["bld_tw_next"][m])
    if not tw:
        z = torch.zeros(1, dtype=torch.float32, device=device)
        return z, z, z, z, z, z
    return tuple(torch.from_numpy(np.concatenate(arr, axis=0)).to(device) for arr in (tw, tws, oat, qrh, hon, nxt))


def _build_energy_features_np(ep: dict[str, Any]) -> np.ndarray:
    """Đặc trưng 14 chiều của toàn tòa nhà phục vụ BuildingEnergyWorldModelTorch."""
    mean_ahu_f = np.mean(ep["ahu_feat"], axis=1)  # (T, 14) -> lấy 7 chiều tóm tắt chính
    mean_ahu_r = np.mean(ep["ahu_res"], axis=1)   # (T, 4)
    mean_pre_r = np.mean(ep["pre_res"], axis=1)   # (T, 2)
    t_len = ep["bld_tw"].shape[0]
    feat = np.column_stack(
        [
            mean_ahu_f[:, 0],  # mean(T - t_mid)/2
            mean_ahu_f[:, 4],  # max heat def
            mean_ahu_f[:, 5],  # max cool def
            mean_ahu_f[:, 6],  # oat diff
            mean_ahu_f[:, 10], # tou now
            mean_ahu_f[:, 13], # frac heating
            mean_ahu_r[:, 0],
            mean_ahu_r[:, 1],
            mean_ahu_r[:, 2],
            mean_ahu_r[:, 3],
            mean_pre_r[:, 0],
            (ep["bld_tw_set"] - ep["bld_tw"]) / 20.0,
            ep["bld_hws_on"],
            ep["bld_reg"].astype(np.float32) / 2.0,
        ]
    ).astype(np.float32)
    assert feat.shape == (t_len, 14)
    return feat


def _build_energy_dataset(episodes: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, ...]:
    ec_p, x_l, y_l = [], [], []
    for ep in episodes:
        ec_p.append(ep["bld_ec_phys"].astype(np.float32))
        x_l.append(_build_energy_features_np(ep))
        y_l.append(ep["bld_ec_true"].astype(np.float32))
    return (
        torch.from_numpy(np.concatenate(ec_p, axis=0)).to(device),
        torch.from_numpy(np.concatenate(x_l, axis=0)).to(device),
        torch.from_numpy(np.concatenate(y_l, axis=0)).to(device),
    )


def _sample_windows(episodes: list[dict[str, Any]], horizon: int = HORIZON, stride: int = 3) -> list[dict[str, np.ndarray]]:
    """Cắt các cửa sổ liên tiếp `horizon` bước từ dữ liệu thật (chọn AHU chính có nhiều vùng nhất)."""
    wins: list[dict[str, np.ndarray]] = []
    # Xác định max_z chung across all windows (padded to 32)
    z_cap = 32
    for ep in episodes:
        t_len = ep["bld_tw"].shape[0]
        if t_len <= horizon + 1:
            continue
        # Chọn AHU có nhiều vùng hoạt động nhất đại diện cho ghép kênh đa vùng
        z_counts = np.sum(ep["z_mask"][0], axis=-1)
        a_idx = int(np.argmax(z_counts))
        z_actual = min(ep["z_obs"].shape[2], z_cap)

        pad_shape = (t_len, z_cap)
        z_o = np.zeros(pad_shape, dtype=np.float32)
        z_w = np.zeros(pad_shape, dtype=np.float32)
        z_s = np.zeros(pad_shape, dtype=np.float32)
        z_m = np.zeros(pad_shape, dtype=np.float32)
        z_th = np.zeros((t_len, z_cap, 6), dtype=np.float32)
        z_o[:, :z_actual] = ep["z_obs"][:, a_idx, :z_actual]
        z_w[:, :z_actual] = ep["z_wall"][:, a_idx, :z_actual]
        z_s[:, :z_actual] = ep["z_slab"][:, a_idx, :z_actual]
        z_m[:, :z_actual] = ep["z_mask"][:, a_idx, :z_actual]
        z_th[:, :z_actual, :] = ep["z_theta"][:, a_idx, :z_actual, :]

        for s in range(0, t_len - horizon, stride):
            sl = slice(s, s + horizon)
            wins.append(
                {
                    "n_zones": np.float32(ep["n_zones"]),
                    "c_lo": np.float32(ep["c_lo"]),
                    "c_hi": np.float32(ep["c_hi"]),
                    "z_obs0": z_o[s],
                    "z_wall0": z_w[s],
                    "z_slab0": z_s[s],
                    "z_mask": z_m[s],
                    "z_theta": z_th[s],
                    "ahu_feat": ep["ahu_feat"][sl, a_idx],
                    "pre_feat": ep["pre_feat"][sl, a_idx],
                    "bld_feat": ep["bld_feat"][sl],
                    "tw0": np.float32(ep["bld_tw"][s]),
                    "tw_set_base": ep["bld_tw_set_base"][sl],
                    "oat": ep["ahu_oat"][sl, a_idx],
                    "doat": ep["ahu_doat"][sl, a_idx],
                    "mean_oat": ep["bld_oat"][sl],
                    "qrh": ep["bld_qrh"][sl],
                    "hws_on": ep["bld_hws_on"][sl],
                    "has_boiler": ep["bld_has_boiler"][sl],
                    "reg": ep["bld_reg"][sl],
                    "cm": ep["bld_cm"][sl],
                    "we": ep["bld_we"][sl],
                    "wg": ep["bld_wg"][sl],
                    "ec_phys": ep["bld_ec_phys"][sl],
                    "hs": ep["ahu_hour_sin"][sl],
                    "hc": ep["ahu_hour_cos"][sl],
                }
            )
    return wins


def _collate_windows(wins: list[dict[str, np.ndarray]], idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    keys = wins[0].keys()
    for k in keys:
        arr = np.stack([wins[i][k] for i in idx], axis=0)
        batch[k] = torch.from_numpy(arr).to(device)
    return batch


def _rollout_differentiable_policy(
    b: dict[str, torch.Tensor],
    zone_wm: ZoneWorldModelTorch,
    boiler_wm: BoilerWorldModelTorch,
    energy_wm: BuildingEnergyWorldModelTorch,
    ahu_head: ResidualHeadTorch,
    pre_head: ResidualHeadTorch,
    boiler_head: ResidualHeadTorch,
) -> torch.Tensor:
    """Chạy mô phỏng khả vi `H = 12` bước trên GPU và tính tổng hàm mục tiêu cuộc thi."""
    tz = b["z_obs0"].clone()
    tw = b["z_wall0"].clone()
    ts = b["z_slab0"].clone()
    t_w = b["tw0"].clone()
    z_m = b["z_mask"]  # (B, Z)
    th = b["z_theta"]  # (B, Z, 6)
    b_z, a_w, a_s, c_out, d_0, d_ig = th[..., 0], th[..., 1], th[..., 2], th[..., 3], th[..., 4], th[..., 5]

    c_lo = b["c_lo"][:, None]
    c_hi = b["c_hi"][:, None]
    t_mid = 0.5 * (c_lo + c_hi)
    inv_zones = 0.6 / torch.clamp(b["n_zones"], min=1.0)
    total_loss = torch.zeros((), dtype=torch.float32, device=tz.device)

    for t in range(HORIZON):
        reg_t = b["reg"][:, t]  # 0 unocc, 1 precond, 2 occ
        is_occ = (reg_t == 2).float()
        is_pre = (reg_t == 1).float()
        cm_t = b["cm"][:, t][:, None]
        oat_t = b["oat"][:, t][:, None]

        # Đặc trưng AHU cập nhật động theo tz hiện tại
        af = b["ahu_feat"][:, t].clone()
        dt_mid = (tz - t_mid) / 2.0
        z_cnt = torch.clamp(torch.sum(z_m, dim=-1, keepdim=True), min=1.0)
        mean_dt = torch.sum(dt_mid * z_m, dim=-1) / z_cnt[:, 0]
        min_dt = torch.min(torch.where(z_m > 0.5, dt_mid, torch.full_like(dt_mid, 1e3)), dim=-1).values
        max_dt = torch.max(torch.where(z_m > 0.5, dt_mid, torch.full_like(dt_mid, -1e3)), dim=-1).values
        var_dt = torch.sum(((dt_mid - mean_dt[:, None]) ** 2) * z_m, dim=-1) / z_cnt[:, 0]
        af[:, 0], af[:, 1], af[:, 2], af[:, 3] = mean_dt, min_dt, max_dt, torch.sqrt(torch.clamp(var_dt, min=1e-6))

        ahu_out = ahu_head(af) * is_occ[:, None]
        pre_out = pre_head(b["pre_feat"][:, t]) * is_pre[:, None]
        bf = b["bld_feat"][:, t].clone()
        bf[:, 0] = torch.clamp((t_w - 310.0) / 40.0, -0.5, 1.5)
        blr_out = boiler_head(bf) * (b["hws_on"][:, t] * b["has_boiler"][:, t])[:, None]

        m_lo = torch.clamp(0.03 + ahu_out[:, 0], 0.0, 0.45)[:, None]
        m_hi = torch.clamp(0.03 + ahu_out[:, 1], 0.0, 0.55)[:, None]
        d_t_set = ahu_out[:, 2]
        d_kkt = ahu_out[:, 3]
        d_lag = pre_out[:, 0:1]
        d_rate = pre_out[:, 1:2]

        lead_eff = torch.clamp(b["pre_feat"][:, t, 0:1] - 0.08 - d_lag, min=0.0, max=1.2)
        h_rate = torch.clamp(20.0 * (1.0 + d_rate), min=4.0, max=35.0)
        c_rate = torch.clamp(18.0 * (1.0 + d_rate), min=4.0, max=35.0)

        t_lo_t = torch.where(reg_t[:, None] == 2, c_lo + m_lo, torch.where(reg_t[:, None] == 1, c_lo + 0.06 - h_rate * lead_eff, c_lo - 25.0))
        t_hi_t = torch.where(reg_t[:, None] == 2, c_hi - m_hi, torch.where(reg_t[:, None] == 1, c_hi - 0.06 + c_rate * lead_eff, c_hi + 20.0))

        t_lin_free = tz + a_w * (tw - tz) + a_s * (ts - tz) + c_out * (oat_t - tz) + d_0 + d_ig * cm_t
        eh = F.softplus(t_lo_t - t_lin_free, beta=12.0)
        ec = F.softplus(t_lin_free - t_hi_t, beta=12.0)
        # Dịch chuyển cân bằng giữa phần bù nhiệt và nhiệt độ gió cấp d_t_set
        q_kw = (eh - ec) / torch.clamp(b_z, min=0.05) + 0.15 * d_t_set[:, None] * (reg_t[:, None] > 0).float()

        z_mean_all = torch.sum(tz * z_m, dim=-1, keepdim=True) / z_cnt
        u_z = torch.stack(
            [
                torch.clamp((oat_t - tz) / 20.0, -2.5, 2.5),
                torch.clamp((tw - tz) / 5.0, -3.0, 3.0),
                torch.clamp((ts - tz) / 5.0, -3.0, 3.0),
                torch.clamp(q_kw / 10.0, -3.0, 3.0),
                torch.clamp((z_mean_all - tz) / 5.0, -3.0, 3.0),
            ],
            dim=-1,
        )
        ctx_z = torch.stack(
            [
                b["hs"][:, t : t + 1].expand_as(tz),
                b["hc"][:, t : t + 1].expand_as(tz),
                cm_t.expand_as(tz),
                torch.clamp(b["doat"][:, t : t + 1].expand_as(tz), -1.0, 1.0),
                (reg_t[:, None].float() / 2.0).expand_as(tz),
                torch.clamp(torch.abs(q_kw) / 10.0, 0.0, 2.0),
                b_z,
            ],
            dim=-1,
        )
        # Cho phép gradient truyền qua World Model đã đóng băng về hành động & trạng thái
        res_z = zone_wm(u_z.reshape(-1, 5), ctx_z.reshape(-1, 7)).reshape_as(tz)

        tz_next = t_lin_free + b_z * q_kw + res_z * z_m
        tw = 0.88 * tw + 0.12 * tz_next
        ts = 0.98 * ts + 0.02 * tz_next
        tz = tz_next

        # Boiler tank step + Energy World Model step
        t_w_set_t = torch.clamp(b["tw_set_base"][:, t] + blr_out[:, 0], 310.0, 350.0)
        t_w_next, q_burner = boiler_wm(t_w, t_w_set_t, b["mean_oat"][:, t], b["qrh"][:, t], b["hws_on"][:, t])
        t_w = torch.where(b["has_boiler"][:, t] > 0.5, t_w_next, t_w)

        # Điều chỉnh vật lý tuyến tính ước lượng + neural Energy World Model
        ec_phys_adj = b["ec_phys"][:, t] + b["wg"][:, t] * 0.25 * (q_burner - b["qrh"][:, t]) * b["has_boiler"][:, t] * b["hws_on"][:, t]
        ec_phys_adj = ec_phys_adj + b["we"][:, t] * 80.0 * (torch.sum(torch.abs(q_kw) * z_m, dim=-1) / CHILLER_COP)
        ec_phys_clean = 0.5 * b["ec_phys"][:, t] + 0.5 * torch.clamp(ec_phys_adj, min=0.0)
        ex_feat = torch.stack(
            [
                af[:, 0],
                af[:, 4],
                af[:, 5],
                af[:, 6],
                af[:, 10],
                af[:, 13],
                ahu_out[:, 0],
                ahu_out[:, 1],
                d_t_set,
                d_kkt,
                pre_out[:, 0],
                (t_w_set_t - t_w) / 20.0,
                b["hws_on"][:, t],
                reg_t.float() / 2.0,
            ],
            dim=-1,
        )
        e_pred = energy_wm(ec_phys_clean, ex_feat)

        dev = torch.clamp(c_lo - tz, min=0.0) + torch.clamp(tz - c_hi, min=0.0)
        sf = torch.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)
        p_loss = inv_zones * torch.sum(sf * z_m, dim=-1) * is_occ
        reg_pen = 1e-4 * (
            torch.sum(ahu_out ** 2, dim=-1)
            + torch.sum(pre_out ** 2, dim=-1)
            + torch.sum(blr_out ** 2, dim=-1)
        )
        total_loss = total_loss + torch.mean((p_loss + e_pred) * 1000.0 + reg_pen)

    return total_loss / float(HORIZON)


# ==============================================================================
# Stage 3: Kiểm chứng & Hiệu chỉnh Gate trên Simulator Thật (`building_train_7`)
# ==============================================================================
def _eval_real_sim(cfg_paths: list[Path], artifacts: dict[str, Any] | None, steps: int) -> tuple[float, dict[str, float]]:
    per_scen: dict[str, float] = {}
    for cfg in cfg_paths:
        env = load_hybrid_environment(str(cfg))
        env._metrics_path = None
        meta = create_building_meta_data(env, cfg.parent)
        spec = env.action_spec()
        pol = (
            EnergyOptimalMPCV10Policy(meta, spec)
            if artifacts is None
            else WorldModelResidualV11Policy(meta, spec, artifacts=artifacts)
        )
        tracker = SimulationTracker(env, capture_snapshots=False)
        obs, _ = env.reset()
        for _ in range(steps):
            act = pol.get_action(obs)
            obs, _, term, trunc, _ = tracker.step(validate_action(act, spec))
            if term or trunc:
                break
        n_s = max(len(tracker.rewards), 1)
        per_scen[f"{cfg.parents[1].name}/{cfg.parent.name}"] = -float(sum(tracker.rewards)) / n_s
        del env, meta, pol, tracker, obs
        gc.collect()
    return float(np.mean(list(per_scen.values()))), per_scen


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v11_world_model on Kaggle PyTorch GPU.")
    parser.add_argument("--mode", choices=("smoke", "fast", "full"), default="full")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "models"))
    parser.add_argument("--build-submit-script", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v11_world_model] mode={args.mode} | device={device} | workers={args.workers}", flush=True)

    # Phân tách train / holdout hoàn toàn tách biệt val_data/
    all_cfgs = sorted((ROOT / "smart_buildings" / "training_scenarios").glob("*/*/config.gin"))
    tr_all = [p for p in all_cfgs if p.parents[1].name != "building_train_7"]
    va_all = [p for p in all_cfgs if p.parents[1].name == "building_train_7"]

    if args.mode == "smoke":
        tr_cfgs, va_cfgs, col_steps = tr_all[:2], va_all[:1], 288
        ep_s1, ep_s2 = 10, 8
    elif args.mode == "fast":
        tr_cfgs, va_cfgs, col_steps = tr_all[:10], va_all[:2], 720
        ep_s1, ep_s2 = 40, 30
    else:
        tr_cfgs, va_cfgs, col_steps = tr_all, va_all, 1440
        ep_s1, ep_s2 = 80, 60

    print(f"[Stage 0] Train configs: {len(tr_cfgs)} (clean + noisy) | Holdout (building_train_7): {len(va_cfgs)} | steps={col_steps}", flush=True)
    tasks: list[tuple[str, int, float, int]] = []
    for i, p in enumerate(tr_cfgs):
        tasks.append((str(p), col_steps, 0.0, args.seed + i))
        tasks.append((str(p), col_steps, 0.50, args.seed + 1000 + i))
    for i, p in enumerate(va_cfgs):
        tasks.append((str(p), col_steps, 0.0, args.seed + 2000 + i))

    t0 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    max_w = max(1, min(args.workers, 2))
    if max_w == 1:
        for tk in tasks:
            episodes.append(_collect_worker(tk))
    else:
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            for res in pool.map(_collect_worker, tasks):
                episodes.append(res)

    n_tr_ep = 2 * len(tr_cfgs)
    tr_eps = episodes[:n_tr_ep]
    va_eps = episodes[n_tr_ep:]
    print(f"[Stage 0 Done] Collected {len(tr_eps)} train + {len(va_eps)} holdout episodes in {time.perf_counter()-t0:.1f}s", flush=True)

    # ---------------- Stage 1: Train 3 World Models on GPU ----------------
    z_tr = _build_zone_dataset(tr_eps, device)
    z_va = _build_zone_dataset(va_eps, device)
    zone_wm = ZoneWorldModelTorch().to(device)
    opt_z = torch.optim.AdamW(zone_wm.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(ep_s1):
        perm = torch.randperm(z_tr[0].shape[0], device=device)
        for i in range(0, z_tr[0].shape[0], 2048):
            idx = perm[i : i + 2048]
            opt_z.zero_grad()
            loss = F.huber_loss(zone_wm(z_tr[0][idx], z_tr[1][idx]), z_tr[2][idx], delta=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(zone_wm.parameters(), 2.0)
            opt_z.step()
    with torch.no_grad():
        z_va_rmse = float(torch.sqrt(torch.mean((zone_wm(z_va[0], z_va[1]) - z_va[2]) ** 2)).item())
        z_base_rmse = float(torch.sqrt(torch.mean(z_va[2] ** 2)).item())

    b_tr = _build_boiler_dataset(tr_eps, device)
    b_va = _build_boiler_dataset(va_eps, device)
    boiler_wm = BoilerWorldModelTorch().to(device)
    opt_b = torch.optim.AdamW(boiler_wm.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(ep_s1):
        perm = torch.randperm(b_tr[0].shape[0], device=device)
        for i in range(0, b_tr[0].shape[0], 512):
            idx = perm[i : i + 512]
            opt_b.zero_grad()
            tw_p, _ = boiler_wm(b_tr[0][idx], b_tr[1][idx], b_tr[2][idx], b_tr[3][idx], b_tr[4][idx])
            loss = F.huber_loss(tw_p, b_tr[5][idx], delta=0.25)
            loss.backward()
            opt_b.step()
    with torch.no_grad():
        tw_p_va, _ = boiler_wm(b_va[0], b_va[1], b_va[2], b_va[3], b_va[4])
        b_va_rmse = float(torch.sqrt(torch.mean((tw_p_va - b_va[5]) ** 2)).item())

    e_tr = _build_energy_dataset(tr_eps, device)
    e_va = _build_energy_dataset(va_eps, device)
    energy_wm = BuildingEnergyWorldModelTorch().to(device)
    opt_e = torch.optim.AdamW(energy_wm.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(ep_s1):
        perm = torch.randperm(e_tr[0].shape[0], device=device)
        for i in range(0, e_tr[0].shape[0], 1024):
            idx = perm[i : i + 1024]
            opt_e.zero_grad()
            loss = F.huber_loss(energy_wm(e_tr[0][idx], e_tr[1][idx]), e_tr[2][idx], delta=0.01)
            loss.backward()
            opt_e.step()
    with torch.no_grad():
        e_va_mae = float(torch.mean(torch.abs(energy_wm(e_va[0], e_va[1]) - e_va[2])).item())
        e_base_mae = float(torch.mean(torch.abs(e_va[0] - e_va[2])).item())

    print(
        f"[Stage 1 Done] Zone RMSE: {z_base_rmse:.4f} -> {z_va_rmse:.4f} K | "
        f"Boiler RMSE: {b_va_rmse:.4f} K | Energy MAE: {e_base_mae:.5f} -> {e_va_mae:.5f}",
        flush=True,
    )

    # ---------------- Stage 2: Differentiable Policy Training ----------------
    for mod in (zone_wm, boiler_wm, energy_wm):
        mod.eval()
        for par in mod.parameters():
            par.requires_grad_(False)

    ahu_head = ResidualHeadTorch(AHU_FEAT_DIM, AHU_HID_DIM, AHU_SCALES, args.seed).to(device)
    pre_head = ResidualHeadTorch(PRECOND_FEAT_DIM, PRECOND_HID_DIM, PRECOND_SCALES, args.seed + 1).to(device)
    blr_head = ResidualHeadTorch(BOILER_FEAT_DIM, BOILER_HID_DIM, BOILER_SCALES, args.seed + 2).to(device)

    wins_tr = _sample_windows(tr_eps, horizon=HORIZON, stride=4 if args.mode == "full" else 2)
    wins_va = _sample_windows(va_eps, horizon=HORIZON, stride=6)
    va_batch = _collate_windows(wins_va, np.arange(len(wins_va)), device)

    pol_params = list(ahu_head.parameters()) + list(pre_head.parameters()) + list(blr_head.parameters())
    opt_p = torch.optim.AdamW(pol_params, lr=1.5e-3, weight_decay=1e-5)
    with torch.no_grad():
        best_va_roll = float(_rollout_differentiable_policy(va_batch, zone_wm, boiler_wm, energy_wm, ahu_head, pre_head, blr_head).item())
    best_dicts = {
        "ahu": ahu_head.export_numpy_dict(),
        "pre": pre_head.export_numpy_dict(),
        "blr": blr_head.export_numpy_dict(),
    }

    n_w = len(wins_tr)
    for ep in range(1, ep_s2 + 1):
        perm = np.random.permutation(n_w)
        for i in range(0, n_w, 128):
            b = _collate_windows(wins_tr, perm[i : i + 128], device)
            opt_p.zero_grad()
            loss = _rollout_differentiable_policy(b, zone_wm, boiler_wm, energy_wm, ahu_head, pre_head, blr_head)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol_params, 1.0)
            opt_p.step()
        if ep % max(1, ep_s2 // 5) == 0 or ep == ep_s2:
            with torch.no_grad():
                vl = float(_rollout_differentiable_policy(va_batch, zone_wm, boiler_wm, energy_wm, ahu_head, pre_head, blr_head).item())
            if vl < best_va_roll - 1e-6:
                best_va_roll = vl
                best_dicts = {
                    "ahu": ahu_head.export_numpy_dict(),
                    "pre": pre_head.export_numpy_dict(),
                    "blr": blr_head.export_numpy_dict(),
                }
    print(f"[Stage 2 Done] Best Holdout Diff-Rollout Loss: {best_va_roll:.6f}", flush=True)

    # ---------------- Stage 3: Real-Simulator Holdout Gate Calibration ----------------
    eval_steps = min(col_steps, 1440)
    base_mean, base_per = _eval_real_sim(va_cfgs, None, eval_steps)
    print(f"[Stage 3] Real Simulator v10 Baseline Holdout Mean: {base_mean:.6f} ({base_per})", flush=True)

    gates = {"alpha_ahu": 0.0, "alpha_precond": 0.0, "alpha_boiler": 0.0}
    cand_art = {
        "schema_version": "v11_world_model_1.0",
        "source": f"pytorch_{device.type}_{args.mode}",
        "ahu_head": best_dicts["ahu"],
        "precond_head": best_dicts["pre"],
        "boiler_head": best_dicts["blr"],
        **gates,
    }
    best_real = base_mean
    for gate_key in ("alpha_ahu", "alpha_precond", "alpha_boiler"):
        best_a = 0.0
        for a in (0.5, 1.0, 1.25):
            trial = {**cand_art, **gates, gate_key: a}
            m_score, _ = _eval_real_sim(va_cfgs, trial, eval_steps)
            if m_score < best_real - 1e-5:
                best_real = m_score
                best_a = a
        gates[gate_key] = best_a
        cand_art[gate_key] = best_a
        print(f"  Calibrated {gate_key}={best_a} -> holdout_mean={best_real:.6f}", flush=True)

    final_mean, final_per = _eval_real_sim(va_cfgs, cand_art, eval_steps) if any(v > 0 for v in gates.values()) else (base_mean, base_per)
    cand_art["metrics"] = {
        "stage1_zone_rmse_base": z_base_rmse,
        "stage1_zone_rmse_wm": z_va_rmse,
        "stage1_boiler_rmse": b_va_rmse,
        "stage1_energy_mae_base": e_base_mae,
        "stage1_energy_mae_wm": e_va_mae,
        "stage2_best_rollout_loss": best_va_roll,
        "holdout_v10_mean": base_mean,
        "holdout_v11_mean": final_mean,
        "holdout_v10_per_scenario": base_per,
        "holdout_v11_per_scenario": final_per,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_path = out_dir / "trained_artifacts_v11_world_model.json"
    art_path.write_text(json.dumps(cand_art, indent=2), encoding="utf-8")
    print(f"[SAVED] {art_path} | gates={gates} | v10={base_mean:.6f} -> v11={final_mean:.6f}", flush=True)

    if args.build_submit_script:
        subprocess.run(
            [
                sys.executable,
                args.build_submit_script,
                "--weights",
                str(art_path),
                "--out-dir",
                str(out_dir),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
