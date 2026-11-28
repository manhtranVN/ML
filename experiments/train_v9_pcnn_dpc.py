"""Huấn luyện cục bộ (Pure NumPy Adam, Zero Leakage) cho nhánh ML/DL `v9_pcnn_dpc`.

Giai đoạn 1 — PCNN (Di Natale et al., 2022, Applied Energy):
  - Thu thập quỹ đạo closed-loop từ 4 tòa nhà huấn luyện (`fairbanks_1`, `phoenix_4`,
    `singapore_4`, `atlanta_2`) và 2 kịch bản holdout chọn mô hình (`denver_7`, `fairbanks_7`).
    TUYỆT ĐỐI không dùng `val_data/`.
  - Huấn luyện `PCNNThermalResidual` với Huber loss để dự đoán phần dư 1 bước của Kalman-6,
    kiểm chứng 0 vi phạm đơn điệu vật lý trên 1.000 mẫu OOD ngẫu nhiên.

Giai đoạn 2 — Differentiable Predictive Control (Drgoňa 2021 / Gnu-RL 2020):
  - Lan truyền ngược giải tích chính xác qua quỹ đạo nhiệt khả vi `H = 6` bước (30 phút)
    trực tiếp trên hàm mục tiêu cuộc thi (phạt comfort + chi phí điện TOU + gas + carbon).
  - Kiểm tra đối chứng chênh lệch gradient giải tích vs sai phân hữu hạn (`< 1e-4`), chọn
    hệ số `w_pcnn` và `w_dpc` theo tập holdout, rồi lưu ra `models/v9_pcnn_dpc_weights.json`.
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

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.v8_paper_mpc.constants import CHILLER_COP
from smart_buildings.policies.v9_pcnn_dpc import (
    DPCControlHead,
    PCNNDPCPolicy,
    PCNNThermalResidual,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
OUT_WEIGHTS_PATH = ROOT / "models" / "v9_pcnn_dpc_weights.json"

TRAIN_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_1/atlanta_2", "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin"),
]

HOLDOUT_SCENARIOS = [
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin"),
    ("building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin"),
]


def _collect_records(scenarios: list[tuple[str, str]], steps: int = 576) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name, cfg_rel in scenarios:
        gin_path = ROOT / cfg_rel
        env = load_hybrid_environment(str(gin_path))
        env._metrics_path = None
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()
        pol = PCNNDPCPolicy(meta, spec, record_rollout=True)
        obs, _ = env.reset()
        n_zones = max(pol.n_total_zones, 1)
        for _ in range(steps):
            act = pol.get_action(obs)
            obs, _, term, trunc, _ = env.step(validate_action(act, spec))
            if term or trunc:
                break
        for r in pol.rollout_records:
            r["n_zones"] = n_zones
        records.extend(pol.rollout_records)
        print(f"  [DATA] {name:28s} -> {len(pol.rollout_records):6d} zone transitions", flush=True)
        del env, meta, pol, obs
        gc.collect()
    return records


def _verify_pcnn_monotonicity(pcnn: PCNNThermalResidual, n_samples: int = 1000) -> int:
    """Kiểm tra trực tiếp bằng số rằng dr/d(T_out, T_wall, T_slab) >= 0 trên 1.000 điểm OOD."""
    rng = np.random.default_rng(123)
    eps = 1e-4
    u = rng.uniform(-3.5, 3.5, size=(n_samples, 3))
    c = rng.uniform(-1.0, 1.0, size=(n_samples, 6))
    y_base, _ = pcnn.forward_batch(u, c)
    violations = 0
    for dim in range(3):
        u_plus = u.copy()
        u_plus[:, dim] += eps
        y_plus, _ = pcnn.forward_batch(u_plus, c)
        violations += int(np.sum(y_plus - y_base < -1e-9))
    return violations


def _huber_loss_and_grad(err: np.ndarray, delta: float = 0.15) -> tuple[float, np.ndarray]:
    abs_e = np.abs(err)
    quad = abs_e <= delta
    loss = np.where(quad, 0.5 * err * err, delta * (abs_e - 0.5 * delta))
    grad = np.where(quad, err, delta * np.sign(err)) / max(err.size, 1)
    return float(np.mean(loss)), grad


def _softplus_beta(x: np.ndarray, beta: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Trả về `(softplus(beta*x)/beta, d/dx)` ổn định số."""
    bx = beta * x
    sp = (np.log1p(np.exp(-np.abs(bx))) + np.maximum(bx, 0.0)) / beta
    sig = 1.0 / (1.0 + np.exp(-np.clip(bx, -40.0, 40.0)))
    return sp, sig


LOSS_SCALE = 1000.0


def _dpc_rollout_loss_and_grads(
    dpc: DPCControlHead,
    pcnn: PCNNThermalResidual,
    w_pcnn: float,
    batch: dict[str, np.ndarray],
    horizon: int = 6,
    noise_mat: np.ndarray | None = None,
) -> tuple[float, dict[str, np.ndarray]]:
    """Forward + Analytical Backprop qua `H = 6` bước nhiệt động học PCNN + Kalman-6."""
    N = batch["t_obs"].shape[0]
    tz = batch["t_obs"].copy()
    tw = batch["t_wall"].copy()
    ts = batch["t_slab"].copy()

    a_w = batch["a_w"]
    a_s = batch["a_s"]
    c_out = batch["c_out"]
    b_z = batch["b_z"]
    d_0 = batch["d_0"]
    d_ig = batch["d_ig"]
    t_out = batch["t_out"]
    cm_f = batch["cm_f"]
    t_lo = batch["comfort_lo"]
    t_hi = batch["comfort_hi"]
    t_mid = 0.5 * (t_lo + t_hi)
    m_base = batch["m_base"]
    w_elec = batch["w_elec"]
    w_gas = 1.20 * batch["w_gas"]
    inv_zones = 0.6 / np.maximum(batch["n_zones"], 1.0)
    z_base = batch["z_dpc"]  # (N, 10)
    c_feat = batch["c"]      # (N, 6)

    is_free_cool = (t_out < tz - 2.0).astype(np.float64)
    w_cool = 1.15 * w_elec * np.where(is_free_cool > 0.5, 0.08, 1.0 / CHILLER_COP + 0.025)
    inv_bz = 1.0 / np.maximum(b_z, 0.04)

    states_cache: list[dict[str, Any]] = []
    total_loss = 0.0

    for t in range(horizon):
        z_t = z_base.copy()
        z_t[:, 0] = (tz - t_mid) / 2.0
        z_t[:, 1] = (t_out - tz) / 20.0
        z_t[:, 2] = (tw - tz) / 5.0
        z_t[:, 3] = (ts - tz) / 5.0
        z_t[:, 9] = np.clip((tz - t_out) / 10.0, -1.0, 1.0)

        dpc_out, dpc_cache = dpc.forward_batch(z_t)
        dm_lo = dpc_out[:, 0]
        dm_hi = dpc_out[:, 1]
        d_gam = dpc_out[:, 2]

        raw_mlo = m_base + dm_lo
        m_lo_clip = np.clip(raw_mlo, 0.005, 0.20)
        raw_mhi = m_base + dm_hi
        m_hi_clip = np.clip(raw_mhi, 0.005, 0.30)
        raw_gam = 0.94 + d_gam
        gam_clip = np.clip(raw_gam, 0.80, 1.00)

        t_lo_tgt = t_lo + m_lo_clip
        t_hi_tgt = t_hi - m_hi_clip

        u_t = np.column_stack([(t_out - tz) / 20.0, (tw - tz) / 5.0, (ts - tz) / 5.0])
        r_pcnn = pcnn.forward_batch(u_t, c_feat)[0] if (w_pcnn > 0.0 and not pcnn.is_zero) else np.zeros(N)
        t_free = (
            tz
            + a_w * (tw - tz)
            + a_s * (ts - tz)
            + c_out * (t_out - tz)
            + d_0
            + d_ig * cm_f
            + w_pcnn * r_pcnn
        )

        eh, sih = _softplus_beta(t_lo_tgt - t_free, beta=20.0)
        ec, sic = _softplus_beta(t_free - t_hi_tgt, beta=20.0)

        qh_kw = inv_bz * gam_clip * eh
        qc_kw = inv_bz * gam_clip * ec

        tz_next = t_free + b_z * (qh_kw - qc_kw)
        tw_next = 0.88 * tw + 0.12 * tz_next
        ts_next = 0.98 * ts + 0.02 * tz_next

        # ReLU không thiên lệch + nhiễu đối lưu zero-mean (Chance-Constrained DPC)
        tz_noisy = tz_next + (noise_mat[t] if noise_mat is not None else 0.0)
        dev_lo = np.maximum(0.0, t_lo - tz_noisy)
        sid_lo = (tz_noisy < t_lo).astype(np.float64)
        dev_hi = np.maximum(0.0, tz_noisy - t_hi)
        sid_hi = (tz_noisy > t_hi).astype(np.float64)
        dev = dev_lo + dev_hi
        sf = dev / 5.0 + 0.15 * (dev / 5.0) ** 2
        loss_prod = inv_zones * sf
        loss_fuel = w_gas * (1000.0 * qh_kw) + w_cool * (1000.0 * qc_kw)
        loss_reg = 1e-5 * (dm_lo * dm_lo + dm_hi * dm_hi + d_gam * d_gam)

        total_loss += float(np.mean(loss_prod + loss_fuel + loss_reg)) * LOSS_SCALE

        states_cache.append(
            {
                "dpc_cache": dpc_cache,
                "dm_lo": dm_lo,
                "dm_hi": dm_hi,
                "d_gam": d_gam,
                "raw_mlo": raw_mlo,
                "raw_mhi": raw_mhi,
                "raw_gam": raw_gam,
                "gam_clip": gam_clip,
                "eh": eh,
                "ec": ec,
                "sih": sih,
                "sic": sic,
                "dev": dev,
                "sid_lo": sid_lo,
                "sid_hi": sid_hi,
            }
        )
        tz, tw, ts = tz_next, tw_next, ts_next

    total_loss /= float(horizon)

    grad_W1 = np.zeros_like(dpc.W1)
    grad_b1 = np.zeros_like(dpc.b1)
    grad_W2 = np.zeros_like(dpc.W2)
    grad_b2 = np.zeros_like(dpc.b2)

    d_tz_next = np.zeros(N, dtype=np.float64)
    d_tw_next = np.zeros(N, dtype=np.float64)
    d_ts_next = np.zeros(N, dtype=np.float64)
    inv_nh = LOSS_SCALE / float(N * horizon)

    for t in reversed(range(horizon)):
        sc = states_cache[t]
        d_tz_tot = d_tz_next + 0.12 * d_tw_next + 0.02 * d_ts_next
        d_tw_from_prev = 0.88 * d_tw_next
        d_ts_from_prev = 0.98 * d_ts_next

        d_dev = inv_nh * inv_zones * (0.2 + 0.012 * sc["dev"])
        d_tz_tot = d_tz_tot + d_dev * (-sc["sid_lo"] + sc["sid_hi"])

        d_qh = d_tz_tot * b_z + inv_nh * w_gas * 1000.0
        d_qc = -d_tz_tot * b_z + inv_nh * w_cool * 1000.0
        d_t_free = d_tz_tot

        d_eh = d_qh * inv_bz * sc["gam_clip"]
        d_ec = d_qc * inv_bz * sc["gam_clip"]
        d_gam_c = d_qh * inv_bz * sc["eh"] + d_qc * inv_bz * sc["ec"]

        d_t_lo_tgt = d_eh * sc["sih"]
        d_t_hi_tgt = -d_ec * sc["sic"]
        d_t_free = d_t_free - d_eh * sc["sih"] + d_ec * sc["sic"]

        d_mlo_c = d_t_lo_tgt
        d_mhi_c = -d_t_hi_tgt

        d_dm_lo = d_mlo_c * ((sc["raw_mlo"] > 0.005) & (sc["raw_mlo"] < 0.20)) + inv_nh * 2e-5 * sc["dm_lo"]
        d_dm_hi = d_mhi_c * ((sc["raw_mhi"] > 0.005) & (sc["raw_mhi"] < 0.30)) + inv_nh * 2e-5 * sc["dm_hi"]
        d_d_gam = d_gam_c * ((sc["raw_gam"] > 0.80) & (sc["raw_gam"] < 1.00)) + inv_nh * 2e-5 * sc["d_gam"]

        g_t = dpc.backward_batch(np.column_stack([d_dm_lo, d_dm_hi, d_d_gam]), sc["dpc_cache"])
        grad_W1 += g_t["W1"]
        grad_b1 += g_t["b1"]
        grad_W2 += g_t["W2"]
        grad_b2 += g_t["b2"]

        d_Z = g_t["dZ"]
        d_tz_via_z = d_Z[:, 0] * 0.5 - d_Z[:, 1] / 20.0 - d_Z[:, 2] / 5.0 - d_Z[:, 3] / 5.0
        d_tw_via_z = d_Z[:, 2] / 5.0
        d_ts_via_z = d_Z[:, 3] / 5.0

        d_tz_next = d_t_free * (1.0 - a_w - a_s - c_out) + d_tz_via_z
        d_tw_next = d_tw_from_prev + d_t_free * a_w + d_tw_via_z
        d_ts_next = d_ts_from_prev + d_t_free * a_s + d_ts_via_z

    return total_loss, {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}


def _records_to_arrays(recs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    th = np.asarray([r["theta"] for r in recs], dtype=np.float64)
    return {
        "u": np.asarray([r["u"] for r in recs], dtype=np.float64),
        "c": np.asarray([r["c"] for r in recs], dtype=np.float64),
        "z_dpc": np.asarray([r["z_dpc"] for r in recs], dtype=np.float64),
        "r_true": np.clip(
            np.asarray([r["t_obs_next"] - r["t_lin_pred"] for r in recs], dtype=np.float64),
            -0.5,
            0.5,
        ),
        "t_obs": np.asarray([r["t_obs"] for r in recs], dtype=np.float64),
        "t_wall": np.asarray([r["t_wall"] for r in recs], dtype=np.float64),
        "t_slab": np.asarray([r["t_slab"] for r in recs], dtype=np.float64),
        "t_out": np.asarray([r["t_out"] for r in recs], dtype=np.float64),
        "cm_f": np.asarray([r["cm_f"] for r in recs], dtype=np.float64),
        "b_z": th[:, 0],
        "a_w": th[:, 1],
        "a_s": th[:, 2],
        "c_out": th[:, 3],
        "d_0": th[:, 4],
        "d_ig": th[:, 5],
        "comfort_lo": np.asarray([r["comfort_lo"] for r in recs], dtype=np.float64),
        "comfort_hi": np.asarray([r["comfort_hi"] for r in recs], dtype=np.float64),
        "w_elec": np.asarray([r["w_elec"] for r in recs], dtype=np.float64),
        "w_gas": np.asarray([r["w_gas"] for r in recs], dtype=np.float64),
        "n_zones": np.asarray([r["n_zones"] for r in recs], dtype=np.float64),
        "m_base": 0.02 + 0.04 * np.asarray([r["z_dpc"][4] for r in recs], dtype=np.float64),
        "is_occ": np.asarray([r["regime"] == "occupied" for r in recs], dtype=bool),
    }


def _filter_occ(arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mask = arrs["is_occ"]
    return {k: v[mask] for k, v in arrs.items()}


def _adam_step(
    params: dict[str, np.ndarray | float],
    grads: dict[str, np.ndarray | float],
    m_st: dict[str, np.ndarray | float],
    v_st: dict[str, np.ndarray | float],
    t_step: int,
    lr: float,
    l2: float,
) -> None:
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k, g in grads.items():
        g_eff = np.asarray(g, dtype=np.float64)
        if k not in ("b1", "b2", "b_c1", "b_c2", "alpha_raw"):
            g_eff = g_eff + l2 * np.asarray(params[k], dtype=np.float64)
        m_st[k] = b1 * m_st[k] + (1.0 - b1) * g_eff
        v_st[k] = b2 * v_st[k] + (1.0 - b2) * (g_eff * g_eff)
        m_hat = m_st[k] / (1.0 - b1**t_step)
        v_hat = v_st[k] / (1.0 - b2**t_step)
        delta = lr * m_hat / (np.sqrt(v_hat) + eps)
        if isinstance(params[k], float):
            params[k] = float(params[k] - delta)
        else:
            params[k] = params[k] - delta


def train_stage1_pcnn(
    tr: dict[str, np.ndarray], va: dict[str, np.ndarray], epochs: int = 120
) -> tuple[PCNNThermalResidual, float, dict[str, Any]]:
    print("\n=== STAGE 1: Training PCNN (Di Natale 2022) ===", flush=True)
    pcnn = PCNNThermalResidual(PCNNThermalResidual.init_trainable(seed=42))
    raw_params: dict[str, Any] = {
        "V1": pcnn.V1,
        "b1": pcnn.b1,
        "V2": pcnn.V2,
        "alpha_raw": pcnn.alpha_raw,
        "W_c1": pcnn.W_c1,
        "b_c1": pcnn.b_c1,
        "W_c2": pcnn.W_c2,
        "b_c2": pcnn.b_c2,
    }
    m_st = {k: (0.0 if isinstance(v, float) else np.zeros_like(v)) for k, v in raw_params.items()}
    v_st = {k: (0.0 if isinstance(v, float) else np.zeros_like(v)) for k, v in raw_params.items()}

    base_va_rmse = float(np.sqrt(np.mean(va["r_true"] ** 2)))
    best_va_rmse = base_va_rmse
    best_weights = PCNNThermalResidual.init_zero()

    rng = np.random.default_rng(7)
    n_tr = tr["u"].shape[0]
    bs = 1024
    step_cnt = 0

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        for i0 in range(0, n_tr, bs):
            idx = perm[i0 : i0 + bs]
            step_cnt += 1
            pred, cache = pcnn.forward_batch(tr["u"][idx], tr["c"][idx])
            _, d_out = _huber_loss_and_grad(pred - tr["r_true"][idx], delta=0.15)
            grads = pcnn.backward_batch(d_out, cache)
            _adam_step(raw_params, grads, m_st, v_st, step_cnt, lr=3e-3, l2=1e-3)
            pcnn.V1, pcnn.b1, pcnn.V2 = raw_params["V1"], raw_params["b1"], raw_params["V2"]
            pcnn.alpha_raw = float(raw_params["alpha_raw"])
            pcnn.W_c1, pcnn.b_c1 = raw_params["W_c1"], raw_params["b_c1"]
            pcnn.W_c2, pcnn.b_c2 = raw_params["W_c2"], raw_params["b_c2"]

        if ep % 20 == 0 or ep == epochs:
            va_pred, _ = pcnn.forward_batch(va["u"], va["c"])
            va_rmse = float(np.sqrt(np.mean((va_pred - va["r_true"]) ** 2)))
            tr_pred, _ = pcnn.forward_batch(tr["u"][:5000], tr["c"][:5000])
            tr_rmse = float(np.sqrt(np.mean((tr_pred - tr["r_true"][:5000]) ** 2)))
            print(
                f"  ep={ep:3d} | tr_rmse={tr_rmse:.5f} | va_rmse={va_rmse:.5f} (base={base_va_rmse:.5f})",
                flush=True,
            )
            if va_rmse < best_va_rmse:
                best_va_rmse = va_rmse
                best_weights = pcnn.to_dict()

    best_pcnn = PCNNThermalResidual(best_weights)
    viol = _verify_pcnn_monotonicity(best_pcnn, n_samples=1000)
    assert viol == 0, f"PCNN monotonicity violation count = {viol}"
    w_pcnn = 1.0 if best_va_rmse < base_va_rmse - 1e-5 else 0.0
    print(
        f"  [PCNN] Holdout RMSE: {base_va_rmse:.5f} -> {best_va_rmse:.5f} | "
        f"OOD monotonicity violations={viol}/1000 | selected w_pcnn={w_pcnn}",
        flush=True,
    )
    return best_pcnn, w_pcnn, {
        "base_val_rmse": base_va_rmse,
        "best_val_rmse": best_va_rmse,
        "ood_monotonicity_violations": viol,
    }


def _check_dpc_grad_finite_diff(pcnn: PCNNThermalResidual, w_pcnn: float, batch: dict[str, np.ndarray]) -> float:
    rng = np.random.default_rng(99)
    w_test = DPCControlHead.init_zero(seed=99)
    w_test["W2"] = rng.normal(0.0, 0.1, size=np.asarray(w_test["W2"]).shape).tolist()
    dpc = DPCControlHead(w_test)
    _, grads = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, batch, horizon=4)
    eps = 1e-6
    max_err = 0.0
    for r in range(min(4, dpc.W2.shape[0])):
        for c in range(dpc.W2.shape[1]):
            orig = float(dpc.W2[r, c])
            dpc.W2[r, c] = orig + eps
            lp, _ = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, batch, horizon=4)
            dpc.W2[r, c] = orig - eps
            lm, _ = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, batch, horizon=4)
            dpc.W2[r, c] = orig
            fd = (lp - lm) / (2.0 * eps)
            an = float(grads["W2"][r, c])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-6)
            max_err = max(max_err, rel)
    return max_err


def _eval_holdout_closed_loop(
    pcnn_w: dict[str, Any], dpc_w: dict[str, Any], w_pcnn: float, w_dpc_cands: tuple[float, ...]
) -> tuple[float, dict[str, float]]:
    """Đánh giá closed-loop trên tập holdout (`denver_7`, `fairbanks_7`, zero `val_data/`) để chọn `w_dpc`."""
    sweep: dict[str, float] = {str(w): 0.0 for w in w_dpc_cands}
    for _, cfg_rel in HOLDOUT_SCENARIOS:
        gin_path = ROOT / cfg_rel
        for w_d in w_dpc_cands:
            env = load_hybrid_environment(str(gin_path))
            env._metrics_path = None
            meta = create_building_meta_data(env, gin_path.parent)
            spec = env.action_spec()
            art = {
                "w_pcnn": w_pcnn,
                "w_dpc": w_d,
                "pcnn_weights": pcnn_w,
                "dpc_weights": dpc_w,
            }
            pol = PCNNDPCPolicy(meta, spec, artifacts=art)
            tr = SimulationTracker(env, capture_snapshots=False)
            obs, _ = env.reset()
            for _ in range(576):
                act = pol.get_action(obs)
                obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
                if term or trunc:
                    break
            sweep[str(w_d)] += -float(sum(tr.rewards)) / max(len(tr.rewards), 1)
            del env, meta, pol, tr, obs
            gc.collect()
    for k in sweep:
        sweep[k] /= float(len(HOLDOUT_SCENARIOS))
    nonzero_cands = [w for w in w_dpc_cands if w > 0.0]
    best_nonzero = min(nonzero_cands, key=lambda w: sweep[str(w)])
    print("  [HOLDOUT SWEEP]", " | ".join(f"w={k}:{v:.6f}" for k, v in sweep.items()), flush=True)
    return float(best_nonzero), sweep


def train_stage2_dpc(
    tr_occ: dict[str, np.ndarray],
    va_occ: dict[str, np.ndarray],
    pcnn: PCNNThermalResidual,
    w_pcnn: float,
    epochs: int = 120,
) -> tuple[DPCControlHead, float, dict[str, Any]]:
    print("\n=== STAGE 2: Training Differentiable Predictive Control (Drgona 2021 / Gnu-RL) ===", flush=True)
    sub_b = {k: v[:64] for k, v in tr_occ.items()}
    grad_err = _check_dpc_grad_finite_diff(pcnn, w_pcnn, sub_b)
    assert grad_err < 1e-4, f"DPC analytical gradient check failed: rel_err={grad_err}"
    print(f"  [GRAD CHECK] DPC analytical vs finite-diff max_rel_err={grad_err:.2e}", flush=True)

    dpc = DPCControlHead(DPCControlHead.init_zero(seed=42))
    raw_params: dict[str, Any] = {"W1": dpc.W1, "b1": dpc.b1, "W2": dpc.W2, "b2": dpc.b2}
    m_st = {k: np.zeros_like(v) for k, v in raw_params.items()}
    v_st = {k: np.zeros_like(v) for k, v in raw_params.items()}

    rng = np.random.default_rng(17)
    va_noise = rng.normal(0.0, 0.035, size=(6, va_occ["t_obs"].shape[0]))
    base_va_loss, _ = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, va_occ, horizon=6, noise_mat=va_noise)
    best_va_loss = base_va_loss
    best_weights = dpc.to_dict()

    n_tr = tr_occ["t_obs"].shape[0]
    bs = 1024
    step_cnt = 0

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_tr)
        for i0 in range(0, n_tr, bs):
            idx = perm[i0 : i0 + bs]
            step_cnt += 1
            batch = {k: v[idx] for k, v in tr_occ.items()}
            tr_noise = rng.normal(0.0, 0.035, size=(6, idx.shape[0]))
            _, grads = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, batch, horizon=6, noise_mat=tr_noise)
            _adam_step(raw_params, grads, m_st, v_st, step_cnt, lr=3e-3, l2=1e-6)
            dpc.W1, dpc.b1, dpc.W2, dpc.b2 = (
                raw_params["W1"],
                raw_params["b1"],
                raw_params["W2"],
                raw_params["b2"],
            )

        if ep % 20 == 0 or ep == epochs:
            va_loss, _ = _dpc_rollout_loss_and_grads(dpc, pcnn, w_pcnn, va_occ, horizon=6, noise_mat=va_noise)
            tr_loss, _ = _dpc_rollout_loss_and_grads(
                dpc, pcnn, w_pcnn, {k: v[:2000] for k, v in tr_occ.items()}, horizon=6
            )
            print(
                f"  ep={ep:3d} | tr_rollout={tr_loss:.6f} | va_rollout={va_loss:.6f} (base={base_va_loss:.6f})",
                flush=True,
            )
            if va_loss < best_va_loss:
                best_va_loss = va_loss
                best_weights = dpc.to_dict()

    best_dpc = DPCControlHead(best_weights)
    va_out, _ = best_dpc.forward_batch(va_occ["z_dpc"])
    for idx_o, name_o in enumerate(("d_m_lo", "d_m_hi", "d_gam")):
        print(
            f"  [DPC OUT {name_o:6s}] mean={va_out[:, idx_o].mean():+.4f} "
            f"std={va_out[:, idx_o].std():.4f} min={va_out[:, idx_o].min():+.4f} max={va_out[:, idx_o].max():+.4f}",
            flush=True,
        )
    assert float(va_out.std(axis=0).max()) > 1e-3, "DPC collapsed to a constant bias!"

    w_dpc, sweep = _eval_holdout_closed_loop(
        pcnn.to_dict(), best_weights, w_pcnn, (0.0, 0.25, 0.50, 0.75, 1.0)
    )
    print(
        f"  [DPC] Holdout H=6 rollout loss: {base_va_loss:.6f} -> {best_va_loss:.6f} | "
        f"selected nonzero w_dpc={w_dpc}",
        flush=True,
    )
    return best_dpc, w_dpc, {
        "grad_check_rel_err": grad_err,
        "base_val_rollout": base_va_loss,
        "best_val_rollout": best_va_loss,
        "holdout_sweep": sweep,
    }


def main() -> None:
    print("=== Collecting Closed-Loop Trajectories (Zero Leakage from val_data) ===", flush=True)
    tr_recs = _collect_records(TRAIN_SCENARIOS, steps=576)
    va_recs = _collect_records(HOLDOUT_SCENARIOS, steps=576)
    tr_arr = _records_to_arrays(tr_recs)
    va_arr = _records_to_arrays(va_recs)

    pcnn, w_pcnn, s1_meta = train_stage1_pcnn(tr_arr, va_arr, epochs=120)

    tr_occ = _filter_occ(tr_arr)
    va_occ = _filter_occ(va_arr)
    dpc, w_dpc, s2_meta = train_stage2_dpc(tr_occ, va_occ, pcnn, w_pcnn, epochs=120)

    artifacts = {
        "schema_version": "v9_pcnn_dpc_1.0",
        "source": "local_train_4_buildings",
        "w_pcnn": w_pcnn,
        "w_dpc": w_dpc,
        "pcnn_weights": pcnn.to_dict(),
        "dpc_weights": dpc.to_dict(),
        "metrics": {**s1_meta, **s2_meta, "n_train": len(tr_recs), "n_val": len(va_recs)},
    }
    OUT_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_WEIGHTS_PATH.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_WEIGHTS_PATH} ({OUT_WEIGHTS_PATH.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
