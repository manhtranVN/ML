"""Mô hình thế giới phần dư đồ thị & 4 đầu điều khiển GNN-RL thuần NumPy (`v15_world_mpc`).

Thiết kế đồng nhất 100% toán học với lớp PyTorch GPU trong `kaggle/train_v15_world_mpc.py`:
- `GraphResidualWorldModel` (`18 -> 32 (tanh) -> 16 (tanh) -> 2 (tanh * [0.50, 1.50])`):
  học trực tiếp phần dư động lực phi tuyến đa bước `[delta_1step, delta_6step]` mà Kalman-6 bỏ sót.
- `GNNWorldMPCPolicy`: 4 đầu GNN + World-Model khởi tạo lớp cuối bằng `0.0`:
  1. `zone_margin_head` (`24 -> 16 -> 2`): `[d_t_lo, d_t_hi] ∈ [-0.40, +0.40] K`
  2. `precond_head` (`24 -> 16 -> 1`): hệ số log-an toàn precond từng vùng `∈ [-0.60, +0.60]`
  3. `ahu_eco_head` (`16 -> 12 -> 2`): `[d_eco_mult, d_kkt_mult] ∈ [-0.80, +0.80]`
  4. `plant_head` (`14 -> 12 -> 2`): `[d_hrem_mult ∈ [-0.50, 0.50], d_precond_tw_k ∈ [-8.0, 8.0]]`
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..v13_gnn_rl_mpc.models import _MLP

WM_IN_DIM = 18
WM_HID1 = 32
WM_HID2 = 16
WM_OUT_DIM = 2
WM_SCALES = np.array([0.50, 1.50], dtype=np.float64)

GNN_ZONE_IN = 24
GNN_ZONE_HID = 16
GNN_PRE_HID = 16
GNN_ECO_IN = 16
GNN_ECO_HID = 12
GNN_PLANT_IN = 14
GNN_PLANT_HID = 12

ZONE_MARGIN_SCALES = np.array([0.40, 0.40], dtype=np.float64)
PRECOND_SCALE = 0.60
ECO_SCALES = np.array([0.80, 0.80], dtype=np.float64)
PLANT_SCALES = np.array([0.50, 8.0], dtype=np.float64)


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class GraphResidualWorldModel:
    """MLP 3 lớp thuần NumPy `18 -> 32 -> 16 -> 2` dự đoán sai số `[1-bước, 6-bước]` của Kalman-6."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 701) -> None:
        w = weights or self.init_zero(seed=seed)
        self.W1 = np.asarray(w["W1"], dtype=np.float64).reshape(WM_IN_DIM, WM_HID1)
        self.b1 = np.asarray(w["b1"], dtype=np.float64).reshape(WM_HID1)
        self.W2 = np.asarray(w["W2"], dtype=np.float64).reshape(WM_HID1, WM_HID2)
        self.b2 = np.asarray(w["b2"], dtype=np.float64).reshape(WM_HID2)
        self.W3 = np.asarray(w["W3"], dtype=np.float64).reshape(WM_HID2, WM_OUT_DIM)
        self.b3 = np.asarray(w["b3"], dtype=np.float64).reshape(WM_OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W3))) == 0.0 and float(np.max(np.abs(self.b3))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 701) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.18, size=(WM_IN_DIM, WM_HID1)).tolist(),
            "b1": np.zeros(WM_HID1, dtype=np.float64).tolist(),
            "W2": rng.normal(0.0, 0.22, size=(WM_HID1, WM_HID2)).tolist(),
            "b2": np.zeros(WM_HID2, dtype=np.float64).tolist(),
            "W3": np.zeros((WM_HID2, WM_OUT_DIM), dtype=np.float64).tolist(),
            "b3": np.zeros(WM_OUT_DIM, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "GraphResidualWorldModel":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "W3": self.W3.tolist(),
            "b3": self.b3.tolist(),
        }

    def predict_batch(self, x_mat: np.ndarray) -> np.ndarray:
        """Dự đoán hàng loạt `(N, 2) = [delta_1step, delta_6step]` theo đơn vị Kelvin."""
        n_rows = int(x_mat.shape[0])
        if n_rows == 0 or self.is_zero:
            return np.zeros((n_rows, WM_OUT_DIM), dtype=np.float64)
        h1 = np.tanh(x_mat @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3) * WM_SCALES


class GNNWorldMPCPolicy:
    """Bộ 4 đầu GNN + World-Model thuần NumPy khởi tạo lớp cuối = `0.0`."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        w = weights or {}
        self.zone_margin_head = _MLP(
            GNN_ZONE_IN, GNN_ZONE_HID, 2, weights=w.get("zone_margin_head"), seed=711
        )
        self.precond_head = _MLP(
            GNN_ZONE_IN, GNN_PRE_HID, 1, weights=w.get("precond_head"), seed=722
        )
        self.ahu_eco_head = _MLP(
            GNN_ECO_IN, GNN_ECO_HID, 2, weights=w.get("ahu_eco_head"), seed=733
        )
        self.plant_head = _MLP(
            GNN_PLANT_IN, GNN_PLANT_HID, 2, weights=w.get("plant_head"), seed=744
        )
        self._heads = (
            self.zone_margin_head,
            self.precond_head,
            self.ahu_eco_head,
            self.plant_head,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "GNNWorldMPCPolicy":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_margin_head": self.zone_margin_head.to_dict(),
            "precond_head": self.precond_head.to_dict(),
            "ahu_eco_head": self.ahu_eco_head.to_dict(),
            "plant_head": self.plant_head.to_dict(),
        }

    def predict_zone_margins(
        self, h_ahu: np.ndarray, m_nbr: np.ndarray, wm_ctx: np.ndarray
    ) -> np.ndarray:
        """Trả về `(N, 2) = [d_t_lo, d_t_hi]` theo K cho từng vùng của một AHU."""
        n_z = int(h_ahu.shape[0])
        if n_z == 0 or self.zone_margin_head.is_zero:
            return np.zeros((n_z, 2), dtype=np.float64)
        x = np.concatenate([h_ahu, m_nbr, wm_ctx], axis=1)
        return np.tanh(self.zone_margin_head.forward_raw(x)) * ZONE_MARGIN_SCALES

    def predict_precond(
        self, h_ahu: np.ndarray, m_nbr: np.ndarray, wm_ctx: np.ndarray
    ) -> np.ndarray:
        """Trả về vector `(N,)` log-hệ số precond từng vùng `∈ [-0.60, +0.60]`."""
        n_z = int(h_ahu.shape[0])
        if n_z == 0 or self.precond_head.is_zero:
            return np.zeros(n_z, dtype=np.float64)
        x = np.concatenate([h_ahu, m_nbr, wm_ctx], axis=1)
        return np.tanh(self.precond_head.forward_raw(x)[:, 0]) * PRECOND_SCALE

    def predict_ahu_eco(self, x_eco: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_eco_mult, d_kkt_mult) ∈ [-0.80, +0.80]` cho AHU."""
        if self.ahu_eco_head.is_zero:
            return 0.0, 0.0
        out = np.tanh(self.ahu_eco_head.forward_raw(x_eco)) * ECO_SCALES
        return float(out[0]), float(out[1])

    def predict_plant(self, x_plant: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_hrem_mult ∈ [-0.50, 0.50], d_precond_tw_k ∈ [-8.0, 8.0])`."""
        if self.plant_head.is_zero:
            return 0.0, 0.0
        out = np.tanh(self.plant_head.forward_raw(x_plant)) * PLANT_SCALES
        return float(out[0]), float(out[1])

    def param_dim(self, include_l1: bool = False) -> int:
        return sum(h.n_trainable(train_encoder=include_l1) for h in self._heads)

    def get_flat(self, include_l1: bool = False) -> np.ndarray:
        return np.concatenate([h.get_flat(include_l1=include_l1) for h in self._heads])

    def set_flat(self, vec: np.ndarray, include_l1: bool = False) -> None:
        v = np.asarray(vec, dtype=np.float64)
        idx = 0
        for head in self._heads:
            n = head.n_trainable(train_encoder=include_l1)
            head.set_flat(v[idx : idx + n], include_l1=include_l1)
            idx += n
        assert idx == v.size, f"Expected flat vector length {idx}, got {v.size}"


def build_wm_zone_features(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    z_nbr_list: Sequence[float],
    t_out: float,
    d_oat_1h: float,
    d_oat_2h: float,
    t_mid: float,
    hour: float,
    cm_f: float,
    occ_frac: float,
    q_ctrl_kw_list: Sequence[float] | None = None,
) -> np.ndarray:
    """Tạo ma trận đặc trưng `(N, 18)` dùng chung cho suy luận & Stage 0/Stage 1."""
    n_z = len(zones)
    out = np.empty((n_z, WM_IN_DIM), dtype=np.float64)
    ang = 2.0 * math.pi * (hour / 24.0)
    sin_h = math.sin(ang)
    cos_h = math.cos(ang)
    do1 = _clip(d_oat_1h / 4.0, -2.0, 2.0)
    do2 = _clip(d_oat_2h / 6.0, -2.0, 2.0)
    for zi, (z, st, t_nbr) in enumerate(zip(zones, z_states, z_nbr_list)):
        t_hat, t_wall, t_slab, _ = st
        q_kw = float(q_ctrl_kw_list[zi]) if q_ctrl_kw_list is not None else 0.0
        th = z.theta
        out[zi] = (
            _clip((t_hat - t_mid) / 2.0, -3.0, 3.0),
            _clip((t_wall - t_hat) / 2.0, -3.0, 3.0),
            _clip((t_slab - t_hat) / 4.0, -3.0, 3.0),
            _clip((t_out - t_hat) / 20.0, -3.0, 3.0),
            _clip((t_nbr - t_hat) / 2.0, -3.0, 3.0),
            do1,
            do2,
            _clip(q_kw / 10.0, -3.0, 3.0),
            _clip(float(th[0]), 0.0, 2.5),
            _clip(float(th[1]), 0.0, 2.0),
            _clip(float(th[2]), 0.0, 1.0),
            _clip(float(th[3]) * 20.0, 0.0, 3.0),
            _clip(float(z.ext_wall_ratio), 0.0, 1.0),
            math.log(max(float(z.area_m2), 1.0)) / 4.0,
            sin_h,
            cos_h,
            cm_f,
            occ_frac,
        )
    return out


def build_wm_ctx_features(
    wm_preds: np.ndarray,
    t_hats: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    d_oat_2h: float,
    d_oat_6h: float,
    tou_now: float,
    tou_ahead: float,
) -> np.ndarray:
    """Tạo ngữ cảnh World-Model 8 chiều `(N, 8)` cho đầu GNN theo từng vùng."""
    n_z = len(t_hats)
    out = np.empty((n_z, 8), dtype=np.float64)
    do2 = _clip(d_oat_2h / 6.0, -2.0, 2.0)
    do6 = _clip(d_oat_6h / 8.0, -2.0, 2.0)
    tn = _clip(tou_now, -3.0, 3.0)
    ta = _clip(tou_ahead, -3.0, 3.0)
    for zi in range(n_z):
        out[zi] = (
            float(wm_preds[zi, 0]),
            float(wm_preds[zi, 1]) * 0.5,
            _clip((t_hats[zi] - t_lo_list[zi]) / 2.0, -3.0, 3.0),
            _clip((t_hi_list[zi] - t_hats[zi]) / 2.0, -3.0, 3.0),
            do2,
            do6,
            tn,
            ta,
        )
    return out


def build_ahu_eco_features(
    t_out: float,
    d_oat_2h: float,
    t_w_sensor: float,
    mean_t_hat: float,
    min_margin: float,
    mean_abs_q_kw: float,
    idle_flow_frac: float,
    heat_frac: float,
    cool_frac: float,
    j_prod_norm: float,
    c_ahu_norm: float,
    hrem_norm: float,
    occ_frac: float,
    tou_now: float,
    tou_ahead: float,
    regime_id: float,
) -> np.ndarray:
    """Vector ngữ cảnh kinh tế AHU 16 chiều cho `ahu_eco_head`."""
    return np.array(
        [
            _clip((t_out - 285.0) / 15.0, -2.5, 2.5),
            _clip(d_oat_2h / 6.0, -2.0, 2.0),
            _clip((t_w_sensor - 325.0) / 20.0, -2.0, 2.0),
            _clip((mean_t_hat - 295.0) / 5.0, -2.5, 2.5),
            _clip(min_margin / 2.0, -2.0, 2.0),
            _clip(mean_abs_q_kw / 10.0, 0.0, 3.0),
            _clip(idle_flow_frac, 0.0, 1.0),
            _clip(heat_frac, 0.0, 1.0),
            _clip(cool_frac, 0.0, 1.0),
            _clip(j_prod_norm, 0.0, 3.0),
            _clip(c_ahu_norm, 0.0, 3.0),
            _clip(hrem_norm, 0.0, 1.0),
            _clip(occ_frac, 0.0, 1.0),
            _clip(tou_now, -3.0, 3.0),
            _clip(tou_ahead, -3.0, 3.0),
            regime_id,
        ],
        dtype=np.float64,
    )


def build_plant_features(
    d_oat_1h: float,
    d_oat_2h: float,
    d_oat_6h: float,
    mean_oat: float,
    t_w_sensor: float,
    hrem_raw: float,
    occ_frac: float,
    has_boiler_tank: bool | None,
    any_heat: bool,
    mean_q_rh_kw: float,
    max_heat_err: float,
    tou_now: float,
    tou_ahead: float,
    regime_id: float,
) -> np.ndarray:
    """Vector trạng thái nhà máy 14 chiều cho `plant_head`."""
    return np.array(
        [
            _clip(d_oat_1h / 4.0, -2.0, 2.0),
            _clip(d_oat_2h / 6.0, -2.0, 2.0),
            _clip(d_oat_6h / 8.0, -2.0, 2.0),
            _clip((mean_oat - 280.0) / 15.0, -2.5, 2.5),
            _clip((t_w_sensor - 325.0) / 20.0, -2.0, 2.0),
            min(max(hrem_raw, 0.0) / 12.0, 1.0),
            _clip(occ_frac, 0.0, 1.0),
            1.0 if has_boiler_tank is True else 0.0,
            1.0 if any_heat else 0.0,
            _clip(mean_q_rh_kw / 50.0, 0.0, 3.0),
            _clip(max_heat_err / 2.0, 0.0, 3.0),
            _clip(tou_now, -3.0, 3.0),
            _clip(tou_ahead, -3.0, 3.0),
            regime_id,
        ],
        dtype=np.float64,
    )
