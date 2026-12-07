"""Mô hình thế giới phần dư 1-bước thuần NumPy (`v16_adaptive_gnn_mpc`).

Kiến trúc khớp 100% với mạng PyTorch trong `experiments/train_v16_adaptive_gnn_mpc.py`:
- `SpatialResidualWM1Step` (`16 -> 24 (tanh) -> 12 (tanh) -> 1 (tanh * 0.35)`):
  dự đoán phần dư nhiệt độ 1-bước `[K]` trên nền `Kalman-6` bằng đúng 16 đặc trưng
  bất biến quy mô tòa nhà (`build_wm16_zone_features`).
- Khởi tạo lớp cuối = `0.0` (`W3=0, b3=0`) để mặc định trả về `0.0 K` chính xác.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

WM16_IN_DIM = 16
WM16_HID1 = 24
WM16_HID2 = 12
WM16_OUT_SCALE = 0.35


def _clip(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def build_wm16_zone_features(
    zones: Sequence[Any],
    t_obs_map: Mapping[str, float],
    z_states: Sequence[tuple[float, float, float, float]],
    z_nbr_list: Sequence[float],
    t_out: float,
    cm_f: float,
    hour: float,
    t_mid: float,
    last_innovs: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Xây ma trận đặc trưng `(N_a, 16)` giống hệt giữa inference online và huấn luyện."""
    n_a = len(zones)
    x_mat = np.empty((n_a, WM16_IN_DIM), dtype=np.float64)
    ang = 2.0 * math.pi * (float(hour) / 24.0)
    sin_h = math.sin(ang)
    cos_h = math.cos(ang)

    for zi, (z, st, t_nbr) in enumerate(zip(zones, z_states, z_nbr_list)):
        t_obs = float(t_obs_map[z.vav_id])
        _, t_wall_k, t_slab_k, _ = st
        th = z.theta
        ca1, t_sa1, q_rh1, on1 = z.u_prev1
        q_prev1_kw = ((ca1 * (t_sa1 - t_obs) + q_rh1) / 1000.0) if on1 else 0.0
        innov_p = 0.0 if last_innovs is None else float(last_innovs.get(z.vav_id, 0.0))

        x_mat[zi] = [
            _clip((t_obs - t_mid) / 4.0, -3.0, 3.0),
            _clip((t_wall_k - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_slab_k - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_nbr - t_obs) / 4.0, -3.0, 3.0),
            _clip((t_out - t_obs) / 20.0, -2.5, 2.5),
            float(cm_f),
            sin_h,
            cos_h,
            _clip(float(getattr(z, "ext_wall_ratio", 0.4)), 0.0, 1.0),
            math.log(max(float(getattr(z, "area_m2", 25.0)), 1.0)) / 4.0,
            _clip(float(getattr(z, "nbr_degree", 0)) / 6.0, 0.0, 2.0),
            min(max(float(th[0]), 0.0), 2.5),
            min(max(float(th[3]) * 20.0, 0.0), 3.0),
            min(max(float(th[5]), 0.0), 1.0),
            _clip(q_prev1_kw / 5.0, -3.0, 3.0),
            _clip(innov_p / 1.0, -2.0, 2.0),
        ]
    return x_mat


class SpatialResidualWM1Step:
    """MLP 3 lớp thuần NumPy `16 -> 24 -> 12 -> 1` dự đoán phần dư 1-bước `[K]`."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 801) -> None:
        w = weights or self.init_zero(seed=seed)
        self.W1 = np.asarray(w["W1"], dtype=np.float64).reshape(WM16_IN_DIM, WM16_HID1)
        self.b1 = np.asarray(w["b1"], dtype=np.float64).reshape(WM16_HID1)
        self.W2 = np.asarray(w["W2"], dtype=np.float64).reshape(WM16_HID1, WM16_HID2)
        self.b2 = np.asarray(w["b2"], dtype=np.float64).reshape(WM16_HID2)
        self.W3 = np.asarray(w["W3"], dtype=np.float64).reshape(WM16_HID2, 1)
        self.b3 = np.asarray(w["b3"], dtype=np.float64).reshape(1)
        self.is_zero = (
            float(np.max(np.abs(self.W3))) == 0.0 and float(np.max(np.abs(self.b3))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 801) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.20, size=(WM16_IN_DIM, WM16_HID1)).tolist(),
            "b1": np.zeros(WM16_HID1, dtype=np.float64).tolist(),
            "W2": rng.normal(0.0, 0.22, size=(WM16_HID1, WM16_HID2)).tolist(),
            "b2": np.zeros(WM16_HID2, dtype=np.float64).tolist(),
            "W3": np.zeros((WM16_HID2, 1), dtype=np.float64).tolist(),
            "b3": np.zeros(1, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SpatialResidualWM1Step":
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
        """Trả về vector `(N,)` phần dư nhiệt độ 1-bước `[K]`."""
        n_rows = int(x_mat.shape[0])
        if n_rows == 0 or self.is_zero:
            return np.zeros(n_rows, dtype=np.float64)
        h1 = np.tanh(x_mat @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3)[:, 0] * WM16_OUT_SCALE
