"""Đầu điều khiển năng lượng Heterogeneous GNN + RL-MPC 4 khí hậu (`v14_rl_energy_mpc`, thuần NumPy).

Kiến trúc `EnergyControlGNNHead` gồm 3 đầu chuyên biệt khởi tạo lớp cuối bằng `0.0`
(khi trọng số = 0 suy biến chính xác `diff = 0.0 / 0`):
1. `precond_zone_head` (`20 -> 10 -> 1`): nhận `[h_z(8), m_nbr_z(8), precond_ctx(4)]`
   trả về log-scale tốc độ gia nhiệt precond từng vùng `u_z ∈ [-0.45, +0.45]`.
2. `heat_zone_head` (`20 -> 10 -> 1`): nhận `[h_z(8), m_nbr_z(8), h_mean[:4]]` trong giờ
   có người trả về chỉnh biên sưởi `d_lo_z ∈ [-0.14, +0.10] K`.
3. `plant_head` (`10 -> 10 -> 2`): nhận vector trạng thái nhà máy 10 chiều trả về
   `(d_precond_lag ∈ [-0.04, +0.05] hr, d_hrem_mult ∈ [-0.35, +0.35])`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..v13_gnn_rl_mpc.models import PLANT_IN_DIM, ZONE_HEAD_IN_DIM, _MLP


class EnergyControlGNNHead:
    """Bộ 3 đầu RL-MPC thuần NumPy tối ưu 99% Energy + Carbon trên 4 khí hậu."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        w = weights or {}
        self.precond_zone_head = _MLP(ZONE_HEAD_IN_DIM, 10, 1, weights=w.get("precond_zone_head"), seed=511)
        self.heat_zone_head = _MLP(ZONE_HEAD_IN_DIM, 10, 1, weights=w.get("heat_zone_head"), seed=522)
        self.plant_head = _MLP(PLANT_IN_DIM, 10, 2, weights=w.get("plant_head"), seed=533)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "EnergyControlGNNHead":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "precond_zone_head": self.precond_zone_head.to_dict(),
            "heat_zone_head": self.heat_zone_head.to_dict(),
            "plant_head": self.plant_head.to_dict(),
        }

    def predict_precond_zones(
        self, h_ahu: np.ndarray, m_nbr_ahu: np.ndarray, precond_ctx: Sequence[float]
    ) -> np.ndarray:
        """Trả về vector `u_z ∈ [-0.45, +0.45]` điều biến `exp(alpha * u_z)` tốc độ gia nhiệt precond."""
        n_z = h_ahu.shape[0]
        if self.precond_zone_head.is_zero or n_z == 0:
            return np.zeros(n_z, dtype=np.float64)
        ctx = np.asarray(precond_ctx, dtype=np.float64).reshape(1, 4)
        z_in = np.concatenate([h_ahu, m_nbr_ahu, np.broadcast_to(ctx, (n_z, 4))], axis=1)
        return np.tanh(self.precond_zone_head.forward_raw(z_in)[:, 0]) * 0.45

    def predict_heat_zones(self, h_ahu: np.ndarray, m_nbr_ahu: np.ndarray) -> np.ndarray:
        """Trả về chỉnh biên sưởi `d_lo_z ∈ [-0.14, +0.10] K` khi có người."""
        n_z = h_ahu.shape[0]
        if self.heat_zone_head.is_zero or n_z == 0:
            return np.zeros(n_z, dtype=np.float64)
        h_mean = np.mean(h_ahu, axis=0)[:4].reshape(1, 4)
        z_in = np.concatenate([h_ahu, m_nbr_ahu, np.broadcast_to(h_mean, (n_z, 4))], axis=1)
        raw = np.tanh(self.heat_zone_head.forward_raw(z_in)[:, 0])
        return np.where(raw >= 0.0, raw * 0.10, raw * 0.14)

    def predict_plant(self, plant_feat: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_precond_lag ∈ [-0.04, +0.05] hr, d_hrem_mult ∈ [-0.35, +0.35])`."""
        if self.plant_head.is_zero:
            return 0.0, 0.0
        raw = np.tanh(self.plant_head.forward_raw(plant_feat))
        d_lag = float(raw[0]) * (0.05 if raw[0] >= 0.0 else 0.04)
        d_hrem = float(raw[1]) * 0.35
        return d_lag, d_hrem

    def get_flat(self, include_l1: bool = False) -> np.ndarray:
        return np.concatenate(
            [
                self.precond_zone_head.get_flat(include_l1=include_l1),
                self.heat_zone_head.get_flat(include_l1=include_l1),
                self.plant_head.get_flat(include_l1=include_l1),
            ]
        )

    def set_flat(self, vec: np.ndarray, include_l1: bool = False) -> None:
        v = np.asarray(vec, dtype=np.float64)
        idx = 0
        for head in (self.precond_zone_head, self.heat_zone_head, self.plant_head):
            n = head.n_trainable(train_encoder=include_l1)
            head.set_flat(v[idx : idx + n], include_l1=include_l1)
            idx += n
        assert idx == v.size, f"Expected vector length {idx}, got {v.size}"
