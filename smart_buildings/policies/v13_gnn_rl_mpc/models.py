"""Kiến trúc Heterogeneous GNN + RL-MPC thuần NumPy (`v13_gnn_rl_mpc`).

Cơ sở khoa học:
- **HVAC-GRACE** (Berkes, Vakalis, Rolnick, Bengio, *ICML CO-BUILD*, 2025): mạng nơ-ron đồ thị
  dị chất bất biến cấu trúc tòa nhà (Zone<->Zone spatial diffusion + Zone->AHU pooling + Plant context),
  cho phép suy luận zero-shot sang các tòa nhà OOD có số vùng/số tầng/mặt bằng hoàn toàn khác.
- **RL-MPC** (Gros & Zanon, *IEEE TAC*, 2020, `arXiv:1904.04152`): các đầu ra điều khiển
  gọn nhẹ (`EcoSwitchHead`, `ZoneTargetGNNHead`, `PlantForecastHead`) được tối ưu vòng kín
  trực tiếp trên hàm mục tiêu kinh tế + phát thải carbon thay vì dự đoán gián tiếp.

Tất cả các đầu ra đều khởi tạo tại `0.0` (khi trọng số lớp cuối = 0), suy biến an toàn 100%
về `v12_physics_opt` và không phụ thuộc PyTorch/SciPy/OpenCV khi chạy offline trên Kaggle.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

ZONE_RAW_DIM = 12
ZONE_EMB_DIM = 8
AHU_POOL_DIM = 20
ZONE_HEAD_IN_DIM = 20  # h_z (8) + m_nbr (8) + ahu_pool[:4] (4)
PLANT_IN_DIM = 10


class _MLP:
    """MLP 2 lớp `in -> hid (tanh) -> out`, khởi tạo lớp cuối tại 0."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        weights: Mapping[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.out_dim = int(out_dim)
        if weights is None:
            weights = self.init_zero(self.in_dim, self.hid_dim, self.out_dim, seed=seed)
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(self.in_dim, self.hid_dim)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(self.hid_dim)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(self.hid_dim, self.out_dim)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(self.out_dim)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(in_dim: int, hid_dim: int, out_dim: int, seed: int = 42) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(in_dim, hid_dim)).tolist(),
            "b1": np.zeros(hid_dim, dtype=np.float64).tolist(),
            "W2": np.zeros((hid_dim, out_dim), dtype=np.float64).tolist(),
            "b2": np.zeros(out_dim, dtype=np.float64).tolist(),
        }

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        """Lan truyền thẳng trả về logit trước hàm kích hoạt đầu ra."""
        h = np.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def n_trainable(self, train_encoder: bool = True) -> int:
        if train_encoder:
            return self.W1.size + self.b1.size + self.W2.size + self.b2.size
        return self.W2.size + self.b2.size

    def get_flat(self, include_l1: bool = True) -> np.ndarray:
        if include_l1:
            return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])
        return np.concatenate([self.W2.ravel(), self.b2.ravel()])

    def set_flat(self, vec: np.ndarray, include_l1: bool = True) -> None:
        v = np.asarray(vec, dtype=np.float64)
        idx = 0
        if include_l1:
            n = self.W1.size
            self.W1 = v[idx : idx + n].reshape(self.W1.shape).copy()
            idx += n
            n = self.b1.size
            self.b1 = v[idx : idx + n].reshape(self.b1.shape).copy()
            idx += n
        n = self.W2.size
        self.W2 = v[idx : idx + n].reshape(self.W2.shape).copy()
        idx += n
        n = self.b2.size
        self.b2 = v[idx : idx + n].reshape(self.b2.shape).copy()
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }


class ZoneEncoder:
    """Bộ mã hóa đặc trưng vùng dùng chung (`12 -> 8 tanh`)."""

    def __init__(self, weights: Mapping[str, Any] | None = None, seed: int = 101) -> None:
        if weights is None:
            rng = np.random.default_rng(seed)
            self.W = rng.normal(0.0, 0.30, size=(ZONE_RAW_DIM, ZONE_EMB_DIM))
            self.b = np.zeros(ZONE_EMB_DIM, dtype=np.float64)
        else:
            self.W = np.asarray(weights["W"], dtype=np.float64).reshape(ZONE_RAW_DIM, ZONE_EMB_DIM)
            self.b = np.asarray(weights["b"], dtype=np.float64).reshape(ZONE_EMB_DIM)

    def encode(self, x_zones: np.ndarray) -> np.ndarray:
        """Ánh xạ `(N_z, 12) -> (N_z, 8)`."""
        return np.tanh(x_zones @ self.W + self.b)

    def get_flat(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b.ravel()])

    def set_flat(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float64)
        n = self.W.size
        self.W = v[:n].reshape(self.W.shape).copy()
        self.b = v[n : n + self.b.size].reshape(self.b.shape).copy()

    def to_dict(self) -> dict[str, Any]:
        return {"W": self.W.tolist(), "b": self.b.tolist()}


class HeteroGNNEcoPolicy:
    """Chính sách Heterogeneous GNN RL-MPC (Zone<->Zone + Zone->AHU + Plant)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        w = weights or {}
        self.zone_encoder = ZoneEncoder(w.get("zone_encoder"), seed=101)
        self.eco_head = _MLP(AHU_POOL_DIM, 12, 2, weights=w.get("eco_head"), seed=202)
        self.zone_head = _MLP(ZONE_HEAD_IN_DIM, 10, 2, weights=w.get("zone_head"), seed=303)
        self.plant_head = _MLP(PLANT_IN_DIM, 10, 2, weights=w.get("plant_head"), seed=404)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "HeteroGNNEcoPolicy":
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_encoder": self.zone_encoder.to_dict(),
            "eco_head": self.eco_head.to_dict(),
            "zone_head": self.zone_head.to_dict(),
            "plant_head": self.plant_head.to_dict(),
        }

    def predict_ahu_and_zones(
        self,
        h_ahu: np.ndarray,
        m_nbr_ahu: np.ndarray,
        ahu_scalars: Sequence[float],
    ) -> tuple[tuple[float, float], np.ndarray]:
        """Suy luận đồng thời `eco_mult=(m_heat, m_cool)` và `d_zone=(N_a, 2)` cho một AHU."""
        n_z = h_ahu.shape[0]
        if n_z == 0:
            return (0.0, 0.0), np.zeros((0, 2), dtype=np.float64)

        h_mean = np.mean(h_ahu, axis=0)
        h_max = np.max(h_ahu, axis=0)
        pool_vec = np.concatenate([h_mean[:4], h_max[:4], np.asarray(ahu_scalars, dtype=np.float64)])
        assert pool_vec.shape[0] == AHU_POOL_DIM

        if self.eco_head.is_zero:
            eco_heat, eco_cool = 0.0, 0.0
        else:
            raw_e = self.eco_head.forward_raw(pool_vec)
            # Khởi tạo W2=0,b2=0 -> raw_e=0 -> eco=0.0; chỉ dương khi thực sự mang lại lợi ích
            eco_heat = float(max(0.0, np.tanh(raw_e[0]))) * 1.80
            eco_cool = float(max(0.0, np.tanh(raw_e[1]))) * 1.80

        if self.zone_head.is_zero:
            d_zones = np.zeros((n_z, 2), dtype=np.float64)
        else:
            pool_bc = np.broadcast_to(h_mean[:4], (n_z, 4))
            z_in = np.concatenate([h_ahu, m_nbr_ahu, pool_bc], axis=1)
            d_zones = np.tanh(self.zone_head.forward_raw(z_in)) * 0.20

        return (eco_heat, eco_cool), d_zones

    def predict_plant(self, plant_feat: np.ndarray) -> tuple[float, float]:
        """Trả về `(d_hrem_mult, d_precond_lag)` cho Boiler/ASHP và pha precond."""
        if self.plant_head.is_zero:
            return 0.0, 0.0
        raw_p = self.plant_head.forward_raw(plant_feat)
        out = np.tanh(raw_p)
        return float(out[0]) * 0.40, float(out[1]) * 0.06
