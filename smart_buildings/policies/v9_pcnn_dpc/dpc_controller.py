"""Luật điều khiển tường minh Differentiable Predictive Control (DPC — Drgoňa 2021 / Gnu-RL 2020).

Trách nhiệm của module này:
- Học một policy nơ-ron tường minh kích thước gọn (`10 -> 12 (tanh) -> 3 (tanh)`) dùng chung cho mọi vùng
  (size-invariant), xuất ra các tinh chỉnh có giới hạn an toàn cho bộ điều khiển MPC:
  1. `d_m_lo` (K): dịch nhẹ biên sưởi dưới (`[-0.06, +0.06] K`).
  2. `d_m_hi` (K): dịch nhẹ biên làm mát trên (`[-0.18, +0.18] K`) để tận dụng giá điện TOU / tích lạnh sớm.
  3. `d_gam`: tinh chỉnh hệ số khuếch đại tỷ lệ (`[-0.08, +0.08]`).
- Lớp đầu ra khởi tạo bằng **0 tuyệt đối** (`W2 = 0, b2 = 0`) nên khi chưa train (hoặc khi tắt DPC)
  bộ điều khiển trùng khớp chính xác với `v8_paper_mpc`.
"""

from typing import Any, Mapping, Sequence

import numpy as np

DPC_IN_DIM = 10
DPC_HID_DIM = 12
DPC_OUT_DIM = 3
DPC_SCALES = np.array([0.06, 0.18, 0.08], dtype=np.float64)


class DPCControlHead:
    """Policy điều khiển nơ-ron tường minh bất biến kích thước tòa nhà (DPC)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(DPC_IN_DIM, DPC_HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(DPC_HID_DIM)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(DPC_HID_DIM, DPC_OUT_DIM)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(DPC_OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo 10->12->3 với lớp đầu ra bằng 0 tuyệt đối."""
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(DPC_IN_DIM, DPC_HID_DIM)).tolist(),
            "b1": np.zeros(DPC_HID_DIM, dtype=np.float64).tolist(),
            "W2": np.zeros((DPC_HID_DIM, DPC_OUT_DIM), dtype=np.float64).tolist(),
            "b2": np.zeros(DPC_OUT_DIM, dtype=np.float64).tolist(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Xuất trọng số thành dict JSON."""
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DPCControlHead":
        return cls(data)

    def predict(self, z_vec: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
        """Dự đoán `(d_m_lo, d_m_hi, d_gam)` cho 1 vùng tại bước hiện tại."""
        if self.is_zero:
            return 0.0, 0.0, 0.0
        z = np.asarray(z_vec, dtype=np.float64)
        h = np.tanh(z @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2) * DPC_SCALES
        return float(out[0]), float(out[1]), float(out[2])

    def forward_batch(self, Z: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Lan truyền xuôi batch `(N, 10) -> (N, 3)` kèm cache cho backprop DPC."""
        h = np.tanh(Z @ self.W1 + self.b1)
        t_out = np.tanh(h @ self.W2 + self.b2)
        out = t_out * DPC_SCALES
        return out, {"Z": Z, "h": h, "t_out": t_out}

    def backward_batch(
        self, d_out: np.ndarray, cache: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Lan truyền ngược chính xác gradient từ hàm loss H-step rollout về W1, b1, W2, b2."""
        t_out = cache["t_out"]
        h = cache["h"]
        Z = cache["Z"]

        d_pre2 = d_out * DPC_SCALES * (1.0 - t_out * t_out)
        d_W2 = h.T @ d_pre2
        d_b2 = np.sum(d_pre2, axis=0)
        d_h = d_pre2 @ self.W2.T
        d_pre1 = d_h * (1.0 - h * h)
        d_W1 = Z.T @ d_pre1
        d_b1 = np.sum(d_pre1, axis=0)
        d_Z = d_pre1 @ self.W1.T
        return {"W1": d_W1, "b1": d_b1, "W2": d_W2, "b2": d_b2, "dZ": d_Z}
