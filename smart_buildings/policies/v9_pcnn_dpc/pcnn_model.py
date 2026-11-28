"""Physically Consistent Neural Network (PCNN — Di Natale et al., 2022, Applied Energy).

Trách nhiệm của module này:
- Xây dựng mạng dự đoán phần dư nhiệt `r(u, c) = f_mono(u) + f_dist(c)` với kiến trúc
  **đảm bảo toán học 100% tính đơn điệu vật lý (monotone physics consistency)**:
  + Nhánh vật lý `f_mono(u)` dùng trọng số không âm tuyệt đối `W = softplus(V) >= 0`
    trên vector chênh lệch nhiệt `u = [(T_out - T_z)/20, (T_wall - T_z)/5, (T_slab - T_z)/5]`:
    hàm kích hoạt `tanh(u @ W1 + b1) - tanh(b1)` luôn thỏa `f_mono(0) == 0` và
    `d(f_mono)/du_i >= 0` tại MỌI điểm, kể cả điểm OOD ngoài phân phối chưa từng thấy.
  + Nhánh nhiễu ngữ cảnh `f_dist(c)` chỉ nhận đặc trưng thời gian/vận hành
    `c = [sin(hod), cos(hod), cm_f, is_pre_open, post_open_decay, d_oat_step]`, độc lập
    hoàn toàn với `T_out, T_wall, T_slab` nên không bao giờ phá vỡ ràng buộc dấu vật lý.
- Hỗ trợ cả suy luận thuần NumPy siêu nhanh (< 0.1 ms/tòa) và `forward_batch` / `backward_batch`
  chính xác để huấn luyện bằng Adam không cần phụ thuộc PyTorch lúc chạy inference.
"""

from typing import Any, Mapping, Sequence

import numpy as np

PCNN_U_DIM = 3
PCNN_C_DIM = 6
PCNN_HID_DIM = 8
PCNN_MAX_RESIDUAL = 0.35


def _softplus(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(arr))) + np.maximum(arr, 0.0)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-arr))


class PCNNThermalResidual:
    """Mạng PCNN thuần NumPy học phần dư phi tuyến của Kalman-6 mà giữ 100% dấu vật lý."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.V1 = np.asarray(weights["V1"], dtype=np.float64).reshape(PCNN_U_DIM, PCNN_HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(PCNN_HID_DIM)
        self.V2 = np.asarray(weights["V2"], dtype=np.float64).reshape(PCNN_HID_DIM, 1)
        self.alpha_raw = float(weights.get("alpha_raw", -40.0))

        self.W_c1 = np.asarray(weights["W_c1"], dtype=np.float64).reshape(PCNN_C_DIM, PCNN_HID_DIM)
        self.b_c1 = np.asarray(weights["b_c1"], dtype=np.float64).reshape(PCNN_HID_DIM)
        self.W_c2 = np.asarray(weights["W_c2"], dtype=np.float64).reshape(PCNN_HID_DIM, 1)
        self.b_c2 = np.asarray(weights["b_c2"], dtype=np.float64).reshape(1)

        self._refresh_cached()

    def _refresh_cached(self) -> None:
        """Tính trước trọng số dương `W1 = softplus(V1)`, `W2 = softplus(V2)` cho inference nhanh."""
        self.W1_pos = _softplus(self.V1)
        self.W2_pos = _softplus(self.V2)
        self.tanh_b1 = np.tanh(self.b1)
        self.alpha = 0.25 * float(_softplus(self.alpha_raw))
        self.is_zero = (
            self.alpha < 1e-9
            and float(np.max(np.abs(self.W_c2))) == 0.0
            and float(np.max(np.abs(self.b_c2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo mạng cho đầu ra bằng 0 tuyệt đối (tương đương 100% với Kalman-6 gốc)."""
        rng = np.random.default_rng(seed)
        return {
            "V1": rng.normal(-0.5, 0.3, size=(PCNN_U_DIM, PCNN_HID_DIM)).tolist(),
            "b1": np.zeros(PCNN_HID_DIM, dtype=np.float64).tolist(),
            "V2": rng.normal(-0.5, 0.3, size=(PCNN_HID_DIM, 1)).tolist(),
            "alpha_raw": -40.0,
            "W_c1": rng.normal(0.0, 0.25, size=(PCNN_C_DIM, PCNN_HID_DIM)).tolist(),
            "b_c1": np.zeros(PCNN_HID_DIM, dtype=np.float64).tolist(),
            "W_c2": np.zeros((PCNN_HID_DIM, 1), dtype=np.float64).tolist(),
            "b_c2": [0.0],
        }

    @staticmethod
    def init_trainable(seed: int = 42) -> dict[str, Any]:
        """Khởi tạo với `alpha` nhỏ và nhánh context zero-init để gradient chảy ngay khi train."""
        w = PCNNThermalResidual.init_zero(seed=seed)
        w["alpha_raw"] = -2.2
        return w

    def to_dict(self) -> dict[str, Any]:
        """Xuất trọng số thành dict thuần JSON."""
        return {
            "V1": self.V1.tolist(),
            "b1": self.b1.tolist(),
            "V2": self.V2.tolist(),
            "alpha_raw": float(self.alpha_raw),
            "W_c1": self.W_c1.tolist(),
            "b_c1": self.b_c1.tolist(),
            "W_c2": self.W_c2.tolist(),
            "b_c2": self.b_c2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PCNNThermalResidual":
        return cls(data)

    def predict(self, u: Sequence[float] | np.ndarray, c: Sequence[float] | np.ndarray) -> float:
        """Dự đoán phần dư nhiệt (K/bước) cho 1 vùng tại 1 bước thời gian."""
        if self.is_zero:
            return 0.0
        u_arr = np.asarray(u, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.float64)
        h_m = np.tanh(u_arr @ self.W1_pos + self.b1) - self.tanh_b1
        f_mono = self.alpha * float((h_m @ self.W2_pos)[0])

        h_c = np.tanh(c_arr @ self.W_c1 + self.b_c1)
        f_dist = 0.25 * float(np.tanh((h_c @ self.W_c2 + self.b_c2)[0]))
        raw = f_mono + f_dist
        return min(max(raw, -PCNN_MAX_RESIDUAL), PCNN_MAX_RESIDUAL)

    def forward_batch(
        self, U: np.ndarray, C: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
        """Lan truyền xuôi theo batch `(N, 3)` và `(N, 6)`, trả về `(out, cache)`."""
        W1 = _softplus(self.V1)
        W2 = _softplus(self.V2)
        alpha = 0.25 * float(_softplus(self.alpha_raw))

        pre1 = U @ W1 + self.b1
        t_pre1 = np.tanh(pre1)
        t_b1 = np.tanh(self.b1)
        h_m = t_pre1 - t_b1
        z_m = (h_m @ W2)[:, 0]
        f_mono = alpha * z_m

        pre_c = C @ self.W_c1 + self.b_c1
        h_c = np.tanh(pre_c)
        pre_c2 = (h_c @ self.W_c2 + self.b_c2)[:, 0]
        t_c2 = np.tanh(pre_c2)
        f_dist = 0.25 * t_c2

        raw = f_mono + f_dist
        out = np.clip(raw, -PCNN_MAX_RESIDUAL, PCNN_MAX_RESIDUAL)
        cache: dict[str, Any] = {
            "U": U,
            "C": C,
            "W1": W1,
            "W2": W2,
            "alpha": alpha,
            "t_pre1": t_pre1,
            "t_b1": t_b1,
            "h_m": h_m,
            "z_m": z_m,
            "h_c": h_c,
            "t_c2": t_c2,
            "raw": raw,
        }
        return out, cache

    def backward_batch(
        self, d_out: np.ndarray, cache: Mapping[str, Any]
    ) -> dict[str, np.ndarray | float]:
        """Lan truyền ngược chính xác toàn bộ gradient theo các tham số không âm & context."""
        raw = cache["raw"]
        d_raw = d_out * ((raw > -PCNN_MAX_RESIDUAL) & (raw < PCNN_MAX_RESIDUAL))

        # Nhánh vật lý đơn điệu
        alpha = float(cache["alpha"])
        z_m = cache["z_m"]
        h_m = cache["h_m"]
        W2 = cache["W2"]
        t_pre1 = cache["t_pre1"]
        t_b1 = cache["t_b1"]
        U = cache["U"]

        d_alpha = float(np.sum(d_raw * z_m))
        d_alpha_raw = d_alpha * 0.25 * float(_sigmoid(self.alpha_raw))
        d_zm = (d_raw * alpha)[:, None]

        d_W2 = h_m.T @ d_zm
        d_V2 = d_W2 * _sigmoid(self.V2)
        d_hm = d_zm @ W2.T

        d_pre1 = d_hm * (1.0 - t_pre1 * t_pre1)
        d_b1 = np.sum(d_pre1 - d_hm * (1.0 - t_b1 * t_b1), axis=0)
        d_W1 = U.T @ d_pre1
        d_V1 = d_W1 * _sigmoid(self.V1)

        # Nhánh nhiễu ngữ cảnh
        h_c = cache["h_c"]
        t_c2 = cache["t_c2"]
        C = cache["C"]
        d_pre_c2 = (d_raw * 0.25 * (1.0 - t_c2 * t_c2))[:, None]
        d_W_c2 = h_c.T @ d_pre_c2
        d_b_c2 = np.sum(d_pre_c2, axis=0)
        d_hc = d_pre_c2 @ self.W_c2.T
        d_pre_c = d_hc * (1.0 - h_c * h_c)
        d_W_c1 = C.T @ d_pre_c
        d_b_c1 = np.sum(d_pre_c, axis=0)

        return {
            "V1": d_V1,
            "b1": d_b1,
            "V2": d_V2,
            "alpha_raw": d_alpha_raw,
            "W_c1": d_W_c1,
            "b_c1": d_b_c1,
            "W_c2": d_W_c2,
            "b_c2": d_b_c2,
        }
