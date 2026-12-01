"""Các đầu điều khiển nơ-ron phần dư bất biến kích thước tòa nhà (`v11_world_model`).

Kiến trúc thuần NumPy cho bước inference Offline (không phụ thuộc PyTorch lúc nộp bài),
khớp toán học 100% với các lớp PyTorch GPU trong `kaggle/train_v11_world_model.py`:
- `AHUResidualHead` (`14 -> 32 (tanh) -> 4 (tanh * scale)`): tinh chỉnh biên tiện nghi,
  nhiệt độ gió cấp `t_set` và hệ số cắt cuối ngày KKT cho từng AHU (DeepSets bất biến số vùng).
- `PrecondResidualHead` (`12 -> 24 (tanh) -> 2 (tanh * scale)`): tinh chỉnh thời gian trễ
  `lead_hr` và tốc độ dốc precond sáng sớm.
- `BoilerResidualHead` (`10 -> 24 (tanh) -> 1 (tanh * scale)`): tinh chỉnh setpoint bồn Boiler.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..v10_energy_mpc.constants import (
    Q_NOISE_FLOOR_W,
    WEEKDAY_PRICE_CENTS_KWH,
    WEEKEND_PRICE_CENTS_KWH,
)

AHU_FEAT_DIM = 14
AHU_HID_DIM = 32
AHU_SCALES = np.array([0.06, 0.12, 1.50, 0.35], dtype=np.float64)

PRECOND_FEAT_DIM = 12
PRECOND_HID_DIM = 24
PRECOND_SCALES = np.array([0.10, 0.30], dtype=np.float64)

BOILER_FEAT_DIM = 10
BOILER_HID_DIM = 24
BOILER_SCALES = np.array([12.0], dtype=np.float64)


class TinyMLPHead:
    """MLP 2 lớp `in -> hid (tanh) -> out (tanh * scales)` khởi tạo đầu ra bằng 0."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        scales: np.ndarray,
        weights: Mapping[str, Any] | None = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.scales = np.asarray(scales, dtype=np.float64).reshape(-1)
        self.out_dim = int(self.scales.shape[0])
        if weights is None:
            weights = self.init_zero(self.in_dim, self.hid_dim, self.out_dim)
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }

    def predict(self, x: Sequence[float] | np.ndarray) -> np.ndarray:
        if self.is_zero:
            return np.zeros(self.out_dim, dtype=np.float64)
        arr = np.asarray(x, dtype=np.float64)
        h = np.tanh(arr @ self.W1 + self.b1)
        return np.tanh(h @ self.W2 + self.b2) * self.scales


class AHUResidualHead(TinyMLPHead):
    """Residual head cấp AHU (`14 -> 32 -> 4`: `d_m_lo, d_m_hi, d_t_set, d_kkt_mult`)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        super().__init__(AHU_FEAT_DIM, AHU_HID_DIM, AHU_SCALES, weights)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "AHUResidualHead":
        return cls(data)


class PrecondResidualHead(TinyMLPHead):
    """Residual head cho pha Preconditioning (`12 -> 24 -> 2`: `d_lag_hr, d_rate_mult`)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        super().__init__(PRECOND_FEAT_DIM, PRECOND_HID_DIM, PRECOND_SCALES, weights)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PrecondResidualHead":
        return cls(data)


class BoilerResidualHead(TinyMLPHead):
    """Residual head cho setpoint bình Boiler (`10 -> 24 -> 1`: `d_t_w_set`)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        super().__init__(BOILER_FEAT_DIM, BOILER_HID_DIM, BOILER_SCALES, weights)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "BoilerResidualHead":
        return cls(data)


def load_v11_artifacts(path: Path | str) -> dict[str, Any]:
    """Đọc file JSON trọng số `v11_world_model`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_ahu_features(
    t_hats: Sequence[float],
    t_free_nexts: Sequence[float],
    t_lo_list: Sequence[float],
    t_hi_list: Sequence[float],
    q_reqs: Sequence[float],
    t_out: float,
    d_oat_step: float,
    hour: float,
    dow: int,
    comfort_lo: float,
    comfort_hi: float,
    evening_start_hour: int,
) -> np.ndarray:
    """Xây vector đặc trưng DeepSets 14 chiều bất biến số vùng cho một AHU."""
    t_mid = 0.5 * (comfort_lo + comfort_hi)
    th = np.asarray(t_hats, dtype=np.float64)
    tf = np.asarray(t_free_nexts, dtype=np.float64)
    tl = np.asarray(t_lo_list, dtype=np.float64)
    thi = np.asarray(t_hi_list, dtype=np.float64)
    qr = np.asarray(q_reqs, dtype=np.float64)

    dt_mid = (th - t_mid) / 2.0
    max_heat_def = float(np.max(np.maximum(0.0, tl - tf))) / 2.0
    max_cool_def = float(np.max(np.maximum(0.0, tf - thi))) / 2.0
    frac_heating = float(np.mean(qr > Q_NOISE_FLOOR_W)) if qr.size > 0 else 0.0

    hod_rad = 2.0 * math.pi * (hour / 24.0)
    h_idx = int(hour) % 24
    ptable = WEEKEND_PRICE_CENTS_KWH if dow >= 5 else WEEKDAY_PRICE_CENTS_KWH
    tou_now = (float(ptable[h_idx]) - 18.0) / 2.0
    tou_ahead_diff = (float(ptable[(h_idx + 2) % 24]) - float(ptable[h_idx])) / 4.0
    ttc_norm = min(max((float(evening_start_hour) - hour) / 2.0, 0.0), 1.0)

    feat = np.array(
        [
            float(np.mean(dt_mid)),
            float(np.min(dt_mid)),
            float(np.max(dt_mid)),
            float(np.std(dt_mid)),
            min(max(max_heat_def, 0.0), 3.0),
            min(max(max_cool_def, 0.0), 3.0),
            min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
            min(max(d_oat_step, -1.0), 1.0),
            math.sin(hod_rad),
            math.cos(hod_rad),
            tou_now,
            tou_ahead_diff,
            ttc_norm,
            frac_heating,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=3.0, neginf=-3.0)


def build_precond_features(
    zones: Sequence[Any],
    z_states: Sequence[tuple[float, float, float, float]],
    t_out: float,
    t_w_sensor: float,
    has_boiler_tank: bool | None,
    hour: float,
    morning_start_hour: int,
    comfort_lo: float,
    comfort_hi: float,
) -> np.ndarray:
    """Xây vector đặc trưng DeepSets 12 chiều bất biến số vùng cho pha Preconditioning."""
    t_mid = 0.5 * (comfort_lo + comfort_hi)
    tts = min(max(float(morning_start_hour) - hour, 0.0), 2.0)
    t_hats = np.array([s[0] for s in z_states], dtype=np.float64)
    t_walls = np.array([s[1] for s in z_states], dtype=np.float64)
    bz = np.array([float(z.theta[0]) for z in zones], dtype=np.float64)

    worst_cold_gap = float(np.max(np.maximum(0.0, comfort_lo - t_hats))) / 5.0
    worst_hot_gap = float(np.max(np.maximum(0.0, t_hats - comfort_hi))) / 5.0
    mean_gap = float(np.mean(t_hats - t_mid)) / 5.0
    max_wall_gap = float(np.max(np.abs(t_walls - t_hats))) / 5.0
    mean_bz = float(np.mean(bz)) if bz.size > 0 else 0.4
    warm_gate = min(1.0, max(0.0, (t_out - 291.0) / 8.0))
    hod_rad = 2.0 * math.pi * (hour / 24.0)

    feat = np.array(
        [
            tts,
            min(worst_cold_gap, 3.0),
            min(worst_hot_gap, 3.0),
            min(max(mean_gap, -3.0), 3.0),
            min(max_wall_gap, 3.0),
            min(max(mean_bz, 0.0), 2.5),
            min(max((t_out - t_mid) / 20.0, -2.5), 2.5),
            min(max((t_w_sensor - 310.0) / 40.0, -0.5), 1.5),
            1.0 if has_boiler_tank is True else 0.0,
            warm_gate,
            math.sin(hod_rad),
            math.cos(hod_rad),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=3.0, neginf=-3.0)


def build_boiler_features(
    t_w_sensor: float,
    mean_oat: float,
    max_v_20: float,
    sum_v_20: float,
    q_rh_tot: float,
    max_building_heat_err: float,
    hour: float,
    dow: int,
    evening_start_hour: int,
    regime: str,
    w_elec: float,
    w_gas: float,
) -> np.ndarray:
    """Xây vector đặc trưng 10 chiều cho đầu điều chỉnh setpoint bồn Boiler."""
    hrem = max(0.0, float(evening_start_hour) - 1.0 / 12.0 - hour) if regime == "occupied" else 6.0
    feat = np.array(
        [
            min(max((t_w_sensor - 310.0) / 40.0, -0.5), 1.5),
            min(max((mean_oat - 280.0) / 15.0, -2.5), 2.5),
            min(max(max_v_20, 0.0), 1.2),
            min(max(sum_v_20 / 10.0, 0.0), 2.0),
            min(max(q_rh_tot / 1.0e5, 0.0), 2.0),
            min(max(max_building_heat_err / 3.0, 0.0), 2.0),
            min(max(hrem / 12.0, 0.0), 1.0),
            1.0 if regime == "precond" else 0.0,
            min(max(w_elec / max(w_gas, 1e-12) - 2.5, -2.0), 3.0),
            1.0 if dow >= 5 else 0.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=3.0, neginf=-3.0)
