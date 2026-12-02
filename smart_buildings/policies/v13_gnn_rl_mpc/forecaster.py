"""Bộ dự báo thời tiết OAT đa chân trời & lọc sinh tồn có người (`v13_gnn_rl_mpc`).

Cơ sở khoa học:
- Garmendia, Morri, Cappart, Le Cadre (*NeurIPS 2023 CityLearn 1st Place*, CHESCA): kết hợp
  mô hình dự báo nhẹ + điều khiển phân cấp giúp tổng quát hóa tốt trên thời tiết chưa từng thấy.
- Wang & Dong (2023/2024): dự báo nhiễu loạn ngoại biên ngắn hạn `[+1h, +2h, +4h, +6h]`
  (vận hành bằng ma trận/MLP thuần NumPy, mặc định fallback `0.0` = giữ nguyên như hiện tại).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


OAT_FEAT_DIM = 11
OAT_HORIZONS = 4  # [+1h (12b), +2h (24b), +4h (48b), +6h (72b)]


def extract_oat_features(oat_hist: list[float], hour: float) -> np.ndarray:
    """Trích xuất vector đặc trưng 11 chiều bất biến vị trí từ lịch sử OAT 5 phút/bước."""
    n = len(oat_hist)
    cur = oat_hist[-1] if n > 0 else 288.0
    t_1h = oat_hist[-13] if n >= 13 else oat_hist[0]
    t_3h = oat_hist[-37] if n >= 37 else oat_hist[0]
    t_6h = oat_hist[-73] if n >= 73 else oat_hist[0]
    t_24h = oat_hist[0] if n >= 288 else oat_hist[0]
    day_mean = float(np.mean(oat_hist)) if n > 0 else cur

    rad = 2.0 * math.pi * (hour / 24.0)
    return np.array(
        [
            1.0,
            (cur - 288.0) / 15.0,
            min(max((cur - t_1h) / 5.0, -3.0), 3.0),
            min(max((cur - t_3h) / 8.0, -3.0), 3.0),
            min(max((cur - t_6h) / 10.0, -3.0), 3.0),
            min(max((cur - t_24h) / 12.0, -3.0), 3.0),
            math.sin(rad),
            math.cos(rad),
            math.sin(2.0 * rad),
            math.cos(2.0 * rad),
            (day_mean - 288.0) / 15.0,
        ],
        dtype=np.float64,
    )


class DiurnalOATForecaster:
    """Bộ dự báo biến thiên OAT đa chân trời `[dT_+1h, dT_+2h, dT_+4h, dT_+6h]` (Kelvin)."""

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        self.oat_hist: list[float] = []
        if weights is None:
            self.W = np.zeros((OAT_FEAT_DIM, OAT_HORIZONS), dtype=np.float64)
            self.is_zero = True
        else:
            self.W = np.asarray(weights["W"], dtype=np.float64).reshape(OAT_FEAT_DIM, OAT_HORIZONS)
            self.is_zero = float(np.max(np.abs(self.W))) == 0.0

    def update(self, mean_oat: float, hour: float) -> tuple[float, float, float, float]:
        """Cập nhật bộ đệm 288 bước (24h) và trả về dự báo `(dT_+1h, dT_+2h, dT_+4h, dT_+6h)`."""
        self.oat_hist.append(float(mean_oat))
        if len(self.oat_hist) > 288:
            del self.oat_hist[0]
        if self.is_zero or len(self.oat_hist) < 6:
            return 0.0, 0.0, 0.0, 0.0
        feat = extract_oat_features(self.oat_hist, hour)
        pred = np.clip(feat @ self.W, -12.0, 12.0)
        return float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3])


class OccupancySurvivalFilter:
    """Theo dõi mức lấp đầy chuẩn hóa theo tòa nhà & xu hướng rời đi 30 phút."""

    def __init__(self, num_occupants_idx: int) -> None:
        self.idx = int(num_occupants_idx)
        self.min_occ: float | None = None
        self.peak_occ: float = 1e-3
        self.hist: list[float] = []

    def update(self, obs: np.ndarray, hour: float, evening_start_hour: int) -> tuple[float, float, float]:
        """Trả về `(occ_frac, occ_trend_30m, est_rem_occ_hr)`."""
        raw = 0.0
        if self.idx >= 0:
            val = float(obs[self.idx])
            if math.isfinite(val):
                if self.min_occ is None or val < self.min_occ:
                    self.min_occ = val
                zero_ref = 0.0 if self.min_occ is None else min(0.0, self.min_occ)
                raw = max(0.0, val - zero_ref)
                if raw > self.peak_occ:
                    self.peak_occ = raw

        self.hist.append(raw)
        if len(self.hist) > 12:
            del self.hist[0]

        occ_frac = min(1.0, raw / max(self.peak_occ, 1e-3)) if self.peak_occ > 0.05 else (1.0 if raw > 1e-4 else 0.0)
        prev_6 = self.hist[-7] if len(self.hist) >= 7 else self.hist[0]
        occ_trend = min(1.0, max(-1.0, (raw - prev_6) / max(self.peak_occ, 1e-3))) if self.peak_occ > 0.05 else 0.0
        rem_hr = max(0.0, float(evening_start_hour) - hour) / 13.0
        return float(occ_frac), float(occ_trend), float(min(1.0, rem_hr))
