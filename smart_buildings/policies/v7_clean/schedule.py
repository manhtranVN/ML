"""Giải mã thời gian, phát hiện ngày lễ/có người, và chọn chế độ gia nhiệt trước (Preconditioning).

Trách nhiệm của module này:
- Giải mã giờ trong ngày `hour` (0..24) và thứ trong tuần `dow` (0..6) từ vector sin/cos (dùng `round()`).
- Phát hiện chính xác ngày lễ Mỹ (0 người liên tục đầu giờ làm việc), người về sớm buổi chiều (>= 13:00),
  và loại bỏ bước ảo 18:55 (khi action được chấm điểm lúc 19:00 với 0 người).
- Ngưỡng Holiday an toàn (`hol_steps = 3` nếu >= 25 vùng, `4` nếu < 25 vùng) tránh tắt nhầm tòa nhà ít người.
- Chọn chế độ vận hành hiện tại (`occupied`, `precond`, hoặc `unoccupied`) và thời gian dẫn trước `lead_hr`.
"""

import math
from typing import Mapping, Sequence

import numpy as np


def cyclic_angle(sin_val: float, cos_val: float) -> float:
    """Tính góc pha trong đoạn [0, 2*pi) từ cặp giá trị (sin, cos)."""
    angle = math.atan2(sin_val, cos_val)
    return angle + 2.0 * math.pi if angle < 0.0 else angle


def decode_time(
    obs: np.ndarray,
    hod_sin_idx: int,
    hod_cos_idx: int,
    dow_sin_idx: int,
    dow_cos_idx: int,
) -> tuple[float, int]:
    """Giải mã `(hour, dow)` từ observation. Dùng `round()` để sửa lỗi sai số float32 của `floor()`."""
    if hod_sin_idx >= 0 and hod_cos_idx >= 0:
        s, c = float(obs[hod_sin_idx]), float(obs[hod_cos_idx])
        hour = (
            24.0 * cyclic_angle(s, c) / (2.0 * math.pi)
            if math.isfinite(s) and math.isfinite(c)
            else 12.0
        )
    else:
        hour = 12.0

    if dow_sin_idx >= 0 and dow_cos_idx >= 0:
        s, c = float(obs[dow_sin_idx]), float(obs[dow_cos_idx])
        dow = (
            int(round(7.0 * cyclic_angle(s, c) / (2.0 * math.pi))) % 7
            if math.isfinite(s) and math.isfinite(c)
            else 0
        )
    else:
        dow = 0
    return hour, dow


class ScheduleTracker:
    """Theo dõi trạng thái có người theo ngày và xác định chế độ điều khiển."""

    def __init__(
        self,
        morning_start_hour: int,
        evening_start_hour: int,
        comfort_now_idx: int,
        comfort_soon_idx: int,
        num_occupants_idx: int,
    ) -> None:
        self.morning_start_hour = morning_start_hour
        self.evening_start_hour = evening_start_hour
        self.comfort_now_idx = comfort_now_idx
        self.comfort_soon_idx = comfort_soon_idx
        self.num_occupants_idx = num_occupants_idx

        self.min_occ_seen: float | None = None
        self.last_dow: int = -1
        self.last_hour: float = -1.0
        self.seen_occ_today: bool = False
        self.cm_steps_today: int = 0

    def detect_occupancy(
        self, obs: np.ndarray, hour: float, dow: int, n_total_zones: int
    ) -> tuple[bool, bool, bool]:
        """Trả về `(is_occupied, comfort_soon, comfort_mode_raw)`."""
        if self.comfort_now_idx >= 0 and math.isfinite(float(obs[self.comfort_now_idx])):
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            comfort_now = (dow < 5) and (self.morning_start_hour <= hour < self.evening_start_hour)

        if self.comfort_soon_idx >= 0 and math.isfinite(float(obs[self.comfort_soon_idx])):
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5
        else:
            comfort_soon = False

        # Reset bộ đếm khi sang ngày mới
        if dow != self.last_dow or (self.last_hour >= 0.0 and hour < self.last_hour - 12.0):
            self.seen_occ_today = False
            self.cm_steps_today = 0
        self.last_dow = dow
        self.last_hour = hour

        has_occ = False
        if self.num_occupants_idx >= 0:
            occ_val = float(obs[self.num_occupants_idx])
            if math.isfinite(occ_val):
                if self.min_occ_seen is None or occ_val < self.min_occ_seen:
                    self.min_occ_seen = occ_val
                occ_zero = 0.0 if self.min_occ_seen is None else min(0.0, self.min_occ_seen)
                has_occ = occ_val > (occ_zero + 1e-4)

        if comfort_now and has_occ:
            self.seen_occ_today = True
        self.cm_steps_today = (self.cm_steps_today + 1) if comfort_now else 0

        # Bước 18:55 được simulator chấm điểm tại 19:00 với 0 người -> không gia nhiệt/làm mát nữa
        if comfort_now and hour >= float(self.evening_start_hour) - (1.0 / 12.0) - 1e-3:
            return False, False, comfort_now
        if not comfort_now:
            return False, comfort_soon, comfort_now

        # Cổng ngày lễ an toàn: 4 bước (20p) với tòa <25 vùng, 3 bước (15p) với tòa >=25 vùng
        hol_steps = 3 if n_total_zones >= 25 else 4
        if not has_occ and not self.seen_occ_today and self.cm_steps_today >= hol_steps:
            return False, False, comfort_now

        # Cổng về sớm buổi chiều (không còn người đến sau 12:00)
        if not has_occ and self.seen_occ_today and hour >= 13.0:
            return False, False, comfort_now

        return True, comfort_soon, comfort_now

    def select_regime(
        self,
        is_occupied: bool,
        comfort_soon: bool,
        hour: float,
        dow: int,
        all_t_hat: Sequence[float],
        comfort_lo: float,
        comfort_hi: float,
        params: Mapping[str, float],
    ) -> tuple[str, float]:
        """Xác định chế độ (`occupied`, `precond`, `unoccupied`) và thời gian dẫn trước `lead_hr`."""
        tts = float(self.morning_start_hour) - hour
        lag_hr = params["precond_lag_hr"]
        if is_occupied:
            return "occupied", 0.0
        if comfort_soon:
            lead_hr = max(0.0, min(max(tts, 0.0), 1.0) - lag_hr)
            return "precond", lead_hr
        if dow < 5 and 1.0 < tts <= params["precond_max_lead_hr"]:
            req_heat_hr = max(
                (max(0.0, comfort_lo + 0.08 - th) / max(params["precond_heat_rate"], 0.5) for th in all_t_hat),
                default=0.0,
            )
            req_cool_hr = max(
                (max(0.0, th - (comfort_hi - 0.08)) / max(params["precond_cool_rate"], 0.5) for th in all_t_hat),
                default=0.0,
            )
            if max(req_heat_hr, req_cool_hr) > 1.0:
                return "precond", max(0.0, tts - lag_hr)
        return "unoccupied", 0.0
