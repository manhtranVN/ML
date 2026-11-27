"""Nhận dạng nhiệt động học trực tuyến 6 trạng thái (Kalman-RLS) + Smith Predictor cho từng vùng.

Trách nhiệm của module này:
- Học liên tục 6 tham số vật lý cho mỗi VAV zone: `theta = [b_z, a_wall, a_slab, c_out, d_0, d_ig]`
  + `b_z`: độ nhạy nhiệt theo công suất HVAC (K / kW).
  + `a_wall`, `a_slab`: tốc độ trao đổi nhiệt với tường (nhanh, tau~40p) và sàn bê tông (chậm, tau~4h).
  + `c_out`: hệ số truyền nhiệt qua vỏ công trình theo chênh lệch nhiệt độ ngoài trời `(T_out - T_z)`.
  + `d_0`: trôi nhiệt nền cố định.
  + `d_ig`: bước nhảy nhiệt nội sinh khi phòng bật chế độ hoạt động (`comfort_mode_raw`).
- Thực hiện Smith Predictor 1 bước để bù trễ điều khiển của bộ mô phỏng.
- Tính độ bất định hậu nghiệm `sigma_z` từ ma trận hiệp phương sai `P` để mở biên an toàn vừa đủ.
"""

import math
from typing import Any

import numpy as np


class ZoneThermalModel:
    """Bộ lọc Kalman-6 và trạng thái điều khiển cho một vùng VAV."""

    def __init__(self, zone_meta: dict[str, Any]) -> None:
        self.vav_id: str = zone_meta["vav_id"]
        self.zt_idx: int = int(zone_meta["zt_idx"])
        self.flow_sp_idx: int = int(zone_meta["flow_sp_idx"])
        self.damper_idx: int | None = zone_meta["damper_idx"]
        self.reheat_idx: int | None = zone_meta["reheat_idx"]

        self.v_max: float = 2.0
        # [b_z, a_wall, a_slab, c_out, d_0, d_ig]
        self.theta = np.array([0.40, 0.35, 0.05, 0.015, 0.0, 0.05], dtype=np.float64)
        self.P = np.diag([0.50, 0.25, 0.10, 0.02, 0.30, 0.10]).astype(np.float64)

        self.t_obs_prev: float | None = None
        self.t_wall_prev: float | None = None
        self.t_slab_prev: float | None = None
        self.u_prev1: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.u_prev2: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.cm_prev1: float = 0.0
        self.cm_prev2: float = 0.0
        self.oat_prev1: float = 295.0
        self.oat_prev2: float = 295.0

        self.last_flow: float = 0.0
        self.int_k: float = 0.0

    def _smith_predict(self, t_obs: float, t_wall: float, t_slab: float) -> float:
        """Dự đoán nhiệt độ `t_hat` sau 1 bước trễ đo đạc nhờ hành động vừa phát `u_prev1`."""
        ca1, t_sa1, q_rh1, on1 = self.u_prev1
        th = self.theta
        b_kw = float(th[0]) / 1000.0
        drift = (
            float(th[1]) * (t_wall - t_obs)
            + float(th[2]) * (t_slab - t_obs)
            + float(th[3]) * (self.oat_prev1 - t_obs)
            + float(th[4])
            + float(th[5]) * self.cm_prev1
        )
        if on1:
            t_hat = (t_obs + drift + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
        else:
            t_hat = t_obs + drift
        return min(max(t_hat, t_obs - 6.0), t_obs + 6.0)

    def update_and_predict(
        self, step_idx: int, t_obs: float, t_out: float, cm_f: float
    ) -> tuple[float, float, float, float]:
        """Cập nhật Kalman-6 và trả về `(t_hat, t_wall_k, t_slab_k, sigma_z)`."""
        if step_idx == 0 or self.t_obs_prev is None:
            self.t_obs_prev = t_obs
            self.t_wall_prev = t_obs
            self.t_slab_prev = t_obs
            t_hat = t_obs
            t_wall_k = t_obs
            t_slab_k = t_obs
        elif step_idx == 1:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat
        else:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            ca2, t_sa2, q_rh2, on2 = self.u_prev2
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            tp = self.t_obs_prev
            phi = np.array(
                [
                    q_exact_kw,
                    self.t_wall_prev - tp,
                    self.t_slab_prev - tp,
                    self.oat_prev2 - tp,
                    1.0,
                    self.cm_prev2,
                ],
                dtype=np.float64,
            )

            # Bước Predict hiệp phương sai (cộng nhiễu quá trình Q)
            p_cov = self.P.copy()
            p_cov[0, 0] += 3e-4 if abs(q_exact_kw) > 0.3 else 1e-6
            p_cov[1, 1] += 1e-4
            p_cov[2, 2] += 3e-5
            p_cov[3, 3] += 2e-5
            p_cov[4, 4] += 0.008
            p_cov[5, 5] += 2e-4 if self.cm_prev2 > 0.5 else 1e-6

            # Bước Update Kalman
            innov = (t_obs - tp) - float(phi @ self.theta)
            s_cov = float(phi @ p_cov @ phi) + 0.015
            k_gain = (p_cov @ phi) / s_cov
            th = self.theta + k_gain * innov
            th[0] = min(max(float(th[0]), 0.04), 2.50)
            th[1] = min(max(float(th[1]), 0.0), 0.85)
            th[2] = min(max(float(th[2]), 0.0), 0.45)
            th[3] = min(max(float(th[3]), 0.0), 0.25)
            th[4] = min(max(float(th[4]), -2.5), 2.5)
            th[5] = min(max(float(th[5]), 0.0), 2.0)

            p_cov = p_cov - np.outer(k_gain, phi @ p_cov)
            p_cov = 0.5 * (p_cov + p_cov.T)
            for i in range(6):
                p_cov[i, i] = min(max(float(p_cov[i, i]), 1e-6), 4.0)

            self.theta = th
            self.P = p_cov
            self.t_wall_prev = 0.88 * self.t_wall_prev + 0.12 * t_obs
            self.t_slab_prev = 0.98 * self.t_slab_prev + 0.02 * t_obs
            self.t_obs_prev = t_obs

            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat

        # Tính độ bất định hậu nghiệm từ P thay vì dùng threshold cứng
        phi_p = np.array(
            [0.0, t_wall_k - t_hat, t_slab_k - t_hat, t_out - t_hat, 1.0, cm_f],
            dtype=np.float64,
        )
        pred_var = max(0.0, float(phi_p @ self.P @ phi_p))
        sigma_z = min(max(math.sqrt(pred_var + 0.01), 0.05), 0.80)

        self.cm_prev2 = self.cm_prev1
        self.cm_prev1 = cm_f
        self.oat_prev2 = self.oat_prev1
        self.oat_prev1 = t_out
        return t_hat, t_wall_k, t_slab_k, sigma_z

    def predict_free_next(
        self, t_hat: float, t_wall_k: float, t_slab_k: float, t_out: float, cm_f: float
    ) -> float:
        """Dự đoán nhiệt độ vùng ở bước tiếp theo nếu tắt hoàn toàn HVAC."""
        th = self.theta
        return (
            t_hat
            + float(th[1]) * (t_wall_k - t_hat)
            + float(th[2]) * (t_slab_k - t_hat)
            + float(th[3]) * (t_out - t_hat)
            + float(th[4])
            + float(th[5]) * cm_f
        )

    def rollout_free_drift(
        self,
        t_start: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        steps: int,
    ) -> list[float]:
        """Mô phỏng quỹ đạo thả trôi tự do trong `steps` bước (dùng cho KKT cuối giờ)."""
        th = self.theta
        a_w, a_s, c_out, d_0, d_ig = (
            float(th[1]),
            float(th[2]),
            float(th[3]),
            float(th[4]),
            float(th[5]),
        )
        tz, tw, ts = t_start, t_wall_k, t_slab_k
        traj: list[float] = []
        for _ in range(steps):
            tz = tz + a_w * (tw - tz) + a_s * (ts - tz) + c_out * (t_out - tz) + d_0 + d_ig * cm_f
            tw = 0.88 * tw + 0.12 * tz
            ts = 0.98 * ts + 0.02 * tz
            traj.append(tz)
        return traj

    def record_action(
        self, ca_act: float, t_sa: float, q_reheat: float, on: bool, flow_m3s: float
    ) -> None:
        """Lưu hành động vừa gửi xuống simulator cho pha học Kalman sau 2 bước trễ."""
        self.u_prev2 = self.u_prev1
        self.u_prev1 = (ca_act, t_sa, q_reheat, on)
        self.last_flow = flow_m3s
