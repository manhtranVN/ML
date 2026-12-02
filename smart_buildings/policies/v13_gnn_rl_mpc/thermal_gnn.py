"""Nhận dạng nhiệt Physics-Constrained Graph Kalman-7 + Geometry Prior MLP (`v13_gnn_rl_mpc`).

Cơ sở khoa học:
- Yang, Gaidhane, Drgoňa et al. (*Energy and AI*, 2024): *Physics-constrained graph modeling
  for building thermal dynamics* — mở rộng phương trình truyền nhiệt thêm thành phần khuếch tán
  không âm giữa các phòng lân cận qua tường chung: `a_nbr * sum_j w_ij * (T_j - T_i)` (`a_nbr >= 0`).
- Bünning et al. (2022) + Huber innovation clipping + Smith Predictor 1 bước.
- Geometry-to-Thermal Prior MLP (`5 -> 16 (tanh) -> 3`): dự đoán tiên nghiệm `[b_z, c_out, a_nbr]`
  từ hình học phòng ngay tại `step = 0` cho các tòa nhà OOD chưa từng thấy.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


class GeomThermalPriorMLP:
    """Mạng MLP thuần NumPy ánh xạ hình học vùng -> tiên nghiệm tham số nhiệt."""

    IN_DIM = 5
    HID_DIM = 16
    OUT_DIM = 3

    def __init__(self, weights: Mapping[str, Any] | None = None) -> None:
        if weights is None:
            weights = self.init_zero()
        self.W1 = np.asarray(weights["W1"], dtype=np.float64).reshape(self.IN_DIM, self.HID_DIM)
        self.b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(self.HID_DIM)
        self.W2 = np.asarray(weights["W2"], dtype=np.float64).reshape(self.HID_DIM, self.OUT_DIM)
        self.b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(self.OUT_DIM)
        self.is_zero = (
            float(np.max(np.abs(self.W2))) == 0.0 and float(np.max(np.abs(self.b2))) == 0.0
        )

    @staticmethod
    def init_zero(seed: int = 13) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.normal(0.0, 0.25, size=(GeomThermalPriorMLP.IN_DIM, GeomThermalPriorMLP.HID_DIM)).tolist(),
            "b1": np.zeros(GeomThermalPriorMLP.HID_DIM, dtype=np.float64).tolist(),
            "W2": np.zeros((GeomThermalPriorMLP.HID_DIM, GeomThermalPriorMLP.OUT_DIM), dtype=np.float64).tolist(),
            "b2": np.zeros(GeomThermalPriorMLP.OUT_DIM, dtype=np.float64).tolist(),
        }

    def predict_prior(
        self, area_m2: float, ext_wall_ratio: float, nbr_degree: int, area_rel: float, v_max: float
    ) -> tuple[float, float, float]:
        """Trả về `(b_z_init, c_out_init, a_nbr_init)` bị chặn biên vật lý."""
        if self.is_zero:
            return 0.40, 0.015, 0.04
        x = np.array(
            [
                math.log(max(area_m2, 1.0)) / 4.0 - 0.8,
                min(max(ext_wall_ratio, 0.0), 1.0),
                min(max(float(nbr_degree), 0.0), 8.0) / 6.0,
                math.log(min(max(area_rel, 0.1), 5.0)),
                math.log(min(max(v_max, 0.1), 10.0)),
            ],
            dtype=np.float64,
        )
        h = np.tanh(x @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2)
        bz_0 = min(max(0.40 * math.exp(0.8 * float(out[0])), 0.08), 1.60)
        cout_0 = min(max(0.015 * math.exp(1.2 * float(out[1])), 0.002), 0.10)
        anbr_0 = min(max(0.04 + 0.08 * float(out[2]), 0.005), 0.20)
        return bz_0, cout_0, anbr_0


class GraphZoneThermalModel:
    """Bộ lọc Kalman-7 liên kết đồ thị phòng (`use_graph_kalman=True`) hoặc Kalman-6 (`False`)."""

    def __init__(self, zone_meta: Mapping[str, Any], use_graph_kalman: bool = True) -> None:
        self.vav_id: str = str(zone_meta["vav_id"])
        self.zt_idx: int = int(zone_meta["zt_idx"])
        self.flow_sp_idx: int = int(zone_meta["flow_sp_idx"])
        self.damper_idx: int | None = zone_meta["damper_idx"]
        self.reheat_idx: int | None = zone_meta["reheat_idx"]

        self.use_graph_kalman: bool = bool(use_graph_kalman)
        self.area_m2: float = float(zone_meta.get("area_m2", 25.0))
        self.area_rel: float = float(zone_meta.get("area_rel", 1.0))
        self.ext_wall_ratio: float = float(zone_meta.get("ext_wall_ratio", 0.4))
        self.nbr_degree: int = int(zone_meta.get("nbr_degree", 0))
        self.nbr_weights: dict[str, float] = dict(zone_meta.get("nbr_weights", {}))

        self.v_max: float = 2.0
        bz_0 = float(zone_meta.get("bz_prior", 0.40)) if self.use_graph_kalman else 0.40
        cout_0 = float(zone_meta.get("cout_prior", 0.015)) if self.use_graph_kalman else 0.015
        anbr_0 = float(zone_meta.get("anbr_prior", 0.04)) if (self.use_graph_kalman and self.nbr_weights) else 0.0

        # [b_z, a_wall, a_slab, c_out, d_0, d_ig, a_nbr]
        self.theta = np.array([bz_0, 0.35, 0.05, cout_0, 0.0, 0.05, anbr_0], dtype=np.float64)
        self.P = np.diag([0.50, 0.25, 0.10, 0.02, 0.30, 0.10, 0.02 if anbr_0 > 0.0 else 0.0]).astype(np.float64)

        self.t_obs_prev: float | None = None
        self.t_wall_prev: float | None = None
        self.t_slab_prev: float | None = None
        self.u_prev1: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.u_prev2: tuple[float, float, float, bool] = (0.0, 295.0, 0.0, False)
        self.cm_prev1: float = 0.0
        self.cm_prev2: float = 0.0
        self.oat_prev1: float = 295.0
        self.oat_prev2: float = 295.0
        self.nbr_prev1: float = 295.0
        self.nbr_prev2: float = 295.0

        self.last_flow: float = 0.0
        self.int_k: float = 0.0

    def _smith_predict(self, t_obs: float, t_wall: float, t_slab: float, t_nbr_1: float) -> float:
        ca1, t_sa1, q_rh1, on1 = self.u_prev1
        th = self.theta
        b_kw = float(th[0]) / 1000.0
        nbr_term = float(th[6]) * (t_nbr_1 - t_obs) if self.use_graph_kalman and self.nbr_weights else 0.0
        drift = (
            float(th[1]) * (t_wall - t_obs)
            + float(th[2]) * (t_slab - t_obs)
            + float(th[3]) * (self.oat_prev1 - t_obs)
            + float(th[4])
            + float(th[5]) * self.cm_prev1
            + nbr_term
        )
        if on1:
            t_hat = (t_obs + drift + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
        else:
            t_hat = t_obs + drift
        return min(max(t_hat, t_obs - 6.0), t_obs + 6.0)

    def update_and_predict(
        self,
        step_idx: int,
        t_obs: float,
        t_out: float,
        cm_f: float,
        t_nbr_now: float | None = None,
        huber_clip: float = 1.20,
    ) -> tuple[float, float, float, float]:
        """Cập nhật Graph Kalman với Huber clipping và trả về `(t_hat, t_wall_k, t_slab_k, sigma_z)`."""
        nbr_cur = t_obs if t_nbr_now is None else float(t_nbr_now)
        if step_idx == 0 or self.t_obs_prev is None:
            self.t_obs_prev = t_obs
            self.t_wall_prev = t_obs
            self.t_slab_prev = t_obs
            self.nbr_prev1 = nbr_cur
            self.nbr_prev2 = nbr_cur
            t_hat = t_obs
            t_wall_k = t_obs
            t_slab_k = t_obs
        elif step_idx == 1:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev, self.nbr_prev1)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat
        else:
            assert self.t_wall_prev is not None and self.t_slab_prev is not None
            ca2, t_sa2, q_rh2, on2 = self.u_prev2
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            tp = self.t_obs_prev
            use_nbr = self.use_graph_kalman and bool(self.nbr_weights)
            d_nbr_2 = (self.nbr_prev2 - tp) if use_nbr else 0.0
            phi = np.array(
                [
                    q_exact_kw,
                    self.t_wall_prev - tp,
                    self.t_slab_prev - tp,
                    self.oat_prev2 - tp,
                    1.0,
                    self.cm_prev2,
                    d_nbr_2,
                ],
                dtype=np.float64,
            )

            p_cov = self.P.copy()
            p_cov[0, 0] += 3e-4 if abs(q_exact_kw) > 0.3 else 1e-6
            p_cov[1, 1] += 1e-4
            p_cov[2, 2] += 3e-5
            p_cov[3, 3] += 2e-5
            p_cov[4, 4] += 0.008
            p_cov[5, 5] += 2e-4 if self.cm_prev2 > 0.5 else 1e-6
            if use_nbr:
                p_cov[6, 6] += 2e-5

            innov = (t_obs - tp) - float(phi @ self.theta)
            innov_eff = min(max(innov, -huber_clip), huber_clip)

            s_cov = float(phi @ p_cov @ phi) + 0.015
            k_gain = (p_cov @ phi) / s_cov
            th = self.theta + k_gain * innov_eff
            th[0] = min(max(float(th[0]), 0.04), 2.50)
            th[1] = min(max(float(th[1]), 0.0), 0.85)
            th[2] = min(max(float(th[2]), 0.0), 0.45)
            th[3] = min(max(float(th[3]), 0.0), 0.25)
            th[4] = min(max(float(th[4]), -2.5), 2.5)
            th[5] = min(max(float(th[5]), 0.0), 2.0)
            th[6] = min(max(float(th[6]), 0.0), 0.35) if use_nbr else 0.0

            p_cov = p_cov - np.outer(k_gain, phi @ p_cov)
            p_cov = 0.5 * (p_cov + p_cov.T)
            n_dim = 7 if use_nbr else 6
            for i in range(n_dim):
                p_cov[i, i] = min(max(float(p_cov[i, i]), 1e-6), 4.0)
            if not use_nbr:
                p_cov[6, :] = 0.0
                p_cov[:, 6] = 0.0

            self.theta = th
            self.P = p_cov
            self.t_wall_prev = 0.88 * self.t_wall_prev + 0.12 * t_obs
            self.t_slab_prev = 0.98 * self.t_slab_prev + 0.02 * t_obs
            self.t_obs_prev = t_obs

            t_hat = self._smith_predict(t_obs, self.t_wall_prev, self.t_slab_prev, self.nbr_prev1)
            t_wall_k = 0.88 * self.t_wall_prev + 0.12 * t_hat
            t_slab_k = 0.98 * self.t_slab_prev + 0.02 * t_hat

        d_nbr_p = (nbr_cur - t_hat) if (self.use_graph_kalman and self.nbr_weights) else 0.0
        phi_p = np.array(
            [0.0, t_wall_k - t_hat, t_slab_k - t_hat, t_out - t_hat, 1.0, cm_f, d_nbr_p],
            dtype=np.float64,
        )
        pred_var = max(0.0, float(phi_p @ self.P @ phi_p))
        sigma_z = min(max(math.sqrt(pred_var + 0.01), 0.05), 0.80)

        self.cm_prev2 = self.cm_prev1
        self.cm_prev1 = cm_f
        self.oat_prev2 = self.oat_prev1
        self.oat_prev1 = t_out
        self.nbr_prev2 = self.nbr_prev1
        self.nbr_prev1 = nbr_cur
        return t_hat, t_wall_k, t_slab_k, sigma_z

    def predict_free_next(
        self,
        t_hat: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        t_nbr: float | None = None,
    ) -> float:
        """Dự đoán nhiệt độ vùng ở bước kế tiếp khi tắt HVAC (có truyền nhiệt lân cận)."""
        th = self.theta
        nbr_term = (
            float(th[6]) * (float(t_nbr) - t_hat)
            if (self.use_graph_kalman and self.nbr_weights and t_nbr is not None)
            else 0.0
        )
        return (
            t_hat
            + float(th[1]) * (t_wall_k - t_hat)
            + float(th[2]) * (t_slab_k - t_hat)
            + float(th[3]) * (t_out - t_hat)
            + float(th[4])
            + float(th[5]) * cm_f
            + nbr_term
        )

    def rollout_free_drift(
        self,
        t_start: float,
        t_wall_k: float,
        t_slab_k: float,
        t_out: float,
        cm_f: float,
        steps: int,
        t_nbr: float | None = None,
    ) -> list[float]:
        """Mô phỏng quỹ đạo thả trôi tự do `steps` bước."""
        th = self.theta
        a_w, a_s, c_out, d_0, d_ig, a_nbr = (
            float(th[1]),
            float(th[2]),
            float(th[3]),
            float(th[4]),
            float(th[5]),
            float(th[6]) if (self.use_graph_kalman and self.nbr_weights and t_nbr is not None) else 0.0,
        )
        nbr_ref = t_start if t_nbr is None else float(t_nbr)
        tz, tw, ts = t_start, t_wall_k, t_slab_k
        traj: list[float] = []
        for _ in range(steps):
            tz = (
                tz
                + a_w * (tw - tz)
                + a_s * (ts - tz)
                + c_out * (t_out - tz)
                + d_0
                + d_ig * cm_f
                + a_nbr * (nbr_ref - tz)
            )
            tw = 0.88 * tw + 0.12 * tz
            ts = 0.98 * ts + 0.02 * tz
            traj.append(tz)
        return traj

    def record_action(
        self,
        ca_act: float,
        t_sa: float,
        q_reheat: float,
        on: bool,
        flow_m3s: float,
    ) -> None:
        self.u_prev2 = self.u_prev1
        self.u_prev1 = (ca_act, t_sa, q_reheat, on)
        self.last_flow = flow_m3s
