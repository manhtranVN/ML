"""Neural-Residual Physics + Multi-Horizon Kalman-RLS Smith Predictor HVAC Policy (v4).

Two-layer size-invariant adaptive controller for Kaggle-scale ML training:
1. Physical backbone: Phase-aligned 3-state Kalman-RLS [b_z, a_z, d_z] system
   identification + 1-step implicit Smith Predictor + anti-windup integrator +
   deficit-gated Just-In-Time preconditioning + implicit AHU/VAV/HWS physics.
2. ML Module A: Multi-Horizon Thermal-Drift Forecaster (16 features -> 2 outputs:
   [delta_d_30m, delta_d_120m], pure-NumPy multi-layer forward pass).
3. ML Module B: Size-Invariant Per-Zone Neural Residual Control Head (8 -> 8 tanh
   -> 3 tanh, outputting bounded per-zone adaptive deltas [d_m_lo, d_m_hi, d_gamma]).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

# Physical constants matching simulator VAV / AHU / HWS
AIR_DENSITY = 1.2  # kg/m^3
AIR_HEAT_CAPACITY = 1006.0  # J/(kg*K)
AIR_CP_VOL = AIR_DENSITY * AIR_HEAT_CAPACITY  # 1207.2 W*s/(m^3*K)
DEFAULT_C_W_MAX = 561.0  # 0.108 * sqrt(20) / 3600 * 1000 * 4180 W/K

MIN_STATIC_PRESSURE_PA = 200.0
DESIGN_STATIC_PRESSURE_PA = 2000.0
ECON_K_PER_PA = 0.00322
MAX_RECIRCULATION = 0.7
MIN_DAMPER = 0.1
MAX_DISCHARGE_TEMP_K = 308.15
Q_NOISE_FLOOR_W = 50.0

CONTROL_HEAD_DIM = 99  # 8*8 + 8 + 8*3 + 3

V4_FORECASTER_FEATURES: tuple[str, ...] = (
    "(t_out - t_hat)/20",
    "((t_out - t_hat)/20)^2",
    "d_oat_step",
    "d_oat_3h",
    "sin(hod)",
    "cos(hod)",
    "sin(dow)",
    "cos(dow)",
    "is_weekday",
    "is_occupied",
    "comfort_soon",
    "tts_norm",
    "ttc_norm",
    "(t_wall - t_hat)/5",
    "b_z_kalman",
    "d_z_kalman",
)

DEFAULT_V4_PARAMS: dict[str, float] = {
    "margin_lo_base": 0.06,
    "margin_hi_base": 0.06,
    "k_unc_margin": 0.12,
    "coast_hours": 0.50,
    "gamma_heat": 0.85,
    "gamma_cool": 0.85,
    "ki_zone": 0.08,
    "w_ml_drift": 0.40,
    "w_ml_med": 0.25,
    "precond_heat_rate": 6.0,
    "precond_cool_rate": 8.0,
    "precond_max_lead_hr": 2.5,
    "unocc_heat_guard": 26.0,
    "unocc_cool_guard": 18.0,
    "hws_base_temp": 316.0,
}

V4_PARAM_NAMES: tuple[str, ...] = tuple(DEFAULT_V4_PARAMS.keys())

V4_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "margin_lo_base": (0.0, 0.35),
    "margin_hi_base": (0.0, 0.35),
    "k_unc_margin": (0.0, 0.60),
    "coast_hours": (0.0, 1.50),
    "gamma_heat": (0.55, 1.00),
    "gamma_cool": (0.55, 1.00),
    "ki_zone": (0.0, 0.25),
    "w_ml_drift": (0.0, 1.00),
    "w_ml_med": (0.0, 1.00),
    "precond_heat_rate": (1.5, 12.0),
    "precond_cool_rate": (3.0, 18.0),
    "precond_max_lead_hr": (1.0, 3.5),
    "unocc_heat_guard": (8.0, 36.0),
    "unocc_cool_guard": (4.0, 28.0),
    "hws_base_temp": (310.0, 330.0),
}


def _numeric_suffix(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def init_zero_control_head(seed: int = 42) -> dict[str, Any]:
    """Initialize 8->8(tanh)->3(tanh) control head with zero final weights."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.25, size=(8, 8))
    b1 = np.zeros(8, dtype=np.float64)
    w2 = np.zeros((8, 3), dtype=np.float64)
    b2 = np.zeros(3, dtype=np.float64)
    return {
        "W1": [[float(x) for x in row] for row in w1],
        "b1": [float(x) for x in b1],
        "W2": [[float(x) for x in row] for row in w2],
        "b2": [float(x) for x in b2],
    }


def pack_control_head(weights: Mapping[str, Any]) -> np.ndarray:
    """Flatten control head dict into a 99-element float64 vector."""
    w1 = np.asarray(weights["W1"], dtype=np.float64).reshape(8, 8)
    b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(8)
    w2 = np.asarray(weights["W2"], dtype=np.float64).reshape(8, 3)
    b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(3)
    return np.concatenate([w1.ravel(), b1, w2.ravel(), b2]).astype(np.float64)


def unpack_control_head(vec: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Unpack a 99-element weight vector into control head dict."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != CONTROL_HEAD_DIM:
        raise ValueError(f"Expected {CONTROL_HEAD_DIM} weights, got {arr.size}")
    w1 = arr[:64].reshape(8, 8)
    b1 = arr[64:72]
    w2 = arr[72:96].reshape(8, 3)
    b2 = arr[96:99]
    return {
        "W1": [[float(x) for x in row] for row in w1],
        "b1": [float(x) for x in b1],
        "W2": [[float(x) for x in row] for row in w2],
        "b2": [float(x) for x in b2],
    }


def load_v4_artifacts(path: Path | str) -> dict[str, Any]:
    """Load unified trained_artifacts.json from disk."""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


class NeuralResidualPhysicsPolicy:
    """Zero-shot generalizable v4 Kalman-RLS + Smith Predictor + ML Forecaster + Control Head."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        params: Mapping[str, float] | None = None,
        forecaster_weights: Mapping[str, Any] | None = None,
        control_head_weights: Mapping[str, Any] | None = None,
        record_trace: bool = False,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.record_trace = bool(record_trace)
        self.trace_buffer: list[tuple[int, str, list[float], float]] = []

        # Merged parameters clamped within design bounds
        p = dict(DEFAULT_V4_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V4_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)
        if forecaster_weights is None:
            p["w_ml_drift"] = 0.0
            p["w_ml_med"] = 0.0
        self.params = p

        # Optional Stage-A multi-horizon forecaster (pure-NumPy multi-layer pass)
        self.has_forecaster = False
        self.fc_x_mean = np.zeros(len(V4_FORECASTER_FEATURES), dtype=np.float64)
        self.fc_x_scale = np.ones(len(V4_FORECASTER_FEATURES), dtype=np.float64)
        self.fc_layers: list[dict[str, Any]] = []
        if forecaster_weights is not None:
            self.fc_x_mean = np.asarray(forecaster_weights["x_mean"], dtype=np.float64)
            self.fc_x_scale = np.maximum(
                np.asarray(forecaster_weights["x_scale"], dtype=np.float64), 1e-6
            )
            layers_raw = forecaster_weights.get("layers")
            if layers_raw is not None:
                self.fc_layers = [
                    {
                        "W": np.asarray(layer["W"], dtype=np.float64),
                        "b": np.asarray(layer["b"], dtype=np.float64).reshape(-1),
                        "act": str(layer.get("act", "linear")),
                    }
                    for layer in layers_raw
                ]
            else:
                model_type = str(forecaster_weights.get("model_type", "mlp"))
                w1 = forecaster_weights.get("W1", [])
                b1 = forecaster_weights.get("b1", [])
                w2 = np.asarray(forecaster_weights["W2"], dtype=np.float64)
                if w2.ndim == 1:
                    w2 = w2[:, None]
                b2 = np.asarray(forecaster_weights["b2"], dtype=np.float64).reshape(-1)
                if model_type != "ridge" and len(w1) > 0:
                    self.fc_layers.append(
                        {
                            "W": np.asarray(w1, dtype=np.float64),
                            "b": np.asarray(b1, dtype=np.float64).reshape(-1),
                            "act": "tanh",
                        }
                    )
                self.fc_layers.append({"W": w2, "b": b2, "act": "linear"})
            self.has_forecaster = len(self.fc_layers) > 0

        # Optional Stage-B2 size-invariant per-zone neural residual control head
        self.has_control_head = False
        self.ch_W1 = np.zeros((8, 8), dtype=np.float64)
        self.ch_b1 = np.zeros(8, dtype=np.float64)
        self.ch_W2 = np.zeros((8, 3), dtype=np.float64)
        self.ch_b2 = np.zeros(3, dtype=np.float64)
        if control_head_weights is not None:
            self.ch_W1 = np.asarray(control_head_weights["W1"], dtype=np.float64)
            self.ch_b1 = np.asarray(
                control_head_weights["b1"], dtype=np.float64
            ).reshape(-1)
            self.ch_W2 = np.asarray(control_head_weights["W2"], dtype=np.float64)
            self.ch_b2 = np.asarray(
                control_head_weights["b2"], dtype=np.float64
            ).reshape(-1)
            self.has_control_head = True

        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])

        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data.get("water_indices", []))
        self.recirculation_indices = list(
            building_meta_data.get("recirculation_indices", [])
        )
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        self.comfort_lo, self.comfort_hi = map(
            float, building_meta_data["comfort_temp_window"]
        )
        self.eco_lo, self.eco_hi = map(float, building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        # Zone temperature observation normalization
        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        if "sample_std" in zt_norm:
            self.zone_temp_std = float(zt_norm["sample_std"])
        else:
            self.zone_temp_std = math.sqrt(float(zt_norm.get("sample_variance", 25.0)))

        # Action normalization bounds
        self.act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.water_temp_bounds = self._find_bounds(
            ("supply_water_temperature_setpoint",), (310.0, 350.0)
        )
        self.water_dp_bounds = self._find_bounds(
            ("differential_pressure_setpoint",), (0.0, 20.0)
        )
        self.damper_bounds = self._find_bounds(
            ("supply_air_damper_percentage_command",), (0.0, 1.0)
        )
        self.reheat_bounds = self._find_bounds(
            ("reheat_valve_percentage_command",), (0.0, 1.0)
        )

        # Common observation field indices
        field_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_now_idx = field_to_idx.get("comfort_mode_now", -1)
        self.comfort_soon_idx = field_to_idx.get("comfort_mode_soon", -1)
        self.num_occupants_idx = field_to_idx.get("num_occupants", -1)
        self.hod_sin_idx = field_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = field_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = field_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = field_to_idx.get("dow_cos_000", -1)
        self.hws_temp_sensor_idx = field_to_idx.get(
            "hws_supply_water_temperature_sensor", -1
        )

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1]
            if len(self.pressure_indices) > self.n_ahu
            else None
        )
        self.water_discrete_idx = (
            self.n_discrete - 1 if self.n_discrete > self.n_ahu else -1
        )

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[dict[str, Any]] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                zt_idx = field_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if zt_idx is None:
                    continue
                flow_sp_idx = field_to_idx.get(
                    f"{vav_id}_supply_air_flowrate_setpoint", -1
                )
                act = self.zone_action_indices.get(vav_id, {})
                zones.append(
                    {
                        "vav_id": vav_id,
                        "zt_idx": int(zt_idx),
                        "flow_sp_idx": int(flow_sp_idx),
                        "damper_idx": act.get("supply_air_damper_percentage_command"),
                        "reheat_idx": act.get("reheat_valve_percentage_command"),
                        "v_max": 2.0,
                        # Phase-aligned Kalman-RLS & Smith Predictor state
                        "theta": np.array([0.40, 0.35, 0.0], dtype=np.float64),
                        "P": np.diag([0.50, 0.25, 0.50]).astype(np.float64),
                        "t_obs_prev": None,
                        "t_wall_prev": None,
                        "u_prev1": (0.0, 295.0, 0.0, False),
                        "u_prev2": (0.0, 295.0, 0.0, False),
                        "int_k": 0.0,
                    }
                )

            sat_bounds = self._find_bounds(
                (
                    f"{ahu_id}_supply_air_temperature_setpoint",
                    "supply_air_temperature_setpoint",
                ),
                (285.0, 305.0),
            )
            press_bounds = self._find_bounds(
                (
                    f"{ahu_id}_supply_air_static_pressure_setpoint",
                    "supply_air_static_pressure_setpoint",
                ),
                (0.0, 2000.0),
            )
            recirc_bounds = self._find_bounds(
                (
                    f"{ahu_id}_recirculation_percentage_command",
                    "recirculation_percentage_command",
                ),
                (0.0, 1.0),
            )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": (
                        self.pressure_indices[i]
                        if i < len(self.pressure_indices)
                        else None
                    ),
                    "recirc_idx": (
                        self.recirculation_indices[i]
                        if i < len(self.recirculation_indices)
                        else None
                    ),
                    "run_discrete_idx": i if i < self.n_discrete else -1,
                    "oat_idx": field_to_idx.get(
                        f"ahs_{ahu_id}_outside_air_temperature_sensor", -1
                    ),
                    "sat_bounds": sat_bounds,
                    "press_bounds": press_bounds,
                    "recirc_bounds": recirc_bounds,
                    "zones": zones,
                    "guard_active": False,
                }
            )

        self.step_idx: int = 0
        self.oat_hist: list[float] = []
        self.min_occ_seen: float | None = None
        self.max_occ_seen: float | None = None

    @classmethod
    def from_artifacts(
        cls,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        artifacts: Mapping[str, Any] | None = None,
        record_trace: bool = False,
    ) -> "NeuralResidualPhysicsPolicy":
        """Instantiate policy directly from unified trained_artifacts.json."""
        art = artifacts or {}
        return cls(
            building_meta_data=building_meta_data,
            action_spec=action_spec,
            params=art.get("policy_params"),
            forecaster_weights=art.get("forecaster_weights"),
            control_head_weights=art.get("control_head_weights"),
            record_trace=record_trace,
        )

    def _find_bounds(
        self, substrings: tuple[str, ...], default: tuple[float, float]
    ) -> tuple[float, float]:
        for substr in substrings:
            if substr in self.act_norm:
                entry = self.act_norm[substr]
                return (
                    float(entry.get("min_native_value", default[0])),
                    float(entry.get("max_native_value", default[1])),
                )
            for k, entry in self.act_norm.items():
                if substr in k:
                    return (
                        float(entry.get("min_native_value", default[0])),
                        float(entry.get("max_native_value", default[1])),
                    )
        return default

    @staticmethod
    def _normalize_to_action(value: float, lo: float, hi: float) -> float:
        span = hi - lo
        if span <= 1e-9:
            return 0.0
        norm = 2.0 * (value - lo) / span - 1.0
        if norm < -1.0:
            return -1.0
        if norm > 1.0:
            return 1.0
        return float(norm)

    @staticmethod
    def _cyclic_angle(sin_val: float, cos_val: float) -> float:
        angle = math.atan2(sin_val, cos_val)
        if angle < 0.0:
            angle += 2.0 * math.pi
        return angle

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        if self.hod_sin_idx >= 0 and self.hod_cos_idx >= 0:
            s = float(obs[self.hod_sin_idx])
            c = float(obs[self.hod_cos_idx])
            hour = (
                24.0 * self._cyclic_angle(s, c) / (2.0 * math.pi)
                if math.isfinite(s) and math.isfinite(c)
                else 12.0
            )
        else:
            hour = 12.0

        if self.dow_sin_idx >= 0 and self.dow_cos_idx >= 0:
            s = float(obs[self.dow_sin_idx])
            c = float(obs[self.dow_cos_idx])
            dow = (
                int(math.floor(7.0 * self._cyclic_angle(s, c) / (2.0 * math.pi))) % 7
                if math.isfinite(s) and math.isfinite(c)
                else 0
            )
        else:
            dow = 0

        return hour, dow

    def _detect_occupancy(
        self, obs: np.ndarray, hour: float, dow: int
    ) -> tuple[bool, bool, bool]:
        if self.comfort_now_idx >= 0 and math.isfinite(float(obs[self.comfort_now_idx])):
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            comfort_now = (dow < 5) and (
                self.morning_start_hour <= hour < self.evening_start_hour
            )

        if self.comfort_soon_idx >= 0 and math.isfinite(
            float(obs[self.comfort_soon_idx])
        ):
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5
        else:
            comfort_soon = False

        has_occupants = False
        if self.num_occupants_idx >= 0:
            occ_val = float(obs[self.num_occupants_idx])
            if math.isfinite(occ_val):
                if self.min_occ_seen is None or occ_val < self.min_occ_seen:
                    self.min_occ_seen = occ_val
                if self.max_occ_seen is None or occ_val > self.max_occ_seen:
                    self.max_occ_seen = occ_val
                has_occupants = occ_val > (self.min_occ_seen + 1e-4)

        is_occupied = comfort_now or has_occupants
        return is_occupied, comfort_soon, comfort_now

    def _denormalize_temp(self, norm_val: float, fallback: float) -> float:
        if not math.isfinite(norm_val):
            return fallback
        return norm_val * self.zone_temp_std + self.zone_temp_mean

    def _kalman_and_smith(
        self, z: dict[str, Any], t_obs: float
    ) -> tuple[float, float, float]:
        """Phase-aligned 3-state Kalman RLS update + 1-step implicit Smith Predictor."""
        if self.step_idx == 0 or z["t_obs_prev"] is None:
            z["t_obs_prev"] = t_obs
            z["t_wall_prev"] = t_obs
            t_hat = t_obs
            t_wall_k = t_obs
        elif self.step_idx == 1:
            ca1, t_sa1, q_rh1, on1 = z["u_prev1"]
            theta = z["theta"]
            b_kw = theta[0] / 1000.0
            a_w = theta[1]
            d_w = theta[2]
            if on1:
                t_hat = (
                    t_obs
                    + a_w * (z["t_wall_prev"] - t_obs)
                    + d_w
                    + b_kw * (ca1 * t_sa1 + q_rh1)
                ) / (1.0 + b_kw * ca1)
            else:
                t_hat = t_obs + a_w * (z["t_wall_prev"] - t_obs) + d_w
            t_hat = min(max(t_hat, t_obs - 6.0), t_obs + 6.0)
            t_wall_k = 0.88 * z["t_wall_prev"] + 0.12 * t_hat
        else:
            ca2, t_sa2, q_rh2, on2 = z["u_prev2"]
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            phi = np.array(
                [q_exact_kw, z["t_wall_prev"] - z["t_obs_prev"], 1.0],
                dtype=np.float64,
            )
            P = z["P"].copy()
            P[0, 0] += 1e-5
            P[1, 1] += 1e-4
            P[2, 2] += 0.025

            y = t_obs - z["t_obs_prev"]
            innov = y - float(phi @ z["theta"])
            S = float(phi @ P @ phi) + 0.025
            K = (P @ phi) / S
            theta = z["theta"] + K * innov
            theta[0] = min(max(float(theta[0]), 0.04), 2.50)
            theta[1] = min(max(float(theta[1]), 0.0), 0.85)
            theta[2] = min(max(float(theta[2]), -5.0), 5.0)

            P = P - np.outer(K, phi @ P)
            P = 0.5 * (P + P.T)
            P[0, 0] = min(max(float(P[0, 0]), 1e-5), 4.0)
            P[1, 1] = min(max(float(P[1, 1]), 1e-5), 4.0)
            P[2, 2] = min(max(float(P[2, 2]), 1e-5), 4.0)

            z["theta"] = theta
            z["P"] = P

            z["t_wall_prev"] = 0.88 * z["t_wall_prev"] + 0.12 * t_obs
            z["t_obs_prev"] = t_obs

            ca1, t_sa1, q_rh1, on1 = z["u_prev1"]
            b_kw = theta[0] / 1000.0
            a_w = theta[1]
            d_w = theta[2]
            if on1:
                t_hat = (
                    t_obs
                    + a_w * (z["t_wall_prev"] - t_obs)
                    + d_w
                    + b_kw * (ca1 * t_sa1 + q_rh1)
                ) / (1.0 + b_kw * ca1)
            else:
                t_hat = t_obs + a_w * (z["t_wall_prev"] - t_obs) + d_w
            t_hat = min(max(t_hat, t_obs - 6.0), t_obs + 6.0)
            t_wall_k = 0.88 * z["t_wall_prev"] + 0.12 * t_hat

        phi_p = np.array([0.0, t_wall_k - t_hat, 1.0], dtype=np.float64)
        pred_var = max(0.0, float(phi_p @ z["P"] @ phi_p))
        sigma_z = min(max(math.sqrt(pred_var + 0.01), 0.05), 0.80)
        return t_hat, t_wall_k, sigma_z

    def _predict_ml_drift(self, x_feat: list[float]) -> tuple[float, float]:
        if not self.has_forecaster or (
            self.params["w_ml_drift"] <= 0.0
            and self.params["w_ml_med"] <= 0.0
            and not self.has_control_head
        ):
            return 0.0, 0.0
        x = np.asarray(x_feat, dtype=np.float64)
        h = (x - self.fc_x_mean) / self.fc_x_scale
        for layer in self.fc_layers:
            h = h @ layer["W"] + layer["b"]
            act = layer["act"]
            if act == "tanh":
                h = np.tanh(h)
            elif act == "silu":
                h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
            elif act == "relu":
                h = np.maximum(0.0, h)
        out = np.asarray(h, dtype=np.float64).reshape(-1)
        d30 = min(max(float(out[0]), -0.45), 0.45) if out.size >= 1 else 0.0
        d120 = min(max(float(out[1]), -0.45), 0.45) if out.size >= 2 else 0.0
        return d30, d120

    def _predict_control_head(
        self,
        d_temp_norm: float,
        t_hat: float,
        t_wall_k: float,
        sigma_z: float,
        d_z: float,
        delta_d_30m: float,
        coast_scale: float,
        b_z: float,
    ) -> tuple[float, float, float]:
        if not self.has_control_head:
            return 0.0, 0.0, 0.0
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        z_ctx = np.array(
            [
                d_temp_norm,
                (t_hat - t_mid) / 3.0,
                (t_wall_k - t_hat) / 5.0,
                sigma_z,
                d_z,
                delta_d_30m,
                coast_scale,
                b_z,
            ],
            dtype=np.float64,
        )
        h = np.tanh(z_ctx @ self.ch_W1 + self.ch_b1)
        out = np.tanh(h @ self.ch_W2 + self.ch_b2)
        return (
            0.12 * float(out[0]),
            0.12 * float(out[1]),
            0.15 * float(out[2]),
        )

    @staticmethod
    def _compute_heat_static_pressure(
        zones: list[dict[str, Any]],
        t_targets_lo: list[float],
        q_reqs: list[float],
        t_sa_actual: float,
        t_w_sensor: float,
        p_floor: float,
        p_hi: float,
    ) -> float:
        if t_w_sensor <= t_sa_actual + 0.5:
            return p_floor
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        ca_sat = (
            DEFAULT_C_W_MAX
            * max(t_w_sensor - t_sa_actual, 0.0)
            / max(t_cap - t_sa_actual, 0.5)
        )
        p_ratio_sq = 0.0
        for z, t_lo_z, q in zip(zones, t_targets_lo, q_reqs):
            if q > Q_NOISE_FLOOR_W:
                if t_sa_actual > t_lo_z + 0.5:
                    v_req = q / (AIR_CP_VOL * (t_sa_actual - t_lo_z))
                elif t_cap > t_lo_z + 0.2:
                    q_eff = min(q, ca_sat * (t_cap - t_lo_z))
                    v_req = q_eff / (AIR_CP_VOL * (t_cap - t_lo_z))
                else:
                    v_req = 0.0
                p_ratio_sq = max(p_ratio_sq, (v_req / max(z["v_max"], 0.05)) ** 2)
        return min(max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params

        hour, dow = self._decode_time(obs)
        is_occupied, comfort_soon, comfort_now = self._detect_occupancy(obs, hour, dow)

        # Hot water temperature sensor (raw Kelvin)
        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)

        # Finite OAT average across AHUs + 30-min slope + 3-hr delta
        oats: list[float] = []
        for ahu in self.ahu_controllers:
            if ahu["oat_idx"] >= 0:
                val = float(obs[ahu["oat_idx"]])
                if math.isfinite(val):
                    oats.append(val)
        mean_oat = float(np.mean(oats)) if oats else 295.0

        if len(self.oat_hist) >= 6:
            d_oat_step = (mean_oat - self.oat_hist[-6]) / 6.0
        elif len(self.oat_hist) >= 1:
            d_oat_step = (mean_oat - self.oat_hist[0]) / float(len(self.oat_hist))
        else:
            d_oat_step = 0.0

        if len(self.oat_hist) >= 2:
            d_oat_3h = min(max((mean_oat - self.oat_hist[0]) / 10.0, -2.0), 2.0)
        else:
            d_oat_3h = 0.0

        self.oat_hist.append(mean_oat)
        if len(self.oat_hist) > 36:
            self.oat_hist.pop(0)

        # Decode sensors, update Kalman-RLS & Smith Predictor
        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        all_t_hat: list[float] = []
        ahu_states: list[list[tuple[float, float, float]]] = []

        for ahu in self.ahu_controllers:
            z_states: list[tuple[float, float, float]] = []
            for z in ahu["zones"]:
                t_obs = self._denormalize_temp(float(obs[z["zt_idx"]]), fallback_temp)
                fidx = z["flow_sp_idx"]
                if fidx >= 0:
                    raw_f = float(obs[fidx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z["v_max"] = min(max(raw_f, 0.05), 10.0)

                t_hat, t_wall_k, sigma_z = self._kalman_and_smith(z, t_obs)
                z_states.append((t_hat, t_wall_k, sigma_z))
                all_t_hat.append(t_hat)
            ahu_states.append(z_states)

        # Occupancy / Deficit-gated Just-In-Time (JIT) preconditioning regime decision
        tts = float(self.morning_start_hour) - hour
        lead_hr = 0.0
        if is_occupied:
            regime = "occupied"
            hrs_to_close = (
                max(0.0, float(self.evening_start_hour) - hour)
                if comfort_now
                else 1.0
            )
            coast_scale = (
                min(1.0, hrs_to_close / p["coast_hours"])
                if (p["coast_hours"] > 1e-3 and comfort_now)
                else 1.0
            )
        else:
            coast_scale = 1.0
            if comfort_soon:
                regime = "precond"
                lead_hr = max(0.0, min(max(tts, 0.0), 1.0) - 0.10)
            elif dow < 5 and 1.0 < tts <= p["precond_max_lead_hr"]:
                req_heat_hr = max(
                    (
                        max(0.0, self.comfort_lo + 0.12 - th)
                        / max(p["precond_heat_rate"], 0.5)
                        for th in all_t_hat
                    ),
                    default=0.0,
                )
                req_cool_hr = max(
                    (
                        max(0.0, th - (self.comfort_hi - 0.10))
                        / max(p["precond_cool_rate"], 0.5)
                        for th in all_t_hat
                    ),
                    default=0.0,
                )
                if max(req_heat_hr, req_cool_hr) > 1.0:
                    regime = "precond"
                    lead_hr = max(0.0, tts - 0.10)
                else:
                    regime = "unoccupied"
            else:
                regime = "unoccupied"

        # Precompute cyclical time features for Forecaster
        hod_rad = 2.0 * math.pi * (hour / 24.0)
        sin_h = math.sin(hod_rad)
        cos_h = math.cos(hod_rad)
        dow_rad = 2.0 * math.pi * (float(dow) / 7.0)
        sin_dow = math.sin(dow_rad)
        cos_dow = math.cos(dow_rad)
        is_wkday_f = float(dow < 5)
        is_occ_f = float(is_occupied)
        is_soon_f = float(comfort_soon)
        tts_norm = min(max((float(self.morning_start_hour) - hour) / 4.0, 0.0), 1.0)
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 2.0, 0.0), 1.0)

        any_building_heat = False
        max_building_heat_err = 0.0

        # Pass 1: Compute per-zone target bands, ML drift, neural residual head, Q_req, and AHU setpoints
        ahu_plans: list[dict[str, Any]] = []
        for ahu, z_states in zip(self.ahu_controllers, ahu_states):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            t_out = mean_oat
            if ahu["oat_idx"] >= 0:
                v = float(obs[ahu["oat_idx"]])
                if math.isfinite(v):
                    t_out = v

            t_hats: list[float] = []
            t_free_nexts: list[float] = []
            t_lo_list: list[float] = []
            t_hi_list: list[float] = []
            gamma_h_list: list[float] = []
            gamma_c_list: list[float] = []
            q_reqs: list[float] = []

            for z, (t_hat, t_wall_k, sigma_z) in zip(ahu["zones"], z_states):
                d_temp_norm = (t_out - t_hat) / 20.0
                x_feat = [
                    d_temp_norm,
                    d_temp_norm * d_temp_norm,
                    d_oat_step,
                    d_oat_3h,
                    sin_h,
                    cos_h,
                    sin_dow,
                    cos_dow,
                    is_wkday_f,
                    is_occ_f,
                    is_soon_f,
                    tts_norm,
                    ttc_norm,
                    (t_wall_k - t_hat) / 5.0,
                    float(z["theta"][0]),
                    float(z["theta"][2]),
                ]
                if self.record_trace:
                    self.trace_buffer.append(
                        (self.step_idx, z["vav_id"], x_feat, float(z["theta"][2]))
                    )

                delta_d_30m, delta_d_120m = self._predict_ml_drift(x_feat)
                if self.has_forecaster:
                    d_eff = (
                        float(z["theta"][2])
                        + p["w_ml_drift"] * delta_d_30m
                        + 0.35 * p["w_ml_med"] * delta_d_120m
                    )
                else:
                    d_eff = float(z["theta"][2])
                t_free_next = t_hat + float(z["theta"][1]) * (t_wall_k - t_hat) + d_eff

                if regime == "occupied":
                    if self.has_control_head:
                        dm_lo, dm_hi, d_gam = self._predict_control_head(
                            d_temp_norm,
                            t_hat,
                            t_wall_k,
                            sigma_z,
                            float(z["theta"][2]),
                            delta_d_30m,
                            coast_scale,
                            float(z["theta"][0]),
                        )
                    else:
                        dm_lo, dm_hi, d_gam = 0.0, 0.0, 0.0
                    m_lo_z = min(
                        0.60,
                        max(
                            0.0,
                            (p["margin_lo_base"] + p["k_unc_margin"] * sigma_z)
                            * coast_scale
                            + dm_lo,
                        ),
                    )
                    m_hi_z = min(
                        0.60,
                        max(
                            0.0,
                            (p["margin_hi_base"] + p["k_unc_margin"] * sigma_z)
                            * coast_scale
                            + dm_hi,
                        ),
                    )
                    gamma_h_z = min(1.00, max(0.50, p["gamma_heat"] + d_gam))
                    gamma_c_z = min(1.00, max(0.50, p["gamma_cool"] + d_gam))
                    t_lo_z = self.comfort_lo + m_lo_z
                    t_hi_z = self.comfort_hi - m_hi_z
                elif regime == "precond":
                    gamma_h_z = p["gamma_heat"]
                    gamma_c_z = p["gamma_cool"]
                    t_lo_z = max(
                        self.comfort_lo - p["unocc_heat_guard"],
                        self.comfort_lo + 0.12 - p["precond_heat_rate"] * lead_hr,
                    )
                    t_hi_z = min(
                        self.comfort_hi + p["unocc_cool_guard"],
                        self.comfort_hi - 0.10 + p["precond_cool_rate"] * lead_hr,
                    )
                else:
                    gamma_h_z = p["gamma_heat"]
                    gamma_c_z = p["gamma_cool"]
                    t_lo_z = self.comfort_lo - p["unocc_heat_guard"]
                    t_hi_z = self.comfort_hi + p["unocc_cool_guard"]

                t_hats.append(t_hat)
                t_free_nexts.append(t_free_next)
                t_lo_list.append(t_lo_z)
                t_hi_list.append(t_hi_z)
                gamma_h_list.append(gamma_h_z)
                gamma_c_list.append(gamma_c_z)

            if regime == "unoccupied":
                hyst = 0.8 if ahu["guard_active"] else 0.0
                for z, t_hat, t_lo_z, t_hi_z in zip(
                    ahu["zones"], t_hats, t_lo_list, t_hi_list
                ):
                    lo_trig = t_lo_z + hyst
                    hi_trig = t_hi_z - hyst
                    z["int_k"] = 0.0
                    c_eff_z = 1000.0 / float(z["theta"][0])
                    if t_hat < lo_trig:
                        q_req = 0.70 * c_eff_z * (lo_trig - t_hat)
                    elif t_hat > hi_trig:
                        q_req = 0.70 * c_eff_z * (hi_trig - t_hat)
                    else:
                        q_req = 0.0
                    if abs(q_req) <= Q_NOISE_FLOOR_W:
                        q_req = 0.0
                    q_reqs.append(q_req)
                ahu["guard_active"] = any(q != 0.0 for q in q_reqs)
            else:
                ahu["guard_active"] = False
                for (
                    z,
                    t_hat,
                    t_free_next,
                    t_lo_z,
                    t_hi_z,
                    gamma_h_z,
                    gamma_c_z,
                ) in zip(
                    ahu["zones"],
                    t_hats,
                    t_free_nexts,
                    t_lo_list,
                    t_hi_list,
                    gamma_h_list,
                    gamma_c_list,
                ):
                    if t_hat < t_lo_z:
                        z["int_k"] = min(
                            1.5, max(0.0, z["int_k"]) + p["ki_zone"] * (t_lo_z - t_hat)
                        )
                    elif t_hat > t_hi_z:
                        z["int_k"] = max(
                            -1.5, min(0.0, z["int_k"]) + p["ki_zone"] * (t_hi_z - t_hat)
                        )
                    else:
                        z["int_k"] *= 0.7

                    c_eff_z = 1000.0 / float(z["theta"][0])
                    if t_free_next < t_lo_z or t_hat < t_lo_z:
                        q_req = c_eff_z * max(
                            0.0, gamma_h_z * (t_lo_z - t_free_next) + z["int_k"]
                        )
                    elif t_free_next > t_hi_z or t_hat > t_hi_z:
                        q_req = c_eff_z * min(
                            0.0, gamma_c_z * (t_hi_z - t_free_next) + z["int_k"]
                        )
                    else:
                        q_req = 0.0
                    if abs(q_req) <= Q_NOISE_FLOOR_W:
                        q_req = 0.0
                    q_reqs.append(q_req)

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            if need_heat:
                any_building_heat = True
                max_h_ahu = max(
                    (max(0.0, t_lo_z - th) for th, t_lo_z in zip(t_hats, t_lo_list)),
                    default=0.0,
                )
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

            t_ret = float(np.mean(t_hats))
            sat_lo, sat_hi = ahu["sat_bounds"]
            p_lo, p_hi = ahu["press_bounds"]
            p_floor = max(MIN_STATIC_PRESSURE_PA, p_lo)
            flow_ratio_200 = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)
            mean_t_hi = float(np.mean(t_hi_list))

            if need_cool and not need_heat:
                t_sa_needed_200 = min(
                    t_hi_z - (-q) / max(AIR_CP_VOL * z["v_max"] * flow_ratio_200, 1.0)
                    for z, t_hi_z, q in zip(ahu["zones"], t_hi_list, q_reqs)
                    if q < -Q_NOISE_FLOOR_W
                )
                t_safe_list: list[float] = []
                for z, t_hat, t_free_next, q in zip(
                    ahu["zones"], t_hats, t_free_nexts, q_reqs
                ):
                    if q >= -Q_NOISE_FLOOR_W:
                        c_eff_z = 1000.0 / float(z["theta"][0])
                        ca_min_200 = (
                            AIR_CP_VOL * MIN_DAMPER * z["v_max"] * flow_ratio_200
                        )
                        allow_drop = max(0.0, t_free_next - (self.comfort_lo + 0.15))
                        t_safe_z = t_hat - (allow_drop * c_eff_z) / max(ca_min_200, 1.0)
                        t_safe_list.append(t_safe_z)
                t_sa_safe = (
                    max(sat_lo, min(mean_t_hi - 1.2, max(t_safe_list)))
                    if t_safe_list
                    else sat_lo
                )

                if t_out > t_ret:
                    t_set = max(
                        sat_lo, min(mean_t_hi - 1.0, min(t_sa_needed_200, t_sa_safe))
                    )
                    r_cmd = 1.0
                else:
                    t_set = max(sat_lo, min(mean_t_hi - 1.0, t_sa_needed_200))
                    if (t_ret - t_out) > p_floor * ECON_K_PER_PA:
                        denom = max(t_ret - t_out, 1e-3)
                        r_cmd = min(max((t_set - t_out) / denom, 0.0), 1.0)
                    else:
                        r_cmd = 1.0

                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)

                p_ratio_sq = 0.0
                for z, t_hi_z, q in zip(ahu["zones"], t_hi_list, q_reqs):
                    if q < -Q_NOISE_FLOOR_W:
                        v_req = (-q) / max(
                            AIR_CP_VOL * max(t_hi_z - t_sa_actual, 0.5), 1.0
                        )
                        p_ratio_sq = max(
                            p_ratio_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                        )
                p_k = min(max(DESIGN_STATIC_PRESSURE_PA * p_ratio_sq, p_floor), p_hi)

            elif need_heat and not need_cool:
                t_set = sat_hi
                r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)
                p_k = self._compute_heat_static_pressure(
                    ahu["zones"],
                    t_lo_list,
                    q_reqs,
                    t_sa_actual,
                    t_w_sensor,
                    p_floor,
                    p_hi,
                )

            else:
                t_sa_needed_200 = min(
                    t_hi_z - (-q) / max(AIR_CP_VOL * z["v_max"] * flow_ratio_200, 1.0)
                    for z, t_hi_z, q in zip(ahu["zones"], t_hi_list, q_reqs)
                    if q < -Q_NOISE_FLOOR_W
                )
                t_set = max(sat_lo, min(mean_t_hi - 1.2, t_sa_needed_200))
                if (t_ret - t_out) > p_floor * ECON_K_PER_PA and t_out < t_ret:
                    denom = max(t_ret - t_out, 1e-3)
                    r_cmd = min(max((t_set - t_out) / denom, 0.0), 1.0)
                else:
                    r_cmd = 1.0
                r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
                t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
                t_sa_actual = min(t_mix, t_set)

                p_cool_sq = 0.0
                for z, t_hi_z, q in zip(ahu["zones"], t_hi_list, q_reqs):
                    if q < -Q_NOISE_FLOOR_W:
                        v_req = (-q) / max(
                            AIR_CP_VOL * max(t_hi_z - t_sa_actual, 0.5), 1.0
                        )
                        p_cool_sq = max(
                            p_cool_sq, (v_req / max(z["v_max"], 0.05)) ** 2
                        )
                p_cool_req = min(
                    max(DESIGN_STATIC_PRESSURE_PA * p_cool_sq, p_floor), p_hi
                )
                p_heat_req = self._compute_heat_static_pressure(
                    ahu["zones"],
                    t_lo_list,
                    q_reqs,
                    t_sa_actual,
                    t_w_sensor,
                    p_floor,
                    p_hi,
                )
                p_k = min(max(max(p_cool_req, p_heat_req), p_floor), p_hi)

            ahu_plans.append(
                {
                    "on": True,
                    "t_set": t_set,
                    "r_cmd": r_cmd,
                    "t_sa_actual": t_sa_actual,
                    "p_k": p_k,
                    "q_reqs": q_reqs,
                    "t_hats": t_hats,
                    "t_free_nexts": t_free_nexts,
                    "t_lo_list": t_lo_list,
                    "t_hi_list": t_hi_list,
                }
            )

        # HWS boiler setpoint & shutdown
        if any_building_heat:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 1
            oat_frac = min(max((288.0 - mean_oat) / 30.0, 0.0), 1.0)
            err_frac = min(max(max_building_heat_err / 2.0, 0.0), 1.0)
            w_base = p["hws_base_temp"]
            t_w_set = w_base + (350.0 - w_base) * max(oat_frac, err_frac)
            if self.water_temp_idx is not None:
                lo, hi = self.water_temp_bounds
                continuous[self.water_temp_idx] = self._normalize_to_action(
                    t_w_set, lo, hi
                )
            if self.water_pressure_idx is not None:
                lo, hi = self.water_dp_bounds
                continuous[self.water_pressure_idx] = self._normalize_to_action(
                    hi, lo, hi
                )
        else:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        # Pass 2: Implicit zone damper & reheat commands + history shift
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds

        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                if ahu["run_discrete_idx"] >= 0:
                    discrete[ahu["run_discrete_idx"]] = 0
                continuous[ahu["temp_idx"]] = 0.0
                if ahu["pressure_idx"] is not None:
                    continuous[ahu["pressure_idx"]] = -1.0
                if ahu["recirc_idx"] is not None:
                    continuous[ahu["recirc_idx"]] = 1.0
                for z in ahu["zones"]:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = -1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = -1.0
                    z["u_prev2"] = z["u_prev1"]
                    z["u_prev1"] = (0.0, 295.0, 0.0, False)
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1

            sat_lo, sat_hi = ahu["sat_bounds"]
            continuous[ahu["temp_idx"]] = self._normalize_to_action(
                plan["t_set"], sat_lo, sat_hi
            )
            if ahu["pressure_idx"] is not None:
                p_lo, p_hi = ahu["press_bounds"]
                continuous[ahu["pressure_idx"]] = self._normalize_to_action(
                    plan["p_k"], p_lo, p_hi
                )
            if ahu["recirc_idx"] is not None:
                r_lo, r_hi = ahu["recirc_bounds"]
                continuous[ahu["recirc_idx"]] = self._normalize_to_action(
                    plan["r_cmd"], r_lo, r_hi
                )

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]

            for z, t_hat, t_free_next, t_lo_z, t_hi_z, q_req in zip(
                ahu["zones"],
                plan["t_hats"],
                plan["t_free_nexts"],
                plan["t_lo_list"],
                plan["t_hi_list"],
                plan["q_reqs"],
            ):
                ca_full = AIR_CP_VOL * z["v_max"] * flow_ratio
                d_z = MIN_DAMPER
                v_z = 0.0

                if q_req < -Q_NOISE_FLOOR_W:
                    d_z = min(
                        1.0,
                        max(
                            MIN_DAMPER,
                            (-q_req) / max(ca_full * max(t_hi_z - t_sa, 0.5), 1.0),
                        ),
                    )
                    v_z = 0.0
                elif q_req > Q_NOISE_FLOOR_W:
                    if t_sa > t_lo_z + 0.5:
                        d_z = min(
                            1.0,
                            max(MIN_DAMPER, q_req / max(ca_full * (t_sa - t_lo_z), 1.0)),
                        )
                        v_z = 0.0
                    elif t_w_sensor > t_sa + 0.5 and t_cap > t_lo_z + 0.2:
                        ca_sat = (
                            DEFAULT_C_W_MAX
                            * max(t_w_sensor - t_sa, 0.0)
                            / max(t_cap - t_sa, 0.5)
                        )
                        d_cap = min(
                            1.0,
                            max(MIN_DAMPER, ca_sat / max(ca_full, 1e-6)),
                        )
                        q_max = (d_cap * ca_full) * max(t_cap - t_lo_z, 0.2)
                        q_target = min(q_req, q_max)
                        d_z = min(
                            d_cap,
                            max(
                                MIN_DAMPER,
                                q_target / max(ca_full * max(t_cap - t_lo_z, 0.2), 1.0),
                            ),
                        )
                        ca_act = d_z * ca_full
                        q_rh_need = q_target + ca_act * (t_lo_z - t_sa)
                        q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                        v_z = min(1.0, max(0.0, q_rh_need / q_rh_max))
                    else:
                        d_z = MIN_DAMPER
                        v_z = 0.0
                else:
                    # Neutral zone: implicit end-of-step temper guard when HWS is ON
                    d_z = MIN_DAMPER
                    v_z = 0.0
                    if (
                        any_building_heat
                        and t_sa < t_free_next - 1.0
                        and t_w_sensor > t_sa + 1.0
                    ):
                        b_kw = float(z["theta"][0]) / 1000.0
                        ca_min = MIN_DAMPER * ca_full
                        t_after_min = (t_free_next + b_kw * ca_min * t_sa) / (
                            1.0 + b_kw * ca_min
                        )
                        if t_after_min < t_lo_z:
                            c_eff_z = 1000.0 / float(z["theta"][0])
                            q_temper = (t_lo_z - t_after_min) * c_eff_z
                            q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                            v_z = min(1.0, max(0.0, q_temper / q_rh_max))

                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = self._normalize_to_action(
                        d_z, d_lo, d_hi
                    )
                if z["reheat_idx"] is not None:
                    continuous[z["reheat_idx"]] = self._normalize_to_action(
                        v_z, rh_lo, rh_hi
                    )

                ca_act = d_z * ca_full
                q_reheat = 0.0
                if any_building_heat and v_z > 0.0 and t_w_sensor > t_sa:
                    c_w = v_z * DEFAULT_C_W_MAX
                    eff = min(1.0, c_w / max(ca_act, 1e-6))
                    headroom = max(0.0, MAX_DISCHARGE_TEMP_K - t_sa)
                    eff = min(eff, headroom / (t_w_sensor - t_sa))
                    q_reheat = eff * ca_act * (t_w_sensor - t_sa)

                z["u_prev2"] = z["u_prev1"]
                z["u_prev1"] = (ca_act, t_sa, q_reheat, True)

        self.step_idx += 1

        continuous = np.nan_to_num(
            continuous, nan=0.0, posinf=1.0, neginf=-1.0
        ).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
