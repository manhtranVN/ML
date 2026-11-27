"""Economic MPC v6 Controller (`EconomicMPCV6Policy`).

Physics-grounded upgrade over `v5_physics` (`EconomicMPCNeuralPolicy`), designed
for zero-shot generalization across unseen buildings, HVAC layouts, weather
stations, holidays, and occupancy patterns while remaining pure NumPy/stdlib at
inference time (< 8 ms/step on 104 zones):

1. Exact Time & Occupancy Gate:
   - Fixes float32 cyclic day-of-week rounding (`round()` instead of `floor()`).
   - Eliminates the `18:55` phantom-step energy burn (`hour >= evening - 1/12`,
     where evaluation occurs at `19:00` with strictly zero occupancy) while
     retaining `comfort_mode_raw = 1.0` for internal-gain state estimation.
   - Fast US Holiday shutoff (`2` steps for >= 20 zones, `3` steps otherwise) and
     afternoon early-departure shutoff (`hour >= 13.0`).
2. 6-State Physics Kalman-RLS + 1-Step Implicit Smith Predictor:
   - Online identification of `[b_z, a_wall, a_slab, c_out, d_0, d_ig]` per VAV
     zone from exact energy input `q_exact_kw`, 2-node thermal storage (`t_wall`,
     `t_slab`), outdoor envelope delta (`t_out - t_obs`), baseline drift `d_0`,
     and explicit `10 W/m^2` vs `2 W/m^2` internal-gain jump `d_ig`.
   - Tracks AHU `20 m^3/s` air-cap scaling in `u_prev1` on 10+ zone AHUs.
   - Occupied-only bounded innovation EMA (`m_add <= max_innov_margin`) to
     protect comfort against stochastic mixing noise without precond inflation.
3. Per-Zone Capacity-Adaptive Pontryagin Preconditioning:
   - Computes physically achievable heating/cooling ramp rates from online
     `b_z`, `v_max`, and free drift per zone, keeping the `05:50-05:55` transition
     buffer intact for clean `06:00` comfort entry.
4. Exact 1D AHU Airside Economic Optimization:
   - Evaluates current-step flow-weighted return temperature and exact step cost
     `w_elec * (Q_chill / 3.5 + P_fan) + w_gas * Q_gas + comfort_penalty` across
     economizer blend ratios and SAT targets (`t_end > t_hi_z` / `< t_lo_z`).
5. Optimal HWS Boiler Tank Harvest & Dynamic Pump Differential Pressure:
   - Balances marginal pump electricity savings `dP_pump / dT_w` against boiler
     tank standing dissipation `UA = 7.3 W/K` and tapers tank storage toward
     `310 K` before `18:55` based on remaining runtime and demand `q_rh_tot`.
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
MAX_AHU_FLOW_M3S = 20.0
ECON_K_PER_PA = 0.00322
MAX_RECIRCULATION = 0.7
MIN_DAMPER = 0.1
MAX_DISCHARGE_TEMP_K = 308.15

BOILER_TANK_CAP_JK = 6.27e6
BOILER_UA_WK = 7.3
PUMP_KV_MAX = 0.108
PUMP_EFF = 0.98
CHILLER_COP = 3.5
FAN_EFF = 0.9
Q_NOISE_FLOOR_W = 50.0

# Exact competition reward & tariff tables
WEEKDAY_PRICE_CENTS_KWH: tuple[int, ...] = (
    16, 16, 16, 16, 16, 16,
    18, 18, 18, 18, 18, 18,
    20, 20, 20, 20, 20, 20, 20,
    16, 16, 16, 16, 16,
)
CARBON_ELEC_G_KWH: tuple[float, ...] = (
    88.2, 87.8, 87.9, 87.8, 88.0, 88.2,
    89.7, 94.0, 98.9, 100.8, 101.4, 101.8,
    102.6, 103.4, 104.1, 104.7, 102.1, 97.0, 93.6,
    92.5, 91.7, 90.7, 89.8, 89.0,
)
C_ELEC_PER_AHU = 80_000.0
C_GAS_PER_AHU = 205_000.0
GAS_PRICE_USD_PER_WH = 7.50 / 293.07107 / 1000.0
GAS_CARBON_KG_PER_WH = 53.12 / 293.07107 / 1000.0

CONTROL_HEAD_IN_DIM = 10
CONTROL_HEAD_HID_DIM = 10
CONTROL_HEAD_OUT_DIM = 4
CONTROL_HEAD_DIM = (
    CONTROL_HEAD_IN_DIM * CONTROL_HEAD_HID_DIM
    + CONTROL_HEAD_HID_DIM
    + CONTROL_HEAD_HID_DIM * CONTROL_HEAD_OUT_DIM
    + CONTROL_HEAD_OUT_DIM
)  # 154

V6_FORECASTER_FEATURES: tuple[str, ...] = (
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
    "d_0_kalman",
    "is_pre_open",
    "post_open_decay",
    "(t_slab - t_hat)/5",
)

DEFAULT_V6_PARAMS: dict[str, float] = {
    "margin_lo_base": 0.02,
    "margin_hi_base": 0.02,
    "k_innov_margin": 0.25,
    "max_innov_margin": 0.12,
    "gamma_heat": 0.94,
    "gamma_cool": 0.94,
    "ki_zone": 0.08,
    "w_ml_drift": 0.0,
    "w_ml_med": 0.0,
    "w_ml_long": 0.0,
    "precond_eta_heat": 0.55,
    "precond_eta_cool": 0.55,
    "precond_heat_min": 10.0,
    "precond_heat_max": 50.0,
    "precond_cool_min": 8.0,
    "precond_cool_cap": 18.0,
    "precond_max_lead_hr": 2.50,
    "precond_lag_heat_hr": 0.12,
    "precond_lag_cool_hr": 0.17,
    "kkt_term_mult": 0.0,
    "hws_harv_frac": 0.80,
    "hws_dp_floor": 0.02,
    "hws_boost_v_thr": 0.35,
    "unocc_heat_guard": 30.0,
    "unocc_cool_guard": 22.0,
}

V6_PARAM_NAMES: tuple[str, ...] = tuple(DEFAULT_V6_PARAMS.keys())

V6_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "margin_lo_base": (0.0, 0.20),
    "margin_hi_base": (0.0, 0.20),
    "k_innov_margin": (0.0, 0.80),
    "max_innov_margin": (0.0, 0.30),
    "gamma_heat": (0.60, 1.00),
    "gamma_cool": (0.60, 1.00),
    "ki_zone": (0.0, 0.25),
    "w_ml_drift": (0.0, 0.80),
    "w_ml_med": (0.0, 0.60),
    "w_ml_long": (0.0, 0.40),
    "precond_eta_heat": (0.30, 0.85),
    "precond_eta_cool": (0.30, 0.85),
    "precond_heat_min": (4.0, 20.0),
    "precond_heat_max": (20.0, 70.0),
    "precond_cool_min": (4.0, 16.0),
    "precond_cool_cap": (10.0, 30.0),
    "precond_max_lead_hr": (1.00, 3.50),
    "precond_lag_heat_hr": (0.05, 0.25),
    "precond_lag_cool_hr": (0.08, 0.28),
    "kkt_term_mult": (0.0, 1.20),
    "hws_harv_frac": (0.20, 1.00),
    "hws_dp_floor": (0.01, 0.20),
    "hws_boost_v_thr": (0.15, 0.80),
    "unocc_heat_guard": (10.0, 38.0),
    "unocc_cool_guard": (6.0, 30.0),
}


def _numeric_suffix(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def init_zero_control_head(seed: int = 42) -> dict[str, Any]:
    """Initialize 10->10(tanh)->4(tanh) control head with exact zero final layer."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.25, size=(CONTROL_HEAD_IN_DIM, CONTROL_HEAD_HID_DIM))
    b1 = np.zeros(CONTROL_HEAD_HID_DIM, dtype=np.float64)
    w2 = np.zeros((CONTROL_HEAD_HID_DIM, CONTROL_HEAD_OUT_DIM), dtype=np.float64)
    b2 = np.zeros(CONTROL_HEAD_OUT_DIM, dtype=np.float64)
    return {
        "W1": [[float(x) for x in row] for row in w1],
        "b1": [float(x) for x in b1],
        "W2": [[float(x) for x in row] for row in w2],
        "b2": [float(x) for x in b2],
    }


def pack_control_head(weights: Mapping[str, Any]) -> np.ndarray:
    """Flatten control head dict into a 154-element float64 vector."""
    w1 = np.asarray(weights["W1"], dtype=np.float64).reshape(
        CONTROL_HEAD_IN_DIM, CONTROL_HEAD_HID_DIM
    )
    b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(CONTROL_HEAD_HID_DIM)
    w2 = np.asarray(weights["W2"], dtype=np.float64).reshape(
        CONTROL_HEAD_HID_DIM, CONTROL_HEAD_OUT_DIM
    )
    b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(CONTROL_HEAD_OUT_DIM)
    return np.concatenate([w1.ravel(), b1, w2.ravel(), b2]).astype(np.float64)


def unpack_control_head(vec: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Unpack a 154-element weight vector into control head dict."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != CONTROL_HEAD_DIM:
        raise ValueError(f"Expected {CONTROL_HEAD_DIM} weights, got {arr.size}")
    n_w1 = CONTROL_HEAD_IN_DIM * CONTROL_HEAD_HID_DIM
    n_b1 = n_w1 + CONTROL_HEAD_HID_DIM
    n_w2 = n_b1 + CONTROL_HEAD_HID_DIM * CONTROL_HEAD_OUT_DIM
    w1 = arr[:n_w1].reshape(CONTROL_HEAD_IN_DIM, CONTROL_HEAD_HID_DIM)
    b1 = arr[n_w1:n_b1]
    w2 = arr[n_b1:n_w2].reshape(CONTROL_HEAD_HID_DIM, CONTROL_HEAD_OUT_DIM)
    b2 = arr[n_w2:]
    return {
        "W1": [[float(x) for x in row] for row in w1],
        "b1": [float(x) for x in b1],
        "W2": [[float(x) for x in row] for row in w2],
        "b2": [float(x) for x in b2],
    }


def load_v6_artifacts(path: Path | str) -> dict[str, Any]:
    """Load unified trained_artifacts_v6.json from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class EconomicMPCV6Policy:
    """Zero-shot generalizable v6 Economic MPC controller with 6-state Kalman ID."""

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

        p = dict(DEFAULT_V6_PARAMS)
        if params:
            for k, v in params.items():
                if k in p:
                    lo, hi = V6_PARAM_BOUNDS[k]
                    p[k] = min(max(float(v), lo), hi)

        self.fc_members = self._parse_forecaster_members(forecaster_weights)
        self.has_forecaster = len(self.fc_members) > 0
        if not self.has_forecaster:
            p["w_ml_drift"] = 0.0
            p["w_ml_med"] = 0.0
            p["w_ml_long"] = 0.0
        self.params = p

        self.ch_members = self._parse_control_head_members(control_head_weights)
        self.has_control_head = len(self.ch_members) > 0

        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])

        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data.get("water_indices", []))
        self.recirculation_indices = list(building_meta_data.get("recirculation_indices", []))
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        self.comfort_lo, self.comfort_hi = map(float, building_meta_data["comfort_temp_window"])
        self.eco_lo, self.eco_hi = map(float, building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        if "sample_std" in zt_norm:
            self.zone_temp_std = float(zt_norm["sample_std"])
        else:
            self.zone_temp_std = math.sqrt(float(zt_norm.get("sample_variance", 25.0)))

        self.act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.water_temp_bounds = self._find_bounds(("supply_water_temperature_setpoint",), (310.0, 350.0))
        self.water_dp_bounds = self._find_bounds(("differential_pressure_setpoint",), (0.0, 20.0))
        self.damper_bounds = self._find_bounds(("supply_air_damper_percentage_command",), (0.0, 1.0))
        self.reheat_bounds = self._find_bounds(("reheat_valve_percentage_command",), (0.0, 1.0))

        field_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_now_idx = field_to_idx.get("comfort_mode_now", -1)
        self.comfort_soon_idx = field_to_idx.get("comfort_mode_soon", -1)
        self.num_occupants_idx = field_to_idx.get("num_occupants", -1)
        self.hod_sin_idx = field_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = field_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = field_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = field_to_idx.get("dow_cos_000", -1)
        self.hws_temp_sensor_idx = field_to_idx.get("hws_supply_water_temperature_sensor", -1)

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1 if self.n_discrete > self.n_ahu else -1

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids[: self.n_ahu]):
            zones: list[dict[str, Any]] = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                zt_idx = field_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if zt_idx is None:
                    continue
                flow_sp_idx = field_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)
                act = self.zone_action_indices.get(vav_id, {})
                zones.append(
                    {
                        "vav_id": vav_id,
                        "zt_idx": int(zt_idx),
                        "flow_sp_idx": int(flow_sp_idx),
                        "damper_idx": act.get("supply_air_damper_percentage_command"),
                        "reheat_idx": act.get("reheat_valve_percentage_command"),
                        "v_max": 2.0,
                        "th6": np.array([0.35, 0.30, 0.08, 0.03, 0.0, 0.32], dtype=np.float64),
                        "P6": np.diag([0.50, 0.15, 0.05, 0.02, 0.20, 0.15]).astype(np.float64),
                        "t_obs_prev": None,
                        "t_wall_prev": None,
                        "t_slab_prev": None,
                        "cm_prev1": 0.0,
                        "cm_prev2": 0.0,
                        "oat_prev1": 295.0,
                        "oat_prev2": 295.0,
                        "innov_ema": 0.03,
                        "u_prev1": (0.0, 295.0, 0.0, False),
                        "u_prev2": (0.0, 295.0, 0.0, False),
                        "last_flow": 0.0,
                        "int_k": 0.0,
                    }
                )

            sat_bounds = self._find_bounds(
                (f"{ahu_id}_supply_air_temperature_setpoint", "supply_air_temperature_setpoint"),
                (285.0, 305.0),
            )
            press_bounds = self._find_bounds(
                (f"{ahu_id}_supply_air_static_pressure_setpoint", "supply_air_static_pressure_setpoint"),
                (0.0, 2000.0),
            )
            recirc_bounds = self._find_bounds(
                (f"{ahu_id}_recirculation_percentage_command", "recirculation_percentage_command"),
                (0.0, 1.0),
            )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                    "recirc_idx": self.recirculation_indices[i] if i < len(self.recirculation_indices) else None,
                    "run_discrete_idx": i if i < self.n_discrete else -1,
                    "oat_idx": field_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor", -1),
                    "sat_bounds": sat_bounds,
                    "press_bounds": press_bounds,
                    "recirc_bounds": recirc_bounds,
                    "zones": zones,
                    "guard_active": False,
                }
            )

        self.n_total_zones = sum(len(a["zones"]) for a in self.ahu_controllers)
        self.step_idx: int = 0
        self.oat_hist: list[float] = []
        self.min_occ_seen: float | None = None
        self.last_dow: int = -1
        self.last_hour: float = -1.0
        self.seen_occ_today: bool = False
        self.cm_steps_today: int = 0

    @classmethod
    def from_artifacts(
        cls,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        artifacts: Mapping[str, Any] | None = None,
        record_trace: bool = False,
    ) -> "EconomicMPCV6Policy":
        """Instantiate v6 policy directly from trained_artifacts_v6.json."""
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
        return angle + 2.0 * math.pi if angle < 0.0 else angle

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        if self.hod_sin_idx >= 0 and self.hod_cos_idx >= 0:
            s, c = float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx])
            hour = (
                24.0 * self._cyclic_angle(s, c) / (2.0 * math.pi)
                if math.isfinite(s) and math.isfinite(c)
                else 12.0
            )
        else:
            hour = 12.0

        if self.dow_sin_idx >= 0 and self.dow_cos_idx >= 0:
            s, c = float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx])
            dow = (
                int(round(7.0 * self._cyclic_angle(s, c) / (2.0 * math.pi))) % 7
                if math.isfinite(s) and math.isfinite(c)
                else 0
            )
        else:
            dow = 0
        return hour, dow

    def _fuel_weights(self, hour: float) -> tuple[float, float]:
        """Compute marginal reward loss per Watt of electricity and gas at `hour`."""
        h = int(hour) % 24
        k_ahu = max(self.n_ahu, 1)
        p_e = WEEKDAY_PRICE_CENTS_KWH[h] / 100.0 / 1000.0
        c_e = CARBON_ELEC_G_KWH[h] / 1.0e6
        mc = C_ELEC_PER_AHU * k_ahu * p_e + C_GAS_PER_AHU * k_ahu * GAS_PRICE_USD_PER_WH
        mb = C_ELEC_PER_AHU * k_ahu * c_e + C_GAS_PER_AHU * k_ahu * GAS_CARBON_KG_PER_WH
        return (
            0.2 * (p_e / max(mc, 1e-12)) + 0.2 * (c_e / max(mb, 1e-12)),
            0.2 * (GAS_PRICE_USD_PER_WH / max(mc, 1e-12))
            + 0.2 * (GAS_CARBON_KG_PER_WH / max(mb, 1e-12)),
        )

    def _detect_occupancy_v6(
        self, obs: np.ndarray, hour: float, dow: int
    ) -> tuple[bool, bool, bool]:
        if self.comfort_now_idx >= 0 and math.isfinite(float(obs[self.comfort_now_idx])):
            comfort_now = float(obs[self.comfort_now_idx]) > 0.5
        else:
            comfort_now = (dow < 5) and (self.morning_start_hour <= hour < self.evening_start_hour)

        if self.comfort_soon_idx >= 0 and math.isfinite(float(obs[self.comfort_soon_idx])):
            comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5
        else:
            comfort_soon = False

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

        # Action at evening_start_hour - 5m (18:55) is graded at 19:00 with 0 occupancy,
        # while internal gains during 18:55->19:00 still follow comfort_mode_raw.
        if comfort_now and hour >= float(self.evening_start_hour) - (1.0 / 12.0) - 1e-3:
            return False, False, comfort_now
        if not comfort_now:
            return False, comfort_soon, comfort_now

        # Fast US Holiday shutoff (zero occupants during early comfort window)
        hol_steps = 2 if self.n_total_zones >= 20 else 3
        if not has_occ and not self.seen_occ_today and self.cm_steps_today >= hol_steps:
            return False, False, comfort_now

        # Afternoon early-departure gate (no arrivals occur after latest_arrival=12:00)
        if not has_occ and self.seen_occ_today and hour >= 13.0:
            return False, False, comfort_now

        return True, comfort_soon, comfort_now

    def _denormalize_temp(self, norm_val: float, fallback: float) -> float:
        if not math.isfinite(norm_val):
            return fallback
        return norm_val * self.zone_temp_std + self.zone_temp_mean

    def _kalman6_and_smith(
        self,
        z: dict[str, Any],
        t_obs: float,
        t_out: float,
        cm_f: float,
        is_occupied: bool,
    ) -> tuple[float, float, float, float]:
        """6-state physics Kalman-RLS + 1-step implicit Smith Predictor."""
        if self.step_idx == 0 or z["t_obs_prev"] is None:
            z["t_obs_prev"] = t_obs
            z["t_wall_prev"] = t_obs
            z["t_slab_prev"] = t_obs
            t_hat = t_obs
            t_wall_k = t_obs
            t_slab_k = t_obs
        elif self.step_idx == 1:
            ca1, t_sa1, q_rh1, on1 = z["u_prev1"]
            th = z["th6"]
            b_kw = float(th[0]) / 1000.0
            dr1 = (
                float(th[1]) * (z["t_wall_prev"] - t_obs)
                + float(th[2]) * (z["t_slab_prev"] - t_obs)
                + float(th[3]) * (z["oat_prev1"] - t_obs)
                + float(th[4])
                + float(th[5]) * z["cm_prev1"]
            )
            if on1:
                t_hat = (t_obs + dr1 + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
            else:
                t_hat = t_obs + dr1
            t_hat = min(max(t_hat, t_obs - 6.0), t_obs + 6.0)
            t_wall_k = 0.88 * z["t_wall_prev"] + 0.12 * t_hat
            t_slab_k = 0.98 * z["t_slab_prev"] + 0.02 * t_hat
        else:
            ca2, t_sa2, q_rh2, on2 = z["u_prev2"]
            q_exact_kw = ((ca2 * (t_sa2 - t_obs) + q_rh2) / 1000.0) if on2 else 0.0
            tp = z["t_obs_prev"]
            phi = np.array(
                [
                    q_exact_kw,
                    z["t_wall_prev"] - tp,
                    z["t_slab_prev"] - tp,
                    z["oat_prev2"] - tp,
                    1.0,
                    z["cm_prev2"],
                ],
                dtype=np.float64,
            )
            p_cov = z["P6"].copy()
            p_cov[0, 0] += 3e-4 if abs(q_exact_kw) > 0.3 else 1e-6
            p_cov[1, 1] += 1e-4
            p_cov[2, 2] += 3e-5
            p_cov[3, 3] += 2e-5
            p_cov[4, 4] += 0.008
            p_cov[5, 5] += 2e-4 if z["cm_prev2"] > 0.5 else 1e-6

            innov = (t_obs - tp) - float(phi @ z["th6"])
            if is_occupied:
                z["innov_ema"] = 0.92 * z["innov_ema"] + 0.08 * min(abs(innov), 0.6)

            s_cov = float(phi @ p_cov @ phi) + 0.015
            k_gain = (p_cov @ phi) / s_cov
            th = z["th6"] + k_gain * innov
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

            z["th6"] = th
            z["P6"] = p_cov
            z["t_wall_prev"] = 0.88 * z["t_wall_prev"] + 0.12 * t_obs
            z["t_slab_prev"] = 0.98 * z["t_slab_prev"] + 0.02 * t_obs
            z["t_obs_prev"] = t_obs

            ca1, t_sa1, q_rh1, on1 = z["u_prev1"]
            b_kw = float(th[0]) / 1000.0
            dr1 = (
                float(th[1]) * (z["t_wall_prev"] - t_obs)
                + float(th[2]) * (z["t_slab_prev"] - t_obs)
                + float(th[3]) * (z["oat_prev1"] - t_obs)
                + float(th[4])
                + float(th[5]) * z["cm_prev1"]
            )
            if on1:
                t_hat = (t_obs + dr1 + b_kw * (ca1 * t_sa1 + q_rh1)) / (1.0 + b_kw * ca1)
            else:
                t_hat = t_obs + dr1
            t_hat = min(max(t_hat, t_obs - 6.0), t_obs + 6.0)
            t_wall_k = 0.88 * z["t_wall_prev"] + 0.12 * t_hat
            t_slab_k = 0.98 * z["t_slab_prev"] + 0.02 * t_hat

        z["cm_prev2"] = z["cm_prev1"]
        z["cm_prev1"] = cm_f
        z["oat_prev2"] = z["oat_prev1"]
        z["oat_prev1"] = t_out
        return t_hat, t_wall_k, t_slab_k, min(max(float(z["innov_ema"]), 0.01), 0.30)

    @staticmethod
    def _normalize_member_weights(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not members:
            return []
        w_sum = sum(m["weight"] for m in members)
        if w_sum > 0.0:
            for m in members:
                m["weight"] /= w_sum
        else:
            uni_w = 1.0 / float(len(members))
            for m in members:
                m["weight"] = uni_w
        return members

    @classmethod
    def _parse_forecaster_members(
        cls, forecaster_weights: Mapping[str, Any] | None
    ) -> list[dict[str, Any]]:
        if forecaster_weights is None:
            return []
        raw_members = (
            list(forecaster_weights.get("members", []))
            if str(forecaster_weights.get("model_type", "")) == "ensemble"
            and "members" in forecaster_weights
            else [forecaster_weights]
        )
        parsed: list[dict[str, Any]] = []
        for m in raw_members:
            if m is None:
                continue
            layers_raw = m.get("layers", [])
            if not layers_raw:
                continue
            parsed.append(
                {
                    "weight": max(float(m.get("weight", 1.0)), 0.0),
                    "x_mean": np.asarray(m["x_mean"], dtype=np.float64),
                    "x_scale": np.maximum(np.asarray(m["x_scale"], dtype=np.float64), 1e-6),
                    "layers": [
                        {
                            "W": np.asarray(layer["W"], dtype=np.float64),
                            "b": np.asarray(layer["b"], dtype=np.float64).reshape(-1),
                            "act": str(layer.get("act", "linear")),
                        }
                        for layer in layers_raw
                    ],
                }
            )
        return cls._normalize_member_weights(parsed)

    @classmethod
    def _parse_control_head_members(
        cls, control_head_weights: Mapping[str, Any] | None
    ) -> list[dict[str, Any]]:
        if control_head_weights is None:
            return []
        raw_members = (
            list(control_head_weights.get("members", []))
            if str(control_head_weights.get("model_type", "")) == "ensemble"
            and "members" in control_head_weights
            else [control_head_weights]
        )
        parsed: list[dict[str, Any]] = []
        for m in raw_members:
            if m is None:
                continue
            parsed.append(
                {
                    "weight": max(float(m.get("weight", 1.0)), 0.0),
                    "W1": np.asarray(m["W1"], dtype=np.float64),
                    "b1": np.asarray(m["b1"], dtype=np.float64).reshape(-1),
                    "W2": np.asarray(m["W2"], dtype=np.float64),
                    "b2": np.asarray(m["b2"], dtype=np.float64).reshape(-1),
                }
            )
        return cls._normalize_member_weights(parsed)

    def _predict_ml_drift(self, x_feat: list[float]) -> tuple[float, float, float]:
        if not self.has_forecaster or (
            self.params["w_ml_drift"] <= 0.0
            and self.params["w_ml_med"] <= 0.0
            and self.params["w_ml_long"] <= 0.0
            and not self.has_control_head
        ):
            return 0.0, 0.0, 0.0
        x = np.asarray(x_feat, dtype=np.float64)
        out_acc = np.zeros(3, dtype=np.float64)
        for m in self.fc_members:
            h = (x - m["x_mean"]) / m["x_scale"]
            for layer in m["layers"]:
                h = h @ layer["W"] + layer["b"]
                act = layer["act"]
                if act == "tanh":
                    h = np.tanh(h)
                elif act == "silu":
                    h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
                elif act == "relu":
                    h = np.maximum(0.0, h)
            out = np.asarray(h, dtype=np.float64).reshape(-1)
            n_out = min(3, out.size)
            if n_out > 0:
                out_acc[:n_out] += m["weight"] * out[:n_out]
        d15 = min(max(float(out_acc[0]), -0.45), 0.45)
        d60 = min(max(float(out_acc[1]), -0.45), 0.45)
        d180 = min(max(float(out_acc[2]), -0.45), 0.45)
        return d15, d60, d180

    def _predict_control_head(
        self,
        d_temp_norm: float,
        t_hat: float,
        t_wall_k: float,
        t_slab_k: float,
        sigma_z: float,
        d_z: float,
        delta_d_15m: float,
        delta_d_60m: float,
        ttc_norm: float,
        tou_norm: float,
    ) -> tuple[float, float, float, float]:
        if not self.has_control_head:
            return 0.0, 0.0, 0.0, 0.0
        t_mid = 0.5 * (self.comfort_lo + self.comfort_hi)
        z_ctx = np.array(
            [
                d_temp_norm,
                (t_hat - t_mid) / 3.0,
                (t_wall_k - t_hat) / 5.0,
                (t_slab_k - t_hat) / 5.0,
                sigma_z,
                d_z,
                delta_d_15m,
                delta_d_60m,
                ttc_norm,
                tou_norm,
            ],
            dtype=np.float64,
        )
        out_sum = np.zeros(CONTROL_HEAD_OUT_DIM, dtype=np.float64)
        for m in self.ch_members:
            h = np.tanh(z_ctx @ m["W1"] + m["b1"])
            out_sum += m["weight"] * np.tanh(h @ m["W2"] + m["b2"])
        return (
            0.12 * float(out_sum[0]),
            0.12 * float(out_sum[1]),
            0.12 * float(out_sum[2]),
            0.35 * float(out_sum[3]),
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
        ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa_actual, 0.0) / max(t_cap - t_sa_actual, 0.5)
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

    def _should_kkt_coast_terminal(
        self,
        ahu: dict[str, Any],
        z_states: list[tuple[float, float, float, float]],
        t_out: float,
        t_w_sensor: float,
        t_lo_list: list[float],
        t_hi_list: list[float],
        q_reqs: list[float],
        t_mix: float,
        t_sa_actual: float,
        p_k: float,
        r_eff: float,
        hour: float,
        w_elec: float,
        w_gas: float,
        mean_d_kkt_scale: float,
    ) -> bool:
        """Whole-AHU terminal KKT coasting gate (disabled when kkt_term_mult <= 0.0)."""
        kkt_mult = self.params["kkt_term_mult"] + mean_d_kkt_scale
        if kkt_mult <= 0.0:
            return False
        hrem = (float(self.evening_start_hour) - 1.0 / 12.0) - hour
        if hrem <= -1e-3 or hrem > 0.68:
            return False
        steps_left = max(1, int(round(hrem * 12.0)) + 1)
        if steps_left > 8:
            return False

        fr = math.sqrt(max(p_k, MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
        v_tot = 0.0
        q_gas_est = 0.0
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        for z, tl, thi, q in zip(ahu["zones"], t_lo_list, t_hi_list, q_reqs):
            ca_f = AIR_CP_VOL * z["v_max"] * fr
            if q < -Q_NOISE_FLOOR_W:
                dz = min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * max(thi - t_sa_actual, 0.5), 1.0)))
            elif q > Q_NOISE_FLOOR_W:
                dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.5), 1.0)))
                q_gas_est += q + dz * ca_f * max(0.0, tl - t_sa_actual)
            else:
                dz = MIN_DAMPER
            v_tot += dz * z["v_max"] * fr

        q_chill_e = (v_tot * AIR_CP_VOL * max(0.0, t_mix - t_sa_actual)) / CHILLER_COP
        q_fan_e = v_tot * max(p_k, MIN_STATIC_PRESSURE_PA) * (2.0 - r_eff) / FAN_EFF
        step_fuel_cost = w_elec * (q_chill_e + q_fan_e) + w_gas * q_gas_est

        j_prod_off = 0.0
        inv_zones = 0.6 / max(self.n_total_zones, 1)
        for z, (tz, tw, ts, _) in zip(ahu["zones"], z_states):
            th6 = z["th6"]
            a_w = float(th6[1])
            a_s = float(th6[2])
            c_out = float(th6[3])
            d_0 = float(th6[4])
            d_ig = float(th6[5])
            for _ in range(steps_left):
                tz = tz + a_w * (tw - tz) + a_s * (ts - tz) + c_out * (t_out - tz) + d_0 + d_ig
                tw = 0.88 * tw + 0.12 * tz
                ts = 0.98 * ts + 0.02 * tz
                dev = max(0.0, self.comfort_lo - tz, tz - self.comfort_hi)
                if dev > 0.0:
                    sf = (dev / 5.0) if dev <= 5.0 else (1.0 + ((dev - 5.0) / 5.0) ** 2)
                    j_prod_off += inv_zones * sf

        return j_prod_off < steps_left * step_fuel_cost * min(1.80, kkt_mult)

    def _plan_ahu_airside(
        self,
        ahu: dict[str, Any],
        t_out: float,
        t_w_sensor: float,
        t_hats: list[float],
        t_free_nexts: list[float],
        t_lo_list: list[float],
        t_hi_list: list[float],
        q_reqs: list[float],
        w_elec: float,
        w_gas: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Exact 1D AHU (T_sa, r_cmd, P_k) economic optimization."""
        w_sum = 0.0
        t_sum = 0.0
        for z, th, q in zip(ahu["zones"], t_hats, q_reqs):
            w_z = max(MIN_DAMPER * z["v_max"], min(z["v_max"], abs(q) / (AIR_CP_VOL * 12.0)))
            t_sum += th * w_z
            w_sum += w_z
        t_ret = t_sum / w_sum if w_sum > 1e-6 else float(np.mean(t_hats))

        sat_lo, sat_hi = ahu["sat_bounds"]
        p_lo, p_hi = ahu["press_bounds"]
        p_floor = max(MIN_STATIC_PRESSURE_PA, p_lo)
        fr2 = math.sqrt(p_floor / DESIGN_STATIC_PRESSURE_PA)
        mean_t_hi = float(np.mean(t_hi_list))

        need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
        need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)

        if need_heat and not need_cool:
            r_cmd = 0.0 if t_out > t_ret + 0.8 else 1.0
            r_eff = min(max(r_cmd, 0.0), MAX_RECIRCULATION)
            t_mix = r_eff * t_ret + (1.0 - r_eff) * t_out
            t_sa_actual = min(t_mix, sat_hi)
            p_k = self._compute_heat_static_pressure(
                ahu["zones"], t_lo_list, q_reqs, t_sa_actual, t_w_sensor, p_floor, p_hi
            )
            return sat_hi, r_cmd, r_eff, t_mix, t_sa_actual, p_k

        t_sa_needed_200 = min(
            t_hi_z - (-q) / max(AIR_CP_VOL * z["v_max"] * fr2, 1.0)
            for z, t_hi_z, q in zip(ahu["zones"], t_hi_list, q_reqs)
            if q < -Q_NOISE_FLOOR_W
        )
        t_safe_list = [
            th
            - (max(0.0, tf - (self.comfort_lo + 0.12)) * (1000.0 / float(z["th6"][0])))
            / max(AIR_CP_VOL * MIN_DAMPER * z["v_max"] * fr2, 1.0)
            for z, th, tf, q in zip(ahu["zones"], t_hats, t_free_nexts, q_reqs)
            if q >= -Q_NOISE_FLOOR_W
        ]
        t_sa_safe = (
            max(sat_lo, min(mean_t_hi - 0.8, max(t_safe_list))) if t_safe_list else sat_lo
        )

        cands: list[tuple[float, float]] = []
        if t_out < mean_t_hi - 0.3:
            for rc in (0.0, 0.25, 0.50, 0.70):
                cands.append((sat_hi, rc))
            if t_ret > t_out + 0.1:
                for tgt in (t_sa_needed_200, t_sa_safe, mean_t_hi - 1.5, mean_t_hi - 3.0):
                    cands.append(
                        (sat_hi, min(max((tgt - t_out) / (t_ret - t_out), 0.0), 1.0))
                    )

        r_mech = 0.0 if (t_out < t_ret - p_floor * ECON_K_PER_PA) else 1.0
        for tc in (
            sat_lo,
            sat_lo + 1.25,
            sat_lo + 2.5,
            sat_lo + 3.75,
            sat_lo + 5.0,
            sat_lo + 6.5,
            sat_lo + 8.0,
            t_sa_needed_200,
            t_sa_safe,
            mean_t_hi - 1.5,
            mean_t_hi - 0.8,
        ):
            tcl = min(max(tc, sat_lo), sat_hi)
            cands.append((tcl, r_mech))
            if need_heat and r_mech < 0.7:
                cands.append((tcl, 1.0))

        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        best_cost = 1e18
        best_sol: tuple[float, float, float, float, float, float] | None = None
        inv_zones = 0.6 / max(self.n_total_zones, 1)

        for t_set, rc in cands:
            re = min(max(rc, 0.0), MAX_RECIRCULATION)
            tm = re * t_ret + (1.0 - re) * t_out
            tsa = min(tm, t_set)
            pcsq = 0.0
            infp = 0.0
            for z, thi, q in zip(ahu["zones"], t_hi_list, q_reqs):
                if q < -Q_NOISE_FLOOR_W:
                    if thi <= tsa + 0.2:
                        infp += 10.0
                    else:
                        pcsq = max(
                            pcsq,
                            ((-q) / (AIR_CP_VOL * (thi - tsa)) / max(z["v_max"], 0.05)) ** 2,
                        )
            p_cool = min(max(DESIGN_STATIC_PRESSURE_PA * pcsq, p_floor), p_hi)
            pk = (
                max(
                    p_cool,
                    self._compute_heat_static_pressure(
                        ahu["zones"], t_lo_list, q_reqs, tsa, t_w_sensor, p_floor, p_hi
                    ),
                )
                if need_heat
                else p_cool
            )
            fr = math.sqrt(pk / DESIGN_STATIC_PRESSURE_PA)
            v_tot = 0.0
            q_gas = 0.0
            p_pen = infp
            for z, tf, tl, thi, q in zip(
                ahu["zones"], t_free_nexts, t_lo_list, t_hi_list, q_reqs
            ):
                ca_f = AIR_CP_VOL * z["v_max"] * fr
                b_z = float(z["th6"][0])
                b_kw = b_z / 1000.0
                if q < -Q_NOISE_FLOOR_W:
                    dz = (
                        min(1.0, max(MIN_DAMPER, (-q) / max(ca_f * (thi - tsa), 1.0)))
                        if thi > tsa + 0.2
                        else 1.0
                    )
                    t_end = (tf + b_kw * dz * ca_f * tsa) / (1.0 + b_kw * dz * ca_f)
                    if t_end > thi:
                        p_pen += inv_zones * (t_end - thi) / 5.0
                elif q > Q_NOISE_FLOOR_W:
                    if tsa > tl + 0.5:
                        dz = min(1.0, max(MIN_DAMPER, q / max(ca_f * (tsa - tl), 1.0)))
                    else:
                        dz = min(
                            1.0,
                            max(MIN_DAMPER, q / max(ca_f * max(t_cap - tl, 0.2), 1.0)),
                        )
                        q_gas += q + dz * ca_f * max(0.0, tl - tsa)
                else:
                    dz = MIN_DAMPER
                    t_end = (tf + b_kw * dz * ca_f * tsa) / (1.0 + b_kw * dz * ca_f)
                    if t_end < tl:
                        if need_heat and t_w_sensor > tsa + 1.0:
                            q_gas += (tl - t_end) * (1000.0 / b_z)
                        else:
                            p_pen += inv_zones * max(0.0, tl - t_end) / 5.0
                v_tot += dz * z["v_max"] * fr

            cost = (
                w_elec
                * (
                    v_tot * AIR_CP_VOL * max(0.0, tm - tsa) / CHILLER_COP
                    + v_tot * pk * (2.0 - re) / FAN_EFF
                )
                + w_gas * q_gas
                + p_pen
            )
            if cost < best_cost:
                best_cost = cost
                best_sol = (t_set, rc, re, tm, tsa, pk)

        assert best_sol is not None
        return best_sol

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        p = self.params

        hour, dow = self._decode_time(obs)
        is_occupied, comfort_soon, comfort_mode_raw = self._detect_occupancy_v6(obs, hour, dow)
        cm_f = 1.0 if comfort_mode_raw else 0.0

        t_w_sensor = 340.0
        if self.hws_temp_sensor_idx >= 0:
            raw_tw = float(obs[self.hws_temp_sensor_idx])
            if math.isfinite(raw_tw):
                t_w_sensor = min(max(raw_tw, 285.0), 355.0)

        oats = [
            float(obs[a["oat_idx"]])
            for a in self.ahu_controllers
            if a["oat_idx"] >= 0 and math.isfinite(float(obs[a["oat_idx"]]))
        ]
        mean_oat = float(np.mean(oats)) if oats else 295.0

        if len(self.oat_hist) >= 6:
            d_oat_step = (mean_oat - self.oat_hist[-6]) / 6.0
        elif len(self.oat_hist) >= 1:
            d_oat_step = (mean_oat - self.oat_hist[0]) / float(len(self.oat_hist))
        else:
            d_oat_step = 0.0
        d_oat_3h = (
            min(max((mean_oat - self.oat_hist[0]) / 10.0, -2.0), 2.0)
            if len(self.oat_hist) >= 2
            else 0.0
        )
        self.oat_hist.append(mean_oat)
        if len(self.oat_hist) > 36:
            self.oat_hist.pop(0)

        fallback_temp = 0.5 * (self.comfort_lo + self.comfort_hi)
        fr200 = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
        ahu_states: list[list[tuple[float, float, float, float]]] = []
        ahu_rates: list[list[tuple[float, float]]] = []

        for ahu in self.ahu_controllers:
            t_oa = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oa = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oa):
                    t_oa = v_oa
            z_states: list[tuple[float, float, float, float]] = []
            z_rates: list[tuple[float, float]] = []
            for z in ahu["zones"]:
                t_obs = self._denormalize_temp(float(obs[z["zt_idx"]]), fallback_temp)
                fidx = z["flow_sp_idx"]
                if fidx >= 0:
                    raw_f = float(obs[fidx])
                    if math.isfinite(raw_f) and raw_f > 0.01:
                        z["v_max"] = min(max(raw_f, 0.05), 10.0)
                st = self._kalman6_and_smith(z, t_obs, t_oa, cm_f, is_occupied)
                z_states.append(st)

                thk, twk, tsk, _ = st
                th6 = z["th6"]
                b_z = float(th6[0])
                ca_200 = AIR_CP_VOL * z["v_max"] * fr200
                dr_free = (
                    float(th6[1]) * (twk - thk)
                    + float(th6[2]) * (tsk - thk)
                    + float(th6[3]) * (t_oa - thk)
                    + float(th6[4])
                )
                q_hk = min(
                    ca_200 * 1.35 * max(MAX_DISCHARGE_TEMP_K - min(thk, self.comfort_lo), 6.0),
                    18000.0,
                ) / 1000.0
                r_heat_z = min(
                    max(
                        12.0 * p["precond_eta_heat"] * max(b_z * q_hk + min(0.0, dr_free), 0.25),
                        p["precond_heat_min"],
                    ),
                    p["precond_heat_max"],
                )
                q_ck = (ca_200 * max(max(thk, self.comfort_hi) - 285.0, 6.0)) / 1000.0
                r_cool_z = min(
                    max(
                        12.0 * p["precond_eta_cool"] * max(b_z * q_ck - max(0.0, dr_free), 0.25),
                        p["precond_cool_min"],
                    ),
                    p["precond_cool_cap"],
                )
                z_rates.append((r_heat_z, r_cool_z))
            ahu_states.append(z_states)
            ahu_rates.append(z_rates)

        # Per-zone capacity-adaptive Pontryagin preconditioning regime
        tts = float(self.morning_start_hour) - hour
        lead_hr_h = 0.0
        lead_hr_c = 0.0
        if is_occupied:
            regime = "occupied"
        elif comfort_soon:
            regime = "precond"
            lead_hr_h = max(0.0, min(max(tts, 0.0), 1.0) - p["precond_lag_heat_hr"])
            lead_hr_c = max(0.0, min(max(tts, 0.0), 1.0) - p["precond_lag_cool_hr"])
        elif dow < 5 and 1.0 < tts <= p["precond_max_lead_hr"]:
            need_early = False
            for z_states, z_rates in zip(ahu_states, ahu_rates):
                for (thk, _, _, _), (r_heat_z, r_cool_z) in zip(z_states, z_rates):
                    if (
                        max(0.0, self.comfort_lo + 0.12 - thk) / r_heat_z
                        > max(0.0, tts - p["precond_lag_heat_hr"])
                        or max(0.0, thk - (self.comfort_hi - 0.12)) / r_cool_z
                        > max(0.0, tts - p["precond_lag_cool_hr"])
                    ):
                        need_early = True
                        break
                if need_early:
                    break
            if need_early:
                regime = "precond"
                lead_hr_h = max(0.0, tts - p["precond_lag_heat_hr"])
                lead_hr_c = max(0.0, tts - p["precond_lag_cool_hr"])
            else:
                regime = "unoccupied"
        else:
            regime = "unoccupied"

        # Shared features for optional Stage-A / Stage-B2 ML hooks
        hod_rad = 2.0 * math.pi * (hour / 24.0)
        sin_h, cos_h = math.sin(hod_rad), math.cos(hod_rad)
        dow_rad = 2.0 * math.pi * (float(dow) / 7.0)
        sin_dow, cos_dow = math.sin(dow_rad), math.cos(dow_rad)
        is_wkday_f = float(dow < 5)
        is_occ_f = float(is_occupied)
        is_soon_f = float(comfort_soon)
        tts_norm = min(max(tts / 4.0, 0.0), 1.0)
        ttc_norm = min(max((float(self.evening_start_hour) - hour) / 2.0, 0.0), 1.0)
        is_pre_open = (
            1.0
            if (dow < 5 and (float(self.morning_start_hour) - 0.50) <= hour < float(self.morning_start_hour))
            else 0.0
        )
        since_open = hour - float(self.morning_start_hour)
        post_open_decay = (
            max(0.0, 1.0 - since_open / 0.50)
            if (is_occupied and 0.0 <= since_open < 0.50)
            else 0.0
        )
        tou_norm = (float(WEEKDAY_PRICE_CENTS_KWH[int(hour) % 24]) - 18.0) / 2.0
        w_elec, w_gas = self._fuel_weights(hour)

        any_building_heat = False
        max_building_heat_err = 0.0
        ahu_plans: list[dict[str, Any]] = []

        # Pass 1: Kalman-6 drift prediction, target bands, Q_req, and airside optimization
        for ahu, z_states, z_rates in zip(self.ahu_controllers, ahu_states, ahu_rates):
            if not z_states:
                ahu_plans.append({"on": False})
                continue

            t_out = mean_oat
            if ahu["oat_idx"] >= 0:
                v_oat = float(obs[ahu["oat_idx"]])
                if math.isfinite(v_oat):
                    t_out = v_oat

            t_hats: list[float] = []
            t_free_nexts: list[float] = []
            t_lo_list: list[float] = []
            t_hi_list: list[float] = []
            gamma_h_list: list[float] = []
            gamma_c_list: list[float] = []
            d_kkt_scales: list[float] = []

            for z, (t_hat, t_wall_k, t_slab_k, innov_z), (r_heat_z, r_cool_z) in zip(
                ahu["zones"], z_states, z_rates
            ):
                th6 = z["th6"]
                d_temp_norm = (t_out - t_hat) / 20.0
                if self.record_trace or self.has_forecaster or self.has_control_head:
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
                        float(th6[0]),
                        float(th6[4]),
                        is_pre_open,
                        post_open_decay,
                        (t_slab_k - t_hat) / 5.0,
                    ]
                    if self.record_trace:
                        self.trace_buffer.append(
                            (self.step_idx, z["vav_id"], x_feat, float(th6[4]))
                        )
                    d15, d60, d180 = self._predict_ml_drift(x_feat)
                else:
                    d15 = d60 = d180 = 0.0

                t_free_next = (
                    t_hat
                    + float(th6[1]) * (t_wall_k - t_hat)
                    + float(th6[2]) * (t_slab_k - t_hat)
                    + float(th6[3]) * (t_out - t_hat)
                    + float(th6[4])
                    + float(th6[5]) * cm_f
                )
                if self.has_forecaster:
                    t_free_next += (
                        p["w_ml_drift"] * d15
                        + 0.40 * p["w_ml_med"] * d60
                        + 0.25 * p["w_ml_long"] * d180
                    )

                m_add = min(p["max_innov_margin"], p["k_innov_margin"] * innov_z)
                if regime == "occupied":
                    if self.has_control_head:
                        dm_lo, dm_hi, d_gam, d_kkt = self._predict_control_head(
                            d_temp_norm,
                            t_hat,
                            t_wall_k,
                            t_slab_k,
                            innov_z,
                            float(th6[4]),
                            d15,
                            d60,
                            ttc_norm,
                            tou_norm,
                        )
                    else:
                        dm_lo, dm_hi, d_gam, d_kkt = 0.0, 0.0, 0.0, 0.0
                    m_lo_z = min(0.45, max(0.0, p["margin_lo_base"] + m_add + dm_lo))
                    m_hi_z = min(0.45, max(0.0, p["margin_hi_base"] + m_add + dm_hi))
                    gamma_h_z = min(1.00, max(0.50, p["gamma_heat"] + d_gam))
                    gamma_c_z = min(1.00, max(0.50, p["gamma_cool"] + d_gam))
                    t_lo_z = self.comfort_lo + m_lo_z
                    t_hi_z = self.comfort_hi - m_hi_z
                    d_kkt_scales.append(d_kkt)
                elif regime == "precond":
                    gamma_h_z = p["gamma_heat"]
                    gamma_c_z = p["gamma_cool"]
                    pre_h = 0.12 if (0.0 < tts <= 0.18 and t_out < 285.0) else 0.06
                    pre_c = 0.12 if (0.0 < tts <= 0.18 and t_out > 295.0) else 0.06
                    t_lo_z = max(
                        self.comfort_lo - p["unocc_heat_guard"],
                        self.comfort_lo + pre_h - r_heat_z * lead_hr_h,
                    )
                    t_hi_z = min(
                        self.comfort_hi + p["unocc_cool_guard"],
                        self.comfort_hi - pre_c + r_cool_z * lead_hr_c,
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

            q_reqs: list[float] = []
            if regime == "unoccupied":
                hyst = 0.8 if ahu["guard_active"] else 0.0
                for z, t_hat, t_lo_z, t_hi_z in zip(ahu["zones"], t_hats, t_lo_list, t_hi_list):
                    z["int_k"] = 0.0
                    c_eff_z = 1000.0 / float(z["th6"][0])
                    if t_hat < t_lo_z + hyst:
                        q_req = 0.70 * c_eff_z * (t_lo_z + hyst - t_hat)
                    elif t_hat > t_hi_z - hyst:
                        q_req = 0.70 * c_eff_z * (t_hi_z - hyst - t_hat)
                    else:
                        q_req = 0.0
                    q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)
                ahu["guard_active"] = any(q != 0.0 for q in q_reqs)
            else:
                ahu["guard_active"] = False
                for z, t_hat, t_free_next, t_lo_z, t_hi_z, gam_h, gam_c in zip(
                    ahu["zones"], t_hats, t_free_nexts, t_lo_list, t_hi_list, gamma_h_list, gamma_c_list
                ):
                    if t_hat < t_lo_z:
                        z["int_k"] = min(1.5, max(0.0, z["int_k"]) + p["ki_zone"] * (t_lo_z - t_hat))
                    elif t_hat > t_hi_z:
                        z["int_k"] = max(-1.5, min(0.0, z["int_k"]) + p["ki_zone"] * (t_hi_z - t_hat))
                    else:
                        z["int_k"] *= 0.7

                    c_eff_z = 1000.0 / float(z["th6"][0])
                    if t_free_next < t_lo_z or t_hat < t_lo_z:
                        q_req = c_eff_z * max(0.0, gam_h * (t_lo_z - t_free_next) + z["int_k"])
                    elif t_free_next > t_hi_z or t_hat > t_hi_z:
                        q_req = c_eff_z * min(0.0, gam_c * (t_hi_z - t_free_next) + z["int_k"])
                    else:
                        q_req = 0.0
                    q_reqs.append(0.0 if abs(q_req) <= Q_NOISE_FLOOR_W else q_req)

            need_heat = any(q > Q_NOISE_FLOOR_W for q in q_reqs)
            need_cool = any(q < -Q_NOISE_FLOOR_W for q in q_reqs)
            if not (need_heat or need_cool):
                ahu_plans.append({"on": False})
                continue

            t_set, r_cmd, r_eff, t_mix, t_sa_actual, p_k = self._plan_ahu_airside(
                ahu, t_out, t_w_sensor, t_hats, t_free_nexts, t_lo_list, t_hi_list, q_reqs, w_elec, w_gas
            )

            if regime == "occupied":
                mean_d_kkt = float(np.mean(d_kkt_scales)) if d_kkt_scales else 0.0
                if self._should_kkt_coast_terminal(
                    ahu,
                    z_states,
                    t_out,
                    t_w_sensor,
                    t_lo_list,
                    t_hi_list,
                    q_reqs,
                    t_mix,
                    t_sa_actual,
                    p_k,
                    r_eff,
                    hour,
                    w_elec,
                    w_gas,
                    mean_d_kkt,
                ):
                    ahu_plans.append({"on": False})
                    continue

            if need_heat:
                any_building_heat = True
                max_h_ahu = max(
                    (max(0.0, tl - th) for th, tl in zip(t_hats, t_lo_list)), default=0.0
                )
                if max_h_ahu > max_building_heat_err:
                    max_building_heat_err = max_h_ahu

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

        # Pass 1B: Solve per-zone dampers and reference 20-bar reheat valve openings
        t_cap = min(t_w_sensor, MAX_DISCHARGE_TEMP_K)
        d_lo, d_hi = self.damper_bounds
        rh_lo, rh_hi = self.reheat_bounds
        v_z_plans: list[list[tuple[float, float, float]] | None] = []
        max_v_20 = 0.0
        q_rh_tot = 0.0

        for ahu, plan in zip(self.ahu_controllers, ahu_plans):
            if not plan["on"]:
                v_z_plans.append(None)
                continue
            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            z_cmds: list[tuple[float, float, float]] = []
            for z, t_free_next, t_lo_z, t_hi_z, q_req in zip(
                ahu["zones"],
                plan["t_free_nexts"],
                plan["t_lo_list"],
                plan["t_hi_list"],
                plan["q_reqs"],
            ):
                ca_full = AIR_CP_VOL * z["v_max"] * flow_ratio
                d_z = MIN_DAMPER
                v_z_20 = 0.0
                if q_req < -Q_NOISE_FLOOR_W:
                    d_z = min(
                        1.0,
                        max(MIN_DAMPER, (-q_req) / max(ca_full * max(t_hi_z - t_sa, 0.5), 1.0)),
                    )
                elif q_req > Q_NOISE_FLOOR_W:
                    if t_sa > t_lo_z + 0.5:
                        d_z = min(
                            1.0,
                            max(MIN_DAMPER, q_req / max(ca_full * (t_sa - t_lo_z), 1.0)),
                        )
                    elif t_w_sensor > t_sa + 0.5 and t_cap > t_lo_z + 0.2:
                        ca_sat = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 0.0) / max(t_cap - t_sa, 0.5)
                        d_cap = min(1.0, max(MIN_DAMPER, ca_sat / max(ca_full, 1e-6)))
                        q_target = min(q_req, (d_cap * ca_full) * max(t_cap - t_lo_z, 0.2))
                        d_z = min(
                            d_cap,
                            max(MIN_DAMPER, q_target / max(ca_full * max(t_cap - t_lo_z, 0.2), 1.0)),
                        )
                        ca_act = d_z * ca_full
                        q_rh_need = q_target + ca_act * (t_lo_z - t_sa)
                        q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                        v_z_20 = min(1.0, max(0.0, q_rh_need / q_rh_max))
                        q_rh_tot += q_rh_need
                elif (
                    any_building_heat
                    and t_sa < t_free_next - 1.0
                    and t_w_sensor > t_sa + 1.0
                ):
                    b_z = float(z["th6"][0])
                    b_kw = b_z / 1000.0
                    ca_min = MIN_DAMPER * ca_full
                    t_after_min = (t_free_next + b_kw * ca_min * t_sa) / (1.0 + b_kw * ca_min)
                    if t_after_min < t_lo_z:
                        q_temper = (t_lo_z - t_after_min) * (1000.0 / b_z)
                        q_rh_max = DEFAULT_C_W_MAX * max(t_w_sensor - t_sa, 1.0)
                        v_z_20 = min(1.0, max(0.0, q_temper / q_rh_max))
                        q_rh_tot += q_temper

                if v_z_20 > max_v_20:
                    max_v_20 = v_z_20
                z_cmds.append((d_z, v_z_20, ca_full))
            v_z_plans.append(z_cmds)

        # Coordinated Optimal HWS Boiler Tank Harvest & Dynamic Pump dP
        lo_dp, hi_dp = self.water_dp_bounds
        target_dp = hi_dp
        dp_scale = 1.0
        hws_on = any_building_heat and max_v_20 > 1e-4
        if hws_on:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 1
            lo_tw, hi_tw = self.water_temp_bounds
            hrem = (
                max(0.0, float(self.evening_start_hour) - 1.0 / 12.0 - hour)
                if regime == "occupied"
                else 12.0
            )
            t_w_harv = lo_tw + max(
                0.0, p["hws_harv_frac"] * q_rh_tot * hrem * 3600.0 / BOILER_TANK_CAP_JK
            )
            dp_nom = min(hi_dp, max(p["hws_dp_floor"], hi_dp * (max_v_20 / 0.96) ** 2))
            sum_v20 = sum(v for cmds in v_z_plans if cmds for (_, v, _) in cmds)
            p_pump_nom = (
                (sum_v20 * PUMP_KV_MAX * math.sqrt(dp_nom) / 3600.0) * dp_nom * 1e5 / PUMP_EFF
            )
            dp_dtw = 3.0 * p_pump_nom / max(t_w_sensor - 285.0, 15.0)
            t_w_set = (
                min(hi_tw, max(lo_tw, t_w_harv))
                if (
                    (w_elec * dp_dtw > w_gas * BOILER_UA_WK)
                    or max_v_20 > p["hws_boost_v_thr"]
                    or max_building_heat_err > 0.5
                )
                else lo_tw
            )
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = self._normalize_to_action(t_w_set, lo_tw, hi_tw)

            dp_floor = min(hi_dp, max(lo_dp, p["hws_dp_floor"]))
            target_dp = min(hi_dp, max(dp_floor, hi_dp * (max_v_20 / 0.96) ** 2))
            dp_scale = math.sqrt(max(hi_dp, 1e-6) / max(target_dp, 1e-6))
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = self._normalize_to_action(target_dp, lo_dp, hi_dp)
        else:
            if self.water_discrete_idx >= 0:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        # Pass 2: Emit AHU/zone commands, scale reheat valves, track 20 m^3/s AHU flow cap
        dp_flow_ratio = math.sqrt(max(target_dp, 0.0) / max(hi_dp, 1e-6))
        for ahu, plan, z_cmds in zip(self.ahu_controllers, ahu_plans, v_z_plans):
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
                    z["last_flow"] = 0.0
                continue

            if ahu["run_discrete_idx"] >= 0:
                discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = self._normalize_to_action(plan["t_set"], *ahu["sat_bounds"])
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = self._normalize_to_action(plan["p_k"], *ahu["press_bounds"])
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = self._normalize_to_action(plan["r_cmd"], *ahu["recirc_bounds"])

            p_eff = max(plan["p_k"], MIN_STATIC_PRESSURE_PA)
            flow_ratio = math.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
            t_sa = plan["t_sa_actual"]
            assert z_cmds is not None
            v_dem = sum(d_z * z["v_max"] * flow_ratio for z, (d_z, _, _) in zip(ahu["zones"], z_cmds))
            ahu_flow_ratio = min(1.0, MAX_AHU_FLOW_M3S / max(v_dem, 1e-6))

            for z, (d_z, v_z_20, ca_full) in zip(ahu["zones"], z_cmds):
                v_z = min(1.0, max(0.0, v_z_20 * dp_scale)) if hws_on else 0.0
                if z["damper_idx"] is not None:
                    continuous[z["damper_idx"]] = self._normalize_to_action(d_z, d_lo, d_hi)
                if z["reheat_idx"] is not None:
                    continuous[z["reheat_idx"]] = self._normalize_to_action(v_z, rh_lo, rh_hi)

                ca_act = d_z * ca_full * ahu_flow_ratio
                q_reheat = 0.0
                if hws_on and v_z > 0.0 and t_w_sensor > t_sa:
                    c_w = v_z * dp_flow_ratio * DEFAULT_C_W_MAX
                    eff = min(1.0, c_w / max(ca_act, 1e-6))
                    eff = min(eff, max(0.0, MAX_DISCHARGE_TEMP_K - t_sa) / (t_w_sensor - t_sa))
                    q_reheat = eff * ca_act * (t_w_sensor - t_sa)

                z["u_prev2"] = z["u_prev1"]
                z["u_prev1"] = (ca_act, t_sa, q_reheat, True)
                z["last_flow"] = d_z * z["v_max"] * flow_ratio * ahu_flow_ratio

        self.step_idx += 1
        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
