"""Self-contained Kaggle submission for NeurIPS 2026 Smart Buildings Competition.

Copy and paste the entire contents of this file into your Kaggle Notebook
(with Internet OFF and Accelerator None), run Save & Run All (Commit),
and submit the generated output to the competition.
"""

from __future__ import annotations

import re
from typing import Any, Dict

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server

SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MAX_PA = 2000.0
MIN_STATIC_PRESSURE_PA = 200.0
ECON_K_PER_PA = 0.00322


class _PIDPolicy:
    """Distributed per-AHU PID controller with proportional fan pressure."""

    def __init__(
        self,
        building_meta_data: Dict[str, Any],
        action_spec: Any,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        integral_limit: float = 10.0,
        zone_damper_full_k: float = 2.0,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.comfort_temp_window = building_meta_data["comfort_temp_window"]
        self.eco_temp_window = building_meta_data["eco_temp_window"]
        self.morning_start_hour = building_meta_data["morning_start_hour"]
        self.evening_start_hour = building_meta_data["evening_start_hour"]

        self.n_discrete = building_meta_data["n_discrete_action"]
        self.n_continuous = building_meta_data["n_continuous_action"]
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = building_meta_data["observation_field_names"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        self.observation_normalization_metadata = building_meta_data[
            "observation_normalization_metadata"
        ]
        self.zone_air_temperature_sensor_mean = self.observation_normalization_metadata[
            "zone_air_temperature_sensor"
        ]["sample_mean"]
        self.zone_air_temperature_sensor_std = self.observation_normalization_metadata[
            "zone_air_temperature_sensor"
        ]["sample_std"]

        self.hod_sin_index = self.field_names.index("hod_sin_000")
        self.hod_cos_index = self.field_names.index("hod_cos_000")
        self.dow_sin_index = self.field_names.index("dow_sin_000")
        self.dow_cos_index = self.field_names.index("dow_cos_000")

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.zone_damper_full_k = zone_damper_full_k

        self._build_ahu_mapping()
        self.reset()

    def _build_ahu_mapping(self) -> None:
        zone_temp_field_index = {
            name: i
            for i, name in enumerate(self.field_names)
            if "zone_air_temperature" in name
        }

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = len(self.temp_indices)
        if len(ahu_ids) != self.n_ahu:
            self.n_ahu = min(self.n_ahu, len(ahu_ids))
            ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zones: list[tuple[str, int, dict[str, int]]] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                vav_field = vav_id + "_zone_air_temperature_sensor"
                if vav_field in zone_temp_field_index:
                    zones.append(
                        (
                            vav_id,
                            zone_temp_field_index[vav_field],
                            self.zone_action_indices.get(vav_id, {}),
                        )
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
                    "run_discrete_idx": i,
                    "zones": zones,
                    "zone_obs_indices": [obs_idx for _, obs_idx, _ in zones],
                }
            )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1]
            if len(self.pressure_indices) > self.n_ahu
            else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    def reset(self) -> None:
        self.pid_state = {
            i: {"integral": 0.0, "prev_error": 0.0} for i in range(self.n_ahu)
        }

    def _cyclic_feature_to_index(
        self, sin_value: float, cos_value: float, period: int
    ) -> int:
        angle = np.arctan2(sin_value, cos_value)
        if angle < 0:
            angle += 2 * np.pi
        return int(np.floor(period * angle / (2 * np.pi)))

    def _get_hour_and_day(self, obs: np.ndarray) -> tuple[int, int]:
        hour = self._cyclic_feature_to_index(
            obs[self.hod_sin_index], obs[self.hod_cos_index], period=24
        )
        day = self._cyclic_feature_to_index(
            obs[self.dow_sin_index], obs[self.dow_cos_index], period=7
        )
        return hour, day

    def _denormalize_zone_temp(self, normalized_value: float) -> float:
        return (
            normalized_value * self.zone_air_temperature_sensor_std
            + self.zone_air_temperature_sensor_mean
        )

    def _deadband_error(self, avg_temp: float, low: float, high: float) -> float:
        if avg_temp < low:
            return low - avg_temp
        if avg_temp > high:
            return high - avg_temp
        return 0.0


class _PIDWorstZonePolicy(_PIDPolicy):
    USE_SENSOR_BAND = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._build_sensor_band_indices()
        self._attach_recirculation_and_weather()

    def _zone_band(
        self, obs: np.ndarray, vav_id: str, low: float, high: float
    ) -> tuple[float, float]:
        if not self.USE_SENSOR_BAND:
            return low, high
        idx = self._sensor_band_indices.get(vav_id)
        if idx is None:
            return low, high
        lo_idx, hi_idx = idx
        lo = float(obs[lo_idx]) if lo_idx is not None else low
        hi = float(obs[hi_idx]) if hi_idx is not None else high
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return low, high
        return lo, hi

    def _build_sensor_band_indices(self) -> None:
        self._sensor_band_indices: dict[str, tuple[int | None, int | None]] = {}
        names = list(self.field_names)

        def find(field: str) -> int | None:
            try:
                return names.index(field)
            except ValueError:
                return None

        for ctrl in self.ahu_controllers:
            for vav_id, _, _ in ctrl["zones"]:
                self._sensor_band_indices[vav_id] = (
                    find(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"),
                    find(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"),
                )

    def _attach_recirculation_and_weather(self) -> None:
        names = list(self.field_names)
        for i, ctrl in enumerate(self.ahu_controllers):
            ctrl["recirc_idx"] = (
                self.recirculation_indices[i]
                if i < len(self.recirculation_indices)
                else None
            )
            field = f"ahs_{ctrl['ahu_id']}_outside_air_temperature_sensor"
            ctrl["oat_idx"] = names.index(field) if field in names else None

    def _worst_zone_error(
        self, obs: np.ndarray, ctrl: dict[str, Any], low: float, high: float
    ) -> float:
        worst = 0.0
        for vav_id, obs_idx, _ in ctrl["zones"]:
            lo, hi = self._zone_band(obs, vav_id, low, high)
            err = self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi
            )
            if abs(err) > abs(worst):
                worst = err
        return worst

    def _ahu_error(
        self, obs: np.ndarray, ctrl: dict[str, Any], low: float, high: float
    ) -> float:
        return self._worst_zone_error(obs, ctrl, low, high)

    def _recirculation(
        self, obs: np.ndarray, ctrl: dict[str, Any], u: float, low: float, high: float
    ) -> float:
        return 1.0

    def _command_zones(
        self,
        continuous: np.ndarray,
        zones: list[tuple[str, int, dict[str, int]]],
        obs: np.ndarray,
        low: float,
        high: float,
    ) -> None:
        for vav_id, obs_idx, action_indices in zones:
            if not action_indices:
                continue
            lo, hi = self._zone_band(obs, vav_id, low, high)
            zone_error = self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi
            )
            damper = min(1.0, abs(zone_error) / self.zone_damper_full_k)
            damper_idx = action_indices.get("supply_air_damper_percentage_command")
            if damper_idx is not None:
                continuous[damper_idx] = 2.0 * damper - 1.0
            reheat_idx = action_indices.get("reheat_valve_percentage_command")
            if reheat_idx is not None:
                continuous[reheat_idx] = 1.0 if zone_error > 0 else -1.0

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        hour, day = self._get_hour_and_day(obs)
        is_weekday = day < 5
        is_work_hour = self.morning_start_hour <= hour < self.evening_start_hour
        if is_weekday and is_work_hour:
            low_temp, high_temp = self.comfort_temp_window
        else:
            low_temp, high_temp = self.eco_temp_window

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        any_heating = False
        any_active = False
        self._last_efforts: list[float] = []

        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            self._command_zones(continuous, ctrl["zones"], obs, low_temp, high_temp)
            error = self._ahu_error(obs, ctrl, low_temp, high_temp)

            state = self.pid_state[i]
            if error == 0.0:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue

            state["integral"] = float(
                np.clip(
                    state["integral"] + error,
                    -self.integral_limit,
                    self.integral_limit,
                )
            )
            derivative = error - state["prev_error"]
            state["prev_error"] = error

            u = float(
                np.clip(
                    self.kp * error + self.ki * state["integral"] + self.kd * derivative,
                    -1.0,
                    1.0,
                )
            )

            continuous[ctrl["temp_idx"]] = u
            self._last_efforts.append(u)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = float(
                    np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = self._recirculation(
                    obs, ctrl, u, low_temp, high_temp
                )

            any_active = True
            if error > 0:
                any_heating = True

        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = 1.0 if any_heating else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = 1.0 if any_active else -1.0
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_active else 0

        return {"continuous_action": continuous, "discrete_action": discrete}


class _PIDEconomizerPolicy(_PIDWorstZonePolicy):
    USE_WORST_ZONE = False

    def _ahu_error(
        self, obs: np.ndarray, ctrl: dict[str, Any], low: float, high: float
    ) -> float:
        if self.USE_WORST_ZONE:
            return self._worst_zone_error(obs, ctrl, low, high)
        temps = [
            self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]
        ]
        return self._deadband_error(float(np.mean(temps)), low, high)

    def _recirculation(
        self, obs: np.ndarray, ctrl: dict[str, Any], u: float, low: float, high: float
    ) -> float:
        oat_idx = ctrl.get("oat_idx")
        if u >= 0.0 or oat_idx is None:
            return 1.0

        outside = float(obs[oat_idx])
        inside = float(
            np.mean(
                [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
            )
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0

        pressure_pa = (
            (self._commanded_pressure(u) + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA
        )
        pressure_pa = max(pressure_pa, MIN_STATIC_PRESSURE_PA)
        breakeven_k = pressure_pa * ECON_K_PER_PA
        if (inside - outside) <= breakeven_k:
            return 1.0

        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (
            SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K
        )
        target = max(target, low)
        if inside <= target:
            return 1.0

        f = (inside - target) / (inside - outside)
        recirculation = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirculation - 1.0

    @staticmethod
    def _commanded_pressure(u: float) -> float:
        return float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))


class _PIDProportionalReheatPolicy(_PIDEconomizerPolicy):
    REHEAT_FULL_K = 2.0

    def _command_zones(
        self,
        continuous: np.ndarray,
        zones: list[tuple[str, int, dict[str, int]]],
        obs: np.ndarray,
        low: float,
        high: float,
    ) -> None:
        for vav_id, obs_idx, action_indices in zones:
            if not action_indices:
                continue
            lo, hi = self._zone_band(obs, vav_id, low, high)
            zone_error = self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi
            )
            damper = min(1.0, abs(zone_error) / self.zone_damper_full_k)
            damper_idx = action_indices.get("supply_air_damper_percentage_command")
            if damper_idx is not None:
                continuous[damper_idx] = 2.0 * damper - 1.0
            reheat_idx = action_indices.get("reheat_valve_percentage_command")
            if reheat_idx is not None:
                opening = min(1.0, max(0.0, zone_error) / self.REHEAT_FULL_K)
                continuous[reheat_idx] = 2.0 * opening - 1.0


class _PIDWaterResetPolicy(_PIDProportionalReheatPolicy):
    RESET_FULL_K = 4.0
    RESET_EFFORT_WEIGHT = 1.0
    RESET_EFFORT_QUANTILE = 0.25
    RESET_DEADBAND_K = 0.25
    RESET_INTEGRAL_GAIN = 0.0
    RESET_INTEGRAL_DECAY = 0.99

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._water_integral = 0.0

    def _heating_shortfall(self, obs: np.ndarray, low: float, high: float) -> float:
        shortfalls = []
        for ctrl in self.ahu_controllers:
            for vav_id, obs_idx, _ in ctrl["zones"]:
                lo, _hi = self._zone_band(obs, vav_id, low, high)
                shortfalls.append(
                    max(0.0, lo - self._denormalize_zone_temp(obs[obs_idx]))
                )
        return float(np.mean(shortfalls)) if shortfalls else 0.0

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        action = super().get_action(obs)
        if self.water_temp_idx is None:
            return action

        hour, day = self._get_hour_and_day(obs)
        is_work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        low, high = self.comfort_temp_window if is_work else self.eco_temp_window
        shortfall = self._heating_shortfall(obs, low, high)

        if shortfall > self.RESET_DEADBAND_K:
            self._water_integral += self.RESET_INTEGRAL_GAIN * (
                shortfall - self.RESET_DEADBAND_K
            )
        else:
            self._water_integral *= self.RESET_INTEGRAL_DECAY
        self._water_integral = float(np.clip(self._water_integral, 0.0, 1.0))

        cont = action["continuous_action"]
        if cont[self.water_temp_idx] <= 0.0:
            return action

        frac = self._water_fraction(shortfall)
        cont[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
        return action

    def _water_fraction(self, shortfall: float) -> float:
        demand = shortfall / self.RESET_FULL_K
        efforts = getattr(self, "_last_efforts", None)
        saturation = 0.0
        if efforts and self.RESET_EFFORT_WEIGHT:
            heating = [max(0.0, u) for u in efforts]
            saturation = self.RESET_EFFORT_WEIGHT * float(
                np.quantile(heating, self.RESET_EFFORT_QUANTILE)
            )
        return float(np.clip(max(demand, saturation) + self._water_integral, 0.0, 1.0))


class _AdaptiveHVACCore(_PIDWaterResetPolicy):
    """Lookahead-preconditioned, climate-aware controller built on pid_water."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        names = list(self.field_names)
        self._cn_idx = (
            names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        )
        self._cs_idx = (
            names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        )
        self._oat_indices = [
            ctrl["oat_idx"]
            for ctrl in self.ahu_controllers
            if ctrl.get("oat_idx") is not None
        ]

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        obs_arr = np.asarray(obs, dtype=np.float32)
        c_now = (
            bool(obs_arr[self._cn_idx] > 0.5)
            if self._cn_idx is not None
            else False
        )
        c_soon = (
            bool(obs_arr[self._cs_idx] > 0.5)
            if self._cs_idx is not None
            else False
        )
        is_precond = (not c_now) and c_soon

        saved_eco = self.eco_temp_window
        try:
            if is_precond:
                self.eco_temp_window = self.comfort_temp_window
            elif not c_now:
                _hour, day = self._get_hour_and_day(obs_arr)
                if day < 5 and self._oat_indices:
                    oats = [
                        float(obs_arr[i])
                        for i in self._oat_indices
                        if np.isfinite(obs_arr[i])
                    ]
                    if oats and float(np.mean(oats)) > self.comfort_temp_window[1]:
                        self.eco_temp_window = (
                            saved_eco[0],
                            min(
                                float(saved_eco[1]),
                                float(self.comfort_temp_window[1]) + 0.2,
                            ),
                        )
            action = super().get_action(obs_arr)
        finally:
            self.eco_temp_window = saved_eco

        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        disc = np.asarray(action["discrete_action"], dtype=np.int32)

        if is_precond:
            for ctrl in self.ahu_controllers:
                if (
                    disc[ctrl["run_discrete_idx"]] == 1
                    and ctrl["pressure_idx"] is not None
                ):
                    cont[ctrl["pressure_idx"]] = np.float32(
                        min(float(cont[ctrl["pressure_idx"]]), -0.2)
                    )

        cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
        cont = np.clip(cont, -1.0, 1.0).astype(np.float32)
        disc = np.clip(disc, 0, 1).astype(np.int32)
        return {
            "continuous_action": cont,
            "discrete_action": disc,
        }


class TransferPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        self._policy = _AdaptiveHVACCore(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
