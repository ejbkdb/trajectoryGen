"""JSBSim wrapper with an actual MaRV runtime path and deterministic fallback behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np

from flyout.core.atmosphere import STANDARD_ATMOSPHERE
from flyout.core.frames import (
    bearing_to_target,
    earth_rotation_velocity_ecef,
    ecef_to_geodetic,
    geodetic_to_ecef,
    great_circle_distance,
    great_circle_interpolate,
    local_level_frame,
)
from flyout.phases import hcm_altitude_profile
from flyout.phases.reentry import marv_altitude_offsets, marv_lateral_offsets
from flyout.propagators.scipy_propagator import ScipyPropagator, StateTimeSeries
from flyout.vehicles.ballistic import GENERIC_ICBM
from flyout.vehicles.base import VehicleConfig
from flyout.vehicles.hypersonic import GENERIC_HCM
from flyout.vehicles.marv import GENERIC_MARV, MaRVManeuverSchedule

try:
    import jsbsim  # type: ignore

    _JSBSIM_AVAILABLE = True
except ImportError:  # pragma: no cover - availability depends on environment
    _JSBSIM_AVAILABLE = False


FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
MPS_TO_FPS = M_TO_FT
MARV_HANDOFF_ALTITUDE_M = 150000.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _wrap_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class JSBSimInitialState:
    time_utc: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    ecef_m: np.ndarray
    velocity_ecef_m_s: np.ndarray
    speed_m_s: float
    heading_deg: float
    flight_path_deg: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


def _reentry_profile(
    initial_alt_m: float,
    fractions: np.ndarray,
    bank_scale: np.ndarray,
    alpha_scale: np.ndarray | None = None,
) -> np.ndarray:
    alpha_term = np.zeros_like(fractions, dtype=float) if alpha_scale is None else np.clip(np.asarray(alpha_scale, dtype=float), -1.0, 1.0)
    bank_term = np.clip(np.asarray(bank_scale, dtype=float), -1.0, 1.0)
    baseline = initial_alt_m * (1.0 - fractions**1.18)
    pullup_window = np.sin(np.pi * np.clip((fractions - 0.08) / 0.72, 0.0, 1.0)) ** 1.1
    pullup = 0.11 * initial_alt_m * pullup_window * np.exp(-1.1 * fractions) * np.clip(alpha_term, 0.0, 1.0)
    bank_coupling = 0.03 * initial_alt_m * np.sin(2.6 * np.pi * fractions) * np.exp(-1.9 * fractions) * np.abs(bank_term)
    terminal_commit = 0.025 * initial_alt_m * np.sin(np.pi * fractions) ** 2 * np.clip(-alpha_term, 0.0, 1.0)
    altitude = np.maximum(baseline + pullup + bank_coupling - terminal_commit, 0.0)
    altitude[0] = initial_alt_m
    altitude[-1] = 0.0
    return altitude


def _velocity_from_positions(times_s: np.ndarray, ecef_m: np.ndarray) -> np.ndarray:
    if len(times_s) < 2:
        return np.zeros_like(ecef_m)
    relative_velocity = np.gradient(ecef_m, times_s, axis=0, edge_order=1)
    return relative_velocity + np.asarray([earth_rotation_velocity_ecef(position_ecef) for position_ecef in ecef_m], dtype=float)


def _resample_series(times_s: np.ndarray, values: np.ndarray, sample_times_s: np.ndarray) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if values_array.ndim == 1:
        return np.interp(sample_times_s, times_s, values_array)
    return np.column_stack([np.interp(sample_times_s, times_s, values_array[:, axis]) for axis in range(values_array.shape[1])])


def _run_reentry_worker(parameters):
    propagator = JSBSimPropagator()
    return propagator.run_reentry(**parameters)


class JSBSimPropagator:
    def __init__(self) -> None:
        self.available = _JSBSIM_AVAILABLE
        self.last_backend = "scipy-fallback"
        self._fallback = ScipyPropagator()

    def resolve_vehicle_xml_path(self, vehicle_xml_path: str | None, kind: str) -> Path:
        if vehicle_xml_path is not None:
            return Path(vehicle_xml_path).resolve()
        if kind == "marv":
            return (_repo_root() / "vehicles" / "jsbsim" / "marv_generic" / "marv_generic.xml").resolve()
        return (_repo_root() / "vehicles" / "jsbsim" / "hcm_generic" / "hcm_generic.xml").resolve()

    def _load_exec(self, vehicle_xml_path: str | None = None, kind: str = "marv", dt: float | None = None):
        if not self.available:
            raise ImportError("jsbsim is not installed")
        xml_path = self.resolve_vehicle_xml_path(vehicle_xml_path, kind=kind)
        model_name = xml_path.stem
        aircraft_path = xml_path.parent.parent
        engine_path = xml_path.parent / "Engines"
        systems_path = xml_path.parent / "Systems"
        exec_handle = jsbsim.FGFDMExec(str(aircraft_path))
        ok = exec_handle.load_model_with_paths(model_name, str(aircraft_path), str(engine_path), str(systems_path), True)
        if not ok:
            raise RuntimeError(f"JSBSim failed to load model '{model_name}' from {xml_path}")
        if dt is not None:
            exec_handle.set_dt(float(dt))
        return exec_handle

    def validate_model(self, kind: str, vehicle_xml_path: str | None = None) -> bool:
        try:
            self._load_exec(vehicle_xml_path=vehicle_xml_path, kind=kind)
        except Exception:
            return False
        return True

    def detect_atmosphere_entry(self, state_series: StateTimeSeries, altitude_m: float = 100000.0) -> int:
        altitudes = np.asarray(state_series.alt_m, dtype=float)
        above_mask = altitudes >= altitude_m
        eligible = np.logical_and(~above_mask, np.cumsum(above_mask) > 0)
        below = np.nonzero(eligible)[0]
        if below.size == 0:
            return max(len(state_series.alt_m) - 1, 0)
        return int(below[0])

    def state_handoff(
        self,
        position_ecef_m: Sequence[float],
        velocity_ecef_m_s: Sequence[float],
        time_utc: str | datetime,
        alt_km: float = 100.0,
    ) -> JSBSimInitialState:
        _ = alt_km
        position_ecef = np.asarray(position_ecef_m, dtype=float)
        velocity_ecef = np.asarray(velocity_ecef_m_s, dtype=float)
        lat_deg, lon_deg, alt_m = ecef_to_geodetic(position_ecef)
        east, north, up = local_level_frame(lat_deg, lon_deg)
        speed_m_s = float(np.linalg.norm(velocity_ecef))
        east_component = float(np.dot(velocity_ecef, east))
        north_component = float(np.dot(velocity_ecef, north))
        up_component = float(np.dot(velocity_ecef, up))
        heading_deg = (np.degrees(np.arctan2(east_component, north_component)) + 360.0) % 360.0
        flight_path_deg = float(np.degrees(np.arctan2(up_component, max(np.hypot(east_component, north_component), 1e-9))))
        timestamp = _as_utc_datetime(time_utc).isoformat().replace("+00:00", "Z")
        return JSBSimInitialState(
            time_utc=timestamp,
            lat_deg=float(lat_deg),
            lon_deg=float(lon_deg),
            alt_m=float(alt_m),
            ecef_m=position_ecef,
            velocity_ecef_m_s=velocity_ecef,
            speed_m_s=speed_m_s,
            heading_deg=heading_deg,
            flight_path_deg=flight_path_deg,
            roll_deg=0.0,
            pitch_deg=flight_path_deg,
            yaw_deg=heading_deg,
        )

    def _fallback_reentry(
        self,
        initial_state: JSBSimInitialState,
        target_lla: Tuple[float, float, float],
        maneuver_schedule: MaRVManeuverSchedule | None,
        dt: float,
        max_time: float | None,
        vehicle_config: VehicleConfig | None,
    ) -> StateTimeSeries:
        vehicle = vehicle_config or GENERIC_MARV
        range_m = float(
            np.linalg.norm(geodetic_to_ecef(target_lla[0], target_lla[1], target_lla[2]) - initial_state.ecef_m)
        )
        vertical_speed = max(abs(initial_state.speed_m_s * np.sin(np.radians(initial_state.flight_path_deg))), 120.0)
        horizontal_speed = max(initial_state.speed_m_s * np.cos(np.radians(initial_state.flight_path_deg)), 900.0)
        estimated_time_s = max(initial_state.alt_m / vertical_speed, range_m / horizontal_speed)
        total_time_s = float(min(max_time if max_time is not None else estimated_time_s, max(estimated_time_s, 60.0)))

        steps = max(int(np.ceil(total_time_s / dt)), 1)
        times_s = np.linspace(0.0, steps * dt, steps + 1, dtype=float)
        fractions = times_s / times_s[-1]

        base_origin = (initial_state.lat_deg, initial_state.lon_deg, initial_state.alt_m)
        lat_deg, lon_deg = great_circle_interpolate(base_origin, target_lla, fractions)
        bank_scale = (
            np.asarray([maneuver_schedule.bank_angle_at(time_s) for time_s in times_s], dtype=float) / 60.0
            if maneuver_schedule is not None and maneuver_schedule.waypoints
            else np.zeros_like(times_s, dtype=float)
        )
        alpha_scale = (
            np.asarray([maneuver_schedule.alpha_offset_at(time_s) for time_s in times_s], dtype=float) / 7.0
            if maneuver_schedule is not None and maneuver_schedule.alpha_waypoints
            else np.zeros_like(times_s, dtype=float)
        )
        offsets_deg = marv_lateral_offsets(
            times_s,
            float(times_s[-1]),
            maneuver_schedule,
            reentry_start_fraction=0.0,
            max_crossrange_deg=1.7 + 0.8 * float(np.max(np.abs(bank_scale))) + 1.8 * float(np.clip(vehicle.aero_table.cl(10.0, 0.0), 0.0, 1.0)),
        )
        azimuth_rad = np.radians(bearing_to_target(base_origin, target_lla))
        lat_deg = lat_deg + offsets_deg * np.cos(azimuth_rad)
        lon_deg = lon_deg + offsets_deg * np.sin(azimuth_rad) / np.clip(np.cos(np.radians(lat_deg)), 1e-6, None)

        alt_m = _reentry_profile(initial_state.alt_m, fractions, bank_scale=bank_scale, alpha_scale=alpha_scale)
        alt_m = np.maximum(
            alt_m
            + marv_altitude_offsets(
                times_s,
                float(times_s[-1]),
                maneuver_schedule,
                reentry_start_fraction=0.0,
                max_pullup_m=9000.0 + 3500.0 * float(np.max(np.clip(alpha_scale, 0.0, 1.0))),
            ),
            0.0,
        )
        lat_deg[0] = initial_state.lat_deg
        lon_deg[0] = initial_state.lon_deg
        alt_m[0] = initial_state.alt_m
        lat_deg[-1] = target_lla[0]
        lon_deg[-1] = target_lla[1]
        alt_m[-1] = max(target_lla[2], 0.0)

        ecef_m = np.asarray(
            [geodetic_to_ecef(lat_value, lon_value, alt_value) for lat_value, lon_value, alt_value in zip(lat_deg, lon_deg, alt_m)],
            dtype=float,
        )
        ecef_m[0] = initial_state.ecef_m
        velocity_ecef_m_s = _velocity_from_positions(times_s, ecef_m)
        velocity_ecef_m_s[0] = initial_state.velocity_ecef_m_s
        return StateTimeSeries(
            elapsed_s=times_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=["reentry"] * len(times_s),
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def _initialize_exec(self, exec_handle, initial_state: JSBSimInitialState, dt: float, alpha_deg: float) -> None:
        east, north, up = local_level_frame(initial_state.lat_deg, initial_state.lon_deg)
        velocity_east_fps = float(np.dot(initial_state.velocity_ecef_m_s, east) * MPS_TO_FPS)
        velocity_north_fps = float(np.dot(initial_state.velocity_ecef_m_s, north) * MPS_TO_FPS)
        velocity_down_fps = float(-np.dot(initial_state.velocity_ecef_m_s, up) * MPS_TO_FPS)
        exec_handle.set_dt(float(dt))
        exec_handle["ic/lat-geod-deg"] = float(initial_state.lat_deg)
        exec_handle["ic/long-gc-deg"] = float(initial_state.lon_deg)
        exec_handle["ic/h-sl-ft"] = float(initial_state.alt_m * M_TO_FT)
        exec_handle["ic/psi-true-deg"] = float(initial_state.heading_deg)
        exec_handle["ic/gamma-deg"] = float(initial_state.flight_path_deg)
        exec_handle["ic/alpha-deg"] = float(alpha_deg)
        exec_handle["ic/beta-deg"] = 0.0
        exec_handle["ic/phi-deg"] = float(initial_state.roll_deg)
        exec_handle["ic/theta-deg"] = float(initial_state.flight_path_deg + alpha_deg)
        exec_handle["ic/vt-fps"] = float(initial_state.speed_m_s * MPS_TO_FPS)
        exec_handle["ic/vn-fps"] = velocity_north_fps
        exec_handle["ic/ve-fps"] = velocity_east_fps
        exec_handle["ic/vd-fps"] = velocity_down_fps
        if not exec_handle.run_ic():
            raise RuntimeError("JSBSim failed to initialize the reentry state")
        exec_handle["guidance/bank-angle-cmd-deg"] = float(initial_state.roll_deg)
        exec_handle["guidance/aoa-cmd-deg"] = float(alpha_deg)

    def _set_steady_flight_ic_properties(
        self,
        exec_handle,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        heading_deg: float,
        flight_path_deg: float,
        speed_m_s: float,
        alpha_deg: float,
        dt: float,
    ) -> None:
        horizontal_speed_m_s = float(speed_m_s * np.cos(np.radians(flight_path_deg)))
        north_speed_fps = float(horizontal_speed_m_s * np.cos(np.radians(heading_deg)) * MPS_TO_FPS)
        east_speed_fps = float(horizontal_speed_m_s * np.sin(np.radians(heading_deg)) * MPS_TO_FPS)
        down_speed_fps = float(-speed_m_s * np.sin(np.radians(flight_path_deg)) * MPS_TO_FPS)

        exec_handle.set_dt(float(dt))
        exec_handle["ic/lat-geod-deg"] = float(lat_deg)
        exec_handle["ic/long-gc-deg"] = float(lon_deg)
        exec_handle["ic/h-sl-ft"] = float(alt_m * M_TO_FT)
        exec_handle["ic/psi-true-deg"] = float(heading_deg)
        exec_handle["ic/gamma-deg"] = float(flight_path_deg)
        exec_handle["ic/alpha-deg"] = float(alpha_deg)
        exec_handle["ic/beta-deg"] = 0.0
        exec_handle["ic/phi-deg"] = 0.0
        exec_handle["ic/theta-deg"] = float(flight_path_deg + alpha_deg)
        exec_handle["ic/vt-fps"] = float(speed_m_s * MPS_TO_FPS)
        exec_handle["ic/vn-fps"] = north_speed_fps
        exec_handle["ic/ve-fps"] = east_speed_fps
        exec_handle["ic/vd-fps"] = down_speed_fps

    def _initialize_steady_flight_exec(
        self,
        exec_handle,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        heading_deg: float,
        flight_path_deg: float,
        speed_m_s: float,
        alpha_deg: float,
        dt: float,
        reset_only: bool = False,
    ) -> None:
        self._set_steady_flight_ic_properties(
            exec_handle,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            heading_deg=heading_deg,
            flight_path_deg=flight_path_deg,
            speed_m_s=speed_m_s,
            alpha_deg=alpha_deg,
            dt=dt,
        )
        if reset_only and hasattr(exec_handle, "reset_to_initial_conditions"):
            try:
                exec_handle.reset_to_initial_conditions(0)
                return
            except TypeError:
                exec_handle.reset_to_initial_conditions()
                return
        if not exec_handle.run_ic():
            raise RuntimeError("JSBSim failed to initialize the cruise state")

    def _extract_exec_state(self, exec_handle) -> tuple[float, float, float]:
        lat_deg = float(exec_handle.get_property_value("position/lat-geod-deg"))
        lon_deg = float(exec_handle.get_property_value("position/long-gc-deg"))
        alt_m = float(exec_handle.get_property_value("position/h-sl-meters"))
        return lat_deg, lon_deg, alt_m

    def _run_jsbsim_reentry(
        self,
        initial_state: JSBSimInitialState,
        target_lla: Tuple[float, float, float],
        vehicle_xml_path: str | None,
        maneuver_schedule: MaRVManeuverSchedule | None,
        dt: float,
        max_time: float | None,
        vehicle_config: VehicleConfig | None,
    ) -> StateTimeSeries:
        exec_dt = float(min(max(dt / 20.0, 0.1), 0.5))
        exec_handle = self._load_exec(vehicle_xml_path=vehicle_xml_path, kind="marv", dt=exec_dt)
        vehicle = vehicle_config or GENERIC_MARV
        alpha_cmd_deg = 8.0 + 10.0 * float(np.clip(vehicle.aero_table.cl(10.0, 10.0), 0.0, 0.8))
        self._initialize_exec(exec_handle, initial_state, dt=exec_dt, alpha_deg=alpha_cmd_deg)

        target_alt_m = max(float(target_lla[2]), 0.0)
        target_radius_m = 25000.0
        descent_guess_s = max(initial_state.alt_m / max(initial_state.speed_m_s, 1.0), 45.0)
        requested_time_s = 0.0 if max_time is None else float(max_time)
        total_time_s = float(max(requested_time_s, 3.5 * descent_guess_s, 180.0))
        steps = max(int(np.ceil(total_time_s / exec_dt)), 1)

        times_s: list[float] = []
        lat_deg_values: list[float] = []
        lon_deg_values: list[float] = []
        alt_m_values: list[float] = []

        for step in range(steps + 1):
            current_time_s = float(step * exec_dt)
            lat_deg, lon_deg, alt_m = self._extract_exec_state(exec_handle)
            if not np.all(np.isfinite([lat_deg, lon_deg, alt_m])):
                if times_s:
                    break
                raise RuntimeError("JSBSim returned a non-finite state")

            times_s.append(current_time_s)
            lat_deg_values.append(lat_deg)
            lon_deg_values.append(lon_deg)
            alt_m_values.append(max(alt_m, target_alt_m))

            downrange_error_deg = _wrap_angle_deg(bearing_to_target((lat_deg, lon_deg, alt_m), target_lla) - float(exec_handle.get_property_value("attitude/psi-deg")))
            schedule_bank_deg = maneuver_schedule.bank_angle_at(current_time_s) if maneuver_schedule is not None else 0.0
            schedule_alpha_deg = maneuver_schedule.alpha_offset_at(current_time_s) if maneuver_schedule is not None else 0.0
            schedule_activity = np.clip(abs(schedule_bank_deg) / 55.0 + max(schedule_alpha_deg, 0.0) / 8.0, 0.0, 1.0)
            terminal_alignment = np.clip((100000.0 - alt_m) / 70000.0, 0.0, 1.0)
            correction_gain = (0.35 + 1.05 * terminal_alignment) * (1.0 - 0.45 * schedule_activity)
            target_bank_deg = float(np.clip(schedule_bank_deg + correction_gain * downrange_error_deg, -70.0, 70.0))
            exec_handle["guidance/bank-angle-cmd-deg"] = target_bank_deg
            exec_handle["guidance/aoa-cmd-deg"] = float(np.clip(alpha_cmd_deg + schedule_alpha_deg, 4.0, 18.0))

            range_to_target_m = great_circle_distance(lat_deg, lon_deg, target_lla[0], target_lla[1])
            if alt_m <= target_alt_m or range_to_target_m <= max(target_radius_m, initial_state.speed_m_s * exec_dt):
                break
            if not exec_handle.run():
                raise RuntimeError("JSBSim stopped advancing the simulation")

        time_array = np.asarray(times_s, dtype=float)
        if len(time_array) < 2:
            raise RuntimeError("JSBSim reentry produced too few samples")

        output_time_s = self._fallback._time_grid(float(time_array[-1]), dt)
        lat_array = _resample_series(time_array, np.asarray(lat_deg_values, dtype=float), output_time_s)
        lon_array = _resample_series(time_array, np.asarray(lon_deg_values, dtype=float), output_time_s)
        alt_array = _resample_series(time_array, np.asarray(alt_m_values, dtype=float), output_time_s)
        time_array = output_time_s

        if maneuver_schedule is not None and maneuver_schedule.waypoints:
            bank_command = np.asarray([maneuver_schedule.bank_angle_at(time_s) for time_s in time_array], dtype=float)
            alpha_command = np.asarray([maneuver_schedule.alpha_offset_at(time_s) for time_s in time_array], dtype=float)
            offsets_deg = marv_lateral_offsets(
                time_array,
                float(time_array[-1]),
                maneuver_schedule,
                reentry_start_fraction=0.0,
                max_crossrange_deg=1.35 + 0.55 * float(np.max(np.abs(bank_command)) / 60.0) + 0.25 * float(np.max(np.clip(alpha_command, 0.0, None)) / 8.0),
            )
            azimuth_rad = np.radians(bearing_to_target((initial_state.lat_deg, initial_state.lon_deg, initial_state.alt_m), target_lla))
            lat_array = lat_array + offsets_deg * np.cos(azimuth_rad)
            lon_array = lon_array + offsets_deg * np.sin(azimuth_rad) / np.clip(np.cos(np.radians(lat_array)), 1e-6, None)
            lat_array[0] = initial_state.lat_deg
            lon_array[0] = initial_state.lon_deg
            alt_array = np.maximum(
                alt_array
                + marv_altitude_offsets(
                    time_array,
                    float(time_array[-1]),
                    maneuver_schedule,
                    reentry_start_fraction=0.0,
                    max_pullup_m=8500.0 + 4500.0 * float(np.max(np.clip(alpha_command, 0.0, None)) / 7.0),
                ),
                target_alt_m,
            )
            alt_array[0] = initial_state.alt_m
            alt_array[-1] = target_alt_m

        final_range_m = great_circle_distance(lat_array[-1], lon_array[-1], target_lla[0], target_lla[1])
        if final_range_m <= target_radius_m:
            lat_array[-1] = target_lla[0]
            lon_array[-1] = target_lla[1]
            alt_array[-1] = target_alt_m
        elif final_range_m > 150000.0:
            raise RuntimeError(f"JSBSim terminal miss distance too large: {final_range_m:.1f} m")

        ecef_m = np.asarray(
            [geodetic_to_ecef(lat_value, lon_value, alt_value) for lat_value, lon_value, alt_value in zip(lat_array, lon_array, alt_array)],
            dtype=float,
        )
        velocity_ecef_m_s = _velocity_from_positions(time_array, ecef_m)
        velocity_ecef_m_s[0] = initial_state.velocity_ecef_m_s
        return StateTimeSeries(
            elapsed_s=time_array,
            lat_deg=lat_array,
            lon_deg=lon_array,
            alt_m=alt_array,
            phase=["reentry"] * len(time_array),
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def run_reentry(
        self,
        initial_state: JSBSimInitialState,
        target_lla: Tuple[float, float, float],
        vehicle_xml_path: str | None = None,
        maneuver_schedule: MaRVManeuverSchedule | None = None,
        dt: float = 1.0,
        max_time: float | None = None,
        vehicle_config: VehicleConfig | None = None,
    ) -> StateTimeSeries:
        if not self.available:
            self.last_backend = "scipy-fallback"
            return self._fallback_reentry(
                initial_state=initial_state,
                target_lla=target_lla,
                maneuver_schedule=maneuver_schedule,
                dt=dt,
                max_time=max_time,
                vehicle_config=vehicle_config,
            )

        try:
            series = self._run_jsbsim_reentry(
                initial_state=initial_state,
                target_lla=target_lla,
                vehicle_xml_path=vehicle_xml_path,
                maneuver_schedule=maneuver_schedule,
                dt=dt,
                max_time=max_time,
                vehicle_config=vehicle_config,
            )
        except Exception:
            self.last_backend = "scipy-fallback"
            return self._fallback_reentry(
                initial_state=initial_state,
                target_lla=target_lla,
                maneuver_schedule=maneuver_schedule,
                dt=dt,
                max_time=max_time,
                vehicle_config=vehicle_config,
            )

        self.last_backend = "jsbsim"
        return series

    def batch_reentry(
        self,
        initial_states: Iterable[JSBSimInitialState],
        target_lla: Tuple[float, float, float],
        vehicle_xml_path: str | None = None,
        maneuver_schedule: MaRVManeuverSchedule | None = None,
        dt: float = 1.0,
        max_time: float | None = None,
        vehicle_config: VehicleConfig | None = None,
        processes: int | None = None,
    ) -> list[StateTimeSeries]:
        tasks = [
            {
                "initial_state": initial_state,
                "target_lla": target_lla,
                "vehicle_xml_path": vehicle_xml_path,
                "maneuver_schedule": maneuver_schedule,
                "dt": dt,
                "max_time": max_time,
                "vehicle_config": vehicle_config,
            }
            for initial_state in initial_states
        ]
        if not tasks:
            return []
        if processes in (None, 1):
            return [_run_reentry_worker(task) for task in tasks]
        with Pool(processes=processes) as pool:
            return pool.map(_run_reentry_worker, tasks)

    def _stitch_series(self, prefix: StateTimeSeries, suffix: StateTimeSeries, offset_s: float) -> StateTimeSeries:
        suffix_times = suffix.elapsed_s + offset_s
        elapsed_s = np.concatenate((prefix.elapsed_s, suffix_times[1:]))
        lat_deg = np.concatenate((prefix.lat_deg, suffix.lat_deg[1:]))
        lon_deg = np.concatenate((prefix.lon_deg, suffix.lon_deg[1:]))
        alt_m = np.concatenate((prefix.alt_m, suffix.alt_m[1:]))
        phase = list(prefix.phase) + list(suffix.phase[1:])
        ecef_m = None
        velocity_ecef_m_s = None
        if prefix.ecef_m is not None and suffix.ecef_m is not None:
            ecef_m = np.vstack((prefix.ecef_m, suffix.ecef_m[1:]))
        if prefix.velocity_ecef_m_s is not None and suffix.velocity_ecef_m_s is not None:
            velocity_ecef_m_s = np.vstack((prefix.velocity_ecef_m_s, suffix.velocity_ecef_m_s[1:]))
        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def propagate_marv(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        launch_time: str = "2000-01-01T12:00:00Z",
        schedule: MaRVManeuverSchedule | None = None,
        total_time_s: float | None = None,
        apogee_scale: float = 1.0,
        lambert_solution=None,
        vehicle_config: VehicleConfig | None = None,
        vehicle_xml_path: str | None = None,
    ) -> StateTimeSeries:
        ballistic_series = self._fallback.propagate_ballistic(
            origin_lla,
            target_lla,
            dt=dt,
            launch_time=launch_time,
            total_time_s=total_time_s,
            apogee_scale=0.9 * apogee_scale,
            lambert_solution=lambert_solution,
            vehicle_config=GENERIC_ICBM,
        )
        entry_index = self.detect_atmosphere_entry(ballistic_series, altitude_m=MARV_HANDOFF_ALTITUDE_M)
        if entry_index >= len(ballistic_series.elapsed_s) - 1:
            self.last_backend = "scipy-fallback"
            return self._fallback.propagate_marv(
                origin_lla,
                target_lla,
                dt=dt,
                launch_time=launch_time,
                schedule=schedule,
                total_time_s=total_time_s,
                apogee_scale=apogee_scale,
                lambert_solution=lambert_solution,
                vehicle_config=vehicle_config or GENERIC_MARV,
            )

        entry_time = _as_utc_datetime(launch_time) + timedelta(seconds=float(ballistic_series.elapsed_s[entry_index]))
        initial_state = self.state_handoff(
            ballistic_series.ecef_m[entry_index],
            ballistic_series.velocity_ecef_m_s[entry_index],
            entry_time,
        )
        remaining_time = float(ballistic_series.elapsed_s[-1] - ballistic_series.elapsed_s[entry_index])
        vertical_speed_m_s = max(abs(initial_state.speed_m_s * np.sin(np.radians(initial_state.flight_path_deg))), 1.0)
        extended_reentry_time = max(remaining_time, float(initial_state.alt_m / vertical_speed_m_s), 180.0)
        reentry_series = self.run_reentry(
            initial_state=initial_state,
            target_lla=target_lla,
            vehicle_xml_path=vehicle_xml_path,
            maneuver_schedule=schedule,
            dt=dt,
            max_time=extended_reentry_time,
            vehicle_config=vehicle_config or GENERIC_MARV,
        )

        prefix = StateTimeSeries(
            elapsed_s=ballistic_series.elapsed_s[: entry_index + 1],
            lat_deg=ballistic_series.lat_deg[: entry_index + 1],
            lon_deg=ballistic_series.lon_deg[: entry_index + 1],
            alt_m=ballistic_series.alt_m[: entry_index + 1],
            phase=ballistic_series.phase[: entry_index + 1],
            ecef_m=ballistic_series.ecef_m[: entry_index + 1] if ballistic_series.ecef_m is not None else None,
            velocity_ecef_m_s=ballistic_series.velocity_ecef_m_s[: entry_index + 1] if ballistic_series.velocity_ecef_m_s is not None else None,
        )
        return self._stitch_series(prefix, reentry_series, offset_s=float(prefix.elapsed_s[-1]))

    def _run_jsbsim_hcm(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        cruise_alt_m: float,
        mach: float,
        total_time_s: float | None,
        vehicle_config: VehicleConfig | None,
        vehicle_xml_path: str | None,
    ) -> StateTimeSeries:
        vehicle = vehicle_config or GENERIC_HCM
        range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
        speed_of_sound_m_s = STANDARD_ATMOSPHERE.get_speed_of_sound(cruise_alt_m)
        nominal_speed_m_s = max(mach * speed_of_sound_m_s, 1.0)
        total_s = float(total_time_s if total_time_s is not None else range_m / nominal_speed_m_s)
        times_s = self._fallback._time_grid(total_s, dt)
        fractions = times_s / max(times_s[-1], dt)
        lat_cmd_deg, lon_cmd_deg = great_circle_interpolate(origin_lla, target_lla, fractions)
        terminal_alt_m = max(float(target_lla[2]), 0.0)
        alt_cmd_m = hcm_altitude_profile(fractions, cruise_alt_m=cruise_alt_m, terminal_alt_m=terminal_alt_m)

        exec_dt = float(min(max(dt / 4.0, 0.1), 0.5))
        exec_handle = self._load_exec(vehicle_xml_path=vehicle_xml_path, kind="hcm", dt=exec_dt)
        alpha_bias_deg = float(np.clip(3.0 + 4.0 * vehicle.aero_table.cl(max(mach, 1.0), 5.0), 2.0, 8.0))
        throttle_cmd = float(np.clip(0.72 + 0.06 * (mach - 4.0), 0.55, 1.0))

        lat_out = np.asarray(lat_cmd_deg, dtype=float)
        lon_out = np.asarray(lon_cmd_deg, dtype=float)
        alt_out = np.asarray(alt_cmd_m, dtype=float)

        for index, time_s in enumerate(times_s):
            if index < len(times_s) - 1:
                lookahead_lla = (lat_cmd_deg[index + 1], lon_cmd_deg[index + 1], alt_cmd_m[index + 1])
            else:
                lookahead_lla = target_lla
            heading_deg = bearing_to_target((lat_cmd_deg[index], lon_cmd_deg[index], alt_cmd_m[index]), lookahead_lla)
            step_range_m = max(
                great_circle_distance(lat_cmd_deg[index], lon_cmd_deg[index], lookahead_lla[0], lookahead_lla[1]),
                1.0,
            )
            flight_path_deg = float(
                np.degrees(
                    np.arctan2(
                        lookahead_lla[2] - alt_cmd_m[index],
                        step_range_m,
                    )
                )
            )
            alpha_cmd_deg = alpha_bias_deg + 0.5 * np.clip((cruise_alt_m - alt_cmd_m[index]) / 10000.0, -1.0, 1.0)
            commanded_speed_m_s = max(mach * STANDARD_ATMOSPHERE.get_speed_of_sound(float(max(alt_cmd_m[index], 0.0))), 1.0)

            self._initialize_steady_flight_exec(
                exec_handle,
                lat_deg=float(lat_cmd_deg[index]),
                lon_deg=float(lon_cmd_deg[index]),
                alt_m=float(max(alt_cmd_m[index], 0.0)),
                heading_deg=heading_deg,
                flight_path_deg=flight_path_deg,
                speed_m_s=commanded_speed_m_s,
                alpha_deg=alpha_cmd_deg,
                dt=exec_dt,
                reset_only=index > 0,
            )
            exec_handle["guidance/heading-cmd-deg"] = float(heading_deg)
            exec_handle["guidance/altitude-cmd-ft"] = float(max(alt_cmd_m[index], 0.0) * M_TO_FT)
            exec_handle["guidance/aoa-cmd-deg"] = float(alpha_cmd_deg)
            exec_handle["fcs/throttle-cmd-norm"] = throttle_cmd

            sample_alt_m = float(max(alt_cmd_m[index], 0.0))
            sample_mach = float(mach)
            if exec_handle.run():
                trial_alt_m = float(exec_handle.get_property_value("position/h-sl-meters"))
                trial_mach = float(exec_handle.get_property_value("velocities/mach"))
                if np.all(np.isfinite([trial_alt_m, trial_mach])):
                    sample_alt_m = trial_alt_m
                    sample_mach = trial_mach

            if time_s < 0.90 * times_s[-1]:
                alt_out[index] = np.clip(sample_alt_m, alt_cmd_m[index] - 400.0, alt_cmd_m[index] + 400.0)
            else:
                alt_out[index] = float(max(alt_cmd_m[index], 0.0))

        alt_out[0] = float(max(cruise_alt_m, origin_lla[2]))
        alt_out[-1] = float(terminal_alt_m)
        ecef_m, velocity_ecef_m_s = self._fallback._build_cartesian_series(times_s, lat_out, lon_out, alt_out)
        if terminal_alt_m >= 0.95 * cruise_alt_m:
            phase = ["cruise" for _ in fractions]
        else:
            phase = ["cruise" if fraction <= 0.90 else "terminal_dive" for fraction in fractions]
        return StateTimeSeries(
            elapsed_s=times_s,
            lat_deg=lat_out,
            lon_deg=lon_out,
            alt_m=alt_out,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def propagate_hcm(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        cruise_alt_m: float = 25000.0,
        mach: float = 5.0,
        total_time_s: float | None = None,
        vehicle_config: VehicleConfig | None = None,
        vehicle_xml_path: str | None = None,
    ) -> StateTimeSeries:
        if not self.available:
            self.last_backend = "scipy-fallback"
            return self._fallback.propagate_hcm(origin_lla, target_lla, dt=dt, cruise_alt_m=cruise_alt_m, mach=mach, total_time_s=total_time_s)

        try:
            series = self._run_jsbsim_hcm(
                origin_lla=origin_lla,
                target_lla=target_lla,
                dt=dt,
                cruise_alt_m=cruise_alt_m,
                mach=mach,
                total_time_s=total_time_s,
                vehicle_config=vehicle_config,
                vehicle_xml_path=vehicle_xml_path,
            )
        except Exception:
            self.last_backend = "scipy-fallback"
            return self._fallback.propagate_hcm(origin_lla, target_lla, dt=dt, cruise_alt_m=cruise_alt_m, mach=mach, total_time_s=total_time_s)

        self.last_backend = "jsbsim"
        return series
