"""Midcourse and terminal ballistic propagation helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Tuple

import numpy as np
from scipy.integrate import solve_ivp

from flyout.core.atmosphere import STANDARD_ATMOSPHERE, AtmosphereModel
from flyout.core.frames import ecef_to_eci, ecef_to_geodetic, eci_to_ecef
from flyout.core.gravity import j2_gravity_acceleration
from flyout.vehicles.base import VehicleConfig


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def ballistic_drag_acceleration_ecef(
    velocity_ecef_m_s: np.ndarray,
    density_kg_m3: float,
    mass_kg: float,
    reference_area_m2: float,
    drag_coefficient: float,
) -> np.ndarray:
    speed_m_s = float(np.linalg.norm(velocity_ecef_m_s))
    if speed_m_s <= 1e-9 or density_kg_m3 <= 0.0:
        return np.zeros(3, dtype=float)
    drag_scale = -0.5 * density_kg_m3 * drag_coefficient * reference_area_m2 / max(mass_kg, 1e-9)
    return drag_scale * speed_m_s * velocity_ecef_m_s


def ballistic_dynamics_eci(
    time_since_burnout_s: float,
    state_eci: np.ndarray,
    coast_start_time: str | datetime,
    vehicle_config: VehicleConfig,
    atmosphere_model: AtmosphereModel | None = None,
) -> np.ndarray:
    position_eci = np.asarray(state_eci[:3], dtype=float)
    velocity_eci = np.asarray(state_eci[3:], dtype=float)
    current_time = _as_utc_datetime(coast_start_time) + timedelta(seconds=float(time_since_burnout_s))
    timestamp = current_time.isoformat().replace("+00:00", "Z")
    position_ecef, velocity_ecef = eci_to_ecef(position_eci, velocity_eci, timestamp)
    lat_deg, lon_deg, alt_m = ecef_to_geodetic(position_ecef)

    atmosphere = atmosphere_model or STANDARD_ATMOSPHERE
    density_kg_m3 = atmosphere.get_density(max(0.0, alt_m), lat_deg=lat_deg, lon_deg=lon_deg, t_utc=timestamp)
    mach = atmosphere.mach(float(np.linalg.norm(velocity_ecef)), max(0.0, alt_m), lat_deg=lat_deg, lon_deg=lon_deg, t_utc=timestamp)
    drag_coefficient = vehicle_config.aero_table.cd(mach, 0.0)
    drag_ecef = ballistic_drag_acceleration_ecef(
        velocity_ecef,
        density_kg_m3,
        mass_kg=vehicle_config.dry_mass_kg,
        reference_area_m2=vehicle_config.ref_area_m2,
        drag_coefficient=drag_coefficient,
    )
    drag_eci = ecef_to_eci(np.zeros(3, dtype=float), drag_ecef, timestamp)[1]
    gravity_eci = j2_gravity_acceleration(position_eci)
    derivative = np.zeros(6, dtype=float)
    derivative[:3] = velocity_eci
    derivative[3:] = gravity_eci + drag_eci
    return derivative


def altitude_event(
    time_since_burnout_s: float,
    state_eci: np.ndarray,
    coast_start_time: str | datetime,
) -> float:
    position_eci = np.asarray(state_eci[:3], dtype=float)
    velocity_eci = np.asarray(state_eci[3:], dtype=float)
    current_time = _as_utc_datetime(coast_start_time) + timedelta(seconds=float(time_since_burnout_s))
    timestamp = current_time.isoformat().replace("+00:00", "Z")
    position_ecef, _ = eci_to_ecef(position_eci, velocity_eci, timestamp)
    return ecef_to_geodetic(position_ecef)[2]


altitude_event.terminal = True
altitude_event.direction = -1


def propagate_midcourse_segment(
    burnout_position_eci: np.ndarray,
    burnout_velocity_eci: np.ndarray,
    coast_times_s: np.ndarray,
    coast_start_time: str | datetime,
    vehicle_config: VehicleConfig,
    atmosphere_model: AtmosphereModel | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if coast_times_s.size == 0:
        empty = np.asarray([], dtype=float)
        empty_xyz = np.empty((0, 3), dtype=float)
        return empty, empty, empty, empty_xyz, empty_xyz

    atmosphere = atmosphere_model or STANDARD_ATMOSPHERE
    initial_state = np.concatenate((np.asarray(burnout_position_eci, dtype=float), np.asarray(burnout_velocity_eci, dtype=float)))
    max_step = float(max(np.min(np.diff(coast_times_s)) if coast_times_s.size > 1 else coast_times_s[-1], 1.0))

    def impact_event(t_value: float, state: np.ndarray) -> float:
        return altitude_event(t_value, state, coast_start_time)

    impact_event.terminal = True
    impact_event.direction = -1

    solution = solve_ivp(
        fun=lambda t_value, state: ballistic_dynamics_eci(t_value, state, coast_start_time, vehicle_config, atmosphere),
        t_span=(0.0, float(coast_times_s[-1])),
        y0=initial_state,
        dense_output=True,
        events=impact_event,
        rtol=1e-7,
        atol=1e-7,
        max_step=max_step,
    )

    evaluation_limit = float(solution.t[-1])
    evaluated_times = np.minimum(coast_times_s, evaluation_limit)
    state_history = solution.sol(evaluated_times).T

    if np.any(coast_times_s > evaluation_limit):
        state_history[coast_times_s > evaluation_limit] = state_history[np.searchsorted(evaluated_times, evaluation_limit, side="right") - 1]

    lat_deg = np.zeros_like(coast_times_s)
    lon_deg = np.zeros_like(coast_times_s)
    alt_m = np.zeros_like(coast_times_s)
    ecef_positions_m = np.zeros((coast_times_s.size, 3), dtype=float)
    velocity_ecef_m_s = np.zeros((coast_times_s.size, 3), dtype=float)

    coast_start_dt = _as_utc_datetime(coast_start_time)
    for index, time_since_burnout_s in enumerate(coast_times_s):
        current_time = coast_start_dt + timedelta(seconds=float(min(time_since_burnout_s, evaluation_limit)))
        timestamp = current_time.isoformat().replace("+00:00", "Z")
        position_ecef, velocity_ecef = eci_to_ecef(state_history[index, :3], state_history[index, 3:], timestamp)
        lat_deg[index], lon_deg[index], alt_m[index] = ecef_to_geodetic(position_ecef)
        ecef_positions_m[index] = position_ecef
        velocity_ecef_m_s[index] = velocity_ecef

    return lat_deg, lon_deg, alt_m, ecef_positions_m, velocity_ecef_m_s
