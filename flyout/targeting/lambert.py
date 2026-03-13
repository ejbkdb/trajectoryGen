"""Lambert solver and two-body propagation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Tuple

import numpy as np
from scipy.optimize import root_scalar

from flyout.core.constants import EARTH_MU_M3_S2
from flyout.core.frames import (
    ecef_to_eci,
    eci_to_ecef,
    geodetic_to_ecef,
    great_circle_distance,
    great_circle_interpolate,
    local_level_frame,
)


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _to_iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def stumpff_c(z: float) -> float:
    if z > 1e-12:
        sqrt_z = math.sqrt(z)
        return (1.0 - math.cos(sqrt_z)) / z
    if z < -1e-12:
        sqrt_neg_z = math.sqrt(-z)
        return (math.cosh(sqrt_neg_z) - 1.0) / (-z)
    return 0.5


def stumpff_s(z: float) -> float:
    if z > 1e-12:
        sqrt_z = math.sqrt(z)
        return (sqrt_z - math.sin(sqrt_z)) / (sqrt_z ** 3)
    if z < -1e-12:
        sqrt_neg_z = math.sqrt(-z)
        return (math.sinh(sqrt_neg_z) - sqrt_neg_z) / (sqrt_neg_z ** 3)
    return 1.0 / 6.0


def _transfer_angle(r1_m: np.ndarray, r2_m: np.ndarray, short_way: bool = True) -> float:
    norm_r1 = np.linalg.norm(r1_m)
    norm_r2 = np.linalg.norm(r2_m)
    cosine = float(np.clip(np.dot(r1_m, r2_m) / (norm_r1 * norm_r2), -1.0, 1.0))
    angle = math.acos(cosine)
    if not short_way:
        angle = 2.0 * math.pi - angle
    return angle


def _lambert_y(z: float, r1_norm: float, r2_norm: float, a_term: float) -> float:
    c_value = stumpff_c(z)
    if c_value <= 0.0:
        return float("nan")
    s_value = stumpff_s(z)
    return r1_norm + r2_norm + a_term * (z * s_value - 1.0) / math.sqrt(c_value)


def _lambert_time_of_flight(z: float, r1_norm: float, r2_norm: float, a_term: float, mu_m3_s2: float) -> float:
    c_value = stumpff_c(z)
    y_value = _lambert_y(z, r1_norm, r2_norm, a_term)
    if c_value <= 0.0 or y_value <= 0.0:
        return float("nan")
    s_value = stumpff_s(z)
    x_value = math.sqrt(y_value / c_value)
    return (x_value ** 3 * s_value + a_term * math.sqrt(y_value)) / math.sqrt(mu_m3_s2)


def solve_lambert_problem(
    r1_m: np.ndarray,
    r2_m: np.ndarray,
    tof_s: float,
    mu_m3_s2: float = EARTH_MU_M3_S2,
    short_way: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    r1 = np.asarray(r1_m, dtype=float)
    r2 = np.asarray(r2_m, dtype=float)
    r1_norm = float(np.linalg.norm(r1))
    r2_norm = float(np.linalg.norm(r2))
    transfer_angle = _transfer_angle(r1, r2, short_way=short_way)

    sine = math.sin(transfer_angle)
    cosine = math.cos(transfer_angle)
    if abs(1.0 - cosine) < 1e-12:
        raise ValueError("Lambert solver requires distinct endpoints")

    a_term = sine * math.sqrt(r1_norm * r2_norm / (1.0 - cosine))
    if abs(a_term) < 1e-12:
        raise ValueError("Lambert geometry is singular for this transfer")

    def objective(z_value: float) -> float:
        return _lambert_time_of_flight(z_value, r1_norm, r2_norm, a_term, mu_m3_s2) - tof_s

    bracket = None
    previous_z = None
    previous_value = None
    best_z = 0.0
    best_abs_value = float("inf")

    for z_value in np.linspace(-16.0 * math.pi ** 2, 16.0 * math.pi ** 2, 2400):
        value = objective(float(z_value))
        if not math.isfinite(value):
            continue
        if abs(value) < best_abs_value:
            best_abs_value = abs(value)
            best_z = float(z_value)
        if previous_z is not None and previous_value is not None:
            if value == 0.0 or previous_value == 0.0 or value * previous_value < 0.0:
                bracket = (previous_z, float(z_value))
                break
        previous_z = float(z_value)
        previous_value = value

    if bracket is not None:
        result = root_scalar(objective, bracket=bracket, method="brentq", xtol=1e-10, rtol=1e-10, maxiter=200)
    else:
        second_guess = best_z + 0.1 if best_z >= 0.0 else best_z - 0.1
        result = root_scalar(objective, x0=best_z, x1=second_guess, method="secant", xtol=1e-10, rtol=1e-10, maxiter=200)

    if not result.converged:
        raise RuntimeError("Lambert solver failed to converge")

    z_value = float(result.root)
    y_value = _lambert_y(z_value, r1_norm, r2_norm, a_term)
    if y_value <= 0.0:
        raise RuntimeError("Lambert solver produced an invalid transfer geometry")

    f_value = 1.0 - y_value / r1_norm
    g_value = a_term * math.sqrt(y_value / mu_m3_s2)
    g_dot = 1.0 - y_value / r2_norm
    if abs(g_value) < 1e-12:
        raise RuntimeError("Lambert solution produced a degenerate g function")

    v1 = (r2 - f_value * r1) / g_value
    v2 = (g_dot * r2 - r1) / g_value
    return v1, v2


def propagate_two_body(
    r0_m: np.ndarray,
    v0_m_s: np.ndarray,
    tof_s: float,
    mu_m3_s2: float = EARTH_MU_M3_S2,
) -> Tuple[np.ndarray, np.ndarray]:
    r0 = np.asarray(r0_m, dtype=float)
    v0 = np.asarray(v0_m_s, dtype=float)
    r0_norm = float(np.linalg.norm(r0))
    v0_norm_sq = float(np.dot(v0, v0))
    radial_velocity = float(np.dot(r0, v0)) / r0_norm
    alpha = 2.0 / r0_norm - v0_norm_sq / mu_m3_s2

    if abs(alpha) > 1e-12:
        chi = math.sqrt(mu_m3_s2) * abs(alpha) * tof_s
    else:
        chi = math.sqrt(mu_m3_s2) * tof_s / r0_norm

    for _ in range(80):
        z_value = alpha * chi * chi
        c_value = stumpff_c(z_value)
        s_value = stumpff_s(z_value)
        f_value = (
            r0_norm * radial_velocity / math.sqrt(mu_m3_s2) * chi * chi * c_value
            + (1.0 - alpha * r0_norm) * chi ** 3 * s_value
            + r0_norm * chi
            - math.sqrt(mu_m3_s2) * tof_s
        )
        radius = (
            chi * chi * c_value
            + r0_norm * radial_velocity / math.sqrt(mu_m3_s2) * chi * (1.0 - z_value * s_value)
            + r0_norm * (1.0 - z_value * c_value)
        )
        correction = f_value / radius
        chi -= correction
        if abs(correction) < 1e-8:
            break

    z_value = alpha * chi * chi
    c_value = stumpff_c(z_value)
    s_value = stumpff_s(z_value)
    f_lagrange = 1.0 - chi * chi / r0_norm * c_value
    g_lagrange = tof_s - chi ** 3 * s_value / math.sqrt(mu_m3_s2)
    r_vec = f_lagrange * r0 + g_lagrange * v0
    r_norm = float(np.linalg.norm(r_vec))
    f_dot = math.sqrt(mu_m3_s2) / (r_norm * r0_norm) * (z_value * s_value - 1.0) * chi
    g_dot = 1.0 - chi * chi / r_norm * c_value
    v_vec = f_dot * r0 + g_dot * v0
    return r_vec, v_vec


def minimum_energy_time_of_flight(r1_m: np.ndarray, r2_m: np.ndarray, mu_m3_s2: float = EARTH_MU_M3_S2) -> float:
    r1_norm = float(np.linalg.norm(r1_m))
    r2_norm = float(np.linalg.norm(r2_m))
    chord = float(np.linalg.norm(np.asarray(r2_m, dtype=float) - np.asarray(r1_m, dtype=float)))
    semiperimeter = 0.5 * (r1_norm + r2_norm + chord)
    semi_major_axis = 0.5 * semiperimeter
    ratio = np.clip((semiperimeter - chord) / semiperimeter, 0.0, 1.0)
    beta = 2.0 * math.asin(math.sqrt(ratio))
    return math.sqrt(semi_major_axis ** 3 / mu_m3_s2) * (math.pi - beta + math.sin(beta))


@dataclass(frozen=True)
class LambertSolution:
    v_burnout_eci: np.ndarray
    v_impact_eci: np.ndarray
    t_flight_s: float
    boost_time_s: float
    burnout_alt_m: float
    burnout_lla: Tuple[float, float, float]
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    speed_m_s: float
    burnout_position_ecef: np.ndarray
    burnout_position_eci: np.ndarray
    impact_position_ecef: np.ndarray
    impact_position_eci: np.ndarray


def minimum_energy_trajectory(
    origin_lla: Tuple[float, float, float],
    target_lla: Tuple[float, float, float],
    launch_time: str = "2000-01-01T12:00:00Z",
    t_flight: float | None = None,
    mode: str = "minimum_energy",
) -> LambertSolution:
    range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
    launch_dt = _as_utc_datetime(launch_time)

    if mode == "depressed":
        burnout_alt_m = max(95000.0, min(130000.0, 0.008 * range_m))
        boost_time_s = float(np.clip(75.0 + range_m / 120000.0, 80.0, 140.0))
        coast_scale = 0.82
    elif mode == "lofted":
        burnout_alt_m = max(150000.0, min(260000.0, 0.020 * range_m))
        boost_time_s = float(np.clip(95.0 + range_m / 90000.0, 110.0, 220.0))
        coast_scale = 1.18
    else:
        burnout_alt_m = max(120000.0, min(180000.0, 0.014 * range_m))
        boost_time_s = float(np.clip(85.0 + range_m / 100000.0, 95.0, 180.0))
        coast_scale = 1.0

    burnout_distance_m = float(np.clip(0.04 * range_m, 50000.0, 350000.0))
    burnout_fraction = burnout_distance_m / max(range_m, 1.0)
    burnout_lat, burnout_lon = great_circle_interpolate(origin_lla, target_lla, [burnout_fraction])
    burnout_lla = (float(burnout_lat[0]), float(burnout_lon[0]), float(burnout_alt_m))
    burnout_position_ecef = geodetic_to_ecef(*burnout_lla)
    impact_position_ecef = geodetic_to_ecef(*target_lla)

    guessed_total_s = float(t_flight) if t_flight is not None else range_m / 3800.0 + 480.0
    guessed_total_s = max(guessed_total_s, boost_time_s + 120.0)

    for _ in range(8):
        burnout_dt = launch_dt + timedelta(seconds=boost_time_s)
        impact_dt = launch_dt + timedelta(seconds=guessed_total_s)
        burnout_position_eci, _ = ecef_to_eci(burnout_position_ecef, np.zeros(3, dtype=float), _to_iso_z(burnout_dt))
        impact_position_eci, _ = ecef_to_eci(impact_position_ecef, np.zeros(3, dtype=float), _to_iso_z(impact_dt))
        if t_flight is not None:
            break
        coast_time_s = minimum_energy_time_of_flight(burnout_position_eci, impact_position_eci) * coast_scale
        updated_total_s = boost_time_s + coast_time_s
        if abs(updated_total_s - guessed_total_s) < 1e-6:
            guessed_total_s = updated_total_s
            break
        guessed_total_s = updated_total_s

    total_flight_s = float(t_flight) if t_flight is not None else guessed_total_s
    total_flight_s = max(total_flight_s, boost_time_s + 120.0)

    burnout_dt = launch_dt + timedelta(seconds=boost_time_s)
    impact_dt = launch_dt + timedelta(seconds=total_flight_s)
    burnout_position_eci, _ = ecef_to_eci(burnout_position_ecef, np.zeros(3, dtype=float), _to_iso_z(burnout_dt))
    impact_position_eci, _ = ecef_to_eci(impact_position_ecef, np.zeros(3, dtype=float), _to_iso_z(impact_dt))
    coast_time_s = total_flight_s - boost_time_s
    v_burnout_eci, v_impact_eci = solve_lambert_problem(burnout_position_eci, impact_position_eci, coast_time_s)

    azimuth_deg, elevation_deg, speed_m_s = burnout_to_launchparams(burnout_lla, v_burnout_eci, _to_iso_z(burnout_dt))

    return LambertSolution(
        v_burnout_eci=v_burnout_eci,
        v_impact_eci=v_impact_eci,
        t_flight_s=total_flight_s,
        boost_time_s=boost_time_s,
        burnout_alt_m=burnout_alt_m,
        burnout_lla=burnout_lla,
        range_m=range_m,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        speed_m_s=speed_m_s,
        burnout_position_ecef=burnout_position_ecef,
        burnout_position_eci=burnout_position_eci,
        impact_position_ecef=impact_position_ecef,
        impact_position_eci=impact_position_eci,
    )


def burnout_to_launchparams(
    origin_lla: Tuple[float, float, float],
    v_burnout_eci: np.ndarray,
    launch_time: str = "2000-01-01T12:00:00Z",
) -> Tuple[float, float, float]:
    origin_ecef = geodetic_to_ecef(origin_lla[0], origin_lla[1], origin_lla[2])
    origin_eci, _ = ecef_to_eci(origin_ecef, np.zeros(3, dtype=float), launch_time)
    _, vel_ecef = eci_to_ecef(origin_eci, np.asarray(v_burnout_eci, dtype=float), launch_time)
    east, north, up = local_level_frame(origin_lla[0], origin_lla[1])
    speed = float(np.linalg.norm(vel_ecef))
    east_component = float(np.dot(vel_ecef, east))
    north_component = float(np.dot(vel_ecef, north))
    up_component = float(np.dot(vel_ecef, up))
    azimuth = (math.degrees(math.atan2(east_component, north_component)) + 360.0) % 360.0
    elevation = math.degrees(math.atan2(up_component, math.hypot(east_component, north_component)))
    return azimuth, elevation, speed
