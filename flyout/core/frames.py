"""Coordinate frame and geodesic helper functions."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Iterable, Tuple, Union

import numpy as np

from .constants import EARTH_OMEGA_RAD_S, EARTH_RADIUS_MEAN_M, WGS84_A, WGS84_B, WGS84_E2


TimeLike = Union[str, datetime]


def _as_utc_datetime(value: TimeLike) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized).astimezone(timezone.utc)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    prime_vertical = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (prime_vertical + alt_m) * cos_lat * cos_lon
    y = (prime_vertical + alt_m) * cos_lat * sin_lon
    z = (prime_vertical * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def ecef_to_geodetic(xyz: Iterable[float]) -> Tuple[float, float, float]:
    x, y, z = np.asarray(xyz, dtype=float)
    lon = math.atan2(y, x)
    p = math.hypot(x, y)

    if p < 1e-12:
        lat = math.copysign(math.pi / 2.0, z)
        alt = abs(z) - WGS84_B
        return math.degrees(lat), math.degrees(lon), alt

    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0

    for _ in range(8):
        sin_lat = math.sin(lat)
        prime_vertical = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        alt = p / max(math.cos(lat), 1e-16) - prime_vertical
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * prime_vertical / (prime_vertical + alt)))

    return math.degrees(lat), math.degrees(lon), alt


def gmst_angle(t_utc: TimeLike) -> float:
    timestamp = _as_utc_datetime(t_utc)
    jd = timestamp.timestamp() / 86400.0 + 2440587.5
    centuries = (jd - 2451545.0) / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * centuries * centuries
        - (centuries ** 3) / 38710000.0
    )
    return math.radians(gmst_deg % 360.0)


def ecef_to_eci(
    xyz_ecef: Iterable[float], vel_ecef: Iterable[float], t_utc: TimeLike
) -> Tuple[np.ndarray, np.ndarray]:
    theta = gmst_angle(t_utc)
    c_theta = math.cos(theta)
    s_theta = math.sin(theta)
    rotation = np.array(
        [[c_theta, -s_theta, 0.0], [s_theta, c_theta, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    xyz_ecef = np.asarray(xyz_ecef, dtype=float)
    vel_ecef = np.asarray(vel_ecef, dtype=float)
    omega = np.array([0.0, 0.0, EARTH_OMEGA_RAD_S], dtype=float)
    xyz_eci = rotation @ xyz_ecef
    vel_eci = rotation @ (vel_ecef + np.cross(omega, xyz_ecef))
    return xyz_eci, vel_eci


def eci_to_ecef(
    xyz_eci: Iterable[float], vel_eci: Iterable[float], t_utc: TimeLike
) -> Tuple[np.ndarray, np.ndarray]:
    theta = gmst_angle(t_utc)
    c_theta = math.cos(theta)
    s_theta = math.sin(theta)
    rotation = np.array(
        [[c_theta, -s_theta, 0.0], [s_theta, c_theta, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    xyz_eci = np.asarray(xyz_eci, dtype=float)
    vel_eci = np.asarray(vel_eci, dtype=float)
    xyz_ecef = rotation.T @ xyz_eci
    omega = np.array([0.0, 0.0, EARTH_OMEGA_RAD_S], dtype=float)
    vel_ecef = rotation.T @ vel_eci - np.cross(omega, xyz_ecef)
    return xyz_ecef, vel_ecef


def great_circle_distance(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    lat1 = math.radians(lat1_deg)
    lon1 = math.radians(lon1_deg)
    lat2 = math.radians(lat2_deg)
    lon2 = math.radians(lon2_deg)
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    hav = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2.0) ** 2
    )
    central_angle = 2.0 * math.atan2(math.sqrt(hav), math.sqrt(max(1.0 - hav, 0.0)))
    return EARTH_RADIUS_MEAN_M * central_angle


def bearing_to_target(origin_lla: Tuple[float, float, float], target_lla: Tuple[float, float, float]) -> float:
    lat1 = math.radians(origin_lla[0])
    lon1 = math.radians(origin_lla[1])
    lat2 = math.radians(target_lla[0])
    lon2 = math.radians(target_lla[1])
    d_lon = lon2 - lon1
    x = math.sin(d_lon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(d_lon)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360.0) % 360.0


def _geocentric_unit(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        dtype=float,
    )


def great_circle_interpolate(
    origin_lla: Tuple[float, float, float],
    target_lla: Tuple[float, float, float],
    fractions: Iterable[float],
) -> Tuple[np.ndarray, np.ndarray]:
    fractions = np.asarray(list(fractions), dtype=float)
    start = _geocentric_unit(origin_lla[0], origin_lla[1])
    end = _geocentric_unit(target_lla[0], target_lla[1])
    omega = math.acos(float(np.clip(np.dot(start, end), -1.0, 1.0)))

    if omega < 1e-12:
        lat = np.full_like(fractions, origin_lla[0], dtype=float)
        lon = np.full_like(fractions, origin_lla[1], dtype=float)
        return lat, lon

    sin_omega = math.sin(omega)
    latitudes = []
    longitudes = []
    for fraction in fractions:
        coeff_start = math.sin((1.0 - fraction) * omega) / sin_omega
        coeff_end = math.sin(fraction * omega) / sin_omega
        unit = coeff_start * start + coeff_end * end
        unit = unit / np.linalg.norm(unit)
        latitudes.append(math.degrees(math.atan2(unit[2], math.hypot(unit[0], unit[1]))))
        longitudes.append(math.degrees(math.atan2(unit[1], unit[0])))

    return np.asarray(latitudes), np.asarray(longitudes)


def local_level_frame(lat_deg: float, lon_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0], dtype=float)
    north = np.array(
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
        dtype=float,
    )
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)], dtype=float)
    return east, north, up


def earth_rotation_velocity_ecef(position_ecef_m: Iterable[float]) -> np.ndarray:
    position = np.asarray(position_ecef_m, dtype=float)
    omega = np.array([0.0, 0.0, EARTH_OMEGA_RAD_S], dtype=float)
    return np.cross(omega, position)


def ned_to_ecef_vector(vector_ned: Iterable[float], lat_deg: float, lon_deg: float) -> np.ndarray:
    north_component, east_component, down_component = np.asarray(vector_ned, dtype=float)
    east, north, up = local_level_frame(lat_deg, lon_deg)
    return north_component * north + east_component * east - down_component * up


def ecef_to_ned_vector(vector_ecef: Iterable[float], lat_deg: float, lon_deg: float) -> np.ndarray:
    vector = np.asarray(vector_ecef, dtype=float)
    east, north, up = local_level_frame(lat_deg, lon_deg)
    return np.array(
        [
            float(np.dot(vector, north)),
            float(np.dot(vector, east)),
            float(-np.dot(vector, up)),
        ],
        dtype=float,
    )
