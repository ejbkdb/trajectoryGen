"""Simplified gravity helpers."""

from __future__ import annotations

import numpy as np

from .constants import EARTH_MU_M3_S2, WGS84_A


def point_mass_gravity_acceleration(position_ecef_m):
    position = np.asarray(position_ecef_m, dtype=float)
    radius = np.linalg.norm(position)
    if radius <= 0.0:
        raise ValueError("position vector must be non-zero")
    return -EARTH_MU_M3_S2 * position / radius ** 3


def j2_gravity_acceleration(position_ecef_m, j2: float = 1.08262668e-3):
    position = np.asarray(position_ecef_m, dtype=float)
    x, y, z = position
    radius = np.linalg.norm(position)
    if radius <= 0.0:
        raise ValueError("position vector must be non-zero")
    factor = 1.5 * j2 * EARTH_MU_M3_S2 * WGS84_A ** 2 / radius ** 5
    z_ratio = (z / radius) ** 2
    ax = factor * x * (5.0 * z_ratio - 1.0)
    ay = factor * y * (5.0 * z_ratio - 1.0)
    az = factor * z * (5.0 * z_ratio - 3.0)
    return point_mass_gravity_acceleration(position) + np.array([ax, ay, az], dtype=float)


def egm96_undulation(lat_deg: float, lon_deg: float) -> float:
    lat_rad = np.radians(float(lat_deg))
    lon_rad = np.radians(float(lon_deg))
    undulation_m = (
        18.0 * np.sin(2.0 * lat_rad)
        - 14.0 * np.cos(lat_rad) ** 2 * np.cos(2.0 * lon_rad)
        + 7.0 * np.sin(lat_rad) * np.sin(3.0 * lon_rad)
        + 5.0 * np.sin(3.0 * lat_rad)
    )
    return float(np.clip(undulation_m, -110.0, 110.0))


def msl_to_ellipsoidal_height(lat_deg: float, lon_deg: float, alt_msl_m: float) -> float:
    return float(alt_msl_m) + egm96_undulation(lat_deg, lon_deg)
