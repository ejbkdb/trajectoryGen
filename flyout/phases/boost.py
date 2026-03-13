"""Boost phase helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from flyout.core.frames import geodetic_to_ecef, great_circle_interpolate


def smoothstep(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def boost_altitude_profile(fractions: np.ndarray, burnout_alt_m: float, origin_alt_m: float = 0.0) -> np.ndarray:
    return origin_alt_m + (burnout_alt_m - origin_alt_m) * smoothstep(fractions ** 0.9)


def build_boost_segment(
    origin_lla: Tuple[float, float, float],
    burnout_lla: Tuple[float, float, float],
    times_s: np.ndarray,
    boost_time_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if times_s.size == 0:
        empty = np.asarray([], dtype=float)
        empty_xyz = np.empty((0, 3), dtype=float)
        return empty, empty, empty, empty_xyz, empty_xyz

    if boost_time_s <= 0.0:
        fractions = np.ones_like(times_s)
    else:
        fractions = np.clip(times_s / boost_time_s, 0.0, 1.0)

    lat_deg, lon_deg = great_circle_interpolate(origin_lla, burnout_lla, fractions)
    alt_m = boost_altitude_profile(fractions, burnout_lla[2], origin_alt_m=origin_lla[2])
    ecef_m = np.asarray(
        [geodetic_to_ecef(lat_value, lon_value, alt_value) for lat_value, lon_value, alt_value in zip(lat_deg, lon_deg, alt_m)],
        dtype=float,
    )
    if times_s.size < 2:
        velocity_ecef_m_s = np.zeros_like(ecef_m)
    else:
        velocity_ecef_m_s = np.gradient(ecef_m, times_s, axis=0, edge_order=1)
    return lat_deg, lon_deg, alt_m, ecef_m, velocity_ecef_m_s
