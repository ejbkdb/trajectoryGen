"""WGS84 geodesic routing helpers used by the CVT propagator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Tuple

import numpy as np

from flyout.core.frames import bearing_to_target, great_circle_distance, great_circle_interpolate

try:  # pragma: no cover - exercised indirectly when pyproj is present
    from pyproj import Geod
except ImportError:  # pragma: no cover - deterministic fallback path
    Geod = None  # type: ignore[assignment]


_WGS84_GEOD = Geod(ellps="WGS84") if Geod is not None else None


def _normalize_lon(lon_deg: float) -> float:
    return ((float(lon_deg) + 180.0) % 360.0) - 180.0


@dataclass(frozen=True)
class GeodesicLeg:
    distance_m: float
    initial_bearing_deg: float
    final_bearing_deg: float


def geodesic_inverse(origin_lla: Tuple[float, float, float], target_lla: Tuple[float, float, float]) -> GeodesicLeg:
    if _WGS84_GEOD is not None:
        az_forward_deg, az_reverse_deg, distance_m = _WGS84_GEOD.inv(origin_lla[1], origin_lla[0], target_lla[1], target_lla[0])
        return GeodesicLeg(
            distance_m=float(distance_m),
            initial_bearing_deg=float(az_forward_deg % 360.0),
            final_bearing_deg=float(az_reverse_deg % 360.0),
        )

    return GeodesicLeg(
        distance_m=float(great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])),
        initial_bearing_deg=float(bearing_to_target(origin_lla, target_lla)),
        final_bearing_deg=float(bearing_to_target(target_lla, origin_lla)),
    )


def geodesic_direct(origin_lla: Tuple[float, float, float], azimuth_deg: float, distance_m: float) -> tuple[float, float, float]:
    if _WGS84_GEOD is not None:
        lon_deg, lat_deg, reverse_azimuth_deg = _WGS84_GEOD.fwd(origin_lla[1], origin_lla[0], azimuth_deg, distance_m)
        return float(lat_deg), _normalize_lon(float(lon_deg)), float(reverse_azimuth_deg % 360.0)

    angular_distance = float(distance_m) / 6371008.7714
    lat1 = math.radians(origin_lla[0])
    lon1 = math.radians(origin_lla[1])
    azimuth = math.radians(azimuth_deg)
    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular_distance)
        + math.cos(lat1) * math.sin(angular_distance) * math.cos(azimuth)
    )
    lon2 = lon1 + math.atan2(
        math.sin(azimuth) * math.sin(angular_distance) * math.cos(lat1),
        math.cos(angular_distance) - math.sin(lat1) * math.sin(lat2),
    )
    reverse = math.degrees(
        math.atan2(
            math.sin(lon1 - lon2) * math.cos(lat1),
            math.cos(lat2) * math.sin(lat1) - math.sin(lat2) * math.cos(lat1) * math.cos(lon1 - lon2),
        )
    )
    return float(math.degrees(lat2)), _normalize_lon(float(math.degrees(lon2))), float(reverse % 360.0)


def sample_geodesic(
    origin_lla: Tuple[float, float, float],
    target_lla: Tuple[float, float, float],
    fractions: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    fractions_array = np.asarray(list(fractions), dtype=float)
    if _WGS84_GEOD is None:
        return great_circle_interpolate(origin_lla, target_lla, fractions_array)

    leg = geodesic_inverse(origin_lla, target_lla)
    latitudes = np.empty_like(fractions_array)
    longitudes = np.empty_like(fractions_array)
    for index, fraction in enumerate(fractions_array):
        latitudes[index], longitudes[index], _ = geodesic_direct(origin_lla, leg.initial_bearing_deg, leg.distance_m * float(fraction))
    return latitudes, longitudes


def route_distance(route_points: Sequence[Tuple[float, float, float]]) -> float:
    if len(route_points) < 2:
        return 0.0
    total_distance_m = 0.0
    for origin_lla, target_lla in zip(route_points[:-1], route_points[1:]):
        total_distance_m += geodesic_inverse(origin_lla, target_lla).distance_m
    return float(total_distance_m)
