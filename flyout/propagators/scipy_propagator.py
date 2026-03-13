"""Deterministic fallback propagators used when high-fidelity backends are unavailable."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Tuple

import numpy as np

from flyout.core.atmosphere import STANDARD_ATMOSPHERE
from flyout.core.frames import (
    bearing_to_target,
    earth_rotation_velocity_ecef,
    ecef_to_geodetic,
    geodetic_to_ecef,
    great_circle_distance,
    great_circle_interpolate,
)
from flyout.phases import (
    build_boost_segment,
    hcm_altitude_profile,
    marv_lateral_offsets,
    propagate_midcourse_segment,
    skip_glide_altitude_profile,
)
from flyout.targeting.lambert import LambertSolution, minimum_energy_trajectory
from flyout.vehicles.ballistic import GENERIC_ICBM
from flyout.vehicles.base import VehicleConfig
from flyout.vehicles.marv import MaRVManeuverSchedule


@dataclass
class StateTimeSeries:
    elapsed_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_m: np.ndarray
    phase: list[str]
    ecef_m: np.ndarray | None = None
    velocity_ecef_m_s: np.ndarray | None = None
    velocity_ned_m_s: np.ndarray | None = None
    speed_ground_m_s: np.ndarray | None = None
    speed_air_m_s: np.ndarray | None = None
    heading_deg: np.ndarray | None = None
    track_angle_deg: np.ndarray | None = None
    wind_ecef_m_s: np.ndarray | None = None
    acceleration_ecef_m_s2: np.ndarray | None = None


class ScipyPropagator:
    """Generates plausible deterministic tracks without optional backend dependencies."""

    def _time_grid(self, total_time_s: float, dt: float) -> np.ndarray:
        steps = max(int(math.ceil(total_time_s / dt)), 1)
        adjusted_total = steps * dt
        return np.linspace(0.0, adjusted_total, steps + 1, dtype=float)

    def _as_utc_datetime(self, value: str | datetime) -> datetime:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc)
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)

    def _apply_crossrange(
        self, lat_deg: np.ndarray, lon_deg: np.ndarray, origin_lla: Tuple[float, float, float], target_lla: Tuple[float, float, float], offsets_deg: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        azimuth = math.radians(bearing_to_target(origin_lla, target_lla))
        lat_adjusted = lat_deg + offsets_deg * math.cos(azimuth)
        cos_lat = np.clip(np.cos(np.radians(lat_deg)), 1e-6, None)
        lon_adjusted = lon_deg + offsets_deg * math.sin(azimuth) / cos_lat
        return lat_adjusted, lon_adjusted

    def _phase_labels(self, times_s: np.ndarray, alt_m: np.ndarray, boost_time_s: float) -> list[str]:
        labels = []
        reentry_started = False
        for time_s, altitude_m in zip(times_s, alt_m):
            if time_s <= boost_time_s:
                labels.append("boost")
                continue
            if altitude_m < 100000.0:
                reentry_started = True
            labels.append("reentry" if reentry_started else "coast")
        return labels

    def _build_cartesian_series(self, times_s: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ecef_m = np.asarray(
            [geodetic_to_ecef(lat_value, lon_value, alt_value) for lat_value, lon_value, alt_value in zip(lat_deg, lon_deg, alt_m)],
            dtype=float,
        )
        velocity_relative_ecef_m_s = np.gradient(ecef_m, times_s, axis=0, edge_order=1)
        velocity_ecef_m_s = velocity_relative_ecef_m_s + np.asarray(
            [earth_rotation_velocity_ecef(position_ecef) for position_ecef in ecef_m],
            dtype=float,
        )
        return ecef_m, velocity_ecef_m_s

    def _clip_to_ground(self, series: StateTimeSeries) -> StateTimeSeries:
        altitudes = np.asarray(series.alt_m, dtype=float)
        above_ground_mask = altitudes > 0.0
        eligible = np.logical_and(~above_ground_mask, np.cumsum(above_ground_mask) > 0)
        impact_candidates = np.nonzero(eligible)[0]
        if impact_candidates.size == 0:
            return series

        impact_index = int(impact_candidates[0])
        previous_index = max(impact_index - 1, 0)
        if previous_index == impact_index:
            return series

        previous_alt_m = float(series.alt_m[previous_index])
        impact_alt_m = float(series.alt_m[impact_index])
        altitude_delta_m = previous_alt_m - impact_alt_m
        fraction = 1.0 if abs(altitude_delta_m) <= 1.0e-9 else np.clip(previous_alt_m / altitude_delta_m, 0.0, 1.0)

        elapsed_s = np.concatenate(
            (
                np.asarray(series.elapsed_s[:impact_index], dtype=float),
                np.asarray(
                    [
                        float(series.elapsed_s[previous_index])
                        + fraction * (float(series.elapsed_s[impact_index]) - float(series.elapsed_s[previous_index]))
                    ],
                    dtype=float,
                ),
            )
        )
        lat_deg = np.concatenate(
            (
                np.asarray(series.lat_deg[:impact_index], dtype=float),
                np.asarray(
                    [
                        float(series.lat_deg[previous_index])
                        + fraction * (float(series.lat_deg[impact_index]) - float(series.lat_deg[previous_index]))
                    ],
                    dtype=float,
                ),
            )
        )
        lon_deg = np.concatenate(
            (
                np.asarray(series.lon_deg[:impact_index], dtype=float),
                np.asarray(
                    [
                        float(series.lon_deg[previous_index])
                        + fraction * (float(series.lon_deg[impact_index]) - float(series.lon_deg[previous_index]))
                    ],
                    dtype=float,
                ),
            )
        )
        alt_m = np.concatenate((np.asarray(series.alt_m[:impact_index], dtype=float), np.asarray([0.0], dtype=float)))
        phase = list(series.phase[:impact_index]) + ["reentry"]

        ecef_m = None
        if series.ecef_m is not None:
            ecef_m = np.concatenate(
                (
                    np.asarray(series.ecef_m[:impact_index], dtype=float),
                    np.asarray(
                        [
                            np.asarray(series.ecef_m[previous_index], dtype=float)
                            + fraction
                            * (np.asarray(series.ecef_m[impact_index], dtype=float) - np.asarray(series.ecef_m[previous_index], dtype=float))
                        ],
                        dtype=float,
                    ),
                ),
                axis=0,
            )

        velocity_ecef_m_s = None
        if series.velocity_ecef_m_s is not None:
            velocity_ecef_m_s = np.concatenate(
                (
                    np.asarray(series.velocity_ecef_m_s[:impact_index], dtype=float),
                    np.asarray(
                        [
                            np.asarray(series.velocity_ecef_m_s[previous_index], dtype=float)
                            + fraction
                            * (
                                np.asarray(series.velocity_ecef_m_s[impact_index], dtype=float)
                                - np.asarray(series.velocity_ecef_m_s[previous_index], dtype=float)
                            )
                        ],
                        dtype=float,
                    ),
                ),
                axis=0,
            )

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_m=alt_m,
            phase=phase,
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )

    def propagate_ballistic(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        launch_time: str = "2000-01-01T12:00:00Z",
        total_time_s: float | None = None,
        apogee_scale: float = 1.0,
        lambert_solution: LambertSolution | None = None,
        vehicle_config: VehicleConfig | None = None,
    ) -> StateTimeSeries:
        if lambert_solution is None:
            mode = "minimum_energy"
            if apogee_scale < 0.92:
                mode = "depressed"
            elif apogee_scale > 1.08:
                mode = "lofted"
            lambert_solution = minimum_energy_trajectory(
                origin_lla,
                target_lla,
                launch_time=launch_time,
                t_flight=total_time_s,
                mode=mode,
            )

        vehicle = vehicle_config or GENERIC_ICBM
        times = self._time_grid(lambert_solution.t_flight_s, dt)
        lat_deg = np.zeros_like(times)
        lon_deg = np.zeros_like(times)
        alt_m = np.zeros_like(times)
        ecef_m = np.zeros((len(times), 3), dtype=float)
        velocity_ecef_m_s = np.zeros((len(times), 3), dtype=float)

        boost_mask = times <= lambert_solution.boost_time_s
        coast_mask = ~boost_mask

        if np.any(boost_mask):
            (
                lat_deg[boost_mask],
                lon_deg[boost_mask],
                alt_m[boost_mask],
                ecef_m[boost_mask],
                velocity_ecef_m_s[boost_mask],
            ) = build_boost_segment(origin_lla, lambert_solution.burnout_lla, times[boost_mask], lambert_solution.boost_time_s)

        if np.any(coast_mask):
            coast_times_s = times[coast_mask] - lambert_solution.boost_time_s
            coast_start_time = (self._as_utc_datetime(launch_time) + timedelta(seconds=float(lambert_solution.boost_time_s))).isoformat().replace("+00:00", "Z")
            (
                lat_deg[coast_mask],
                lon_deg[coast_mask],
                alt_m[coast_mask],
                ecef_m[coast_mask],
                velocity_ecef_m_s[coast_mask],
            ) = propagate_midcourse_segment(
                lambert_solution.burnout_position_eci,
                lambert_solution.v_burnout_eci,
                coast_times_s,
                coast_start_time=coast_start_time,
                vehicle_config=vehicle,
            )

        ecef_m[0] = geodetic_to_ecef(origin_lla[0], origin_lla[1], origin_lla[2])
        lat_deg = np.zeros_like(times)
        lon_deg = np.zeros_like(times)
        alt_m = np.zeros_like(times)
        for index, position_ecef in enumerate(ecef_m):
            lat_deg[index], lon_deg[index], alt_m[index] = ecef_to_geodetic(position_ecef)

        gradient_velocity = np.gradient(ecef_m, times, axis=0, edge_order=1)
        velocity_ecef_m_s[boost_mask] = gradient_velocity[boost_mask]
        series = StateTimeSeries(
            times,
            lat_deg,
            lon_deg,
            alt_m,
            self._phase_labels(times, alt_m, lambert_solution.boost_time_s),
            ecef_m=ecef_m,
            velocity_ecef_m_s=velocity_ecef_m_s,
        )
        return self._clip_to_ground(series)

    def propagate_marv(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        launch_time: str = "2000-01-01T12:00:00Z",
        schedule: MaRVManeuverSchedule | None = None,
        total_time_s: float | None = None,
        apogee_scale: float = 1.0,
        lambert_solution: LambertSolution | None = None,
        vehicle_config: VehicleConfig | None = None,
    ) -> StateTimeSeries:
        series = self.propagate_ballistic(
            origin_lla,
            target_lla,
            dt=dt,
            launch_time=launch_time,
            total_time_s=total_time_s,
            apogee_scale=0.9 * apogee_scale,
            lambert_solution=lambert_solution,
            vehicle_config=vehicle_config or GENERIC_ICBM,
        )
        offsets = marv_lateral_offsets(series.elapsed_s, float(series.elapsed_s[-1]), schedule)
        lat_deg, lon_deg = self._apply_crossrange(series.lat_deg, series.lon_deg, origin_lla, target_lla, offsets)
        reentry_mask = np.asarray(series.phase) == "reentry"
        if np.any(reentry_mask):
            local = np.linspace(0.0, 1.0, int(np.sum(reentry_mask)), dtype=float)
            series.alt_m[reentry_mask] += 12000.0 * np.sin(3.0 * np.pi * local) * np.exp(-2.0 * local)
            series.alt_m = np.maximum(series.alt_m, 0.0)
        series.lat_deg = lat_deg
        series.lon_deg = lon_deg
        series.ecef_m, series.velocity_ecef_m_s = self._build_cartesian_series(series.elapsed_s, series.lat_deg, series.lon_deg, series.alt_m)
        return series

    def propagate_hgv(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        total_time_s: float | None = None,
    ) -> StateTimeSeries:
        range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
        total = total_time_s if total_time_s is not None else range_m / 2500.0 + 900.0
        times = self._time_grid(total, dt)
        fractions = times / times[-1]
        lat_deg, lon_deg = great_circle_interpolate(origin_lla, target_lla, fractions)
        alt_m = skip_glide_altitude_profile(fractions, insertion_alt_m=max(60000.0, 0.015 * range_m))
        phase = ["boost" if fraction <= 0.10 else "glide" if fraction <= 0.90 else "terminal" for fraction in fractions]
        ecef_m, velocity_ecef_m_s = self._build_cartesian_series(times, lat_deg, lon_deg, alt_m)
        return StateTimeSeries(times, lat_deg, lon_deg, alt_m, phase, ecef_m=ecef_m, velocity_ecef_m_s=velocity_ecef_m_s)

    def propagate_hcm(
        self,
        origin_lla: Tuple[float, float, float],
        target_lla: Tuple[float, float, float],
        dt: float,
        cruise_alt_m: float = 25000.0,
        mach: float = 5.0,
        total_time_s: float | None = None,
    ) -> StateTimeSeries:
        range_m = great_circle_distance(origin_lla[0], origin_lla[1], target_lla[0], target_lla[1])
        speed_of_sound = STANDARD_ATMOSPHERE.get_speed_of_sound(cruise_alt_m)
        total = total_time_s if total_time_s is not None else range_m / max(mach * speed_of_sound, 1.0)
        times = self._time_grid(total, dt)
        fractions = times / times[-1]
        lat_deg, lon_deg = great_circle_interpolate(origin_lla, target_lla, fractions)
        terminal_alt_m = max(float(target_lla[2]), 0.0)
        alt_m = hcm_altitude_profile(fractions, cruise_alt_m=cruise_alt_m, terminal_alt_m=terminal_alt_m)
        if terminal_alt_m >= 0.95 * cruise_alt_m:
            phase = ["cruise" for _ in fractions]
        else:
            phase = ["cruise" if fraction <= 0.90 else "terminal_dive" for fraction in fractions]
        ecef_m, velocity_ecef_m_s = self._build_cartesian_series(times, lat_deg, lon_deg, alt_m)
        return StateTimeSeries(times, lat_deg, lon_deg, alt_m, phase, ecef_m=ecef_m, velocity_ecef_m_s=velocity_ecef_m_s)
