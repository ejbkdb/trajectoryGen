"""Constant-velocity target propagator on a rotating WGS84 Earth."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Sequence

import numpy as np

from flyout.core import (
    ecef_to_ned_vector,
    geodetic_to_ecef,
    msl_to_ellipsoidal_height,
    ned_to_ecef_vector,
)
from flyout.propagators.scipy_propagator import StateTimeSeries
from flyout.targeting import geodesic_direct, geodesic_inverse
from flyout.vehicles.aircraft import AircraftConfig, HoldingPattern
from flyout.wind import WindModel, ZeroWind


def _as_utc_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _wrap_heading_deg(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def _bearing_from_ned(vector_ned_m_s: np.ndarray) -> float:
    north_component, east_component = float(vector_ned_m_s[0]), float(vector_ned_m_s[1])
    if abs(north_component) < 1e-9 and abs(east_component) < 1e-9:
        return 0.0
    return _wrap_heading_deg(math.degrees(math.atan2(east_component, north_component)))


def _angular_difference_deg(lhs_deg: float, rhs_deg: float) -> float:
    return abs(((float(lhs_deg) - float(rhs_deg) + 180.0) % 360.0) - 180.0)


def _local_ne_from_reference(
    point_lla: tuple[float, float, float],
    reference_lla: tuple[float, float, float],
) -> np.ndarray:
    point_ecef = geodetic_to_ecef(
        point_lla[0],
        point_lla[1],
        msl_to_ellipsoidal_height(point_lla[0], point_lla[1], point_lla[2]),
    )
    reference_ecef = geodetic_to_ecef(
        reference_lla[0],
        reference_lla[1],
        msl_to_ellipsoidal_height(reference_lla[0], reference_lla[1], reference_lla[2]),
    )
    delta_ned = ecef_to_ned_vector(point_ecef - reference_ecef, reference_lla[0], reference_lla[1])
    return np.array([float(delta_ned[0]), float(delta_ned[1])], dtype=float)


def _lla_from_local_ne(
    reference_lla: tuple[float, float, float],
    local_ne_m: np.ndarray,
    alt_m: float,
) -> tuple[float, float, float]:
    distance_m = float(np.linalg.norm(local_ne_m))
    if distance_m <= 1e-9:
        return float(reference_lla[0]), float(reference_lla[1]), float(alt_m)
    bearing_deg = _bearing_from_ned(np.array([float(local_ne_m[0]), float(local_ne_m[1]), 0.0], dtype=float))
    lat_deg, lon_deg, _ = geodesic_direct(reference_lla, bearing_deg, distance_m)
    return float(lat_deg), float(lon_deg), float(alt_m)


@dataclass(frozen=True)
class CVTWaypoint:
    lat_deg: float
    lon_deg: float
    alt_m: float

    def as_tuple(self) -> tuple[float, float, float]:
        return float(self.lat_deg), float(self.lon_deg), float(self.alt_m)


@dataclass
class _StraightSegment:
    target_lla: tuple[float, float, float]
    phase: str


@dataclass
class _HoldingSegment:
    center_lla: tuple[float, float, float]
    radial_bearing_deg: float
    remaining_angle_rad: float
    signed_turn_rate_rad_s: float
    phase: str = "holding"


def _as_waypoints(waypoints: Sequence[tuple[float, float, float]] | None) -> tuple[CVTWaypoint, ...]:
    if not waypoints:
        return ()
    return tuple(CVTWaypoint(float(lat), float(lon), float(alt)) for lat, lon, alt in waypoints)


def _constant_altitude_m(
    origin_lla: tuple[float, float, float],
    target_lla: tuple[float, float, float],
    waypoints: Sequence[tuple[float, float, float]],
    aircraft_config: AircraftConfig,
) -> float:
    specified_altitudes = [float(point[2]) for point in (origin_lla, *waypoints, target_lla) if abs(float(point[2])) > 1e-6]
    if specified_altitudes and max(specified_altitudes) - min(specified_altitudes) <= 1.0:
        return float(specified_altitudes[0])
    return float(aircraft_config.cruise_alt_m)


class CVTPropagator:
    def __init__(self) -> None:
        self.available = True
        self.last_backend = "cvt-python"
        self.last_error: str | None = None

    def _append_state(
        self,
        arrays: dict[str, list],
        timestamp: datetime,
        lat_deg: float,
        lon_deg: float,
        alt_msl_m: float,
        phase: str,
        track_angle_deg: float,
        speed_ground_m_s: float,
        wind_model: WindModel,
    ) -> None:
        wind_ned_m_s = np.asarray(wind_model.get_wind_ned(lat_deg, lon_deg, alt_msl_m, timestamp), dtype=float)
        velocity_ground_ned_m_s = np.array(
            [
                speed_ground_m_s * math.cos(math.radians(track_angle_deg)),
                speed_ground_m_s * math.sin(math.radians(track_angle_deg)),
                0.0,
            ],
            dtype=float,
        )
        velocity_air_ned_m_s = velocity_ground_ned_m_s - wind_ned_m_s
        heading_deg = _bearing_from_ned(velocity_air_ned_m_s)
        speed_air_m_s = float(np.linalg.norm(velocity_air_ned_m_s))

        ellipsoidal_alt_m = msl_to_ellipsoidal_height(lat_deg, lon_deg, alt_msl_m)
        ecef_m = geodetic_to_ecef(lat_deg, lon_deg, ellipsoidal_alt_m)
        wind_ecef_m_s = ned_to_ecef_vector(wind_ned_m_s, lat_deg, lon_deg)
        velocity_ecef_m_s = ned_to_ecef_vector(velocity_ground_ned_m_s, lat_deg, lon_deg)

        arrays["elapsed_s"].append(float((timestamp - arrays["epoch"]).total_seconds()))
        arrays["lat_deg"].append(float(lat_deg))
        arrays["lon_deg"].append(float(lon_deg))
        arrays["alt_m"].append(float(alt_msl_m))
        arrays["phase"].append(str(phase))
        arrays["ecef_m"].append(ecef_m)
        arrays["velocity_ecef_m_s"].append(velocity_ecef_m_s)
        arrays["velocity_ned_m_s"].append(velocity_ground_ned_m_s)
        arrays["speed_ground_m_s"].append(float(speed_ground_m_s))
        arrays["speed_air_m_s"].append(speed_air_m_s)
        arrays["heading_deg"].append(float(heading_deg))
        arrays["track_angle_deg"].append(float(_wrap_heading_deg(track_angle_deg)))
        arrays["wind_ecef_m_s"].append(wind_ecef_m_s)

    def _initial_track_angle(
        self,
        current_lla: tuple[float, float, float],
        segments: Sequence[_StraightSegment | _HoldingSegment],
    ) -> float:
        if not segments:
            return 0.0
        first_segment = segments[0]
        if isinstance(first_segment, _StraightSegment):
            leg = geodesic_inverse(current_lla, first_segment.target_lla)
            return float(leg.initial_bearing_deg)
        return _wrap_heading_deg(
            float(first_segment.radial_bearing_deg) + (90.0 if first_segment.signed_turn_rate_rad_s < 0.0 else -90.0)
        )

    def _propagate_spline_route(
        self,
        origin_lla: tuple[float, float, float],
        route_waypoints: Sequence[tuple[float, float, float]],
        target_lla: tuple[float, float, float],
        launch_time: str,
        dt: float,
        total_time_s: float | None,
        speed_ground_m_s: float,
        wind_model: WindModel,
        alt_m: float,
    ) -> StateTimeSeries:
        control_llas = [origin_lla, *route_waypoints, target_lla]
        if len(control_llas) < 3:
            raise ValueError("Spline routing requires at least one waypoint")

        reference_lla = control_llas[0]
        control_points_ne = np.asarray(
            [_local_ne_from_reference((point[0], point[1], alt_m), reference_lla) for point in control_llas],
            dtype=float,
        )

        tangents = np.zeros_like(control_points_ne)
        tangents[0] = control_points_ne[1] - control_points_ne[0]
        tangents[-1] = control_points_ne[-1] - control_points_ne[-2]
        for index in range(1, len(control_points_ne) - 1):
            tangents[index] = 0.5 * (control_points_ne[index + 1] - control_points_ne[index - 1])

        dense_positions: list[np.ndarray] = []
        dense_segment_ids: list[int] = []
        samples_per_segment = 64
        for index in range(len(control_points_ne) - 1):
            p0 = control_points_ne[index]
            p1 = control_points_ne[index + 1]
            m0 = tangents[index]
            m1 = tangents[index + 1]
            u_values = np.linspace(0.0, 1.0, samples_per_segment, endpoint=(index == len(control_points_ne) - 2))
            for local_index, u_value in enumerate(u_values):
                if index > 0 and local_index == 0:
                    continue
                h00 = 2.0 * u_value**3 - 3.0 * u_value**2 + 1.0
                h10 = u_value**3 - 2.0 * u_value**2 + u_value
                h01 = -2.0 * u_value**3 + 3.0 * u_value**2
                h11 = u_value**3 - u_value**2
                dense_positions.append(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1)
                dense_segment_ids.append(index)

        dense_positions_array = np.asarray(dense_positions, dtype=float)
        if len(dense_positions_array) < 2:
            raise ValueError("Spline route sampling produced too few points")

        segment_lengths_m = np.linalg.norm(np.diff(dense_positions_array, axis=0), axis=1)
        cumulative_lengths_m = np.concatenate(([0.0], np.cumsum(segment_lengths_m)))
        sample_spacing_m = speed_ground_m_s * dt
        max_distance_m = cumulative_lengths_m[-1]
        if total_time_s is not None:
            max_distance_m = min(max_distance_m, speed_ground_m_s * float(total_time_s))
        sample_distances_m = np.arange(0.0, max_distance_m + 1e-9, sample_spacing_m)
        resampled_north_m = np.interp(sample_distances_m, cumulative_lengths_m, dense_positions_array[:, 0])
        resampled_east_m = np.interp(sample_distances_m, cumulative_lengths_m, dense_positions_array[:, 1])
        resampled_positions_ne = np.column_stack((resampled_north_m, resampled_east_m))

        if len(resampled_positions_ne) < 2:
            resampled_positions_ne = dense_positions_array[:2].copy()
            sample_distances_m = np.asarray([0.0, speed_ground_m_s * dt], dtype=float)

        local_deltas = np.zeros_like(resampled_positions_ne)
        if len(resampled_positions_ne) > 1:
            local_deltas[1:-1] = 0.5 * (resampled_positions_ne[2:] - resampled_positions_ne[:-2])
            local_deltas[0] = resampled_positions_ne[1] - resampled_positions_ne[0]
            local_deltas[-1] = resampled_positions_ne[-1] - resampled_positions_ne[-2]

        track_angles_deg = np.asarray(
            [_bearing_from_ned(np.array([delta[0], delta[1], 0.0], dtype=float)) for delta in local_deltas],
            dtype=float,
        )
        timestamps = [
            _as_utc_datetime(launch_time) + timedelta(seconds=float(index) * float(dt))
            for index in range(len(resampled_positions_ne))
        ]

        arrays: dict[str, list] = {
            "epoch": timestamps[0],
            "elapsed_s": [],
            "lat_deg": [],
            "lon_deg": [],
            "alt_m": [],
            "phase": [],
            "ecef_m": [],
            "velocity_ecef_m_s": [],
            "velocity_ned_m_s": [],
            "speed_ground_m_s": [],
            "speed_air_m_s": [],
            "heading_deg": [],
            "track_angle_deg": [],
            "wind_ecef_m_s": [],
        }

        for timestamp, position_ne, track_angle_deg in zip(timestamps, resampled_positions_ne, track_angles_deg):
            lat_deg, lon_deg, _ = _lla_from_local_ne(reference_lla, position_ne, alt_m)
            self._append_state(
                arrays,
                timestamp,
                lat_deg,
                lon_deg,
                alt_m,
                "cruise",
                track_angle_deg,
                speed_ground_m_s,
                wind_model,
            )

        elapsed_s = np.asarray(arrays["elapsed_s"], dtype=float)
        velocity_ecef_m_s = np.asarray(arrays["velocity_ecef_m_s"], dtype=float)
        acceleration_ecef_m_s2 = (
            np.gradient(velocity_ecef_m_s, elapsed_s, axis=0, edge_order=1)
            if len(elapsed_s) >= 2
            else np.zeros_like(velocity_ecef_m_s)
        )

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=np.asarray(arrays["lat_deg"], dtype=float),
            lon_deg=np.asarray(arrays["lon_deg"], dtype=float),
            alt_m=np.asarray(arrays["alt_m"], dtype=float),
            phase=list(arrays["phase"]),
            ecef_m=np.asarray(arrays["ecef_m"], dtype=float),
            velocity_ecef_m_s=velocity_ecef_m_s,
            velocity_ned_m_s=np.asarray(arrays["velocity_ned_m_s"], dtype=float),
            speed_ground_m_s=np.asarray(arrays["speed_ground_m_s"], dtype=float),
            speed_air_m_s=np.asarray(arrays["speed_air_m_s"], dtype=float),
            heading_deg=np.asarray(arrays["heading_deg"], dtype=float),
            track_angle_deg=np.asarray(arrays["track_angle_deg"], dtype=float),
            wind_ecef_m_s=np.asarray(arrays["wind_ecef_m_s"], dtype=float),
            acceleration_ecef_m_s2=acceleration_ecef_m_s2,
        )

    def _advance_straight_segment(
        self,
        current_lla: tuple[float, float, float],
        segment: _StraightSegment,
        speed_ground_m_s: float,
        dt_remaining_s: float,
    ) -> tuple[tuple[float, float, float], float, float, bool]:
        leg = geodesic_inverse(current_lla, segment.target_lla)
        if leg.distance_m <= 1e-9:
            return current_lla, 0.0, dt_remaining_s, True

        track_angle_deg = float(leg.initial_bearing_deg)
        max_step_distance_m = speed_ground_m_s * dt_remaining_s
        if max_step_distance_m + 1e-9 < leg.distance_m:
            next_lat_deg, next_lon_deg, _ = geodesic_direct(current_lla, track_angle_deg, max_step_distance_m)
            return (float(next_lat_deg), float(next_lon_deg), float(current_lla[2])), track_angle_deg, 0.0, False

        time_consumed_s = leg.distance_m / max(speed_ground_m_s, 1e-9)
        return segment.target_lla, track_angle_deg, max(0.0, dt_remaining_s - time_consumed_s), True

    def _advance_holding_segment(
        self,
        segment: _HoldingSegment,
        speed_ground_m_s: float,
        dt_remaining_s: float,
    ) -> tuple[tuple[float, float, float], float, float, bool]:
        turn_rate_rad_s = abs(segment.signed_turn_rate_rad_s)
        if segment.remaining_angle_rad <= 1e-12 or turn_rate_rad_s <= 1e-12:
            current_lat_deg, current_lon_deg, _ = geodesic_direct(
                segment.center_lla,
                segment.radial_bearing_deg,
                speed_ground_m_s / max(turn_rate_rad_s, 1e-9),
            )
            return (float(current_lat_deg), float(current_lon_deg), float(segment.center_lla[2])), 0.0, dt_remaining_s, True

        step_angle_rad = min(turn_rate_rad_s * dt_remaining_s, segment.remaining_angle_rad)
        step_dt_s = step_angle_rad / turn_rate_rad_s
        segment.radial_bearing_deg = _wrap_heading_deg(
            float(segment.radial_bearing_deg) + math.degrees(math.copysign(step_angle_rad, segment.signed_turn_rate_rad_s))
        )
        segment.remaining_angle_rad = max(0.0, float(segment.remaining_angle_rad) - step_angle_rad)
        radius_m = speed_ground_m_s / turn_rate_rad_s
        next_lat_deg, next_lon_deg, _ = geodesic_direct(segment.center_lla, segment.radial_bearing_deg, radius_m)
        track_angle_deg = _wrap_heading_deg(
            float(segment.radial_bearing_deg) + (90.0 if segment.signed_turn_rate_rad_s < 0.0 else -90.0)
        )
        return (
            (float(next_lat_deg), float(next_lon_deg), float(segment.center_lla[2])),
            track_angle_deg,
            max(0.0, dt_remaining_s - step_dt_s),
            bool(segment.remaining_angle_rad <= 1e-12),
        )

    def propagate(
        self,
        origin_lla: tuple[float, float, float],
        target_lla: tuple[float, float, float],
        dt: float,
        total_time_s: float | None = None,
        launch_time: str = "2026-01-01T00:00:00Z",
        aircraft_config: AircraftConfig | None = None,
        waypoints: Sequence[tuple[float, float, float]] | None = None,
        wind_model: WindModel | None = None,
        holding_pattern: HoldingPattern | None = None,
        arrival_radius_m: float = 1000.0,
    ) -> StateTimeSeries:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if aircraft_config is None:
            raise ValueError("aircraft_config is required")

        route_waypoints = tuple(waypoint.as_tuple() for waypoint in _as_waypoints(waypoints))
        constant_alt_m = _constant_altitude_m(origin_lla, target_lla, route_waypoints, aircraft_config)
        speed_ground_m_s = float(aircraft_config.cruise_speed_ms)
        wind_model_resolved = wind_model or ZeroWind()

        if route_waypoints and holding_pattern is None:
            return self._propagate_spline_route(
                origin_lla=(float(origin_lla[0]), float(origin_lla[1]), constant_alt_m),
                route_waypoints=tuple((float(point[0]), float(point[1]), constant_alt_m) for point in route_waypoints),
                target_lla=(float(target_lla[0]), float(target_lla[1]), constant_alt_m),
                launch_time=launch_time,
                dt=dt,
                total_time_s=total_time_s,
                speed_ground_m_s=speed_ground_m_s,
                wind_model=wind_model_resolved,
                alt_m=constant_alt_m,
            )

        current_lla = (float(origin_lla[0]), float(origin_lla[1]), constant_alt_m)
        target_constant_lla = (float(target_lla[0]), float(target_lla[1]), constant_alt_m)
        timestamp = _as_utc_datetime(launch_time)
        sample_interval_s = float(dt)

        arrays: dict[str, list] = {
            "epoch": timestamp,
            "elapsed_s": [],
            "lat_deg": [],
            "lon_deg": [],
            "alt_m": [],
            "phase": [],
            "ecef_m": [],
            "velocity_ecef_m_s": [],
            "velocity_ned_m_s": [],
            "speed_ground_m_s": [],
            "speed_air_m_s": [],
            "heading_deg": [],
            "track_angle_deg": [],
            "wind_ecef_m_s": [],
        }

        segments: list[_StraightSegment | _HoldingSegment] = []
        for waypoint in route_waypoints:
            segments.append(_StraightSegment((float(waypoint[0]), float(waypoint[1]), constant_alt_m), phase="cruise"))

        if holding_pattern is not None:
            hold_center_lla = tuple(
                holding_pattern.center if holding_pattern.center is not None else target_constant_lla
            )
            hold_center_lla = (float(hold_center_lla[0]), float(hold_center_lla[1]), constant_alt_m)
            hold_start_radial_bearing_deg = 180.0
            hold_entry_lla = geodesic_direct(hold_center_lla, hold_start_radial_bearing_deg, holding_pattern.radius_m)
            hold_entry_lla = (float(hold_entry_lla[0]), float(hold_entry_lla[1]), constant_alt_m)
            segments.append(_StraightSegment(hold_entry_lla, phase="cruise"))
            signed_turn_rate_rad_s = (
                (-speed_ground_m_s / float(holding_pattern.radius_m))
                if bool(holding_pattern.clockwise)
                else (speed_ground_m_s / float(holding_pattern.radius_m))
            )
            segments.append(
                _HoldingSegment(
                    center_lla=hold_center_lla,
                    radial_bearing_deg=hold_start_radial_bearing_deg,
                    remaining_angle_rad=abs(2.0 * math.pi * float(holding_pattern.n_laps)),
                    signed_turn_rate_rad_s=signed_turn_rate_rad_s,
                )
            )

        segments.append(_StraightSegment(target_constant_lla, phase="cruise"))

        self._append_state(
            arrays,
            timestamp,
            current_lla[0],
            current_lla[1],
            current_lla[2],
            "cruise",
            self._initial_track_angle(current_lla, segments),
            speed_ground_m_s,
            wind_model_resolved,
        )

        segment_index = 0
        horizon_tolerance_s = 1.0e-6
        while segment_index < len(segments):
            elapsed_s = float((timestamp - arrays["epoch"]).total_seconds())
            if total_time_s is not None:
                remaining_horizon_s = float(total_time_s) - elapsed_s
                if remaining_horizon_s <= horizon_tolerance_s:
                    break
                step_dt_s = min(sample_interval_s, remaining_horizon_s)
            else:
                step_dt_s = sample_interval_s

            dt_remaining_s = step_dt_s
            sample_phase = "cruise"
            sample_track_angle_deg = self._initial_track_angle(current_lla, segments[segment_index:])
            step_completed = False

            while dt_remaining_s > 1e-12 and segment_index < len(segments):
                segment = segments[segment_index]
                if isinstance(segment, _StraightSegment):
                    current_lla, sample_track_angle_deg, dt_remaining_s, segment_complete = self._advance_straight_segment(
                        current_lla,
                        segment,
                        speed_ground_m_s,
                        dt_remaining_s,
                    )
                    sample_phase = segment.phase
                    if segment_complete:
                        if geodesic_inverse(current_lla, segment.target_lla).distance_m <= max(
                            float(arrival_radius_m),
                            speed_ground_m_s * sample_interval_s * 0.5,
                        ):
                            current_lla = segment.target_lla
                        segment_index += 1
                    else:
                        step_completed = True
                        break
                else:
                    current_lla, sample_track_angle_deg, dt_remaining_s, segment_complete = self._advance_holding_segment(
                        segment,
                        speed_ground_m_s,
                        dt_remaining_s,
                    )
                    sample_phase = segment.phase
                    if segment_complete:
                        segment_index += 1
                    else:
                        step_completed = True
                        break

            if segment_index >= len(segments) and dt_remaining_s > 1e-12:
                break

            timestamp = timestamp + timedelta(seconds=step_dt_s)
            self._append_state(
                arrays,
                timestamp,
                current_lla[0],
                current_lla[1],
                current_lla[2],
                sample_phase,
                sample_track_angle_deg,
                speed_ground_m_s,
                wind_model_resolved,
            )

        elapsed_s = np.asarray(arrays["elapsed_s"], dtype=float)
        velocity_ecef_m_s = np.asarray(arrays["velocity_ecef_m_s"], dtype=float)
        acceleration_ecef_m_s2 = (
            np.gradient(velocity_ecef_m_s, elapsed_s, axis=0, edge_order=1)
            if len(elapsed_s) >= 2
            else np.zeros_like(velocity_ecef_m_s)
        )

        return StateTimeSeries(
            elapsed_s=elapsed_s,
            lat_deg=np.asarray(arrays["lat_deg"], dtype=float),
            lon_deg=np.asarray(arrays["lon_deg"], dtype=float),
            alt_m=np.asarray(arrays["alt_m"], dtype=float),
            phase=list(arrays["phase"]),
            ecef_m=np.asarray(arrays["ecef_m"], dtype=float),
            velocity_ecef_m_s=velocity_ecef_m_s,
            velocity_ned_m_s=np.asarray(arrays["velocity_ned_m_s"], dtype=float),
            speed_ground_m_s=np.asarray(arrays["speed_ground_m_s"], dtype=float),
            speed_air_m_s=np.asarray(arrays["speed_air_m_s"], dtype=float),
            heading_deg=np.asarray(arrays["heading_deg"], dtype=float),
            track_angle_deg=np.asarray(arrays["track_angle_deg"], dtype=float),
            wind_ecef_m_s=np.asarray(arrays["wind_ecef_m_s"], dtype=float),
            acceleration_ecef_m_s2=acceleration_ecef_m_s2,
        )
