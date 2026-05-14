"""Top-level public API for truth-track generation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from flyout.core.atmosphere import STANDARD_ATMOSPHERE
from flyout.core.frames import great_circle_distance
from flyout.output.track import TruthTrack
from flyout.propagators import CVTPropagator, DymosPropagator, JSBSimPropagator, TudatPropagator
from flyout.targeting import minimum_energy_trajectory, route_distance
from flyout.vehicles.aircraft import AircraftConfig, AircraftType, HoldingPattern, aircraft_config_for_type
from flyout.vehicles.ballistic import GENERIC_ICBM
from flyout.vehicles.base import VehicleConfig
from flyout.vehicles.hypersonic import GENERIC_HCM, GENERIC_HGV
from flyout.vehicles.marv import GENERIC_MARV, MaRVManeuverSchedule
from flyout.wind import ConstantWind, WindConfig, WindModel, ZeroWind


ProgressCallback = Callable[[str], None]


class VehicleType(str, Enum):
    BALLISTIC = "ballistic"
    MARV = "marv"
    HGV = "hgv"
    HCM = "hcm"
    CVT = "cvt"


@dataclass
class TrajectoryConfig:
    vehicle_type: VehicleType
    origin: Tuple[float, float, float]
    target: Tuple[float, float, float]
    launch_time: str = "2026-01-01T00:00:00Z"
    dt: float = 1.0
    total_time_s: Optional[float] = None
    apogee_scale: float = 1.0
    cruise_alt_m: float = 25000.0
    cruise_mach: float = 5.0
    maneuver_schedule: Optional[MaRVManeuverSchedule] = None
    seed: Optional[int] = None
    vehicle_params: Dict[str, float] = field(default_factory=dict)
    progress_callback: Optional[ProgressCallback] = None
    aircraft_type: AircraftType = AircraftType.COMMERCIAL_JET
    cruise_speed_ms: Optional[float] = None
    climb_rate_ms: Optional[float] = None
    descent_rate_ms: Optional[float] = None
    waypoints: Tuple[Tuple[float, float, float], ...] = field(default_factory=tuple)
    wind: WindConfig | WindModel | None = None
    holding_pattern: Optional[HoldingPattern] = None

    def __post_init__(self) -> None:
        self.vehicle_type = VehicleType(self.vehicle_type)
        self.aircraft_type = AircraftType(self.aircraft_type)
        self.origin = tuple(float(value) for value in self.origin)
        self.target = tuple(float(value) for value in self.target)
        self.waypoints = tuple(tuple(float(component) for component in waypoint) for waypoint in self.waypoints)
        if len(self.origin) != 3 or len(self.target) != 3:
            raise ValueError("origin and target must be (lat_deg, lon_deg, alt_m)")
        if any(len(waypoint) != 3 for waypoint in self.waypoints):
            raise ValueError("waypoints must contain (lat_deg, lon_deg, alt_m) tuples")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.total_time_s is not None and self.total_time_s <= 0.0:
            raise ValueError("total_time_s must be positive when provided")
        if self.cruise_alt_m < 0.0:
            raise ValueError("cruise_alt_m must be non-negative")
        if self.cruise_mach <= 0.0:
            raise ValueError("cruise_mach must be positive")
        if self.cruise_speed_ms is not None and self.cruise_speed_ms <= 0.0:
            raise ValueError("cruise_speed_ms must be positive when provided")
        if self.climb_rate_ms is not None and self.climb_rate_ms <= 0.0:
            raise ValueError("climb_rate_ms must be positive when provided")
        if self.descent_rate_ms is not None and self.descent_rate_ms <= 0.0:
            raise ValueError("descent_rate_ms must be positive when provided")
        if self.wind is not None and not isinstance(self.wind, (WindConfig, WindModel)):
            raise TypeError("wind must be a WindConfig or WindModel instance")


def _notify(callback: Optional[ProgressCallback], message: str) -> None:
    if callback is not None:
        callback(message)


def _resolve_float(config: TrajectoryConfig, key: str, default: float) -> float:
    if key in config.vehicle_params:
        return float(config.vehicle_params[key])
    return float(default)


def _ballistic_mode(apogee_scale: float) -> str:
    if apogee_scale < 0.92:
        return "depressed"
    if apogee_scale > 1.08:
        return "lofted"
    return "minimum_energy"


def _base_vehicle_config(vehicle_type: VehicleType) -> VehicleConfig:
    if vehicle_type is VehicleType.BALLISTIC:
        return GENERIC_ICBM
    if vehicle_type is VehicleType.MARV:
        return GENERIC_MARV
    if vehicle_type is VehicleType.HGV:
        return GENERIC_HGV
    if vehicle_type is VehicleType.HCM:
        return GENERIC_HCM
    raise ValueError(f"Unsupported missile vehicle type: {vehicle_type}")


def _resolve_vehicle_config(config: TrajectoryConfig) -> VehicleConfig:
    base_config = _base_vehicle_config(config.vehicle_type)
    supported_keys = {
        "mass_kg",
        "ref_area_m2",
        "length_m",
        "diameter_m",
        "drag_coefficient",
        "lift_coefficient",
    }
    overrides = {key: float(value) for key, value in config.vehicle_params.items() if key in supported_keys}
    if not overrides:
        return base_config
    return base_config.with_overrides(**overrides)


def _resolve_aircraft_config(config: TrajectoryConfig) -> AircraftConfig:
    aircraft = aircraft_config_for_type(config.aircraft_type)
    overrides = {}
    if config.cruise_speed_ms is not None:
        overrides["cruise_speed_ms"] = float(config.cruise_speed_ms)
    if config.cruise_alt_m is not None:
        overrides["cruise_alt_m"] = float(config.cruise_alt_m)
    if config.climb_rate_ms is not None:
        overrides["climb_rate_ms"] = float(config.climb_rate_ms)
    if config.descent_rate_ms is not None:
        overrides["descent_rate_ms"] = float(config.descent_rate_ms)
    return aircraft if not overrides else aircraft.with_overrides(**overrides)


def _resolve_wind_model(config: TrajectoryConfig) -> WindModel:
    if config.wind is None:
        return ZeroWind()
    if isinstance(config.wind, WindModel):
        return config.wind
    return ConstantWind.from_config(config.wind)


def generate_trajectory(config: TrajectoryConfig) -> TruthTrack:
    vehicle_type = VehicleType(config.vehicle_type)

    if vehicle_type is VehicleType.CVT:
        aircraft_config = _resolve_aircraft_config(config)
        _notify(config.progress_callback, "propagating constant-velocity target trajectory")
        propagator = CVTPropagator()
        series = propagator.propagate(
            config.origin,
            config.target,
            dt=config.dt,
            total_time_s=config.total_time_s,
            launch_time=config.launch_time,
            aircraft_config=aircraft_config,
            waypoints=config.waypoints,
            wind_model=_resolve_wind_model(config),
            holding_pattern=config.holding_pattern,
        )
        track = TruthTrack.from_state_time_series(series, launch_time=config.launch_time)
        track.metadata.update(
            {
                "backend": propagator.last_backend,
                "vehicle_name": aircraft_config.name,
                "vehicle_type": vehicle_type.value,
                "aircraft_type": config.aircraft_type.value,
                "origin": tuple(config.origin),
                "target": tuple(config.target),
                "waypoints": [tuple(waypoint) for waypoint in config.waypoints],
                "dt": float(config.dt),
            }
        )
        return track

    vehicle_config = _resolve_vehicle_config(config)
    backend = "scipy-fallback"

    if vehicle_type is VehicleType.BALLISTIC:
        _notify(config.progress_callback, "solving ballistic burnout conditions")
        apogee_scale = _resolve_float(config, "apogee_scale", config.apogee_scale)
        lambert = minimum_energy_trajectory(
            config.origin,
            config.target,
            launch_time=config.launch_time,
            t_flight=config.total_time_s,
            mode=_ballistic_mode(apogee_scale),
        )
        _notify(config.progress_callback, "propagating ballistic trajectory")
        propagator = TudatPropagator()
        series = propagator.propagate_ballistic(
            config.origin,
            config.target,
            dt=config.dt,
            launch_time=config.launch_time,
            total_time_s=lambert.t_flight_s,
            apogee_scale=apogee_scale,
            lambert_solution=lambert,
            vehicle_config=vehicle_config,
        )
        backend = propagator.last_backend
    elif vehicle_type is VehicleType.MARV:
        _notify(config.progress_callback, "solving marv burnout conditions")
        apogee_scale = _resolve_float(config, "apogee_scale", config.apogee_scale)
        lambert = minimum_energy_trajectory(
            config.origin,
            config.target,
            launch_time=config.launch_time,
            t_flight=config.total_time_s,
            mode=_ballistic_mode(apogee_scale),
        )
        _notify(config.progress_callback, "propagating marv trajectory")
        propagator = JSBSimPropagator()
        series = propagator.propagate_marv(
            config.origin,
            config.target,
            dt=config.dt,
            launch_time=config.launch_time,
            total_time_s=lambert.t_flight_s,
            apogee_scale=apogee_scale,
            schedule=config.maneuver_schedule,
            lambert_solution=lambert,
            vehicle_config=vehicle_config,
        )
        backend = propagator.last_backend
    elif vehicle_type is VehicleType.HGV:
        _notify(config.progress_callback, "solving hypersonic glide trajectory")
        propagator = DymosPropagator()
        series = propagator.propagate_hgv(
            config.origin,
            config.target,
            dt=config.dt,
            total_time_s=config.total_time_s,
            vehicle_config=vehicle_config,
            launch_time=config.launch_time,
        )
        backend = propagator.last_backend
    else:
        _notify(config.progress_callback, "solving hypersonic cruise trajectory")
        propagator = JSBSimPropagator()
        series = propagator.propagate_hcm(
            config.origin,
            config.target,
            dt=config.dt,
            cruise_alt_m=_resolve_float(config, "cruise_alt_m", config.cruise_alt_m),
            mach=_resolve_float(config, "cruise_mach", config.cruise_mach),
            total_time_s=config.total_time_s,
            vehicle_config=vehicle_config,
        )
        backend = propagator.last_backend

    track = TruthTrack.from_state_time_series(series, launch_time=config.launch_time)
    track.metadata.update(
        {
            "backend": backend,
            "vehicle_name": vehicle_config.name,
            "vehicle_type": vehicle_type.value,
            "origin": tuple(config.origin),
            "target": tuple(config.target),
            "dt": float(config.dt),
        }
    )
    return track


def generate_ensemble(config: TrajectoryConfig, n: int = 100, seed: int = 42) -> List[TruthTrack]:
    rng = np.random.default_rng(seed)
    base_total_time = config.total_time_s
    if base_total_time is None:
        if config.vehicle_type in (VehicleType.BALLISTIC, VehicleType.MARV):
            base_total_time = minimum_energy_trajectory(
                config.origin,
                config.target,
                launch_time=config.launch_time,
                mode=_ballistic_mode(config.apogee_scale),
            ).t_flight_s
        elif config.vehicle_type is VehicleType.HGV:
            range_m = great_circle_distance(config.origin[0], config.origin[1], config.target[0], config.target[1])
            base_total_time = range_m / 2500.0 + 900.0
        elif config.vehicle_type is VehicleType.HCM:
            range_m = great_circle_distance(config.origin[0], config.origin[1], config.target[0], config.target[1])
            base_total_time = range_m / max(config.cruise_mach * STANDARD_ATMOSPHERE.get_speed_of_sound(config.cruise_alt_m), 1.0)
        else:
            aircraft = _resolve_aircraft_config(config)
            route_points = [config.origin] + list(config.waypoints) + [config.target]
            route_m = route_distance(route_points)
            base_total_time = route_m / max(aircraft.cruise_speed_ms, 1.0)

    tracks = []
    for _ in range(n):
        if config.vehicle_type is VehicleType.CVT:
            aircraft = _resolve_aircraft_config(config)
            varied = replace(
                config,
                total_time_s=max(config.dt, base_total_time * (1.0 + rng.normal(0.0, 0.03))),
                cruise_alt_m=max(100.0, aircraft.cruise_alt_m + rng.normal(0.0, 200.0)),
                cruise_speed_ms=max(10.0, aircraft.cruise_speed_ms + rng.normal(0.0, max(aircraft.cruise_speed_ms * 0.03, 2.0))),
                climb_rate_ms=max(0.5, aircraft.climb_rate_ms + rng.normal(0.0, max(aircraft.climb_rate_ms * 0.05, 0.25))),
                descent_rate_ms=max(0.5, aircraft.descent_rate_ms + rng.normal(0.0, max(aircraft.descent_rate_ms * 0.05, 0.25))),
            )
        else:
            varied = replace(
                config,
                apogee_scale=max(0.7, config.apogee_scale * (1.0 + rng.normal(0.0, 0.07))),
                total_time_s=max(config.dt, base_total_time * (1.0 + rng.normal(0.0, 0.02))),
                cruise_alt_m=max(10000.0, config.cruise_alt_m + rng.normal(0.0, 300.0)),
                cruise_mach=max(1.0, config.cruise_mach + rng.normal(0.0, 0.05)),
            )
        tracks.append(generate_trajectory(varied))
    return tracks
