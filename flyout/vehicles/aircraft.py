"""Aircraft presets and CVT-specific flight configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class AircraftType(str, Enum):
    COMMERCIAL_JET = "commercial_jet"
    WIDE_BODY_JET = "wide_body_jet"
    FIGHTER_JET = "fighter_jet"
    UAV_MEDIUM = "uav_medium"
    UAV_SMALL = "uav_small"
    HELICOPTER = "helicopter"
    PROP_AIRCRAFT = "prop_aircraft"
    SUPERSONIC_CRUISE = "supersonic_cruise"


@dataclass(frozen=True)
class HoldingPattern:
    center: tuple[float, float, float] | None = None
    radius_m: float = 5000.0
    n_laps: float = 1.0
    clockwise: bool = True

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0:
            raise ValueError("holding radius_m must be positive")
        if self.n_laps <= 0.0:
            raise ValueError("holding n_laps must be positive")


@dataclass(frozen=True)
class AircraftConfig:
    name: str
    cruise_speed_ms: float
    cruise_alt_m: float
    climb_rate_ms: float
    descent_rate_ms: float
    description: str = ""
    climb_speed_factor: float = 0.90
    descent_speed_factor: float = 0.82
    holding_bank_deg: float = 3.0

    def __post_init__(self) -> None:
        if self.cruise_speed_ms <= 0.0:
            raise ValueError("cruise_speed_ms must be positive")
        if self.cruise_alt_m < 0.0:
            raise ValueError("cruise_alt_m must be non-negative")
        if self.climb_rate_ms <= 0.0 or self.descent_rate_ms <= 0.0:
            raise ValueError("climb and descent rates must be positive")

    @property
    def climb_speed_ms(self) -> float:
        return float(self.cruise_speed_ms * self.climb_speed_factor)

    @property
    def descent_speed_ms(self) -> float:
        return float(self.cruise_speed_ms * self.descent_speed_factor)

    def with_overrides(self, **overrides) -> "AircraftConfig":
        return replace(self, **overrides)


AIRCRAFT_PRESETS = {
    AircraftType.COMMERCIAL_JET: AircraftConfig(
        name="COMMERCIAL_JET",
        cruise_speed_ms=245.0,
        cruise_alt_m=10700.0,
        climb_rate_ms=8.0,
        descent_rate_ms=6.0,
        description="737/A320-class subsonic transport",
    ),
    AircraftType.WIDE_BODY_JET: AircraftConfig(
        name="WIDE_BODY_JET",
        cruise_speed_ms=255.0,
        cruise_alt_m=11300.0,
        climb_rate_ms=7.5,
        descent_rate_ms=6.0,
        description="777/A350-class long-haul transport",
    ),
    AircraftType.FIGHTER_JET: AircraftConfig(
        name="FIGHTER_JET",
        cruise_speed_ms=400.0,
        cruise_alt_m=12000.0,
        climb_rate_ms=50.0,
        descent_rate_ms=35.0,
        description="Supersonic-capable tactical jet in subsonic cruise",
        climb_speed_factor=0.80,
        descent_speed_factor=0.78,
    ),
    AircraftType.UAV_MEDIUM: AircraftConfig(
        name="UAV_MEDIUM",
        cruise_speed_ms=60.0,
        cruise_alt_m=5000.0,
        climb_rate_ms=5.0,
        descent_rate_ms=3.5,
        description="Predator/Reaper-class MALE UAV",
    ),
    AircraftType.UAV_SMALL: AircraftConfig(
        name="UAV_SMALL",
        cruise_speed_ms=20.0,
        cruise_alt_m=400.0,
        climb_rate_ms=3.0,
        descent_rate_ms=2.5,
        description="Group 1-2 small UAV",
        climb_speed_factor=0.85,
        descent_speed_factor=0.75,
    ),
    AircraftType.HELICOPTER: AircraftConfig(
        name="HELICOPTER",
        cruise_speed_ms=65.0,
        cruise_alt_m=500.0,
        climb_rate_ms=4.0,
        descent_rate_ms=3.0,
        description="Generic medium helicopter",
        climb_speed_factor=0.92,
        descent_speed_factor=0.90,
    ),
    AircraftType.PROP_AIRCRAFT: AircraftConfig(
        name="PROP_AIRCRAFT",
        cruise_speed_ms=70.0,
        cruise_alt_m=3000.0,
        climb_rate_ms=3.5,
        descent_rate_ms=2.8,
        description="General-aviation prop aircraft",
    ),
    AircraftType.SUPERSONIC_CRUISE: AircraftConfig(
        name="SUPERSONIC_CRUISE",
        cruise_speed_ms=580.0,
        cruise_alt_m=18000.0,
        climb_rate_ms=80.0,
        descent_rate_ms=45.0,
        description="Concorde/SR-71-style high-altitude cruise surrogate",
        climb_speed_factor=0.72,
        descent_speed_factor=0.70,
    ),
}


def aircraft_config_for_type(aircraft_type: AircraftType) -> AircraftConfig:
    return AIRCRAFT_PRESETS[AircraftType(aircraft_type)]
