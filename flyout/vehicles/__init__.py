"""Vehicle configuration models."""

from .aircraft import AIRCRAFT_PRESETS, AircraftConfig, AircraftType, HoldingPattern, aircraft_config_for_type
from .ballistic import GENERIC_ICBM
from .base import AeroTable, VehicleConfig, make_flat_aero_table
from .hypersonic import GENERIC_HCM, GENERIC_HGV
from .marv import GENERIC_MARV, MaRVManeuverSchedule

__all__ = [
    "AeroTable",
    "AIRCRAFT_PRESETS",
    "AircraftConfig",
    "AircraftType",
    "GENERIC_HCM",
    "GENERIC_HGV",
    "GENERIC_ICBM",
    "GENERIC_MARV",
    "HoldingPattern",
    "MaRVManeuverSchedule",
    "VehicleConfig",
    "aircraft_config_for_type",
    "make_flat_aero_table",
]
