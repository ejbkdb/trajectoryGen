"""Generic maneuvering reentry vehicle definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np

from .base import VehicleConfig, make_flat_aero_table


@dataclass(frozen=True)
class MaRVManeuverSchedule:
    waypoints: Sequence[Tuple[float, float]] = field(default_factory=tuple)
    alpha_waypoints: Sequence[Tuple[float, float]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        normalized_bank = tuple((float(time_s), float(bank_deg)) for time_s, bank_deg in self.waypoints)
        normalized_alpha = tuple((float(time_s), float(alpha_deg)) for time_s, alpha_deg in self.alpha_waypoints)
        if any(normalized_bank[index][0] > normalized_bank[index + 1][0] for index in range(len(normalized_bank) - 1)):
            raise ValueError("MaRVManeuverSchedule waypoints must be sorted by time")
        if any(normalized_alpha[index][0] > normalized_alpha[index + 1][0] for index in range(len(normalized_alpha) - 1)):
            raise ValueError("MaRVManeuverSchedule alpha_waypoints must be sorted by time")
        object.__setattr__(self, "waypoints", normalized_bank)
        object.__setattr__(self, "alpha_waypoints", normalized_alpha)

    @staticmethod
    def _interpolate_waypoints(waypoints: Sequence[Tuple[float, float]], time_s: float) -> float:
        if not waypoints:
            return 0.0
        times = np.asarray([item[0] for item in waypoints], dtype=float)
        values = np.asarray([item[1] for item in waypoints], dtype=float)
        return float(np.interp(time_s, times, values, left=values[0], right=values[-1]))

    def bank_angle_at(self, time_s: float) -> float:
        return self._interpolate_waypoints(self.waypoints, time_s)

    def alpha_offset_at(self, time_s: float) -> float:
        return self._interpolate_waypoints(self.alpha_waypoints, time_s)

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.waypoints:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        times = np.asarray([item[0] for item in self.waypoints], dtype=float)
        angles = np.asarray([item[1] for item in self.waypoints], dtype=float)
        return times, angles

    def alpha_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.alpha_waypoints:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        times = np.asarray([item[0] for item in self.alpha_waypoints], dtype=float)
        offsets = np.asarray([item[1] for item in self.alpha_waypoints], dtype=float)
        return times, offsets

    @property
    def duration_s(self) -> float:
        if not self.waypoints and not self.alpha_waypoints:
            return 0.0
        start_time_s = min(
            self.waypoints[0][0] if self.waypoints else float("inf"),
            self.alpha_waypoints[0][0] if self.alpha_waypoints else float("inf"),
        )
        end_time_s = max(
            self.waypoints[-1][0] if self.waypoints else float("-inf"),
            self.alpha_waypoints[-1][0] if self.alpha_waypoints else float("-inf"),
        )
        return float(end_time_s - start_time_s)


GENERIC_MARV = VehicleConfig(
    name="GENERIC_MARV",
    mass_kg=500.0,
    isp_s=(0.0,),
    propellant_mass_kg=(100.0,),
    ref_area_m2=0.32,
    length_m=2.4,
    diameter_m=0.7,
    aero_table=make_flat_aero_table(cd=0.32, cl=0.08),
    description="Generic biconic maneuvering reentry body with programmed bank-angle schedule.",
)
