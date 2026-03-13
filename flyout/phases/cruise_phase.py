"""Simple climb, cruise, descent, and holding helpers for CVT propagation."""

from __future__ import annotations

import math

from flyout.core.constants import G0_M_S2


def target_tas_for_phase(cruise_speed_ms: float, phase: str, climb_speed_factor: float = 0.90, descent_speed_factor: float = 0.82) -> float:
    if phase == "climb":
        return float(cruise_speed_ms * climb_speed_factor)
    if phase == "descent":
        return float(cruise_speed_ms * descent_speed_factor)
    return float(cruise_speed_ms)


def required_descent_distance_m(altitude_delta_m: float, speed_ground_ms: float, descent_rate_ms: float) -> float:
    if altitude_delta_m <= 0.0:
        return 0.0
    descent_time_s = altitude_delta_m / max(descent_rate_ms, 1e-9)
    return float(max(speed_ground_ms, 1.0) * descent_time_s)


def holding_turn_rate_rad_s(speed_ground_ms: float, bank_angle_deg: float = 3.0) -> float:
    return float(G0_M_S2 * math.tan(math.radians(bank_angle_deg)) / max(speed_ground_ms, 1e-9))
