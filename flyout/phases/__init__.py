"""Phase helper functions used by the simplified fallback propagators."""

from .boost import boost_altitude_profile, build_boost_segment, smoothstep
from .cruise_phase import holding_turn_rate_rad_s, required_descent_distance_m, target_tas_for_phase
from .glide import hcm_altitude_profile, skip_glide_altitude_profile
from .midcourse import ballistic_dynamics_eci, ballistic_drag_acceleration_ecef, propagate_midcourse_segment
from .reentry import marv_lateral_offsets

__all__ = [
    "ballistic_drag_acceleration_ecef",
    "ballistic_dynamics_eci",
    "boost_altitude_profile",
    "build_boost_segment",
    "hcm_altitude_profile",
    "holding_turn_rate_rad_s",
    "marv_lateral_offsets",
    "propagate_midcourse_segment",
    "required_descent_distance_m",
    "skip_glide_altitude_profile",
    "smoothstep",
    "target_tas_for_phase",
]
