"""Core physical models and coordinate transforms."""

from .atmosphere import (
    AtmosphereModel,
    CompositeAtmosphere,
    NRLMSISE00Atmosphere,
    STANDARD_ATMOSPHERE,
    USStd1976Atmosphere,
)
from .frames import (
    bearing_to_target,
    ecef_to_eci,
    ecef_to_ned_vector,
    ecef_to_geodetic,
    earth_rotation_velocity_ecef,
    eci_to_ecef,
    geodetic_to_ecef,
    gmst_angle,
    great_circle_distance,
    great_circle_interpolate,
    local_level_frame,
    ned_to_ecef_vector,
)
from .gravity import egm96_undulation, msl_to_ellipsoidal_height

__all__ = [
    "AtmosphereModel",
    "CompositeAtmosphere",
    "NRLMSISE00Atmosphere",
    "STANDARD_ATMOSPHERE",
    "USStd1976Atmosphere",
    "bearing_to_target",
    "ecef_to_eci",
    "ecef_to_ned_vector",
    "ecef_to_geodetic",
    "earth_rotation_velocity_ecef",
    "egm96_undulation",
    "eci_to_ecef",
    "geodetic_to_ecef",
    "gmst_angle",
    "great_circle_distance",
    "great_circle_interpolate",
    "local_level_frame",
    "msl_to_ellipsoidal_height",
    "ned_to_ecef_vector",
]
