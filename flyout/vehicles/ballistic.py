"""Generic ballistic missile reference configuration."""

from .base import VehicleConfig, make_flat_aero_table


GENERIC_ICBM = VehicleConfig(
    name="GENERIC_ICBM",
    mass_kg=40000.0,
    isp_s=(250.0, 285.0, 300.0),
    propellant_mass_kg=(18000.0, 9000.0, 6000.0),
    ref_area_m2=1.8,
    length_m=18.0,
    diameter_m=1.5,
    aero_table=make_flat_aero_table(cd=0.22, cl=0.0),
    description="Generic three-stage ballistic vehicle for deterministic fallback trajectories.",
)
