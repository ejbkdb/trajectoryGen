"""Generic hypersonic glide and cruise vehicle definitions."""

import numpy as np

from .base import VehicleConfig, AeroTable, make_flat_aero_table


def _cav_h_aero_table() -> AeroTable:
    mach = np.asarray([5.0, 10.0, 15.0, 20.0, 25.0], dtype=float)
    alpha = np.asarray([0.0, 5.0, 10.0, 15.0, 20.0], dtype=float)
    cd_matrix = np.asarray(
        [
            [0.055, 0.060, 0.070, 0.085, 0.100],
            [0.060, 0.065, 0.075, 0.090, 0.105],
            [0.065, 0.070, 0.080, 0.095, 0.110],
            [0.070, 0.075, 0.085, 0.100, 0.115],
            [0.075, 0.080, 0.090, 0.105, 0.120],
        ],
        dtype=float,
    )
    cl_matrix = np.asarray(
        [
            [0.00, 0.10, 0.20, 0.28, 0.34],
            [0.00, 0.095, 0.19, 0.265, 0.325],
            [0.00, 0.090, 0.18, 0.250, 0.310],
            [0.00, 0.085, 0.17, 0.235, 0.295],
            [0.00, 0.080, 0.16, 0.220, 0.280],
        ],
        dtype=float,
    )
    return AeroTable(mach_breakpoints=mach, alpha_breakpoints=alpha, cd_matrix=cd_matrix, cl_matrix=cl_matrix)


GENERIC_HGV = VehicleConfig(
    name="GENERIC_HGV",
    mass_kg=1000.0,
    isp_s=(0.0,),
    propellant_mass_kg=(50.0,),
    ref_area_m2=0.35,
    length_m=5.5,
    diameter_m=1.1,
    aero_table=_cav_h_aero_table(),
    description="Generic CAV-H-class skip-glide vehicle with tabulated hypersonic lift and drag.",
)


GENERIC_HCM = VehicleConfig(
    name="GENERIC_HCM",
    mass_kg=1500.0,
    isp_s=(1200.0,),
    propellant_mass_kg=(600.0,),
    ref_area_m2=1.3,
    length_m=7.0,
    diameter_m=0.9,
    aero_table=make_flat_aero_table(cd=0.15, cl=0.30),
    description="Generic sustained-thrust hypersonic cruise vehicle.",
)
