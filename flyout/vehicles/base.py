"""Vehicle and aerodynamic parameter data structures."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True)
class AeroTable:
    mach_breakpoints: Sequence[float]
    alpha_breakpoints: Sequence[float]
    cd_matrix: Sequence[Sequence[float]]
    cl_matrix: Sequence[Sequence[float]]
    _cd_interp: RegularGridInterpolator = field(init=False, repr=False)
    _cl_interp: RegularGridInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mach = np.asarray(self.mach_breakpoints, dtype=float)
        alpha = np.asarray(self.alpha_breakpoints, dtype=float)
        cd = np.asarray(self.cd_matrix, dtype=float)
        cl = np.asarray(self.cl_matrix, dtype=float)
        if cd.shape != (mach.size, alpha.size):
            raise ValueError("cd_matrix must have shape (len(mach_breakpoints), len(alpha_breakpoints))")
        if cl.shape != (mach.size, alpha.size):
            raise ValueError("cl_matrix must have shape (len(mach_breakpoints), len(alpha_breakpoints))")
        object.__setattr__(self, "mach_breakpoints", mach)
        object.__setattr__(self, "alpha_breakpoints", alpha)
        object.__setattr__(self, "cd_matrix", cd)
        object.__setattr__(self, "cl_matrix", cl)
        object.__setattr__(
            self,
            "_cd_interp",
            RegularGridInterpolator((mach, alpha), cd, bounds_error=False, fill_value=None),
        )
        object.__setattr__(
            self,
            "_cl_interp",
            RegularGridInterpolator((mach, alpha), cl, bounds_error=False, fill_value=None),
        )

    def cd(self, mach: float, alpha_deg: float) -> float:
        return float(self._cd_interp((mach, alpha_deg)))

    def cl(self, mach: float, alpha_deg: float) -> float:
        return float(self._cl_interp((mach, alpha_deg)))


@dataclass(frozen=True)
class VehicleConfig:
    name: str
    mass_kg: float
    isp_s: Sequence[float]
    propellant_mass_kg: Sequence[float]
    ref_area_m2: float
    length_m: float
    diameter_m: float
    aero_table: AeroTable
    description: str = ""

    def __post_init__(self) -> None:
        isp_s = tuple(float(value) for value in self.isp_s)
        propellant = tuple(float(value) for value in self.propellant_mass_kg)
        if len(isp_s) != len(propellant):
            raise ValueError("isp_s and propellant_mass_kg must have matching lengths")
        if self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be positive")
        if sum(propellant) >= self.mass_kg:
            raise ValueError("propellant mass must be less than total mass")
        object.__setattr__(self, "isp_s", isp_s)
        object.__setattr__(self, "propellant_mass_kg", propellant)

    @property
    def n_stages(self) -> int:
        return len(self.isp_s)

    @property
    def dry_mass_kg(self) -> float:
        return self.mass_kg - float(sum(self.propellant_mass_kg))

    def with_overrides(self, **overrides) -> "VehicleConfig":
        updated = dict(overrides)
        drag_coefficient = updated.pop("drag_coefficient", None)
        lift_coefficient = updated.pop("lift_coefficient", None)
        if drag_coefficient is not None or lift_coefficient is not None:
            updated["aero_table"] = make_flat_aero_table(
                cd=float(drag_coefficient if drag_coefficient is not None else self.aero_table.cd(0.0, 0.0)),
                cl=float(lift_coefficient if lift_coefficient is not None else self.aero_table.cl(0.0, 0.0)),
                mach_breakpoints=self.aero_table.mach_breakpoints,
                alpha_breakpoints=self.aero_table.alpha_breakpoints,
            )
        return replace(self, **updated)


def make_flat_aero_table(cd: float, cl: float = 0.0, mach_breakpoints: Iterable[float] | None = None, alpha_breakpoints: Iterable[float] | None = None) -> AeroTable:
    mach_source = [0.0, 5.0, 10.0, 20.0] if mach_breakpoints is None else list(mach_breakpoints)
    alpha_source = [0.0, 10.0, 20.0, 30.0] if alpha_breakpoints is None else list(alpha_breakpoints)
    mach = np.asarray(mach_source, dtype=float)
    alpha = np.asarray(alpha_source, dtype=float)
    cd_matrix = np.full((mach.size, alpha.size), float(cd), dtype=float)
    cl_matrix = np.full((mach.size, alpha.size), float(cl), dtype=float)
    return AeroTable(mach_breakpoints=mach, alpha_breakpoints=alpha, cd_matrix=cd_matrix, cl_matrix=cl_matrix)
