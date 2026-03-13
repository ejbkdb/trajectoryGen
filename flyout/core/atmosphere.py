"""Atmosphere model wrappers used by the simplified fallback propagators."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Iterable

import numpy as np

from .constants import (
    G0_M_S2,
    GAMMA_AIR,
    R_AIR_J_KG_K,
    SEA_LEVEL_DENSITY_KG_M3,
    SEA_LEVEL_PRESSURE_PA,
    SEA_LEVEL_TEMPERATURE_K,
)


_STD_BASE_ALT_M = np.array([0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0], dtype=float)
_STD_BASE_TEMP_K = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946], dtype=float)
_STD_LAPSE_K_M = np.array([-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020], dtype=float)


def _base_pressures() -> np.ndarray:
    pressures = [SEA_LEVEL_PRESSURE_PA]
    for index, lapse_rate in enumerate(_STD_LAPSE_K_M):
        h0 = _STD_BASE_ALT_M[index]
        h1 = _STD_BASE_ALT_M[index + 1]
        t0 = _STD_BASE_TEMP_K[index]
        p0 = pressures[index]
        if abs(lapse_rate) < 1e-12:
            p1 = p0 * math.exp(-G0_M_S2 * (h1 - h0) / (R_AIR_J_KG_K * t0))
        else:
            t1 = t0 + lapse_rate * (h1 - h0)
            exponent = -G0_M_S2 / (lapse_rate * R_AIR_J_KG_K)
            p1 = p0 * (t1 / t0) ** exponent
        pressures.append(p1)
    return np.asarray(pressures, dtype=float)


_STD_BASE_PRESSURE_PA = _base_pressures()

_THERMO_ANCHOR_ALT_KM = np.array([86.0, 100.0, 150.0, 200.0, 400.0, 1000.0, 2000.0], dtype=float)
_THERMO_ANCHOR_RHO = np.array([6.957e-6, 5.60e-7, 2.0e-9, 2.8e-10, 4.0e-12, 1.0e-15, 1.0e-17], dtype=float)
_THERMO_ANCHOR_TEMP_K = np.array([186.9, 195.0, 350.0, 700.0, 900.0, 1000.0, 1000.0], dtype=float)


class AtmosphereModel(ABC):
    @abstractmethod
    def get_density(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_temperature(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        raise NotImplementedError

    def get_speed_of_sound(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        temperature = self.get_temperature(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)
        return math.sqrt(GAMMA_AIR * R_AIR_J_KG_K * temperature)

    def mach(self, velocity_ms: float, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        speed_of_sound = self.get_speed_of_sound(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)
        return float(velocity_ms / max(speed_of_sound, 1e-9))

    def q_bar(self, velocity_ms: float, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        density = self.get_density(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)
        return 0.5 * density * velocity_ms * velocity_ms


class USStd1976Atmosphere(AtmosphereModel):
    """Simple COESA-1976 implementation for 0-86 km."""

    def _layer_index(self, alt_m: float) -> int:
        altitude = float(np.clip(alt_m, _STD_BASE_ALT_M[0], _STD_BASE_ALT_M[-1]))
        return int(np.searchsorted(_STD_BASE_ALT_M, altitude, side="right") - 1)

    def get_temperature(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        altitude = float(np.clip(alt_m, _STD_BASE_ALT_M[0], _STD_BASE_ALT_M[-1]))
        index = self._layer_index(altitude)
        if index == len(_STD_LAPSE_K_M):
            return float(_STD_BASE_TEMP_K[-1])
        return float(_STD_BASE_TEMP_K[index] + _STD_LAPSE_K_M[index] * (altitude - _STD_BASE_ALT_M[index]))

    def get_density(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        altitude = float(np.clip(alt_m, _STD_BASE_ALT_M[0], _STD_BASE_ALT_M[-1]))
        index = self._layer_index(altitude)
        if index == len(_STD_LAPSE_K_M):
            temperature = _STD_BASE_TEMP_K[-1]
            pressure = _STD_BASE_PRESSURE_PA[-1]
        else:
            h0 = _STD_BASE_ALT_M[index]
            t0 = _STD_BASE_TEMP_K[index]
            p0 = _STD_BASE_PRESSURE_PA[index]
            lapse_rate = _STD_LAPSE_K_M[index]
            if abs(lapse_rate) < 1e-12:
                temperature = t0
                pressure = p0 * math.exp(-G0_M_S2 * (altitude - h0) / (R_AIR_J_KG_K * temperature))
            else:
                temperature = t0 + lapse_rate * (altitude - h0)
                exponent = -G0_M_S2 / (lapse_rate * R_AIR_J_KG_K)
                pressure = p0 * (temperature / t0) ** exponent
        return float(pressure / (R_AIR_J_KG_K * temperature))


class NRLMSISE00Atmosphere(AtmosphereModel):
    """Log-linear thermosphere approximation used when pyatmos is unavailable."""

    def __init__(self) -> None:
        self._lower = USStd1976Atmosphere()

    def get_temperature(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        if alt_m <= 86000.0:
            return self._lower.get_temperature(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)
        return float(np.interp(alt_m / 1000.0, _THERMO_ANCHOR_ALT_KM, _THERMO_ANCHOR_TEMP_K))

    def get_density(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        if alt_m <= 86000.0:
            return self._lower.get_density(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)
        log_density = np.interp(alt_m / 1000.0, _THERMO_ANCHOR_ALT_KM, np.log(_THERMO_ANCHOR_RHO))
        return float(np.exp(log_density))


class CompositeAtmosphere(AtmosphereModel):
    """Blend lower and upper atmosphere models with a fixed switchover altitude."""

    def __init__(self, lower: AtmosphereModel | None = None, upper: AtmosphereModel | None = None, transition_alt_m: float = 86000.0) -> None:
        self.lower = lower or USStd1976Atmosphere()
        self.upper = upper or NRLMSISE00Atmosphere()
        self.transition_alt_m = transition_alt_m

    def _select(self, alt_m: float) -> AtmosphereModel:
        if alt_m <= self.transition_alt_m:
            return self.lower
        return self.upper

    def get_temperature(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        return self._select(alt_m).get_temperature(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)

    def get_density(self, alt_m: float, lat_deg: float = 0.0, lon_deg: float = 0.0, t_utc=None) -> float:
        return self._select(alt_m).get_density(alt_m, lat_deg=lat_deg, lon_deg=lon_deg, t_utc=t_utc)


STANDARD_ATMOSPHERE = CompositeAtmosphere()


def density_profile(model: AtmosphereModel, altitudes_m: Iterable[float]) -> np.ndarray:
    return np.asarray([model.get_density(alt) for alt in altitudes_m], dtype=float)


def sea_level_density() -> float:
    return SEA_LEVEL_DENSITY_KG_M3
