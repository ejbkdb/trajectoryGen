"""ERA5/ECMWF wind stub reserved for future integration."""

from __future__ import annotations

from dataclasses import dataclass

from .wind_model import WindModel


@dataclass(frozen=True)
class ECMWFWind(WindModel):
    netcdf_path: str

    def get_wind_ned(self, lat_deg: float, lon_deg: float, alt_m: float, t_utc) -> tuple[float, float, float]:
        raise NotImplementedError("ECMWFWind is a stub in flyout 0.1. Supply a custom WindModel implementation instead.")
