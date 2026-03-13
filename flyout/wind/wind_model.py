"""Wind-model interfaces used by the CVT propagator."""

from __future__ import annotations

from abc import ABC, abstractmethod


class WindModel(ABC):
    @abstractmethod
    def get_wind_ned(self, lat_deg: float, lon_deg: float, alt_m: float, t_utc) -> tuple[float, float, float]:
        raise NotImplementedError
