"""Simple deterministic wind models."""

from __future__ import annotations

from dataclasses import dataclass

from .wind_model import WindModel


@dataclass(frozen=True)
class WindConfig:
    """Horizontal wind components where u is eastward and v is northward."""

    u_ms: float = 0.0
    v_ms: float = 0.0
    w_ms: float = 0.0

    @property
    def east_ms(self) -> float:
        return float(self.u_ms)

    @property
    def north_ms(self) -> float:
        return float(self.v_ms)

    @property
    def down_ms(self) -> float:
        return float(-self.w_ms)


@dataclass(frozen=True)
class ZeroWind(WindModel):
    def get_wind_ned(self, lat_deg: float, lon_deg: float, alt_m: float, t_utc) -> tuple[float, float, float]:
        return 0.0, 0.0, 0.0


@dataclass(frozen=True)
class ConstantWind(WindModel):
    north_ms: float = 0.0
    east_ms: float = 0.0
    down_ms: float = 0.0

    @classmethod
    def from_config(cls, config: WindConfig | None) -> "ConstantWind":
        if config is None:
            return cls()
        return cls(north_ms=config.north_ms, east_ms=config.east_ms, down_ms=config.down_ms)

    def get_wind_ned(self, lat_deg: float, lon_deg: float, alt_m: float, t_utc) -> tuple[float, float, float]:
        return float(self.north_ms), float(self.east_ms), float(self.down_ms)
