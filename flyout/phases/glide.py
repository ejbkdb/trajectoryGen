"""Glide and cruise altitude approximations."""

from __future__ import annotations

import numpy as np


def skip_glide_altitude_profile(
    fractions: np.ndarray,
    insertion_alt_m: float = 80000.0,
    terminal_alt_m: float = 0.0,
    skip_count: int = 2,
) -> np.ndarray:
    baseline = insertion_alt_m * (1.0 - fractions) ** 1.2 + terminal_alt_m * fractions
    skips = 0.18 * insertion_alt_m * np.sin(skip_count * np.pi * fractions) ** 2 * (1.0 - fractions)
    return np.maximum(baseline + skips, 0.0)


def hcm_altitude_profile(
    fractions: np.ndarray,
    cruise_alt_m: float = 25000.0,
    terminal_alt_m: float = 0.0,
    terminal_start: float = 0.90,
) -> np.ndarray:
    altitude = np.full_like(fractions, cruise_alt_m, dtype=float)
    terminal_alt_m = float(max(terminal_alt_m, 0.0))
    if terminal_alt_m >= 0.95 * float(cruise_alt_m):
        return altitude
    terminal = fractions >= terminal_start
    if np.any(terminal):
        local = (fractions[terminal] - terminal_start) / max(1.0 - terminal_start, 1e-9)
        altitude[terminal] = cruise_alt_m + (terminal_alt_m - cruise_alt_m) * local
    return altitude
