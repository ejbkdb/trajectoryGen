"""Reentry phase helpers for MaRV-style cross-range deviations."""

from __future__ import annotations

import numpy as np

from flyout.vehicles.marv import MaRVManeuverSchedule


def marv_lateral_offsets(
    times_s: np.ndarray,
    total_time_s: float,
    schedule: MaRVManeuverSchedule | None,
    reentry_start_fraction: float = 0.72,
    max_crossrange_deg: float = 2.0,
) -> np.ndarray:
    if schedule is None or not schedule.waypoints:
        return np.zeros_like(times_s, dtype=float)
    start_time = reentry_start_fraction * total_time_s
    span = max(total_time_s - start_time, 1e-9)
    local = np.clip((times_s - start_time) / span, 0.0, 1.0)
    bank_angles = np.asarray([schedule.bank_angle_at(t) for t in times_s], dtype=float)
    bank_scale = np.clip(bank_angles / 60.0, -1.0, 1.0)
    if len(times_s) < 2:
        return np.zeros_like(times_s, dtype=float)

    dt_s = np.diff(times_s, prepend=times_s[0])
    response = np.cumsum(bank_scale * np.sin(np.pi * local) ** 1.2 * dt_s)
    response = response - np.linspace(0.0, float(response[-1]), len(response), dtype=float)
    peak = float(np.max(np.abs(response)))
    if peak <= 1e-9:
        return np.zeros_like(times_s, dtype=float)

    envelope = 0.25 + 0.75 * np.sin(np.pi * local) ** 0.9
    offsets_deg = max_crossrange_deg * envelope * response / peak
    offsets_deg = np.where(local > 0.0, offsets_deg, 0.0)
    offsets_deg[0] = 0.0
    return offsets_deg


def marv_altitude_offsets(
    times_s: np.ndarray,
    total_time_s: float,
    schedule: MaRVManeuverSchedule | None,
    reentry_start_fraction: float = 0.72,
    max_pullup_m: float = 12000.0,
) -> np.ndarray:
    if schedule is None or not schedule.alpha_waypoints:
        return np.zeros_like(times_s, dtype=float)
    start_time = reentry_start_fraction * total_time_s
    span = max(total_time_s - start_time, 1e-9)
    local = np.clip((times_s - start_time) / span, 0.0, 1.0)
    alpha_offsets_deg = np.asarray([schedule.alpha_offset_at(t) for t in times_s], dtype=float)
    positive_alpha = np.clip(alpha_offsets_deg / 7.0, 0.0, 1.0)
    negative_alpha = np.clip(-alpha_offsets_deg / 5.0, 0.0, 1.0)
    pullup_window = np.sin(np.pi * np.clip((local - 0.05) / 0.6, 0.0, 1.0)) ** 1.1
    commit_window = np.sin(np.pi * np.clip((local - 0.45) / 0.55, 0.0, 1.0)) ** 1.2
    offsets_m = max_pullup_m * (pullup_window * positive_alpha - 0.55 * commit_window * negative_alpha)
    offsets_m = np.where(local > 0.0, offsets_m, 0.0)
    offsets_m[0] = 0.0
    offsets_m[-1] = 0.0
    return offsets_m
