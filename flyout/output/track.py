"""Truth-track output object."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from flyout.core.atmosphere import AtmosphereModel, STANDARD_ATMOSPHERE
from flyout.core.frames import ecef_to_geodetic, ecef_to_ned_vector, earth_rotation_velocity_ecef, geodetic_to_ecef


def _as_epoch_seconds(launch_time: str | None, elapsed_s: np.ndarray) -> np.ndarray:
    if launch_time is None:
        return elapsed_s.astype(float)
    timestamp = datetime.fromisoformat(launch_time.replace("Z", "+00:00")).astimezone(timezone.utc)
    return timestamp.timestamp() + elapsed_s.astype(float)


def _finite_difference(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2:
        return np.zeros_like(values)
    return np.gradient(values, grid, axis=0, edge_order=1)


def _utc_iso_from_epoch(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _wrap_heading_deg(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def _bearing_from_components(north_component: float, east_component: float) -> float:
    if abs(north_component) < 1e-9 and abs(east_component) < 1e-9:
        return float("nan")
    return _wrap_heading_deg(math.degrees(math.atan2(east_component, north_component)))


def _fill_nan_angles(angle_deg: np.ndarray, fallback_deg: np.ndarray | None = None) -> np.ndarray:
    filled = np.asarray(angle_deg, dtype=float)
    if filled.size == 0:
        return filled

    if fallback_deg is not None:
        fallback = np.asarray(fallback_deg, dtype=float)
        nan_mask = ~np.isfinite(filled)
        filled[nan_mask] = fallback[nan_mask]

    valid_indices = np.flatnonzero(np.isfinite(filled))
    if valid_indices.size == 0:
        return np.zeros_like(filled)

    first_valid = int(valid_indices[0])
    filled[:first_valid] = filled[first_valid]
    for index in range(first_valid + 1, filled.size):
        if not np.isfinite(filled[index]):
            filled[index] = filled[index - 1]
    return np.mod(filled, 360.0)


def _interp_columns(x_new: np.ndarray, x_old: np.ndarray, values: np.ndarray) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if values_array.ndim == 1:
        return np.interp(x_new, x_old, values_array)
    return np.column_stack([np.interp(x_new, x_old, values_array[:, axis]) for axis in range(values_array.shape[1])])


def _derive_motion_fields(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    ecef_m: np.ndarray,
    velocity_ecef_m_s: np.ndarray,
    atmosphere_model: AtmosphereModel | None = None,
    wind_ecef_m_s: np.ndarray | None = None,
    velocity_ned_m_s: np.ndarray | None = None,
    speed_ground_m_s: np.ndarray | None = None,
    speed_air_m_s: np.ndarray | None = None,
    heading_deg: np.ndarray | None = None,
    track_angle_deg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    atmosphere = atmosphere_model or STANDARD_ATMOSPHERE
    wind_ecef = np.zeros_like(ecef_m) if wind_ecef_m_s is None else np.asarray(wind_ecef_m_s, dtype=float)

    relative_velocity_ecef_m_s = velocity_ecef_m_s - np.asarray([earth_rotation_velocity_ecef(position) for position in ecef_m], dtype=float)
    if velocity_ned_m_s is None:
        velocity_ned = np.asarray(
            [
                ecef_to_ned_vector(relative_velocity, lat_value, lon_value)
                for relative_velocity, lat_value, lon_value in zip(relative_velocity_ecef_m_s, lat_deg, lon_deg)
            ],
            dtype=float,
        )
    else:
        velocity_ned = np.asarray(velocity_ned_m_s, dtype=float)

    wind_ned = np.asarray(
        [ecef_to_ned_vector(wind_row, lat_value, lon_value) for wind_row, lat_value, lon_value in zip(wind_ecef, lat_deg, lon_deg)],
        dtype=float,
    )
    air_velocity_ned = velocity_ned - wind_ned

    speed = np.linalg.norm(velocity_ecef_m_s, axis=1)
    speed_ground = (
        np.linalg.norm(velocity_ned[:, :2], axis=1)
        if speed_ground_m_s is None
        else np.asarray(speed_ground_m_s, dtype=float)
    )
    speed_air = (
        np.linalg.norm(air_velocity_ned, axis=1)
        if speed_air_m_s is None
        else np.asarray(speed_air_m_s, dtype=float)
    )

    derived_track_angle = np.asarray(
        [_bearing_from_components(north_component, east_component) for north_component, east_component in velocity_ned[:, :2]],
        dtype=float,
    )
    derived_heading = np.asarray(
        [_bearing_from_components(north_component, east_component) for north_component, east_component in air_velocity_ned[:, :2]],
        dtype=float,
    )

    track_angle = _fill_nan_angles(derived_track_angle if track_angle_deg is None else np.asarray(track_angle_deg, dtype=float))
    heading = _fill_nan_angles(derived_heading if heading_deg is None else np.asarray(heading_deg, dtype=float), fallback_deg=track_angle)
    mach = np.asarray(
        [
            atmosphere.mach(speed_air_value, alt_value, lat_deg=lat_value, lon_deg=lon_value)
            for speed_air_value, alt_value, lat_value, lon_value in zip(speed_air, alt_m, lat_deg, lon_deg)
        ],
        dtype=float,
    )

    return {
        "velocity_ned": velocity_ned,
        "speed": speed,
        "speed_ground": speed_ground,
        "speed_air": speed_air,
        "heading": heading,
        "track_angle": track_angle,
        "mach": mach,
        "wind_ecef": wind_ecef,
    }


@dataclass
class TruthTrack:
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    ecef: np.ndarray
    velocity_ecef: np.ndarray
    speed: np.ndarray
    mach: np.ndarray
    heading: np.ndarray
    phase: list[str]
    velocity_ned: np.ndarray
    speed_ground: np.ndarray
    speed_air: np.ndarray
    track_angle: np.ndarray
    wind_ecef: np.ndarray
    acceleration_ecef: np.ndarray | None = None
    launch_time: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.acceleration_ecef is None:
            self.acceleration_ecef = _finite_difference(self.velocity_ecef, self.time)
        else:
            self.acceleration_ecef = np.asarray(self.acceleration_ecef, dtype=float)
        lengths = {
            len(self.time),
            len(self.lat),
            len(self.lon),
            len(self.alt),
            len(self.ecef),
            len(self.velocity_ecef),
            len(self.speed),
            len(self.mach),
            len(self.heading),
            len(self.phase),
            len(self.velocity_ned),
            len(self.speed_ground),
            len(self.speed_air),
            len(self.track_angle),
            len(self.wind_ecef),
            len(self.acceleration_ecef),
        }
        if len(lengths) != 1:
            raise ValueError("All TruthTrack fields must have the same length")

    @classmethod
    def from_geodetic_series(
        cls,
        elapsed_s: Sequence[float],
        lat_deg: Sequence[float],
        lon_deg: Sequence[float],
        alt_m: Sequence[float],
        phase: Sequence[str],
        launch_time: str | None = None,
        atmosphere_model: AtmosphereModel | None = None,
    ) -> "TruthTrack":
        elapsed_s_array = np.asarray(elapsed_s, dtype=float)
        lat = np.asarray(lat_deg, dtype=float)
        lon = np.asarray(lon_deg, dtype=float)
        alt = np.asarray(alt_m, dtype=float)
        ecef = np.asarray([geodetic_to_ecef(lat_i, lon_i, alt_i) for lat_i, lon_i, alt_i in zip(lat, lon, alt)], dtype=float)
        velocity_ecef = _finite_difference(ecef, elapsed_s_array)
        derived = _derive_motion_fields(lat, lon, alt, ecef, velocity_ecef, atmosphere_model=atmosphere_model)
        time = _as_epoch_seconds(launch_time, elapsed_s_array)
        return cls(
            time=time,
            lat=lat,
            lon=lon,
            alt=alt,
            ecef=ecef,
            velocity_ecef=velocity_ecef,
            speed=derived["speed"],
            mach=derived["mach"],
            heading=derived["heading"],
            phase=list(phase),
            velocity_ned=derived["velocity_ned"],
            speed_ground=derived["speed_ground"],
            speed_air=derived["speed_air"],
            track_angle=derived["track_angle"],
            wind_ecef=derived["wind_ecef"],
            acceleration_ecef=_finite_difference(velocity_ecef, time),
            launch_time=launch_time,
        )

    @classmethod
    def from_state_time_series(
        cls,
        states_ecef,
        elapsed_s: Sequence[float] | None = None,
        phases: Sequence[str] | None = None,
        launch_time: str | None = None,
        atmosphere_model: AtmosphereModel | None = None,
    ) -> "TruthTrack":
        if elapsed_s is None and phases is None and hasattr(states_ecef, "elapsed_s"):
            series = states_ecef
            elapsed_s_array = np.asarray(series.elapsed_s, dtype=float)
            lat = np.asarray(series.lat_deg, dtype=float)
            lon = np.asarray(series.lon_deg, dtype=float)
            alt = np.asarray(series.alt_m, dtype=float)
            if getattr(series, "ecef_m", None) is None:
                ecef = np.asarray([geodetic_to_ecef(lat_i, lon_i, alt_i) for lat_i, lon_i, alt_i in zip(lat, lon, alt)], dtype=float)
            else:
                ecef = np.asarray(series.ecef_m, dtype=float)
            velocity_ecef = getattr(series, "velocity_ecef_m_s", None)
            if velocity_ecef is None:
                velocity_ecef = _finite_difference(ecef, elapsed_s_array)
            velocity_ecef = np.asarray(velocity_ecef, dtype=float)
            derived = _derive_motion_fields(
                lat,
                lon,
                alt,
                ecef,
                velocity_ecef,
                atmosphere_model=atmosphere_model,
                wind_ecef_m_s=getattr(series, "wind_ecef_m_s", None),
                velocity_ned_m_s=getattr(series, "velocity_ned_m_s", None),
                speed_ground_m_s=getattr(series, "speed_ground_m_s", None),
                speed_air_m_s=getattr(series, "speed_air_m_s", None),
                heading_deg=getattr(series, "heading_deg", None),
                track_angle_deg=getattr(series, "track_angle_deg", None),
            )
            return cls(
                time=_as_epoch_seconds(launch_time, elapsed_s_array),
                lat=lat,
                lon=lon,
                alt=alt,
                ecef=ecef,
                velocity_ecef=velocity_ecef,
                speed=derived["speed"],
                mach=derived["mach"],
                heading=derived["heading"],
                phase=list(series.phase),
                velocity_ned=derived["velocity_ned"],
                speed_ground=derived["speed_ground"],
                speed_air=derived["speed_air"],
                track_angle=derived["track_angle"],
                wind_ecef=derived["wind_ecef"],
                acceleration_ecef=getattr(series, "acceleration_ecef_m_s2", None),
                launch_time=launch_time,
            )

        ecef = np.asarray(list(states_ecef), dtype=float)
        lat_lon_alt = np.asarray([ecef_to_geodetic(row) for row in ecef], dtype=float)
        return cls.from_geodetic_series(
            elapsed_s=elapsed_s,
            lat_deg=lat_lon_alt[:, 0],
            lon_deg=lat_lon_alt[:, 1],
            alt_m=lat_lon_alt[:, 2],
            phase=phases,
            launch_time=launch_time,
            atmosphere_model=atmosphere_model,
        )

    def to_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError("pandas is not installed.") from exc

        return pd.DataFrame(
            {
                "time": self.time,
                "lat": self.lat,
                "lon": self.lon,
                "alt": self.alt,
                "x": self.ecef[:, 0],
                "y": self.ecef[:, 1],
                "z": self.ecef[:, 2],
                "vx": self.velocity_ecef[:, 0],
                "vy": self.velocity_ecef[:, 1],
                "vz": self.velocity_ecef[:, 2],
                "ax": self.acceleration_ecef[:, 0],
                "ay": self.acceleration_ecef[:, 1],
                "az": self.acceleration_ecef[:, 2],
                "vn": self.velocity_ned[:, 0],
                "ve": self.velocity_ned[:, 1],
                "vd": self.velocity_ned[:, 2],
                "wind_x": self.wind_ecef[:, 0],
                "wind_y": self.wind_ecef[:, 1],
                "wind_z": self.wind_ecef[:, 2],
                "speed": self.speed,
                "speed_ground": self.speed_ground,
                "speed_air": self.speed_air,
                "mach": self.mach,
                "heading": self.heading,
                "track_angle": self.track_angle,
                "phase": self.phase,
            }
        )

    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            metadata_payload = {
                "launch_time": self.launch_time,
                "metadata": self.metadata,
            }
            handle.write(f"# flyout_metadata={json.dumps(metadata_payload, sort_keys=True)}\n")
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "time",
                    "lat",
                    "lon",
                    "alt",
                    "x",
                    "y",
                    "z",
                    "vx",
                    "vy",
                    "vz",
                    "ax",
                    "ay",
                    "az",
                    "vn",
                    "ve",
                    "vd",
                    "wind_x",
                    "wind_y",
                    "wind_z",
                    "speed",
                    "speed_ground",
                    "speed_air",
                    "mach",
                    "heading",
                    "track_angle",
                    "phase",
                ]
            )
            for index in range(len(self.time)):
                writer.writerow(
                    [
                        self.time[index],
                        self.lat[index],
                        self.lon[index],
                        self.alt[index],
                        self.ecef[index, 0],
                        self.ecef[index, 1],
                        self.ecef[index, 2],
                        self.velocity_ecef[index, 0],
                        self.velocity_ecef[index, 1],
                        self.velocity_ecef[index, 2],
                        self.acceleration_ecef[index, 0],
                        self.acceleration_ecef[index, 1],
                        self.acceleration_ecef[index, 2],
                        self.velocity_ned[index, 0],
                        self.velocity_ned[index, 1],
                        self.velocity_ned[index, 2],
                        self.wind_ecef[index, 0],
                        self.wind_ecef[index, 1],
                        self.wind_ecef[index, 2],
                        self.speed[index],
                        self.speed_ground[index],
                        self.speed_air[index],
                        self.mach[index],
                        self.heading[index],
                        self.track_angle[index],
                        self.phase[index],
                    ]
                )

    @classmethod
    def from_csv(cls, path: str) -> "TruthTrack":
        with open(path, "r", newline="", encoding="utf-8") as handle:
            metadata = {}
            launch_time = None
            first_line = handle.readline()
            if first_line.startswith("# flyout_metadata="):
                payload = json.loads(first_line[len("# flyout_metadata=") :].strip())
                launch_time = payload.get("launch_time")
                metadata = payload.get("metadata", {})
            else:
                handle.seek(0)
            rows = list(csv.DictReader(handle))

        time = np.asarray([float(row["time"]) for row in rows], dtype=float)
        lat = np.asarray([float(row["lat"]) for row in rows], dtype=float)
        lon = np.asarray([float(row["lon"]) for row in rows], dtype=float)
        alt = np.asarray([float(row["alt"]) for row in rows], dtype=float)
        ecef = np.asarray([[float(row["x"]), float(row["y"]), float(row["z"])] for row in rows], dtype=float)
        velocity_ecef = np.asarray([[float(row["vx"]), float(row["vy"]), float(row["vz"])] for row in rows], dtype=float)
        phase = [row["phase"] for row in rows]

        if rows and {"vn", "ve", "vd", "wind_x", "wind_y", "wind_z", "speed_ground", "speed_air", "track_angle"} <= rows[0].keys():
            velocity_ned = np.asarray([[float(row["vn"]), float(row["ve"]), float(row["vd"])] for row in rows], dtype=float)
            wind_ecef = np.asarray([[float(row["wind_x"]), float(row["wind_y"]), float(row["wind_z"])] for row in rows], dtype=float)
            speed_ground = np.asarray([float(row["speed_ground"]) for row in rows], dtype=float)
            speed_air = np.asarray([float(row["speed_air"]) for row in rows], dtype=float)
            speed = np.asarray([float(row["speed"]) for row in rows], dtype=float)
            mach = np.asarray([float(row["mach"]) for row in rows], dtype=float)
            heading = np.asarray([float(row["heading"]) for row in rows], dtype=float)
            track_angle = np.asarray([float(row["track_angle"]) for row in rows], dtype=float)
            acceleration_ecef = np.asarray([[float(row["ax"]), float(row["ay"]), float(row["az"])] for row in rows], dtype=float)
        else:
            derived = _derive_motion_fields(lat, lon, alt, ecef, velocity_ecef)
            velocity_ned = derived["velocity_ned"]
            wind_ecef = derived["wind_ecef"]
            speed_ground = derived["speed_ground"]
            speed_air = derived["speed_air"]
            speed = derived["speed"]
            mach = derived["mach"]
            heading = derived["heading"]
            track_angle = derived["track_angle"]
            acceleration_ecef = _finite_difference(velocity_ecef, time)

        return cls(
            time=time,
            lat=lat,
            lon=lon,
            alt=alt,
            ecef=ecef,
            velocity_ecef=velocity_ecef,
            speed=speed,
            mach=mach,
            heading=heading,
            phase=phase,
            velocity_ned=velocity_ned,
            speed_ground=speed_ground,
            speed_air=speed_air,
            track_angle=track_angle,
            wind_ecef=wind_ecef,
            acceleration_ecef=acceleration_ecef,
            launch_time=launch_time,
            metadata=metadata,
        )

    def to_stonesoup(self):
        from .stonesoup import to_stonesoup_path

        return to_stonesoup_path(self)

    def visualize(self, **kwargs):
        from .visualize import plot_track

        return plot_track(self, **kwargs)

    def resample(self, dt: float) -> "TruthTrack":
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if len(self.time) < 2:
            return TruthTrack(
                time=np.copy(self.time),
                lat=np.copy(self.lat),
                lon=np.copy(self.lon),
                alt=np.copy(self.alt),
                ecef=np.copy(self.ecef),
                velocity_ecef=np.copy(self.velocity_ecef),
                speed=np.copy(self.speed),
                mach=np.copy(self.mach),
                heading=np.copy(self.heading),
                phase=list(self.phase),
                velocity_ned=np.copy(self.velocity_ned),
                speed_ground=np.copy(self.speed_ground),
                speed_air=np.copy(self.speed_air),
                track_angle=np.copy(self.track_angle),
                wind_ecef=np.copy(self.wind_ecef),
                acceleration_ecef=np.copy(self.acceleration_ecef),
                launch_time=self.launch_time,
                metadata=dict(self.metadata),
            )

        time_start = float(self.time[0])
        time_end = float(self.time[-1])
        steps = max(int(np.ceil((time_end - time_start) / dt)), 1)
        new_time = time_start + np.arange(steps + 1, dtype=float) * dt
        new_time[-1] = time_end

        phase_indices = np.searchsorted(self.time, new_time, side="right") - 1
        phase_indices = np.clip(phase_indices, 0, len(self.phase) - 1)
        phase = [self.phase[index] for index in phase_indices]

        return TruthTrack(
            time=np.copy(new_time),
            lat=_interp_columns(new_time, self.time, self.lat),
            lon=_interp_columns(new_time, self.time, self.lon),
            alt=_interp_columns(new_time, self.time, self.alt),
            ecef=_interp_columns(new_time, self.time, self.ecef),
            velocity_ecef=_interp_columns(new_time, self.time, self.velocity_ecef),
            speed=_interp_columns(new_time, self.time, self.speed),
            mach=_interp_columns(new_time, self.time, self.mach),
            heading=_interp_columns(new_time, self.time, self.heading),
            phase=phase,
            velocity_ned=_interp_columns(new_time, self.time, self.velocity_ned),
            speed_ground=_interp_columns(new_time, self.time, self.speed_ground),
            speed_air=_interp_columns(new_time, self.time, self.speed_air),
            track_angle=_interp_columns(new_time, self.time, self.track_angle),
            wind_ecef=_interp_columns(new_time, self.time, self.wind_ecef),
            acceleration_ecef=_interp_columns(new_time, self.time, self.acceleration_ecef),
            launch_time=self.launch_time if self.launch_time is not None else None,
            metadata=dict(self.metadata),
        )

    def add_noise(self, sigma_pos_m: float, sigma_vel_ms: float, seed: int | None = None) -> "TruthTrack":
        rng = np.random.default_rng(seed)
        ecef = self.ecef + rng.normal(scale=sigma_pos_m, size=self.ecef.shape)
        velocity = self.velocity_ecef + rng.normal(scale=sigma_vel_ms, size=self.velocity_ecef.shape)
        lat_lon_alt = np.asarray([ecef_to_geodetic(row) for row in ecef], dtype=float)
        derived = _derive_motion_fields(
            lat_lon_alt[:, 0],
            lat_lon_alt[:, 1],
            lat_lon_alt[:, 2],
            ecef,
            velocity,
            wind_ecef_m_s=self.wind_ecef,
        )
        return TruthTrack(
            time=np.copy(self.time),
            lat=lat_lon_alt[:, 0],
            lon=lat_lon_alt[:, 1],
            alt=lat_lon_alt[:, 2],
            ecef=ecef,
            velocity_ecef=velocity,
            speed=derived["speed"],
            mach=derived["mach"],
            heading=derived["heading"],
            phase=list(self.phase),
            velocity_ned=derived["velocity_ned"],
            speed_ground=derived["speed_ground"],
            speed_air=derived["speed_air"],
            track_angle=derived["track_angle"],
            wind_ecef=derived["wind_ecef"],
            acceleration_ecef=_finite_difference(velocity, self.time),
            launch_time=self.launch_time,
            metadata=dict(self.metadata),
        )
