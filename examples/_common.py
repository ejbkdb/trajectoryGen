"""Shared helpers for the runnable example scripts."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from flyout.core.frames import great_circle_distance
from flyout.output.track import TruthTrack


def example_output_dir(example_name: str, output_dir: str | Path | None = None) -> Path:
    if output_dir is None:
        root = Path(__file__).resolve().parent / "output" / example_name
    else:
        root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def quiet_backend_call(func, *args, **kwargs):
    capture = StringIO()
    try:
        with redirect_stdout(capture), redirect_stderr(capture):
            return func(*args, **kwargs)
    except Exception:
        transcript = capture.getvalue().strip()
        if transcript:
            print(transcript[-4000:], file=sys.stderr)
        raise


def write_track_csv_and_globe(
    track: TruthTrack,
    stem: str,
    output_dir: str | Path,
    altitude_exaggeration: float = 0.02,
    color_by: str = "phase",
) -> tuple[Path, Path]:
    destination = Path(output_dir)
    csv_path = destination / f"{stem}.csv"
    html_path = destination / f"{stem}.html"
    track.to_csv(str(csv_path))
    track.visualize(altitude_exaggeration=altitude_exaggeration, color_by=color_by).write_html(str(html_path))
    return csv_path, html_path


def save_figure_html(figure, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(destination))
    return destination


def downrange_km(track: TruthTrack) -> np.ndarray:
    return np.asarray(
        [great_circle_distance(float(track.lat[0]), float(track.lon[0]), float(lat), float(lon)) / 1000.0 for lat, lon in zip(track.lat, track.lon)],
        dtype=float,
    )


def advance_launch_time(launch_time: str, offset_s: float) -> str:
    timestamp = datetime.fromisoformat(launch_time.replace("Z", "+00:00")).astimezone(timezone.utc)
    return (timestamp + timedelta(seconds=float(offset_s))).isoformat().replace("+00:00", "Z")


def stitch_tracks(tracks: Sequence[TruthTrack]) -> TruthTrack:
    if not tracks:
        raise ValueError("At least one track is required")

    arrays = {
        "time": [],
        "lat": [],
        "lon": [],
        "alt": [],
        "ecef": [],
        "velocity_ecef": [],
        "acceleration_ecef": [],
        "velocity_ned": [],
        "wind_ecef": [],
        "speed": [],
        "speed_ground": [],
        "speed_air": [],
        "mach": [],
        "heading": [],
        "track_angle": [],
        "phase": [],
    }

    for index, track in enumerate(tracks):
        start = 0 if index == 0 else 1
        arrays["time"].append(np.asarray(track.time[start:], dtype=float))
        arrays["lat"].append(np.asarray(track.lat[start:], dtype=float))
        arrays["lon"].append(np.asarray(track.lon[start:], dtype=float))
        arrays["alt"].append(np.asarray(track.alt[start:], dtype=float))
        arrays["ecef"].append(np.asarray(track.ecef[start:], dtype=float))
        arrays["velocity_ecef"].append(np.asarray(track.velocity_ecef[start:], dtype=float))
        arrays["acceleration_ecef"].append(np.asarray(track.acceleration_ecef[start:], dtype=float))
        arrays["velocity_ned"].append(np.asarray(track.velocity_ned[start:], dtype=float))
        arrays["wind_ecef"].append(np.asarray(track.wind_ecef[start:], dtype=float))
        arrays["speed"].append(np.asarray(track.speed[start:], dtype=float))
        arrays["speed_ground"].append(np.asarray(track.speed_ground[start:], dtype=float))
        arrays["speed_air"].append(np.asarray(track.speed_air[start:], dtype=float))
        arrays["mach"].append(np.asarray(track.mach[start:], dtype=float))
        arrays["heading"].append(np.asarray(track.heading[start:], dtype=float))
        arrays["track_angle"].append(np.asarray(track.track_angle[start:], dtype=float))
        arrays["phase"].extend(track.phase[start:])

    return TruthTrack(
        time=np.concatenate(arrays["time"]),
        lat=np.concatenate(arrays["lat"]),
        lon=np.concatenate(arrays["lon"]),
        alt=np.concatenate(arrays["alt"]),
        ecef=np.concatenate(arrays["ecef"]),
        velocity_ecef=np.concatenate(arrays["velocity_ecef"]),
        acceleration_ecef=np.concatenate(arrays["acceleration_ecef"]),
        velocity_ned=np.concatenate(arrays["velocity_ned"]),
        wind_ecef=np.concatenate(arrays["wind_ecef"]),
        speed=np.concatenate(arrays["speed"]),
        speed_ground=np.concatenate(arrays["speed_ground"]),
        speed_air=np.concatenate(arrays["speed_air"]),
        mach=np.concatenate(arrays["mach"]),
        heading=np.concatenate(arrays["heading"]),
        track_angle=np.concatenate(arrays["track_angle"]),
        phase=list(arrays["phase"]),
        launch_time=tracks[0].launch_time,
        metadata=dict(tracks[0].metadata),
    )


def ground_track_figure(
    named_tracks: Sequence[tuple[str, TruthTrack]],
    title: str,
    waypoints: Sequence[tuple[str, float, float]] | None = None,
):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required to render the example figures.") from exc

    figure = go.Figure()
    palette = ("#d62828", "#1d3557", "#2a9d8f", "#6d597a", "#f77f00")
    for index, (name, track) in enumerate(named_tracks):
        figure.add_trace(
            go.Scattergeo(
                lat=track.lat,
                lon=track.lon,
                mode="lines",
                line={"width": 3, "color": palette[index % len(palette)]},
                name=name,
            )
        )

    markers = []
    if named_tracks:
        first_track = named_tracks[0][1]
        markers.extend(
            [
                ("origin", float(first_track.lat[0]), float(first_track.lon[0])),
                ("target", float(first_track.lat[-1]), float(first_track.lon[-1])),
            ]
        )
    if waypoints:
        markers.extend(list(waypoints))

    if markers:
        figure.add_trace(
            go.Scattergeo(
                lat=[item[1] for item in markers],
                lon=[item[2] for item in markers],
                text=[item[0] for item in markers],
                mode="markers+text",
                textposition="top center",
                marker={"size": 8, "color": "#111111"},
                name="markers",
            )
        )

    figure.update_layout(
        title=title,
        geo={
            "projection_type": "natural earth",
            "showland": True,
            "landcolor": "#e9edc9",
            "showocean": True,
            "oceancolor": "#dceaf7",
            "showcoastlines": True,
        },
        legend={"orientation": "h"},
    )
    return figure


def altitude_profile_figure(track: TruthTrack, title: str):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required to render the example figures.") from exc

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=downrange_km(track),
            y=np.asarray(track.alt, dtype=float) / 1000.0,
            mode="lines",
            line={"width": 3, "color": "#2a9d8f"},
            name="altitude",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Downrange (km)",
        yaxis_title="Altitude (km)",
        template="plotly_white",
    )
    return figure
