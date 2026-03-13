"""CVT example: smooth maneuvering constant-velocity target with clean ECEF kinematics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from flyout import AircraftType, TrajectoryConfig, VehicleType, generate_trajectory

from _common import example_output_dir, quiet_backend_call, save_figure_html, write_track_csv_and_globe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory where the CSV and HTML artifacts will be written.")
    return parser.parse_args()


def speed_profile_figure(track, title: str):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required to render the example figures.") from exc

    elapsed_hours = (np.asarray(track.time, dtype=float) - float(track.time[0])) / 3600.0
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=elapsed_hours,
            y=track.speed_air,
            mode="lines",
            line={"width": 3, "color": "#1d3557"},
            name="true airspeed",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=elapsed_hours,
            y=track.speed_ground,
            mode="lines",
            line={"width": 3, "color": "#d62828"},
            name="groundspeed",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Elapsed time (hours)",
        yaxis_title="Speed (m/s)",
        template="plotly_white",
    )
    return figure


def ecef_kinematics_figure(track, title: str):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required to render the example figures.") from exc

    elapsed_hours = (np.asarray(track.time, dtype=float) - float(track.time[0])) / 3600.0
    figure = make_subplots(
        rows=3,
        cols=3,
        shared_xaxes=True,
        subplot_titles=(
            "x (ECEF m)",
            "y (ECEF m)",
            "z (ECEF m)",
            "vx (m/s)",
            "vy (m/s)",
            "vz (m/s)",
            "ax (m/s²)",
            "ay (m/s²)",
            "az (m/s²)",
        ),
    )

    series = (
        track.ecef[:, 0],
        track.ecef[:, 1],
        track.ecef[:, 2],
        track.velocity_ecef[:, 0],
        track.velocity_ecef[:, 1],
        track.velocity_ecef[:, 2],
        track.acceleration_ecef[:, 0],
        track.acceleration_ecef[:, 1],
        track.acceleration_ecef[:, 2],
    )
    colors = ("#1d3557", "#457b9d", "#2a9d8f", "#d62828", "#f77f00", "#6a4c93", "#264653", "#8d99ae", "#e76f51")
    for index, values in enumerate(series):
        row = index // 3 + 1
        col = index % 3 + 1
        figure.add_trace(
            go.Scatter(
                x=elapsed_hours,
                y=values,
                mode="lines",
                line={"width": 2, "color": colors[index]},
                showlegend=False,
            ),
            row=row,
            col=col,
        )

    figure.update_layout(
        title=title,
        template="plotly_white",
        height=900,
    )
    figure.update_xaxes(title_text="Elapsed time (hours)", row=3, col=1)
    figure.update_xaxes(title_text="Elapsed time (hours)", row=3, col=2)
    figure.update_xaxes(title_text="Elapsed time (hours)", row=3, col=3)
    return figure


def main(output_dir: str | Path | None = None) -> None:
    artifacts_dir = example_output_dir("cvt_example", output_dir)

    track = quiet_backend_call(
        generate_trajectory,
        TrajectoryConfig(
            vehicle_type=VehicleType.CVT,  # Select the rotating-Earth constant-velocity target backend.
            aircraft_type=AircraftType.COMMERCIAL_JET,  # Moderate-speed target keeps the maneuver smooth and bounded.
            origin=(35.0, -120.0, 10700.0),  # Start directly at the constant-altitude operating level.
            target=(36.2, -117.8, 10700.0),  # Final point after the smooth maneuvering route.
            launch_time="2026-03-12T00:00:00Z",  # UTC epoch anchors the Earth-rotation term in velocity_ecef.
            dt=10.0,  # Fixed cadence for tracker-facing state vectors.
            cruise_alt_m=10700.0,  # Constant target altitude.
            waypoints=(
                (35.4, -119.6, 10700.0),
                (35.8, -118.9, 10700.0),
                (36.0, -118.3, 10700.0),
            ),  # These waypoints define the smooth spline-shaped maneuver.
        ),
    )

    csv_path, globe_path = write_track_csv_and_globe(track, "cvt_track", artifacts_dir, altitude_exaggeration=0.0)
    speed_path = save_figure_html(
        speed_profile_figure(track, title="CVT airspeed and groundspeed profile"),
        artifacts_dir / "cvt_speed_profile.html",
    )
    kinematics_path = save_figure_html(
        ecef_kinematics_figure(track, title="CVT ECEF position, velocity, and acceleration"),
        artifacts_dir / "cvt_ecef_kinematics.html",
    )

    print(f"backend={track.metadata.get('backend')}")
    print(f"samples={len(track.time)}")
    print(f"phases={sorted(set(track.phase))}")
    print(f"speed_ground_ms={float(np.median(track.speed_ground)):.1f}")
    print(f"speed_air_ms={float(np.median(track.speed_air)):.1f}")
    print(f"accel_ecef_p95_ms2={float(np.percentile(np.linalg.norm(track.acceleration_ecef, axis=1), 95)):.3f}")
    print(f"max_step_dv_ecef_ms={float(np.max(np.linalg.norm(np.diff(track.velocity_ecef, axis=0), axis=1))):.3f}")
    print(f"csv={csv_path}")
    print(f"globe_html={globe_path}")
    print(f"speed_html={speed_path}")
    print(f"kinematics_html={kinematics_path}")


if __name__ == "__main__":
    main(parse_args().output_dir)
