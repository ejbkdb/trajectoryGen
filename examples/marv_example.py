"""MaRV example: staged pull-up and bank-reversal terminal maneuver against a ballistic baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.core.frames import great_circle_distance
from flyout.vehicles import MaRVManeuverSchedule

from _common import example_output_dir, ground_track_figure, quiet_backend_call, save_figure_html, write_track_csv_and_globe

MARV_HANDOFF_ALTITUDE_M = 150000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory where the CSV and HTML artifacts will be written.")
    return parser.parse_args()


def _sample_reentry_time(ballistic_track, target_mach: float) -> float:
    elapsed_s = np.asarray(ballistic_track.time, dtype=float) - float(ballistic_track.time[0])
    reentry_indices = np.flatnonzero(np.asarray(ballistic_track.phase) == "reentry")
    search_indices = reentry_indices if reentry_indices.size else np.arange(len(ballistic_track.time))
    target_index = int(search_indices[np.argmin(np.abs(np.asarray(ballistic_track.mach)[search_indices] - target_mach))])
    return float(elapsed_s[target_index])


def _staged_terminal_profile(ballistic_track) -> tuple[MaRVManeuverSchedule, dict[str, float]]:
    elapsed_s = np.asarray(ballistic_track.time, dtype=float) - float(ballistic_track.time[0])
    altitude_m = np.asarray(ballistic_track.alt, dtype=float)
    above_mask = altitude_m >= MARV_HANDOFF_ALTITUDE_M
    handoff_candidates = np.flatnonzero(np.logical_and(~above_mask, np.cumsum(above_mask) > 0))
    if handoff_candidates.size == 0:
        raise ValueError("Ballistic baseline does not descend through the MaRV handoff altitude")

    reentry_start_s = float(elapsed_s[int(handoff_candidates[0])])
    mach_15_s = _sample_reentry_time(ballistic_track, 15.0)
    mach_10_s = _sample_reentry_time(ballistic_track, 10.0)
    settle_s = max(reentry_start_s + 20.0, mach_15_s - 70.0)
    pull_up_s = max(settle_s + 20.0, mach_15_s - 35.0)
    left_bank_s = max(pull_up_s + 20.0, mach_15_s - 5.0)
    right_bank_s = max(left_bank_s + 30.0, mach_15_s + 35.0)
    commit_s = max(right_bank_s + 35.0, mach_10_s + 10.0)
    recover_s = commit_s + 35.0

    schedule = MaRVManeuverSchedule(
        waypoints=(
            (0.0, 0.0),
            (settle_s - reentry_start_s, 8.0),
            (pull_up_s - reentry_start_s, 18.0),
            (left_bank_s - reentry_start_s, 55.0),
            (right_bank_s - reentry_start_s, -62.0),
            (commit_s - reentry_start_s, 16.0),
            (recover_s - reentry_start_s, 0.0),
        ),
        alpha_waypoints=(
            (0.0, 0.0),
            (settle_s - reentry_start_s, 3.5),
            (pull_up_s - reentry_start_s, 7.0),
            (left_bank_s - reentry_start_s, 6.0),
            (right_bank_s - reentry_start_s, 1.5),
            (commit_s - reentry_start_s, -3.0),
            (recover_s - reentry_start_s, 0.0),
        ),
    )
    return schedule, {
        "reentry_start_launch_s": reentry_start_s,
        "mach_15_launch_s": mach_15_s,
        "mach_10_launch_s": mach_10_s,
        "settle_reentry_s": settle_s - reentry_start_s,
        "pull_up_reentry_s": pull_up_s - reentry_start_s,
        "left_bank_reentry_s": left_bank_s - reentry_start_s,
        "right_bank_reentry_s": right_bank_s - reentry_start_s,
        "commit_reentry_s": commit_s - reentry_start_s,
        "recover_reentry_s": recover_s - reentry_start_s,
        "settle_launch_s": settle_s,
        "pull_up_launch_s": pull_up_s,
        "left_bank_launch_s": left_bank_s,
        "right_bank_launch_s": right_bank_s,
        "commit_launch_s": commit_s,
        "recover_launch_s": recover_s,
    }


def _reentry_detail_figure(baseline_track, marv_track):
    baseline_elapsed_s = np.asarray(baseline_track.time, dtype=float) - float(baseline_track.time[0])
    marv_elapsed_s = np.asarray(marv_track.time, dtype=float) - float(marv_track.time[0])
    baseline_reentry = np.asarray(baseline_track.phase) == "reentry"
    marv_reentry = np.asarray(marv_track.phase) == "reentry"

    marv_reentry_elapsed_s = marv_elapsed_s[marv_reentry]
    baseline_lat_interp = np.interp(marv_reentry_elapsed_s, baseline_elapsed_s, np.asarray(baseline_track.lat, dtype=float))
    baseline_lon_interp = np.interp(marv_reentry_elapsed_s, baseline_elapsed_s, np.asarray(baseline_track.lon, dtype=float))
    baseline_alt_interp_km = np.interp(
        marv_reentry_elapsed_s,
        baseline_elapsed_s,
        np.asarray(baseline_track.alt, dtype=float) / 1000.0,
    )

    marv_lat_reentry = np.asarray(marv_track.lat, dtype=float)[marv_reentry]
    marv_lon_reentry = np.asarray(marv_track.lon, dtype=float)[marv_reentry]
    marv_alt_reentry_km = np.asarray(marv_track.alt, dtype=float)[marv_reentry] / 1000.0

    horizontal_separation_km = np.asarray(
        [
            great_circle_distance(lat_base, lon_base, lat_marv, lon_marv) / 1000.0
            for lat_base, lon_base, lat_marv, lon_marv in zip(
                baseline_lat_interp,
                baseline_lon_interp,
                marv_lat_reentry,
                marv_lon_reentry,
            )
        ],
        dtype=float,
    )

    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Terminal Ground Track",
            "Reentry Altitude",
            "Horizontal Separation",
            "Altitude Delta vs Ballistic",
        ),
    )

    figure.add_trace(
        go.Scatter(
            x=np.asarray(baseline_track.lon, dtype=float)[baseline_reentry],
            y=np.asarray(baseline_track.lat, dtype=float)[baseline_reentry],
            mode="lines",
            line={"width": 3, "color": "#1d3557"},
            name="ballistic baseline",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=marv_lon_reentry,
            y=marv_lat_reentry,
            mode="lines",
            line={"width": 3, "color": "#d62828"},
            name="MaRV maneuver",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=np.asarray(baseline_track.time, dtype=float)[baseline_reentry] - float(baseline_track.time[0]),
            y=np.asarray(baseline_track.alt, dtype=float)[baseline_reentry] / 1000.0,
            mode="lines",
            line={"width": 3, "color": "#1d3557"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=marv_reentry_elapsed_s,
            y=marv_alt_reentry_km,
            mode="lines",
            line={"width": 3, "color": "#d62828"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=marv_reentry_elapsed_s,
            y=horizontal_separation_km,
            mode="lines",
            line={"width": 3, "color": "#d62828"},
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=marv_reentry_elapsed_s,
            y=marv_alt_reentry_km - baseline_alt_interp_km,
            mode="lines",
            line={"width": 3, "color": "#457b9d"},
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    figure.update_xaxes(title_text="Longitude (deg)", row=1, col=1)
    figure.update_yaxes(title_text="Latitude (deg)", row=1, col=1)
    figure.update_xaxes(title_text="Elapsed time from launch (s)", row=1, col=2)
    figure.update_yaxes(title_text="Altitude (km)", row=1, col=2)
    figure.update_xaxes(title_text="Elapsed time from launch (s)", row=2, col=1)
    figure.update_yaxes(title_text="Separation (km)", row=2, col=1)
    figure.update_xaxes(title_text="Elapsed time from launch (s)", row=2, col=2)
    figure.update_yaxes(title_text="Altitude delta (km)", row=2, col=2)
    figure.update_layout(
        title="MaRV terminal maneuver detail vs ballistic baseline",
        template="plotly_white",
        height=900,
    )
    return figure


def _terminal_profile_figure(schedule: MaRVManeuverSchedule, stage_times: dict[str, float]):
    bank_time_s, bank_angle_deg = schedule.as_arrays()
    alpha_time_s, alpha_offset_deg = schedule.alpha_arrays()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=bank_time_s,
            y=bank_angle_deg,
            mode="lines+markers",
            line={"width": 3, "color": "#d62828"},
            name="bank angle",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=alpha_time_s,
            y=alpha_offset_deg,
            mode="lines+markers",
            line={"width": 3, "color": "#1d3557"},
            name="AoA offset",
            yaxis="y2",
        )
    )
    annotations = {
        "settle_reentry_s": "settle",
        "pull_up_reentry_s": "pull-up",
        "left_bank_reentry_s": "bank left",
        "right_bank_reentry_s": "bank reverse",
        "commit_reentry_s": "terminal commit",
    }
    for key, label in annotations.items():
        stage_time_s = stage_times[key]
        figure.add_vline(x=stage_time_s, line={"color": "#adb5bd", "dash": "dot"})
        figure.add_annotation(x=stage_time_s, y=1.02, yref="paper", text=label, showarrow=False)
    figure.update_layout(
        title="Programmed MaRV terminal profile",
        xaxis_title="Elapsed time from reentry handoff (s)",
        yaxis={"title": "Bank angle (deg)"},
        yaxis2={"title": "AoA offset (deg)", "overlaying": "y", "side": "right"},
        template="plotly_white",
    )
    return figure


def main(output_dir: str | Path | None = None) -> None:
    artifacts_dir = example_output_dir("marv_example", output_dir)

    baseline_config = TrajectoryConfig(
        vehicle_type=VehicleType.BALLISTIC,  # Baseline comparison uses a non-maneuvering ballistic body.
        origin=(39.0392, 125.7625, 0.0),  # Launch site near Pyongyang.
        target=(13.4443, 144.7937, 0.0),  # Aim point near Guam.
        launch_time="2026-03-12T00:00:00Z",  # Common epoch keeps the comparison deterministic.
        dt=1.0,  # Use a finer output cadence so the terminal maneuver renders as a continuous path.
    )
    baseline_track = quiet_backend_call(generate_trajectory, baseline_config)
    schedule, stage_times = _staged_terminal_profile(baseline_track)

    marv_track = quiet_backend_call(
        generate_trajectory,
        TrajectoryConfig(
            vehicle_type=VehicleType.MARV,  # Select the MaRV reentry backend.
            origin=baseline_config.origin,  # Use the same launch point as the ballistic baseline.
            target=baseline_config.target,  # Use the same aim point so terminal behavior is the only difference.
            launch_time=baseline_config.launch_time,  # Keep atmosphere/planet timing aligned across both tracks.
            dt=baseline_config.dt,  # Match the baseline sample spacing for a clean overlay.
            maneuver_schedule=schedule,  # Program a pull-up, bank reversal, and terminal commit sequence.
        ),
    )

    baseline_csv = artifacts_dir / "ballistic_baseline.csv"
    baseline_track.to_csv(str(baseline_csv))
    marv_csv, marv_globe = write_track_csv_and_globe(marv_track, "marv_track", artifacts_dir, altitude_exaggeration=0.04)

    overlay_html = save_figure_html(
        ground_track_figure(
            [("Ballistic baseline", baseline_track), ("MaRV staged terminal maneuver", marv_track)],
            title="Pyongyang to Guam: ballistic baseline vs staged MaRV terminal maneuver",
        ),
        artifacts_dir / "marv_overlay.html",
    )

    schedule_html = save_figure_html(_terminal_profile_figure(schedule, stage_times), artifacts_dir / "marv_terminal_profile.html")
    detail_html = save_figure_html(_reentry_detail_figure(baseline_track, marv_track), artifacts_dir / "marv_reentry_detail.html")

    print(f"baseline_backend={baseline_track.metadata.get('backend')}")
    print(f"marv_backend={marv_track.metadata.get('backend')}")
    print(f"reentry_start_launch_s={stage_times['reentry_start_launch_s']:.1f}")
    print(f"mach_15_launch_s={stage_times['mach_15_launch_s']:.1f}")
    print(f"pull_up_reentry_s={stage_times['pull_up_reentry_s']:.1f}")
    print(f"bank_reversal_reentry_s={stage_times['right_bank_reentry_s']:.1f}")
    print(f"terminal_commit_reentry_s={stage_times['commit_reentry_s']:.1f}")
    print(f"baseline_csv={baseline_csv}")
    print(f"marv_csv={marv_csv}")
    print(f"marv_globe_html={marv_globe}")
    print(f"overlay_html={overlay_html}")
    print(f"schedule_html={schedule_html}")
    print(f"detail_html={detail_html}")


if __name__ == "__main__":
    main(parse_args().output_dir)
