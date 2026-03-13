"""HCM example: route a Mach 5 cruise missile around mountainous terrain with waypoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.core.frames import great_circle_distance

from _common import advance_launch_time, example_output_dir, ground_track_figure, quiet_backend_call, save_figure_html, stitch_tracks, write_track_csv_and_globe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory where the CSV and HTML artifacts will be written.")
    return parser.parse_args()


def _leg_distance_km(route_points) -> float:
    total_m = 0.0
    for start, end in zip(route_points, route_points[1:]):
        total_m += great_circle_distance(float(start[0]), float(start[1]), float(end[0]), float(end[1]))
    return total_m / 1000.0


def main(output_dir: str | Path | None = None) -> None:
    artifacts_dir = example_output_dir("hcm_example", output_dir)

    route_points = (
        (35.6895, 139.6917, 0.0),  # Tokyo launch point.
        (34.9756, 138.3828, 25000.0),  # Suruga Bay corridor to stay south of central Honshu terrain.
        (33.8392, 132.7657, 25000.0),  # Inland Sea corridor over lower-relief coastal terrain.
        (35.1796, 129.0756, 0.0),  # Busan terminal target after the coastal corridor.
    )

    legs = []
    launch_time = "2026-03-12T00:00:00Z"
    for leg_index, (origin, target) in enumerate(zip(route_points, route_points[1:]), start=1):
        leg_track = quiet_backend_call(
            generate_trajectory,
            TrajectoryConfig(
                vehicle_type=VehicleType.HCM,  # Select the air-breathing hypersonic cruise backend.
                origin=origin,  # Start of the current routed leg.
                target=target,  # End of the current routed leg; intermediate waypoints stay at cruise altitude.
                launch_time=launch_time,  # Offset each leg so the stitched route has monotonic timestamps.
                dt=5.0,  # Five-second samples keep the routed example compact.
                cruise_alt_m=25000.0,  # Hold the cruise body near 25 km between waypoints.
                cruise_mach=5.0,  # Fly the corridor at Mach 5.
            ),
        )
        legs.append(leg_track)
        leg_duration_s = float(leg_track.time[-1] - leg_track.time[0])
        launch_time = advance_launch_time(launch_time, leg_duration_s)

    routed_track = stitch_tracks(legs)
    routed_track.metadata["waypoint_count"] = len(route_points) - 2

    csv_path, globe_path = write_track_csv_and_globe(routed_track, "hcm_routed_track", artifacts_dir, altitude_exaggeration=0.02)
    route_html = save_figure_html(
        ground_track_figure(
            [("Terrain-avoidance corridor", routed_track)],
            title="Tokyo to Busan HCM routed around central Honshu terrain",
            waypoints=(
                ("origin", route_points[0][0], route_points[0][1]),
                ("wp1", route_points[1][0], route_points[1][1]),
                ("wp2", route_points[2][0], route_points[2][1]),
                ("target", route_points[3][0], route_points[3][1]),
            ),
        ),
        artifacts_dir / "hcm_waypoint_route.html",
    )

    print(f"backend={routed_track.metadata.get('backend')}")
    print(f"legs={len(legs)}")
    print(f"route_distance_km={_leg_distance_km(route_points):.1f}")
    print(f"csv={csv_path}")
    print(f"globe_html={globe_path}")
    print(f"route_html={route_html}")


if __name__ == "__main__":
    main(parse_args().output_dir)
