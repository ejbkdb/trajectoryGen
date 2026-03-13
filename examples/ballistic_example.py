"""Ballistic truth-track example: Pyongyang to Guam."""

from __future__ import annotations

import argparse
from pathlib import Path

from flyout import TrajectoryConfig, VehicleType, generate_trajectory

from _common import example_output_dir, quiet_backend_call, write_track_csv_and_globe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory where the CSV and HTML artifacts will be written.")
    return parser.parse_args()


def main(output_dir: str | Path | None = None) -> None:
    artifacts_dir = example_output_dir("ballistic_example", output_dir)

    track = quiet_backend_call(
        generate_trajectory,
        TrajectoryConfig(
            vehicle_type=VehicleType.BALLISTIC,  # Selects the ballistic phase chain.
            origin=(39.0392, 125.7625, 0.0),  # Launch site near Pyongyang in geodetic degrees/meters.
            target=(13.4443, 144.7937, 0.0),  # Impact point near Guam in geodetic degrees/meters.
            launch_time="2026-03-12T00:00:00Z",  # UTC epoch used for Earth rotation and atmosphere timing.
            dt=5.0,  # Request a 5-second truth-track sample cadence.
        ),
    )

    csv_path, globe_path = write_track_csv_and_globe(track, "ballistic_track", artifacts_dir, altitude_exaggeration=0.04)

    print(f"backend={track.metadata.get('backend')}")
    print(f"samples={len(track.time)}")
    print(f"apogee_km={float(track.alt.max()) / 1000.0:.1f}")
    print(f"csv={csv_path}")
    print(f"html={globe_path}")


if __name__ == "__main__":
    main(parse_args().output_dir)
