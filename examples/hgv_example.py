"""HGV example: Dymos-backed skip-glide track with altitude-vs-range plot."""

from __future__ import annotations

import argparse
from pathlib import Path

from flyout import TrajectoryConfig, VehicleType, generate_trajectory

from _common import altitude_profile_figure, example_output_dir, quiet_backend_call, save_figure_html, write_track_csv_and_globe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory where the CSV and HTML artifacts will be written.")
    return parser.parse_args()


def main(output_dir: str | Path | None = None) -> None:
    artifacts_dir = example_output_dir("hgv_example", output_dir)

    track = quiet_backend_call(
        generate_trajectory,
        TrajectoryConfig(
            vehicle_type=VehicleType.HGV,  # Select the Dymos-backed hypersonic glide backend.
            origin=(37.5665, 126.9780, 0.0),  # Launch point near Seoul.
            target=(13.4443, 144.7937, 0.0),  # Target point near Guam.
            launch_time="2026-03-12T00:00:00Z",  # UTC epoch used by the glide atmosphere model.
            dt=10.0,  # Coarser cadence keeps the example quick while preserving the skip structure.
        ),
    )

    csv_path, globe_path = write_track_csv_and_globe(track, "hgv_track", artifacts_dir, altitude_exaggeration=0.06)
    profile_path = save_figure_html(
        altitude_profile_figure(track, title="HGV skip-glide altitude profile"),
        artifacts_dir / "hgv_altitude_profile.html",
    )

    print(f"backend={track.metadata.get('backend')}")
    print(f"phases={sorted(set(track.phase))}")
    print(f"peak_altitude_km={float(track.alt.max()) / 1000.0:.1f}")
    print(f"csv={csv_path}")
    print(f"globe_html={globe_path}")
    print(f"profile_html={profile_path}")


if __name__ == "__main__":
    main(parse_args().output_dir)
