"""Stone Soup tracking examples driven by flyout truth tracks."""

from __future__ import annotations

import argparse
import numpy as np

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.output.stonesoup import run_ballistic_ekf_pipeline, run_marv_imm_pipeline
from flyout.vehicles import MaRVManeuverSchedule


def _ballistic_truth_track():
    return generate_trajectory(
        TrajectoryConfig(
            vehicle_type=VehicleType.BALLISTIC,
            origin=(37.5665, 126.9780, 0.0),
            target=(13.4443, 170.0, 0.0),
            launch_time="2026-03-12T00:00:00Z",
            dt=2.0,
        )
    ).resample(2.0)


def _marv_truth_track():
    return generate_trajectory(
        TrajectoryConfig(
            vehicle_type=VehicleType.MARV,
            origin=(37.5665, 126.9780, 0.0),
            target=(13.4443, 170.0, 0.0),
            launch_time="2026-03-12T00:00:00Z",
            dt=2.0,
            maneuver_schedule=MaRVManeuverSchedule(waypoints=((0.0, 0.0), (60.0, 20.0), (120.0, -20.0))),
        )
    ).resample(2.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicle", choices=["ballistic", "marv"], default="ballistic")
    args = parser.parse_args()

    if args.vehicle == "marv":
        truth_track = _marv_truth_track()
        result = run_marv_imm_pipeline(truth_track)
        maneuver_probabilities = result.model_probabilities[:, 1]
        phase_labels = np.asarray(result.phase_labels)
        print(f"vehicle={args.vehicle}")
        print(f"backend={truth_track.metadata.get('backend')}")
        print(f"steps={len(result.estimated_track)}")
        print(f"coast_maneuver_probability={float(np.mean(maneuver_probabilities[phase_labels == 'coast'])):.3f}")
        print(f"reentry_maneuver_probability={float(np.mean(maneuver_probabilities[phase_labels == 'reentry'])):.3f}")
        return

    truth_track = _ballistic_truth_track()
    result = run_ballistic_ekf_pipeline(truth_track)
    print(f"vehicle={args.vehicle}")
    print(f"backend={truth_track.metadata.get('backend')}")
    print(f"steps={len(result.estimated_track)}")
    print(f"mean_ospa_m={result.mean_ospa_m:.3f}")
    print(f"max_ospa_m={result.max_ospa_m:.3f}")


if __name__ == "__main__":
    main()
