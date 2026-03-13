import unittest

import numpy as np

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.output.stonesoup import run_ballistic_ekf_pipeline, run_marv_imm_pipeline
from flyout.vehicles import MaRVManeuverSchedule

try:
    import stonesoup  # noqa: F401

    _STONESOUP_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    _STONESOUP_AVAILABLE = False


@unittest.skipUnless(_STONESOUP_AVAILABLE, "stonesoup is not installed")
class StoneSoupIntegrationTests(unittest.TestCase):
    def test_ballistic_truth_track_drives_radar_ekf_with_low_ospa(self):
        truth_track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 170.0, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=2.0,
            )
        ).resample(2.0)

        result = run_ballistic_ekf_pipeline(truth_track)

        self.assertEqual(len(result.estimated_track), len(result.ground_truth_path))
        self.assertLess(result.mean_ospa_m, 500.0)
        self.assertLessEqual(result.max_ospa_m, 500.0)
        self.assertEqual(len(result.detections), len(result.ground_truth_path))

    def test_marv_truth_track_drives_imm_style_probability_switch(self):
        truth_track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.MARV,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 170.0, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=2.0,
                maneuver_schedule=MaRVManeuverSchedule(waypoints=((0.0, 0.0), (60.0, 20.0), (120.0, -20.0))),
            )
        ).resample(2.0)

        result = run_marv_imm_pipeline(truth_track)

        maneuver_probabilities = result.model_probabilities[:, 1]
        phase_labels = np.asarray(result.phase_labels)
        coast_mean = float(np.mean(maneuver_probabilities[phase_labels == "coast"]))
        reentry_mean = float(np.mean(maneuver_probabilities[phase_labels == "reentry"]))

        self.assertEqual(result.model_names, ("ballistic", "maneuver"))
        self.assertGreater(reentry_mean, coast_mean + 0.1)
        self.assertGreater(reentry_mean, 0.15)
