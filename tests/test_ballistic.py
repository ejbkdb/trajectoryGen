import unittest

import numpy as np

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.core.frames import great_circle_distance


class BallisticTests(unittest.TestCase):
    def test_ballistic_track_generates(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
            )
        )
        self.assertGreater(len(track.time), 10)
        self.assertGreater(float(track.alt.max()), 100000.0)
        self.assertEqual(track.phase[0], "boost")
        self.assertEqual(track.phase[-1], "reentry")
        self.assertFalse(np.isnan(track.speed).any())
        terminal_error_m = great_circle_distance(track.lat[-1], track.lon[-1], 13.4443, 144.7937)
        self.assertLess(terminal_error_m, 10000.0)

    def test_ballistic_track_has_coast_before_reentry(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
            )
        )
        self.assertIn("coast", track.phase)
        first_reentry_index = track.phase.index("reentry")
        self.assertGreaterEqual(track.alt[first_reentry_index], 0.0)
        self.assertLess(track.alt[first_reentry_index], 100000.0)
        self.assertEqual(track.phase[first_reentry_index - 1], "coast")

    def test_ballistic_track_terminates_at_first_ground_impact(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
            )
        )
        self.assertAlmostEqual(float(track.alt[-1]), 0.0, delta=1.0e-6)
        self.assertGreater(float(track.alt[-2]), 0.0)

    def test_lofted_arc_reaches_higher_apogee_than_depressed_arc(self):
        depressed = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
                apogee_scale=0.85,
            )
        )
        lofted = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
                apogee_scale=1.15,
            )
        )
        self.assertLess(float(depressed.alt.max()), float(lofted.alt.max()))
