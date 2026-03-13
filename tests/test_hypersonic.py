import unittest

import numpy as np

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.core.frames import great_circle_distance
from flyout.propagators import DymosPropagator, JSBSimPropagator


class HypersonicTests(unittest.TestCase):
    def test_hgv_track_generates(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.HGV,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
            )
        )
        self.assertIn("glide", set(track.phase))
        self.assertGreater(float(track.alt.max()), 50000.0)
        if DymosPropagator().available:
            self.assertEqual(track.metadata["backend"], "dymos")

    def test_hgv_dymos_solution_exposes_skip_and_constraint_metrics(self):
        propagator = DymosPropagator()
        series = propagator.propagate_hgv(
            origin_lla=(37.5665, 126.9780, 0.0),
            target_lla=(13.4443, 144.7937, 0.0),
            dt=10.0,
            launch_time="2026-03-12T00:00:00Z",
        )

        if propagator.available:
            self.assertEqual(propagator.last_backend, "dymos")
            self.assertIn("skip", set(series.phase))
            self.assertLessEqual(propagator.last_metrics["max_heating_rate_kw_m2"], 1000.0)
            self.assertLessEqual(propagator.last_metrics["max_load_factor_g"], 3.0)
            self.assertAlmostEqual(float(series.alt_m[-1]), 0.0, places=6)

    def test_hcm_track_generates(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.HCM,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
                cruise_alt_m=25000.0,
                cruise_mach=5.0,
            )
        )
        self.assertEqual(track.phase[0], "cruise")
        self.assertEqual(track.phase[-1], "terminal_dive")
        if JSBSimPropagator().available:
            self.assertEqual(track.metadata["backend"], "jsbsim")

        cruise_mask = np.asarray(track.phase) == "cruise"
        self.assertTrue(np.all(np.abs(track.alt[cruise_mask] - 25000.0) <= 500.0))
        self.assertTrue(np.all(np.abs(track.mach[cruise_mask] - 5.0) <= 0.15))
        miss_distance_m = great_circle_distance(track.lat[-1], track.lon[-1], 13.4443, 144.7937)
        self.assertLess(miss_distance_m, 5000.0)

    def test_hcm_intermediate_leg_can_hold_cruise_altitude(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.HCM,
                origin=(35.6895, 139.6917, 0.0),
                target=(34.6937, 135.5023, 25000.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
                cruise_alt_m=25000.0,
                cruise_mach=5.0,
            )
        )
        self.assertTrue(all(phase == "cruise" for phase in track.phase))
        self.assertAlmostEqual(float(track.alt[-1]), 25000.0, delta=500.0)
