import unittest

import numpy as np

from flyout import AircraftType, HoldingPattern, TrajectoryConfig, VehicleType, WindConfig, generate_trajectory


class CVTTests(unittest.TestCase):
    def test_cvt_track_is_constant_speed_constant_altitude(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.FIGHTER_JET,
                origin=(35.0, -120.0, 12000.0),
                target=(36.2, -117.8, 12000.0),
                launch_time="2026-03-13T00:00:00Z",
                dt=10.0,
                cruise_alt_m=12000.0,
            )
        )
        self.assertGreater(len(track.time), 50)
        self.assertEqual(track.metadata["backend"], "cvt-python")
        self.assertEqual(set(track.phase), {"cruise"})
        self.assertTrue(np.allclose(track.alt, 12000.0, atol=1e-6))
        self.assertEqual(track.acceleration_ecef.shape, track.velocity_ecef.shape)
        self.assertTrue(np.all(np.isfinite(track.acceleration_ecef)))
        self.assertTrue(np.allclose(track.speed_ground, 400.0, atol=1e-6))
        self.assertAlmostEqual(float(track.speed_ground[-1]), 400.0, delta=1e-6)
        self.assertLess(float(np.percentile(np.linalg.norm(track.acceleration_ecef, axis=1), 95)), 0.1)

    def test_waypoint_route_is_smooth_and_constant_speed(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.COMMERCIAL_JET,
                origin=(35.0, -120.0, 10700.0),
                target=(36.2, -117.8, 10700.0),
                waypoints=((35.4, -119.6, 10700.0), (35.8, -118.9, 10700.0), (36.0, -118.3, 10700.0)),
                launch_time="2026-03-13T00:00:00Z",
                dt=10.0,
                cruise_alt_m=10700.0,
            )
        )
        self.assertEqual(set(track.phase), {"cruise"})
        self.assertTrue(np.allclose(track.alt, 10700.0, atol=1e-6))
        self.assertTrue(np.allclose(track.speed_ground, 245.0, atol=1e-6))
        step_delta_v = np.linalg.norm(np.diff(track.velocity_ecef, axis=0), axis=1)
        self.assertLess(float(step_delta_v.max()), 6.0)
        self.assertLess(float(np.percentile(np.linalg.norm(track.acceleration_ecef, axis=1), 95)), 0.5)

    def test_velocity_ecef_matches_groundspeed_without_earth_rotation_inflation(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.PROP_AIRCRAFT,
                origin=(0.0, 0.0, 3000.0),
                target=(0.0, 3.0, 3000.0),
                dt=30.0,
                cruise_alt_m=3000.0,
            )
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(track.velocity_ecef[0])),
            float(track.speed_ground[0]),
            delta=1e-6,
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(track.velocity_ned[0, :2])),
            float(track.speed_ground[0]),
            delta=1e-6,
        )

    def test_total_time_limits_cvt_before_arrival(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.PROP_AIRCRAFT,
                origin=(0.0, 0.0, 3000.0),
                target=(0.0, 3.0, 3000.0),
                dt=20.0,
                total_time_s=95.0,
                cruise_alt_m=3000.0,
            )
        )
        elapsed_s = np.asarray(track.time, dtype=float) - float(track.time[0])
        self.assertAlmostEqual(float(elapsed_s[-1]), 95.0, delta=1e-9)
        np.testing.assert_allclose(np.diff(elapsed_s)[:-1], 20.0, atol=1e-9)
        self.assertAlmostEqual(float(np.diff(elapsed_s)[-1]), 15.0, delta=1e-9)
        self.assertTrue(np.allclose(track.speed_ground, 70.0, atol=1e-6))
        self.assertLess(float(track.lon[-1]), 1.0)

    def test_wind_changes_airspeed_while_groundspeed_stays_constant(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.COMMERCIAL_JET,
                origin=(10.0, 0.0, 0.0),
                target=(20.0, 0.0, 0.0),
                dt=30.0,
                cruise_alt_m=10000.0,
                wind=WindConfig(u_ms=0.0, v_ms=-50.0),
            )
        )
        self.assertAlmostEqual(float(np.median(track.speed_ground)), 245.0, delta=1e-6)
        self.assertAlmostEqual(float(np.median(track.speed_air)), 295.0, delta=1.0)

    def test_holding_pattern_inserts_holding_phase(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.UAV_MEDIUM,
                origin=(34.0, -118.4, 5000.0),
                target=(34.05, -118.25, 5000.0),
                dt=15.0,
                cruise_alt_m=5000.0,
                holding_pattern=HoldingPattern(radius_m=2000.0, n_laps=1.25),
            )
        )
        self.assertIn("holding", set(track.phase))
        self.assertGreater(track.phase.count("holding"), 5)
        self.assertTrue(np.allclose(track.alt, 5000.0, atol=1e-6))
        self.assertAlmostEqual(float(track.speed_ground[-1]), 60.0, delta=1e-6)
        self.assertAlmostEqual(float(track.lat[-1]), 34.05, delta=0.02)
        self.assertAlmostEqual(float(track.lon[-1]), -118.25, delta=0.02)
        holding_mask = np.asarray([phase == "holding" for phase in track.phase], dtype=bool)
        holding_acceleration = np.linalg.norm(track.acceleration_ecef[holding_mask], axis=1)
        self.assertAlmostEqual(float(np.median(holding_acceleration)), (60.0**2) / 2000.0, delta=0.3)
