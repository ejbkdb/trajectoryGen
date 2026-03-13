import unittest
from unittest.mock import patch

import numpy as np

from flyout import AircraftType, TrajectoryConfig, VehicleType, WindConfig, generate_ensemble, generate_trajectory
from flyout.propagators import StateTimeSeries
from flyout.vehicles import MaRVManeuverSchedule


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.origin = (37.5665, 126.9780, 0.0)
        self.target = (13.4443, 144.7937, 0.0)

    def test_all_vehicle_types_generate_tracks(self):
        configs = [
            TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=5.0),
            TrajectoryConfig(
                vehicle_type=VehicleType.MARV,
                origin=self.origin,
                target=self.target,
                dt=5.0,
                maneuver_schedule=MaRVManeuverSchedule(waypoints=((0.0, 0.0), (600.0, 15.0), (900.0, -15.0))),
            ),
            TrajectoryConfig(vehicle_type=VehicleType.HGV, origin=self.origin, target=self.target, dt=10.0),
            TrajectoryConfig(vehicle_type=VehicleType.HCM, origin=self.origin, target=self.target, dt=10.0),
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.COMMERCIAL_JET,
                origin=(35.0, -120.0, 10700.0),
                target=(36.5, -117.5, 10700.0),
                dt=20.0,
                cruise_alt_m=10700.0,
                wind=WindConfig(u_ms=15.0, v_ms=-5.0),
            ),
        ]

        for config in configs:
            with self.subTest(vehicle=config.vehicle_type):
                track = generate_trajectory(config)
                self.assertGreater(len(track.time), 2)
                self.assertFalse(np.isnan(track.alt).any())
                self.assertEqual(track.velocity_ned.shape[1], 3)
                self.assertEqual(track.wind_ecef.shape[1], 3)
                if len(track.time) > 1:
                    deltas = np.diff(track.time)
                    self.assertAlmostEqual(float(deltas.min()), config.dt, places=6)
                    self.assertAlmostEqual(float(deltas.max()), config.dt, places=6)

    def test_generate_ensemble_is_deterministic_for_seed(self):
        config = TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=10.0)
        ensemble_a = generate_ensemble(config, n=3, seed=123)
        ensemble_b = generate_ensemble(config, n=3, seed=123)
        self.assertEqual(len(ensemble_a), 3)
        self.assertEqual(len(ensemble_b), 3)
        for track_a, track_b in zip(ensemble_a, ensemble_b):
            np.testing.assert_allclose(track_a.alt, track_b.alt)
            np.testing.assert_allclose(track_a.lat, track_b.lat)
            np.testing.assert_allclose(track_a.lon, track_b.lon)

    def test_generate_ensemble_varies_members(self):
        config = TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=10.0)
        ensemble = generate_ensemble(config, n=3, seed=7)
        maxima = np.asarray([track.alt.max() for track in ensemble], dtype=float)
        self.assertGreater(float(np.std(maxima)), 0.0)

    def test_invalid_dt_rejected(self):
        with self.assertRaises(ValueError):
            TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=0.0)

    def test_track_metadata_includes_backend_and_vehicle(self):
        track = generate_trajectory(
            TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=10.0)
        )
        self.assertEqual(track.metadata["vehicle_type"], "ballistic")
        self.assertEqual(track.metadata["vehicle_name"], "GENERIC_ICBM")
        self.assertIn("backend", track.metadata)
        self.assertEqual(track.metadata["dt"], 10.0)

    def test_vehicle_overrides_change_ballistic_profile(self):
        baseline = generate_trajectory(
            TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=10.0)
        )
        modified = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=self.origin,
                target=self.target,
                dt=10.0,
                vehicle_params={"mass_kg": 36000.0, "drag_coefficient": 1.1},
            )
        )
        self.assertGreater(float(np.max(np.abs(baseline.alt - modified.alt))), 1000.0)

    def test_ballistic_backend_uses_propagator_last_backend(self):
        stub_series = StateTimeSeries(
            elapsed_s=np.asarray([0.0, 10.0], dtype=float),
            lat_deg=np.asarray([self.origin[0], self.target[0]], dtype=float),
            lon_deg=np.asarray([self.origin[1], self.target[1]], dtype=float),
            alt_m=np.asarray([1000.0, 0.0], dtype=float),
            phase=["boost", "reentry"],
        )

        class StubTudat:
            def __init__(self):
                self.available = True
                self.last_backend = "scipy-fallback"

            def propagate_ballistic(self, *args, **kwargs):
                return stub_series

        with patch("flyout.api.TudatPropagator", StubTudat):
            track = generate_trajectory(
                TrajectoryConfig(vehicle_type=VehicleType.BALLISTIC, origin=self.origin, target=self.target, dt=10.0)
            )

        self.assertEqual(track.metadata["backend"], "scipy-fallback")

    def test_hgv_backend_uses_propagator_last_backend(self):
        stub_series = StateTimeSeries(
            elapsed_s=np.asarray([0.0, 10.0], dtype=float),
            lat_deg=np.asarray([self.origin[0], self.target[0]], dtype=float),
            lon_deg=np.asarray([self.origin[1], self.target[1]], dtype=float),
            alt_m=np.asarray([60000.0, 0.0], dtype=float),
            phase=["glide", "terminal"],
        )

        class StubDymos:
            def __init__(self):
                self.available = True
                self.last_backend = "scipy-fallback"

            def propagate_hgv(self, *args, **kwargs):
                return stub_series

        with patch("flyout.api.DymosPropagator", StubDymos):
            track = generate_trajectory(
                TrajectoryConfig(vehicle_type=VehicleType.HGV, origin=self.origin, target=self.target, dt=10.0)
            )

        self.assertEqual(track.metadata["backend"], "scipy-fallback")
