import tempfile
import unittest

import numpy as np

from flyout.propagators.scipy_propagator import StateTimeSeries
from flyout.output.track import TruthTrack


class OutputTests(unittest.TestCase):
    def test_csv_round_trip(self):
        track = TruthTrack.from_geodetic_series(
            elapsed_s=[0.0, 1.0, 2.0],
            lat_deg=[0.0, 0.1, 0.2],
            lon_deg=[0.0, 0.1, 0.2],
            alt_m=[0.0, 100.0, 0.0],
            phase=["boost", "coast", "reentry"],
            launch_time="2026-03-12T00:00:00Z",
        )
        track.metadata["backend"] = "scipy-fallback"
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/track.csv"
            track.to_csv(path)
            restored = TruthTrack.from_csv(path)
        np.testing.assert_allclose(track.time, restored.time)
        np.testing.assert_allclose(track.ecef, restored.ecef)
        self.assertEqual(track.phase, restored.phase)
        self.assertEqual(restored.launch_time, "2026-03-12T00:00:00Z")
        self.assertEqual(restored.metadata["backend"], "scipy-fallback")

    def test_add_noise(self):
        track = TruthTrack.from_geodetic_series(
            elapsed_s=[0.0, 1.0, 2.0],
            lat_deg=[0.0, 0.1, 0.2],
            lon_deg=[0.0, 0.1, 0.2],
            alt_m=[0.0, 100.0, 0.0],
            phase=["boost", "coast", "reentry"],
        )
        noisy = track.add_noise(10.0, 1.0, seed=7)
        self.assertEqual(len(track.time), len(noisy.time))
        self.assertFalse(np.array_equal(track.ecef, noisy.ecef))

    def test_from_state_time_series_uses_direct_velocity(self):
        ecef = np.asarray(
            [
                [6378137.0, 0.0, 0.0],
                [6378137.0, 10.0, 0.0],
                [6378137.0, 20.0, 0.0],
            ],
            dtype=float,
        )
        velocity = np.asarray([[0.0, 10.0, 0.0], [0.0, 10.0, 0.0], [0.0, 10.0, 0.0]], dtype=float)
        series = StateTimeSeries(
            elapsed_s=np.asarray([0.0, 1.0, 2.0], dtype=float),
            lat_deg=np.asarray([0.0, 0.0, 0.0], dtype=float),
            lon_deg=np.asarray([0.0, 0.0, 0.0], dtype=float),
            alt_m=np.asarray([0.0, 0.0, 0.0], dtype=float),
            phase=["boost", "coast", "reentry"],
            ecef_m=ecef,
            velocity_ecef_m_s=velocity,
        )
        track = TruthTrack.from_state_time_series(series, launch_time="2026-03-12T00:00:00Z")
        np.testing.assert_allclose(track.velocity_ecef, velocity)

    def test_resample_preserves_endpoints_and_dt(self):
        track = TruthTrack.from_geodetic_series(
            elapsed_s=[0.0, 2.0, 4.0],
            lat_deg=[0.0, 0.2, 0.4],
            lon_deg=[0.0, 0.2, 0.4],
            alt_m=[0.0, 200.0, 0.0],
            phase=["boost", "coast", "reentry"],
            launch_time="2026-03-12T00:00:00Z",
        )
        resampled = track.resample(1.0)
        np.testing.assert_allclose(np.diff(resampled.time), np.ones(4, dtype=float))
        self.assertEqual(resampled.phase[0], "boost")
        self.assertEqual(resampled.phase[-1], "reentry")
        self.assertAlmostEqual(float(resampled.alt[0]), 0.0)
        self.assertAlmostEqual(float(resampled.alt[-1]), 0.0)
