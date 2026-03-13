from datetime import datetime, timedelta, timezone
import unittest

import numpy as np

from flyout.propagators import TudatPropagator
from flyout.propagators.scipy_propagator import StateTimeSeries
from flyout.targeting.lambert import minimum_energy_trajectory
from flyout.vehicles.ballistic import GENERIC_ICBM


class TudatPropagatorTests(unittest.TestCase):
    def setUp(self):
        self.origin = (37.5665, 126.9780, 0.0)
        self.target = (13.4443, 144.7937, 0.0)
        self.launch_time = "2026-03-12T00:00:00Z"
        self.lambert = minimum_energy_trajectory(
            self.origin,
            self.target,
            launch_time=self.launch_time,
        )

    def test_boost_helper_returns_boost_only_series_without_tudat(self):
        propagator = TudatPropagator()
        series = propagator.propagate_boost(
            origin_lla=self.origin,
            azimuth_deg=self.lambert.azimuth_deg,
            vehicle_config=GENERIC_ICBM,
            t_start=self.launch_time,
            dt=5.0,
            lambert_solution=self.lambert,
        )

        self.assertGreater(len(series.elapsed_s), 5)
        self.assertTrue(all(phase == "boost" for phase in series.phase))
        self.assertGreater(float(series.alt_m[-1]), 100000.0)

    def test_midcourse_helper_clips_to_first_100km_crossing(self):
        propagator = TudatPropagator()
        burnout_time = (
            datetime.fromisoformat(self.launch_time.replace("Z", "+00:00")).astimezone(timezone.utc)
            + timedelta(seconds=float(self.lambert.boost_time_s))
        ).isoformat().replace("+00:00", "Z")
        series = propagator.propagate_midcourse(
            burnout_state_eci=np.concatenate((self.lambert.burnout_position_eci, self.lambert.v_burnout_eci)),
            t_burnout=burnout_time,
            t_entry=self.lambert.t_flight_s - self.lambert.boost_time_s,
            dt=5.0,
            vehicle_config=GENERIC_ICBM,
        )

        self.assertGreater(len(series.elapsed_s), 5)
        self.assertLess(float(series.alt_m[-1]), 100000.0)
        self.assertEqual(series.phase[-1], "reentry")
        self.assertEqual(propagator.detect_atmosphere_entry(series), len(series.alt_m) - 1)
        if len(series.alt_m) >= 2:
            self.assertGreaterEqual(float(series.alt_m[-2]), 100000.0)

    def test_ballistic_helper_uses_fallback_backend_when_tudat_missing(self):
        propagator = TudatPropagator()
        series = propagator.propagate_ballistic(
            self.origin,
            self.target,
            dt=10.0,
            launch_time=self.launch_time,
            lambert_solution=self.lambert,
            vehicle_config=GENERIC_ICBM,
        )

        self.assertEqual(propagator.last_backend, "scipy-fallback")
        self.assertEqual(series.phase[0], "boost")
        self.assertEqual(series.phase[-1], "reentry")
        self.assertLess(float(series.alt_m[-1]), 1.0)

    def test_ground_clip_stops_at_zero_altitude(self):
        propagator = TudatPropagator()
        series = StateTimeSeries(
            elapsed_s=np.asarray([0.0, 10.0, 20.0], dtype=float),
            lat_deg=np.asarray([0.0, 0.5, 1.0], dtype=float),
            lon_deg=np.asarray([10.0, 10.5, 11.0], dtype=float),
            alt_m=np.asarray([5000.0, 1000.0, -2000.0], dtype=float),
            phase=["reentry", "reentry", "reentry"],
            ecef_m=np.asarray(
                [
                    [1.0, 2.0, 3.0],
                    [2.0, 3.0, 4.0],
                    [3.0, 4.0, 5.0],
                ],
                dtype=float,
            ),
            velocity_ecef_m_s=np.asarray(
                [
                    [10.0, 20.0, 30.0],
                    [20.0, 30.0, 40.0],
                    [30.0, 40.0, 50.0],
                ],
                dtype=float,
            ),
        )

        clipped = propagator._clip_to_ground(series)

        self.assertEqual(clipped.phase[-1], "reentry")
        self.assertEqual(float(clipped.alt_m[-1]), 0.0)
        self.assertGreaterEqual(float(np.min(clipped.alt_m)), 0.0)
        self.assertLess(float(clipped.elapsed_s[-1]), 20.0)


if __name__ == "__main__":
    unittest.main()
