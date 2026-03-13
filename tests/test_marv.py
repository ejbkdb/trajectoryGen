import unittest
from datetime import datetime, timezone

import numpy as np

from flyout import TrajectoryConfig, VehicleType, generate_trajectory
from flyout.core.frames import great_circle_distance
from flyout.propagators import JSBSimPropagator
from flyout.vehicles import MaRVManeuverSchedule

try:
    import jsbsim  # type: ignore  # noqa: F401

    _JSBSIM_AVAILABLE = True
except ImportError:
    _JSBSIM_AVAILABLE = False


class MaRVTests(unittest.TestCase):
    def _entry_index(self, track) -> int:
        altitudes = np.asarray(track.alt, dtype=float)
        above_mask = altitudes >= 100000.0
        eligible = np.logical_and(~above_mask, np.cumsum(above_mask) > 0)
        return int(np.nonzero(eligible)[0][0])

    def test_marv_track_generates(self):
        schedule = MaRVManeuverSchedule(waypoints=((0.0, 0.0), (600.0, 20.0), (900.0, -25.0)))
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.MARV,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
                maneuver_schedule=schedule,
            )
        )
        self.assertGreater(len(track.phase), 10)
        self.assertIn("reentry", set(track.phase))
        self.assertGreater(float(track.alt.max()), 100000.0)

    def test_state_handoff_preserves_speed(self):
        ballistic = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
            )
        )
        entry_index = self._entry_index(ballistic)
        timestamp = datetime.fromtimestamp(float(ballistic.time[entry_index]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
        initial = JSBSimPropagator().state_handoff(
            ballistic.ecef[entry_index],
            ballistic.velocity_ecef[entry_index],
            timestamp,
        )
        self.assertAlmostEqual(initial.speed_m_s, float(ballistic.speed[entry_index]), delta=0.001 * float(ballistic.speed[entry_index]))

    def test_maneuver_schedule_deflects_reentry_path(self):
        baseline = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.MARV,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
                maneuver_schedule=MaRVManeuverSchedule(),
            )
        )
        maneuvered = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.MARV,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
                maneuver_schedule=MaRVManeuverSchedule(
                    waypoints=((0.0, 0.0), (20.0, 8.0), (40.0, 18.0), (60.0, 55.0), (90.0, -62.0), (125.0, 16.0), (160.0, 0.0)),
                    alpha_waypoints=((0.0, 0.0), (20.0, 3.5), (40.0, 7.0), (60.0, 6.0), (90.0, 1.5), (125.0, -3.0), (160.0, 0.0)),
                ),
            )
        )
        reentry_mask = np.asarray(maneuvered.phase) == "reentry"
        reentry_times = np.asarray(maneuvered.time, dtype=float)[reentry_mask] - float(maneuvered.time[0])
        baseline_times = np.asarray(baseline.time, dtype=float) - float(baseline.time[0])
        baseline_lat_interp = np.interp(reentry_times, baseline_times, np.asarray(baseline.lat, dtype=float))
        baseline_lon_interp = np.interp(reentry_times, baseline_times, np.asarray(baseline.lon, dtype=float))
        baseline_alt_interp = np.interp(reentry_times, baseline_times, np.asarray(baseline.alt, dtype=float))
        horizontal_separation_m = np.asarray(
            [
                great_circle_distance(lat_base, lon_base, lat_maneuver, lon_maneuver)
                for lat_base, lon_base, lat_maneuver, lon_maneuver in zip(
                    baseline_lat_interp,
                    baseline_lon_interp,
                    np.asarray(maneuvered.lat, dtype=float)[reentry_mask],
                    np.asarray(maneuvered.lon, dtype=float)[reentry_mask],
                )
            ],
            dtype=float,
        )
        altitude_delta_m = np.asarray(maneuvered.alt, dtype=float)[reentry_mask] - baseline_alt_interp
        impact_miss_m = great_circle_distance(float(maneuvered.lat[-1]), float(maneuvered.lon[-1]), 13.4443, 144.7937)

        self.assertGreater(float(np.max(horizontal_separation_m)), 25000.0)
        self.assertGreater(float(np.max(altitude_delta_m)), 1000.0)
        self.assertLess(float(impact_miss_m), 25000.0)

    def test_batch_reentry_returns_multiple_segments(self):
        propagator = JSBSimPropagator()
        ballistic = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=10.0,
            )
        )
        entry_index = self._entry_index(ballistic)
        timestamp = datetime.fromtimestamp(float(ballistic.time[entry_index]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
        initial = propagator.state_handoff(ballistic.ecef[entry_index], ballistic.velocity_ecef[entry_index], timestamp)
        batch = propagator.batch_reentry([initial, initial], target_lla=(13.4443, 144.7937, 0.0), dt=5.0, processes=1)
        self.assertEqual(len(batch), 2)
        self.assertTrue(all(segment.phase[0] == "reentry" for segment in batch))

    @unittest.skipUnless(_JSBSIM_AVAILABLE, "jsbsim is not installed")
    def test_jsbsim_runtime_reentry_path_is_exercised(self):
        propagator = JSBSimPropagator()
        ballistic = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.BALLISTIC,
                origin=(37.5665, 126.9780, 0.0),
                target=(13.4443, 144.7937, 0.0),
                launch_time="2026-03-12T00:00:00Z",
                dt=5.0,
            )
        )
        entry_index = self._entry_index(ballistic)
        timestamp = datetime.fromtimestamp(float(ballistic.time[entry_index]), tz=timezone.utc).isoformat().replace("+00:00", "Z")
        initial = propagator.state_handoff(
            ballistic.ecef[entry_index],
            ballistic.velocity_ecef[entry_index],
            timestamp,
        )
        segment = propagator.run_reentry(
            initial_state=initial,
            target_lla=(13.4443, 144.7937, 0.0),
            maneuver_schedule=MaRVManeuverSchedule(waypoints=((0.0, 0.0), (30.0, 20.0), (60.0, -20.0))),
            dt=1.0,
            max_time=180.0,
        )
        self.assertEqual(propagator.last_backend, "jsbsim")
        self.assertTrue(np.all(np.isfinite(segment.alt_m)))
        self.assertLess(float(segment.alt_m[-1]), float(segment.alt_m[0]))
