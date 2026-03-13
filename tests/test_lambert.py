import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from flyout.core.frames import eci_to_ecef, ecef_to_geodetic, great_circle_distance
from flyout.targeting.lambert import minimum_energy_trajectory, propagate_two_body


class LambertTests(unittest.TestCase):
    def _impact_timestamp(self, total_flight_s: float) -> str:
        launch = datetime(2026, 3, 12, tzinfo=timezone.utc)
        impact = launch + timedelta(seconds=total_flight_s)
        return impact.isoformat().replace("+00:00", "Z")

    def test_transfer_closes_on_target(self):
        origin = (37.5665, 126.9780, 0.0)
        target = (13.4443, 144.7937, 0.0)
        solution = minimum_energy_trajectory(origin, target, launch_time="2026-03-12T00:00:00Z")
        coast_time = solution.t_flight_s - solution.boost_time_s
        final_position_eci, final_velocity_eci = propagate_two_body(
            solution.burnout_position_eci,
            solution.v_burnout_eci,
            coast_time,
        )
        final_position_ecef, _ = eci_to_ecef(
            final_position_eci,
            final_velocity_eci,
            self._impact_timestamp(solution.t_flight_s),
        )
        np.testing.assert_allclose(final_position_eci, solution.impact_position_eci, atol=5.0)
        np.testing.assert_allclose(final_position_ecef, solution.impact_position_ecef, atol=5.0)

    def test_mode_ordering(self):
        origin = (0.0, 0.0, 0.0)
        target = (0.0, 3.0, 0.0)
        depressed = minimum_energy_trajectory(origin, target, mode="depressed")
        nominal = minimum_energy_trajectory(origin, target, mode="minimum_energy")
        lofted = minimum_energy_trajectory(origin, target, mode="lofted")
        self.assertLess(depressed.burnout_alt_m, nominal.burnout_alt_m)
        self.assertLess(nominal.burnout_alt_m, lofted.burnout_alt_m)
        self.assertLess(depressed.t_flight_s, nominal.t_flight_s)
        self.assertLess(nominal.t_flight_s, lofted.t_flight_s)

    def test_geodetic_impact_error_is_small(self):
        origin = (35.6895, 139.6917, 0.0)
        target = (37.5665, 126.9780, 0.0)
        solution = minimum_energy_trajectory(origin, target, launch_time="2026-03-12T00:00:00Z")
        coast_time = solution.t_flight_s - solution.boost_time_s
        final_position_eci, final_velocity_eci = propagate_two_body(
            solution.burnout_position_eci,
            solution.v_burnout_eci,
            coast_time,
        )
        final_position_ecef, _ = eci_to_ecef(
            final_position_eci,
            final_velocity_eci,
            self._impact_timestamp(solution.t_flight_s),
        )
        lat_deg, lon_deg, _ = ecef_to_geodetic(final_position_ecef)
        error_m = great_circle_distance(lat_deg, lon_deg, target[0], target[1])
        self.assertLess(error_m, 1000.0)
