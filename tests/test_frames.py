import unittest

import numpy as np

from flyout.core.frames import (
    bearing_to_target,
    ecef_to_eci,
    ecef_to_geodetic,
    eci_to_ecef,
    geodetic_to_ecef,
    great_circle_distance,
)


class FrameTransformTests(unittest.TestCase):
    def test_geodetic_round_trip(self):
        points = [
            (0.0, 0.0, 0.0),
            (45.0, 10.0, 1200.0),
            (-20.0, 120.0, 100000.0),
            (89.5, -45.0, 10.0),
        ]
        for lat, lon, alt in points:
            with self.subTest(point=(lat, lon, alt)):
                xyz = geodetic_to_ecef(lat, lon, alt)
                lat2, lon2, alt2 = ecef_to_geodetic(xyz)
                self.assertAlmostEqual(lat, lat2, places=6)
                self.assertAlmostEqual(lon, lon2, places=6)
                self.assertAlmostEqual(alt, alt2, places=3)

    def test_ecef_eci_round_trip(self):
        xyz = geodetic_to_ecef(34.0, -118.0, 1000.0)
        vel = np.array([100.0, -10.0, 5.0], dtype=float)
        xyz_eci, vel_eci = ecef_to_eci(xyz, vel, "2026-03-12T00:00:00Z")
        xyz_ecef, vel_ecef = eci_to_ecef(xyz_eci, vel_eci, "2026-03-12T00:00:00Z")
        np.testing.assert_allclose(xyz, xyz_ecef, atol=1e-6)
        np.testing.assert_allclose(vel, vel_ecef, atol=1e-6)

    def test_range_and_bearing(self):
        distance = great_circle_distance(37.5665, 126.9780, 13.4443, 144.7937)
        bearing = bearing_to_target((37.5665, 126.9780, 0.0), (13.4443, 144.7937, 0.0))
        self.assertGreater(distance, 2_000_000.0)
        self.assertGreaterEqual(bearing, 0.0)
        self.assertLessEqual(bearing, 360.0)
