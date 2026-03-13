import unittest

from flyout.core.atmosphere import NRLMSISE00Atmosphere, USStd1976Atmosphere


class AtmosphereTests(unittest.TestCase):
    def test_sea_level_density(self):
        model = USStd1976Atmosphere()
        self.assertAlmostEqual(model.get_density(0.0), 1.225, places=3)

    def test_mach_number(self):
        model = USStd1976Atmosphere()
        mach = model.mach(340.0, 0.0)
        self.assertAlmostEqual(mach, 1.0, delta=0.03)

    def test_thermosphere_density(self):
        model = NRLMSISE00Atmosphere()
        density = model.get_density(200000.0)
        self.assertGreater(density, 1e-11)
        self.assertLess(density, 1e-9)
