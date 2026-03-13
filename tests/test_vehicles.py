import unittest

from flyout.vehicles import GENERIC_HCM, GENERIC_HGV, GENERIC_ICBM, GENERIC_MARV


class VehicleConfigTests(unittest.TestCase):
    def test_vehicle_configs_validate(self):
        for vehicle in (GENERIC_ICBM, GENERIC_MARV, GENERIC_HGV, GENERIC_HCM):
            with self.subTest(vehicle=vehicle.name):
                self.assertGreater(vehicle.mass_kg, vehicle.dry_mass_kg)
                self.assertGreater(vehicle.ref_area_m2, 0.0)

    def test_aero_interpolation(self):
        cd = GENERIC_HGV.aero_table.cd(10.0, 5.0)
        cl = GENERIC_HGV.aero_table.cl(10.0, 5.0)
        self.assertGreater(cd, 0.0)
        self.assertGreater(cl, 0.0)

    def test_vehicle_overrides_return_new_config(self):
        modified = GENERIC_ICBM.with_overrides(mass_kg=35000.0, drag_coefficient=0.5)
        self.assertEqual(modified.mass_kg, 35000.0)
        self.assertEqual(GENERIC_ICBM.mass_kg, 40000.0)
        self.assertAlmostEqual(modified.aero_table.cd(10.0, 0.0), 0.5)
