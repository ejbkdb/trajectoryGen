import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from flyout.propagators import JSBSimPropagator


ROOT = Path(__file__).resolve().parents[1]

try:
    import jsbsim  # type: ignore  # noqa: F401

    _JSBSIM_AVAILABLE = True
except ImportError:
    _JSBSIM_AVAILABLE = False


def _table_values(root: ET.Element, function_name: str) -> list[tuple[float, float]]:
    node = root.find(f".//function[@name='{function_name}']/product/table/tableData")
    if node is None or node.text is None:
        return []
    values = []
    for line in node.text.strip().splitlines():
        columns = [item for item in line.split() if item]
        if len(columns) == 2:
            values.append((float(columns[0]), float(columns[1])))
    return values


class JSBSimConfigTests(unittest.TestCase):
    def test_marv_and_hcm_xml_parse(self):
        paths = [
            ROOT / "vehicles" / "jsbsim" / "marv_generic" / "marv_generic.xml",
            ROOT / "vehicles" / "jsbsim" / "marv_generic" / "Systems" / "marv_fcs.xml",
            ROOT / "vehicles" / "jsbsim" / "marv_generic" / "Engines" / "marv_noengine.xml",
            ROOT / "vehicles" / "jsbsim" / "hcm_generic" / "hcm_generic.xml",
            ROOT / "vehicles" / "jsbsim" / "hcm_generic" / "Systems" / "hcm_fcs.xml",
            ROOT / "vehicles" / "jsbsim" / "hcm_generic" / "Engines" / "scramjet.xml",
        ]
        for path in paths:
            with self.subTest(path=path):
                tree = ET.parse(path)
                self.assertIsNotNone(tree.getroot())

    def test_marv_airframe_contains_expected_sections_and_cd(self):
        path = ROOT / "vehicles" / "jsbsim" / "marv_generic" / "marv_generic.xml"
        root = ET.parse(path).getroot()
        self.assertEqual(root.tag, "fdm_config")
        self.assertIsNotNone(root.find("metrics"))
        self.assertIsNotNone(root.find("mass_balance"))
        self.assertIsNotNone(root.find("aerodynamics"))
        self.assertIsNotNone(root.find("system"))

        cd_rows = _table_values(root, "aero/coefficient/CD0")
        cd_at_mach_10 = dict(cd_rows)[10.0]
        self.assertGreater(cd_at_mach_10, 0.1)
        self.assertLess(cd_at_mach_10, 0.5)

    def test_hcm_airframe_contains_expected_sections(self):
        path = ROOT / "vehicles" / "jsbsim" / "hcm_generic" / "hcm_generic.xml"
        root = ET.parse(path).getroot()
        self.assertEqual(root.tag, "fdm_config")
        self.assertIsNotNone(root.find("system"))
        self.assertIsNotNone(root.find("external_reactions"))
        self.assertIsNotNone(root.find("propulsion"))

    @unittest.skipUnless(_JSBSIM_AVAILABLE, "jsbsim is not installed")
    def test_models_load_in_jsbsim(self):
        propagator = JSBSimPropagator()
        self.assertTrue(propagator.validate_model("marv"))
        self.assertTrue(propagator.validate_model("hcm"))

    @unittest.skipUnless(_JSBSIM_AVAILABLE, "jsbsim is not installed")
    def test_hcm_model_runs_briefly_without_nan(self):
        propagator = JSBSimPropagator()
        exec_handle = propagator._load_exec(kind="hcm", dt=0.5)
        speed_fps = (5.0 * 320.0) / 0.3048
        exec_handle["ic/lat-geod-deg"] = 34.5
        exec_handle["ic/long-gc-deg"] = -118.25
        exec_handle["ic/h-sl-ft"] = 25000.0 / 0.3048
        exec_handle["ic/psi-true-deg"] = 270.0
        exec_handle["ic/gamma-deg"] = 0.0
        exec_handle["ic/alpha-deg"] = 2.0
        exec_handle["ic/beta-deg"] = 0.0
        exec_handle["ic/phi-deg"] = 0.0
        exec_handle["ic/theta-deg"] = 2.0
        exec_handle["ic/vt-fps"] = speed_fps
        exec_handle["ic/vn-fps"] = 0.0
        exec_handle["ic/ve-fps"] = -speed_fps
        exec_handle["ic/vd-fps"] = 0.0
        self.assertTrue(exec_handle.run_ic())
        exec_handle["guidance/heading-cmd-deg"] = float(exec_handle.get_property_value("attitude/psi-deg"))
        exec_handle["guidance/altitude-cmd-ft"] = float(exec_handle.get_property_value("position/h-sl-ft"))
        exec_handle["guidance/aoa-cmd-deg"] = 2.0
        exec_handle["fcs/throttle-cmd-norm"] = 0.85

        altitudes = []
        for _ in range(10):
            altitudes.append(float(exec_handle.get_property_value("position/h-sl-meters")))
            self.assertTrue(exec_handle.run())

        self.assertTrue(np.all(np.isfinite(np.asarray(altitudes, dtype=float))))
        self.assertGreater(float(min(altitudes)), 15000.0)
