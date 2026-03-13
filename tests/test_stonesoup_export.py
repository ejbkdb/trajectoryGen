import sys
import types
import unittest
from unittest.mock import patch

from flyout.output.track import TruthTrack


class _FakeStateVector(list):
    pass


class _FakeGroundTruthState:
    def __init__(self, state_vector, timestamp, metadata):
        self.state_vector = state_vector
        self.timestamp = timestamp
        self.metadata = metadata


class _FakeGroundTruthPath(list):
    pass


class StoneSoupExportTests(unittest.TestCase):
    def _fake_modules(self):
        stonesoup_module = types.ModuleType("stonesoup")
        types_module = types.ModuleType("stonesoup.types")
        array_module = types.ModuleType("stonesoup.types.array")
        groundtruth_module = types.ModuleType("stonesoup.types.groundtruth")

        array_module.StateVector = _FakeStateVector
        groundtruth_module.GroundTruthState = _FakeGroundTruthState
        groundtruth_module.GroundTruthPath = _FakeGroundTruthPath

        return {
            "stonesoup": stonesoup_module,
            "stonesoup.types": types_module,
            "stonesoup.types.array": array_module,
            "stonesoup.types.groundtruth": groundtruth_module,
        }

    def test_stonesoup_export_ordering_and_metadata(self):
        track = TruthTrack.from_geodetic_series(
            elapsed_s=[0.0, 1.0, 2.0],
            lat_deg=[0.0, 0.1, 0.2],
            lon_deg=[0.0, 0.1, 0.2],
            alt_m=[0.0, 100.0, 0.0],
            phase=["boost", "coast", "reentry"],
            launch_time="2026-03-12T00:00:00Z",
        )
        track.metadata["backend"] = "scipy-fallback"

        with patch.dict(sys.modules, self._fake_modules(), clear=False):
            path = track.to_stonesoup()

        self.assertEqual(len(path), 3)
        first = path[0]
        self.assertEqual(first.metadata["phase"], "boost")
        self.assertEqual(first.metadata["backend"], "scipy-fallback")
        self.assertEqual(first.state_vector[0][0], track.ecef[0, 0])
        self.assertEqual(first.state_vector[1][0], track.velocity_ecef[0, 0])
        self.assertEqual(first.state_vector[2][0], track.ecef[0, 1])
        self.assertEqual(first.state_vector[3][0], track.velocity_ecef[0, 1])
