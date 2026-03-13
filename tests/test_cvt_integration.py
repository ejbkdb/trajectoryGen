import sys
import types
import unittest
from unittest import mock

from flyout import AircraftType, HoldingPattern, TrajectoryConfig, VehicleType, generate_ensemble, generate_trajectory


class _FakeStateVector(list):
    pass


class _FakeGroundTruthState:
    def __init__(self, state_vector, timestamp, metadata):
        self.state_vector = state_vector
        self.timestamp = timestamp
        self.metadata = metadata


class _FakeGroundTruthPath(list):
    pass


class CVTIntegrationTests(unittest.TestCase):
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

    def test_cvt_to_stonesoup_preserves_holding_phase_metadata(self):
        track = generate_trajectory(
            TrajectoryConfig(
                vehicle_type=VehicleType.CVT,
                aircraft_type=AircraftType.UAV_MEDIUM,
                origin=(34.0, -118.4, 5000.0),
                target=(34.05, -118.25, 5000.0),
                dt=15.0,
                cruise_alt_m=5000.0,
                holding_pattern=HoldingPattern(radius_m=2000.0, n_laps=1.25),
            )
        )

        with mock.patch.dict(sys.modules, self._fake_modules(), clear=False):
            path = track.to_stonesoup()

        self.assertEqual(len(path), len(track.time))
        phases = {state.metadata["phase"] for state in path}
        self.assertIn("holding", phases)

    def test_generate_ensemble_for_cvt_varies_flight_time(self):
        config = TrajectoryConfig(
            vehicle_type=VehicleType.CVT,
            aircraft_type=AircraftType.COMMERCIAL_JET,
            origin=(35.0, -120.0, 10700.0),
            target=(36.5, -117.5, 10700.0),
            dt=20.0,
            cruise_alt_m=10700.0,
        )
        tracks = generate_ensemble(config, n=5, seed=11)
        durations = [float(track.time[-1] - track.time[0]) for track in tracks]
        self.assertEqual(len(tracks), 5)
        self.assertGreater(max(durations) - min(durations), 5.0)
