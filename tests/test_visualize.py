import unittest

from flyout.output.track import TruthTrack
from flyout.output.visualize import plot_ensemble, plot_track


class VisualizeTests(unittest.TestCase):
    def setUp(self):
        self.track = TruthTrack.from_geodetic_series(
            elapsed_s=[0.0, 1.0, 2.0, 3.0],
            lat_deg=[0.0, 0.1, 0.2, 0.3],
            lon_deg=[0.0, 0.1, 0.2, 0.3],
            alt_m=[0.0, 1000.0, 500.0, 0.0],
            phase=["boost", "coast", "reentry", "reentry"],
            launch_time="2026-03-12T00:00:00Z",
        )

    def test_plot_track_phase_coloring(self):
        figure = plot_track(self.track, altitude_exaggeration=0.1, color_by="phase")
        self.assertGreaterEqual(len(figure.data), 3)
        self.assertEqual(figure.data[-1].name, "markers")

    def test_plot_track_speed_coloring(self):
        figure = plot_track(self.track, color_by="speed")
        self.assertGreaterEqual(len(figure.data), 2)
        self.assertEqual(figure.data[0].name, "truth-track")

    def test_plot_ensemble(self):
        figure = plot_ensemble([self.track, self.track])
        self.assertEqual(len(figure.data), 2)
