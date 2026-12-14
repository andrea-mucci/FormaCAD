import unittest
from unittest.mock import patch

from scripts import replication_openings as probe


class SecondExposure(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(probe.paired_interval([(1, 4)] * 4, draws=20), "+25.00 [+25.00, +25.00]")
        self.assertEqual(probe.paired_interval([(0, 0)] * 4, draws=20), "—")

    def test_failure_retains_all(self):
        truth = [["box", 80, 72, 24], ["through", "top", 0, 0, 5], ["move", 0, 0, 0]]
        result = probe.unavailable({"truth": truth}, 1, "interrupted")
        self.assertEqual(result["bins"]["all/4-8"]["n"], 1)
        self.assertEqual(result["bins"]["all/4-8"]["found"], 0)
        self.assertEqual(probe.right(result["openings"], "n"), 1)
        self.assertEqual(probe.right(result["openings"], "final_right"), 0)

    def test_only_sensor_output_to_predictor(self):
        sample = object()
        with (
            patch.object(probe.equal_windows, "capture", return_value=sample),
            patch.object(probe.equal_windows, "predict") as predict,
        ):
            probe.capture("V4", {}, dict(code=[], tilt=[]), object(), [63, 23], 0.1, 0.04)
        predict.assert_called_once_with(probe._MODEL, sample)
