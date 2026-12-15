"""Small synthetic checks for aggregate comparison metrics."""

from collections import Counter
import unittest

from formacad.data.design_schema import Program
from scripts.check_design_transfer import compare, neighbours


class TransferChecks(unittest.TestCase):
    def test_independent_components_and_plate_rotation(self):
        def pair(gap):
            return Program(
                ("ring", "seat"),
                dict(diameter=35, bore=20, height=10, wall=5, clearance=gap, tolerance=0.05),
            )

        def plate(x, y):
            return Program(("plate",), dict(length=x, width=y, thickness=10))

        result = neighbours([pair(0.5), plate(90, 80)], [pair(0.6), plate(80, 90)])
        self.assertEqual(result["plate"]["within_0_hundredths_mm"], 1)
        self.assertEqual(result["ring"]["within_0_hundredths_mm"], 1)
        self.assertEqual(result["seat"]["within_0_hundredths_mm"], 0)
        self.assertEqual(result["design"]["within_0_hundredths_mm"], 1)
        self.assertEqual(result["design"]["within_10_hundredths_mm"], 2)

    def test_replay_differences_do_not_hide_structure_changes(self):
        expected = [["through", "top", 1, 0, 5], ["yaw", 1]]
        counts = Counter()
        compare(counts, expected, [["through", "top", 1.2, 0, 5], ["yaw", 1.05]])
        compare(counts, expected, [["through", "right", 1, 0, 5], ["yaw", 1]])
        compare(counts, expected, [["blind", "top", 1, 0, 5, 2], ["yaw", 1]])
        self.assertEqual(counts["operation_sequence_exact"], 2)
        self.assertEqual(counts["structure_exact"], 1)
        self.assertEqual(counts["structure_and_within_0.01_mm"], 0)
        self.assertAlmostEqual(counts["max_mm"], 0.2)
        self.assertAlmostEqual(counts["max_deg"], 0.05)
