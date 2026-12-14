"""Historical controls do not imply replication of T1 on additional seeds."""

from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import report_controls as report
from tests.test_replication_study import routing
from tests.test_report_replication import fixtures, SIZES


class Controls(unittest.TestCase):
    def setUp(self):
        self.items = [
            dict(item, signals=routing(), guard="pass")
            for item in fixtures()
            if item["seed"] <= 6100
        ]

    def test_complete_prior_cohort_and_no_replication_claim(self):
        with (
            patch.object(report, "original_rows", return_value=self.items),
            patch.object(report.replication_panel, "SIZE", SIZES),
            patch.object(report.replication_openings, "render", return_value="probe"),
        ):
            text = report.render(Path("."))
        self.assertIn("T1 uses 6100 alone", text)
        self.assertIn("| P2 | 9/9", text)
        self.assertIn("| T1 | 3/3", text)
        self.assertNotIn("6101", text)
        self.assertNotIn("private", text)

    def test_bound_counts_and_recomputed_decisions(self):
        with self.assertRaises(ValueError):
            report.summarize(self.items[:-1], SIZES)
        self.items[0]["returned"]["guard"] = 0
        with self.assertRaises(ValueError):
            report.summarize(self.items, SIZES)
