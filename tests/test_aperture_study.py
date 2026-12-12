import unittest
from unittest.mock import patch

from formacad.inspect import scan_screen
from scripts import aperture_panel, aperture_study


class ApertureStudy(unittest.TestCase):
    def test_wait_for_cpu_recovery_before_next_case(self):
        with (
            patch.object(aperture_study.common, "package_sensor") as sensor,
            patch.object(aperture_study.common.time, "sleep") as pause,
        ):
            read = sensor.return_value.read_text
            read.side_effect = ["92999"]
            aperture_study.common.cool()
            pause.assert_not_called()
            read.side_effect = ["93000", "93500", "91000", "90999"]
            aperture_study.common.cool()
            self.assertEqual(pause.call_count, 2)
            for args in pause.call_args_list:
                self.assertEqual(args.args, (0.25,))

    def test_domain_and_scope_partition(self):
        locations = {}
        for split in aperture_panel.GROUPS:
            for name, i in aperture_panel.plan(split):
                domain = aperture_panel.START[name] + i
                if domain in locations:
                    self.assertIn(locations[domain], aperture_panel.SHIFT)
                    self.assertIn(name, aperture_panel.SHIFT)
                locations[domain] = name
                self.assertFalse(80_000_000 <= domain < 85_000_000)
        self.assertEqual(len(aperture_panel.SCOPE), 5)
        for a, b in zip(aperture_panel.DEV_SCOPE, aperture_panel.SCOPE, strict=True):
            self.assertEqual(aperture_panel.SIZE[a], aperture_panel.SIZE[b])
            self.assertNotEqual(aperture_panel.START[a], aperture_panel.START[b])

    def test_question_and_reference_grading_are_independent(self):
        evidence = scan_screen.failure()
        evidence["verifiers"]["fixed"] = "pass"
        opt = dict(
            inspection=evidence,
            mandatory=[],
            uncertain=[],
            grade=dict(exact=0, complete=0, geometry_v3=0),
        )
        policy = dict(verifier="fixed", questions=[], thresholds={"s1": 0.4})
        self.assertEqual(aperture_study.routed(opt, policy)["decision"], "return")
        evidence["checks"]["s1"] = 0.5
        row = aperture_study.routed(opt, policy)
        self.assertEqual((row["decision"], row["decision_before_scope"]), ("ask", "return"))
        self.assertEqual(row["geometry_v3"], 0)

    def test_unverified_typed_grade_and_missing_draft(self):
        code = [["box", 40, 50, 20], ["move", 0, 0, 0]]
        with patch.object(aperture_study.geometry_v3, "grade", side_effect=AssertionError):
            for source, expected in ((None, 0), (code, 1)):
                row = aperture_study.grade(code, source, None, False)
                self.assertEqual((row["exact"], row["complete"]), (expected, expected))
                self.assertIsNone(row["geometry_v3"])
