"""Re-tally full and ordinary-only seeds without leaking score denominators."""

import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import aperture_predict, report_specialist as report, specialist_study


def example(panel="test", group="", *, interrupted=False, wrong=False):
    success = int(not interrupted)
    row = dict(
        panel=panel,
        group=group,
        failure="interrupted" if interrupted else None,
        raw=dict(executable=success, exact=success),
        continuous=dict(complete=success),
        final=dict(
            complete=success,
            exact=success,
            geometry_v3=int(not wrong),
            verified=bool(success),
            decision="return" if success else "refuse",
        ),
    )
    if panel == "test":
        row["openings"] = dict(
            smallest="6-8", bins={"6-8": dict(n=1, final_found=success, final_right=success)}
        )
        row["families"] = dict(step=dict(n=1, found=success, right=success))
        row["probe"] = (
            []
            if interrupted
            else [
                dict(
                    size="6-8",
                    family="step",
                    truth="counterbore",
                    network="through",
                    specialist="counterbore",
                )
            ]
        )
    return row


class SpecialistReport(unittest.TestCase):
    def test_denominators_scope_exposure_and_extra_test_only_row(self):
        test = [example(), example(interrupted=True)]
        held = [example("held", group) for group in report.programs.HOLDOUTS]
        scope = [
            example(k, "D-hole" if k == "extra" else "keyhole", wrong=k == "near")
            for k in report.panel.SCOPE
        ]
        shift = [example(k) for k in report.panel.SHIFT]
        sizes = dict.fromkeys(report.panel.SIZE, 1)
        sizes.update(test=2, held=len(held))
        with patch.dict(report.panel.SIZE, sizes):
            full = report.collect(test + held + scope + shift, dict(n=1, raw=1))
            extra = report.collect(test)
            with self.assertRaisesRegex(ValueError, "incomplete confirmation"):
                report.collect(test[:1])
        self.assertEqual(full["groups"]["exposed"]["n"], 1)
        self.assertEqual(full["groups"]["held-out"]["wrong"], 1)
        targets = report._targets(full)
        self.assertEqual(targets["M5 verified among complete ≥80%"], "1/1 (100.00%) pass")
        self.assertEqual(targets["M4 exact below 8 px ≥50%"], "1/2 (50.00%) pass")
        self.assertEqual(targets["M4 right type at 4–8 px ≥72%"], "1/2 (50.00%) miss")
        self.assertEqual(full["probe"]["bins"]["step/all"]["n"], 1)
        self.assertEqual(full["groups"]["test"]["interrupted"], 1)
        text = report.markdown({"P2": full, "T1": extra})
        self.assertIn("| near | 1/1 (100.00%) miss", text)
        self.assertIn("| train | 1 · — · 0/0 · 1 | — |", text)
        self.assertIn("| step | 1/1/2 · 0/1/1", text)
        self.assertIn("| counterbore | 0 0 0 1 0 0 0 0 0", text)
        self.assertLess(len(text.splitlines()), 125)

    def test_invalid_tallies_fail_closed(self):
        row = example()
        row["final"]["geometry_v3"] = None
        with self.assertRaisesRegex(ValueError, "invalid confirmation decision"):
            report.collect([row])
        row = example()
        row["families"]["step"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "family and size tallies disagree"):
            report.collect([row])

    def test_interrupted_rescan_in_summary_and_tamper_detection(self):
        prediction = dict(raw_score=dict(executable=0, exact=0), failure="interrupted", openings={})
        stored = aperture_predict.summarize([prediction])
        with (
            patch.object(specialist_study, "inputs_for", return_value=({}, {})),
            patch.object(aperture_predict, "full_rows", return_value=[prediction]),
            patch.object(report.common, "read_unique", return_value=stored),
        ):
            counts = report._train(Path("."), "test")
            self.assertEqual(counts, dict(n=1, raw=0, interrupted=1, failed=1))
            stored["counts"]["exact"] = 1
            with self.assertRaisesRegex(ValueError, "changed re-scan summary"):
                report._train(Path("."), "test")
