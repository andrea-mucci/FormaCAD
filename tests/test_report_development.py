"""Small controlled receipts for the development-only report."""

from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import report_development as report


def probe():
    item = dict(size="4-6", truth="counterbore", family="step", network="through")
    control = report.opening_specialist.summarize([dict(item, specialist="point")])
    native = report.opening_specialist.summarize([dict(item, specialist="counterbore")])
    return dict(V1=control, V2=native, selected="V2", attempts=4000)


def gates(labels):
    seed = dict(
        n=1000, failed=2, continuous=496, exact=640, complete=520, returned=300, typed=270, v3=295
    )
    count = len(labels)
    scope = {
        k: dict(attempts=count * report.specialist_panel.SIZE[k], wrong=0)
        for k in report.specialist_panel.DEV_SCOPE
    }
    policy = dict(
        numeric=[],
        verifier="fixed",
        supported=True,
        thresholds=dict(s1=0.4),
        questions=[],
        confidence=0.7,
        other=1,
        edits=dict(change=0.5, none=None, extra=[]),
    )
    result = dict(
        attempts=count * 1000,
        returned=count * 300,
        complete=count * 270,
        v3=count * 295,
        tier="target",
        worst=0,
        scope=scope,
    )
    support = dict(
        enabled=True,
        complete=520,
        complete_gain=40,
        legacy=dict(verified=420, verified_complete=380, wrong_v3=7),
        supported=dict(verified=462, verified_complete=420, wrong_v3=7),
        diagnosis={"pass": 40, "unexplained opening": 4},
    )

    def trial(t):
        return dict(threshold=t, gain=50, loss=1, p=0.001, passed=True)

    return dict(
        policy=policy,
        result=result,
        seeds=dict.fromkeys(labels, seed),
        edit_gates=[dict(name="change", trials=[trial(0.5), trial(0.7)])],
        gates=dict(fixed=dict(confidence=[trial(0.7)], other=[trial(0.8)])),
        verifier=dict.fromkeys(report.scan_screen.VERIFIERS, support),
        frontier=[dict(returned=i, complete=i - 1) for i in range(500, 300, -1)],
    )


class DevelopmentReport(unittest.TestCase):
    def test_quarter_pitch_probe_retains_both_controls_and_matched_denominators(self):
        data = probe()
        data["V3"] = data["V2"]
        data["V2"] = data["V1"]
        data["selected"] = "V3"
        text = "\n".join(report._probe(data))
        self.assertIn("V1 miss, V2 miss, V3 pass. Selected V3.", text)
        self.assertIn("one quarter of the pitch", text)
        self.assertIn("| P1 cohort (px) | Base network | V1 | V2 | V3 |", text)
        self.assertEqual(text.count("1/1 (100.00%) pass"), 2)
        self.assertIn("| 4-6 | 0/0/0/1/1", text)
        self.assertIn("| True kind | Base network | V1 | V2 | V3 |", text)
        self.assertIn(
            "| counterbore | 1 0 0 0 0 0 0 0 0 | 0 0 1 0 0 0 0 0 0 | "
            "0 0 1 0 0 0 0 0 0 | 0 0 0 1 0 0 0 0 0 |",
            text,
        )
        data["selected"] = "V1"
        self.assertIn("Selected V1.", "\n".join(report._probe(data)))
        data["V3"]["bins"]["step/4-8"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "different matched subsets"):
            report._probe(data)
        data["selected"] = "V3"
        del data["V3"]
        with self.assertRaisesRegex(ValueError, "selected probe unavailable"):
            report._probe(data)

    def test_report_contains_every_pair_and_development_diagnoses_only(self):
        def read(path):
            if path.name == "probe.json":
                return probe()
            labels = report.FAMILIES[path.stem]
            if path.parent.name == "numeric":
                return report.numeric_gates.aggregate([dict(steps={})] * (len(labels) * 1000))
            return gates(labels)

        def diagnostic(root, label, split):
            self.assertEqual(split, "diagnosis")
            for name in report.specialist_panel.DIAGNOSTIC:
                yield from [dict(panel=name, first="pass")] * 99
                yield dict(panel=name, first="unavailable")

        with (
            patch.object(report.common, "read_unique", side_effect=read),
            patch.object(report.specialist_study, "rows_for", side_effect=diagnostic) as rows,
        ):
            text = report.report(Path("."))
        self.assertEqual(rows.call_count, 4)
        self.assertIn("V1 miss, V2 pass. Selected V2", text)
        self.assertIn("| 4-6 | 0/0/1/1", text)
        self.assertIn("0/1 (0.00%) miss by 70.00 pp", text)
        self.assertIn("**0.5 50/1 0.001 ✓**", text)
        self.assertIn("**0.7 50/1 0.001 ✓**", text)
        self.assertNotIn("**0.8 50/1", text)
        self.assertIn("pass 40, unexplained opening 4", text)
        self.assertEqual(text.count("pass 99, unavailable 1"), 12)
        self.assertEqual(text.count("301→300"), 2)
        self.assertEqual(text.count("500→499"), 2)
        self.assertLessEqual(len(text.splitlines()), 150)

    def test_rejects_mismatched_openings_missing_attempts_and_ungated_choices(self):
        data = probe()
        data["V1"]["bins"]["step/4-8"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "different matched subsets"):
            report._probe(data)
        with self.assertRaisesRegex(ValueError, "incomplete diagnosis"):
            report._diagnoses([])
        with self.assertRaisesRegex(ValueError, "unexpected diagnostic"):
            report._diagnoses([dict(panel="test", first="pass")])
        gate = gates(report.FAMILIES["P2"])
        gate["gates"]["fixed"]["confidence"][0]["passed"] = False
        with self.assertRaisesRegex(ValueError, "failed its gate"):
            report._actions(gate)
