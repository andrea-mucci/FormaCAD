import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scripts import aligned_panel as panel, check_aligned as check
from formacad.eval import aligned_study as study


class Panels(unittest.TestCase):
    def test_scopes(self):
        for i in range(8):
            self.assertTrue(len(panel.scope(i * 20)))
        self.assertEqual(len(list(panel.plan("test"))), 3008)
        self.assertEqual(len(list(panel.plan("shift"))), 2000)

    def test_paired(self):
        scans = [panel.generate(p, 0) for p in panel.SHIFTS]
        a, b, c, d = scans
        for other in scans[1:]:
            np.testing.assert_array_equal(a["target"], other["target"])
        for prefix in ("", "negative_"):
            mask = prefix + "mask"
            depth = prefix + "depth_mm"
            np.testing.assert_array_equal(a[mask], b[mask])
            np.testing.assert_array_equal(a[mask], d[mask])
            self.assertFalse(np.array_equal(a[depth], b[depth]))
            ratio = c[mask].sum((1, 2)) / a[mask].sum((1, 2))
            self.assertTrue(((ratio > 0.85) & (ratio < 0.95)).all())
            diff = np.abs(a[depth] - d[depth]).max()
            self.assertTrue(0 < diff <= 0.3)
            self.assertFalse(c[depth][~c[mask]].any())

    def test_claim_survives_interruption(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(check.deadline, "bounded", return_value=[[], []]) as infer,
        ):
            path = Path(tmp) / "case"
            result = check.once(path, "a", {})
            self.assertEqual(result, check.once(path, "a", {}))
            path.with_suffix(".draft").unlink()
            self.assertEqual(check.once(path, "a", {})["failure"], "interrupted")
            infer.assert_called_once()
            with self.assertRaises(ValueError):
                check.once(path, "b", {})

    def test_decisions_and_ties(self):
        labels = [
            study.decision(True, []),
            study.decision(True, []),
            study.decision(True, ["rim"]),
            study.decision(False, []),
        ]
        self.assertEqual(labels, ["return", "return", "questions", "refuse"])
        rows = [
            dict(
                panel="test",
                cuts=1,
                final=dict(decision=k, threshold=t, complete=i % 2, geometry_v3=1),
            )
            for i, (k, t) in enumerate(zip(labels, [1, 1, 2, None], strict=True))
        ]
        curve = list(study.curve(rows))
        self.assertEqual([x["n"] for x in curve], [0, 2])
        self.assertEqual(curve[-1]["total"], 4)
        self.assertEqual(list(study.curve(rows, include_questions=True))[-1]["n"], 3)
        counts = study.aggregate(rows, "final")
        self.assertEqual(counts["test"]["returned_complete"], 1)
        self.assertEqual(counts["test/questions"]["n"], 1)
