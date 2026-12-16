from pathlib import Path
import unittest
from unittest.mock import patch

from formacad.eval import design_retention
from scripts import check_shaft_forms, dialogue_benchmark


class ShaftForms(unittest.TestCase):
    def test_supply_labels_preserving_every_value(self):
        self.check_forms(list(check_shaft_forms.forms()))
        self.check_forms(list(check_shaft_forms.forms(design_retention)))

    def check_forms(self, forms):
        self.assertEqual(len(forms), 288)
        self.assertEqual(len({case.text for case in forms}), 288)
        keys = (
            "diameter",
            "length",
            "wall",
            "height",
            "flange",
            "clearance",
            "tolerance",
            "span",
            "shell",
        )
        for start in range(0, len(forms), 3):
            triple = forms[start : start + 3]
            barrel, inserted, ambiguous = triple
            self.assertEqual(barrel.target, inserted.target)
            self.assertIsNone(ambiguous.target)
            self.assertEqual("spacer" in barrel.target.ops, "sleeve spacer" in barrel.text)
            expected = tuple(barrel.target.values[key] for key in keys)
            for case, q in zip(
                triple, dialogue_benchmark.queries(triple, bindings=True), strict=True
            ):
                label = check_shaft_forms.LABELS[case.issue]
                self.assertEqual(case.text.replace(label, "barrel length"), barrel.text)
                self.assertEqual(tuple(map(float, q.numbers)), expected)

    def test_retention_uses_fresh_forms_for_both_releases(self):
        expected = list(check_shaft_forms.forms(design_retention))
        releases = [Path("prior"), Path("main")]

        def score(panel, rows, folder, *, current, retention, **kwargs):
            self.assertTrue(retention)
            self.assertEqual(folder, releases[int(current)])
            self.assertEqual(panel, expected)
            for row in rows:
                grade = dict(returned=False, exact=False)
                row["network" if current else "previous"] = [grade] * 3
                row["consensus" if current else "previous_consensus"] = [grade]
            return 1

        with (
            patch.object(check_shaft_forms.check_familiar, "_apply", side_effect=score),
            patch.object(
                check_shaft_forms.private_io, "read_unique", return_value={"vocab": ["mm"]}
            ),
        ):
            result = check_shaft_forms.run(*releases, retention=True)
        for label in check_shaft_forms.LABELS:
            for arm in ("previous", "network", "previous_consensus", "consensus", "parser"):
                expected_n = 288 if arm in {"previous", "network"} else 96
                self.assertEqual(result[label][arm]["attempts"], expected_n)
