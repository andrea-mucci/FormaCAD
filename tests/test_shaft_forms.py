import unittest

from scripts import check_shaft_forms, dialogue_benchmark


class ShaftForms(unittest.TestCase):
    def test_supply_labels_preserving_every_value(self):
        forms = list(check_shaft_forms.forms())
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
