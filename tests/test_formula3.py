"""Neural relation generation, copy fidelity, and graph guards."""

from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from cadbench import constraints2, formula3 as f, formula3_data as d


class Formula(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = f.load()

    def test_no_grammar_fallback(self):
        with patch.object(constraints2, "parse", side_effect=AssertionError):
            a = self.model.translate(
                "Use the average of feature 1 x and feature 2 x for feature 3 x"
            )
            self.assertEqual(a["method"], "formula3")
            self.assertEqual(a["target"], 3)
            self.assertEqual(
                a["terms"], [dict(source=j, source_field="x", scale=0.5) for j in [1, 2]]
            )

    def test_copies_unseen_numbers_and_offset(self):
        a = self.model.translate(
            "Set feature 9 diameter to 17/23 times feature 2 height minus 0.327 times plate thickness plus 0.85 cm"
        )
        self.assertEqual([t["scale"] for t in a["terms"]], [17 / 23, -0.327])
        self.assertEqual(a["offset"], 8.5)

    def test_bad_formulas(self):
        base = "Set feature 3 x to feature 1 x plus feature 2 x"
        self.assertTrue(f.candidate(base))
        self.assertFalse(f.candidate("Link feature 3 diameter to feature 1 diameter."))
        for text in [
            "Do not " + base,
            base + " plus",
            base + " minus 1 degree",
            base + " unless the part is wide",
            base.replace("plus", "times"),
            base.replace("plus", "divided by"),
            base.replace("plus", "plus 1/0 times"),
            base.replace("feature 2", "feature 4"),
            base + " plus 2 mm plus 2 mm",
            base + " plus plate width squared",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.model.translate(text)

    def test_copy_must_be_consumed(self):
        text = "Set feature 4 diameter to 0.125 times feature 2 height plus plate thickness"
        _, items = f.lex(text)
        with self.assertRaises(ValueError):
            f.expression(text, items, ["target", "one", "one"])

    def test_dependency_checked(self):
        request = next(constraints2.cases())["target"]
        request["parameters"]["f3_x"] = 0
        del request["relations"]["f3_x"]
        a = dict(request=request, questions=[])
        link = self.model.translate(
            "Keep feature 3 x at the midpoint between feature 1 x and feature 2 x plus 2 mm"
        )
        with self.assertRaisesRegex(ValueError, "nominal"):
            constraints2.apply(a, link)

    def test_checkpoint_and_split(self):
        report = json.loads(f.REPORT.read_text())
        self.assertEqual(report["sha256"], sha256(f.WEIGHTS.read_bytes()).hexdigest())
        self.assertFalse(set(d.WRAPS["train"]) & set(d.WRAPS["test"]))
        self.assertEqual(sum(s["n"] for s in report["test"].values()), report["data"]["test"]["n"])
