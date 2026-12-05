import copy
import unittest
from unittest.mock import patch

from cadbench import affine, fields15, human15, sections15

PLATE = """Stock
thickness = 0.75 cm
width = 168 mm
depth = 74 mm
Place a horizontal slot
x = −51 mm
y = 0 mm
length = 24 mm
width = 7 mm
Make a boss
x = 0 mm
y = 16 mm
diameter = 13 mm
height = 3 mm
Cut a rectangular window
x = 47 mm
y = match the horizontal slot
length = 27 mm
width = 7 mm"""


class Sections(unittest.TestCase):
    def test_roles_and_replay(self):
        a = sections15.predict(PLATE)
        q = a["request"]
        self.assertEqual([f["kind"] for f in q["features"]], ["slot_x", "boss", "rectangle"])
        self.assertEqual(q["parameters"]["thickness"], 7.5)
        self.assertEqual(q["parameters"]["f1_x"], -51)
        self.assertEqual(affine.expand_parameters(q, {"f1_y": 8})["f3_y"], 8)
        self.assertIn("f3_width", q["parameters"])
        for e in a["trace"]["evidence"].values():
            self.assertEqual(PLATE[slice(*e["span"])], e["text"])
        b = sections15.revise(a, {"f1_width": "f3_width"})
        self.assertEqual(affine.expand_parameters(b["request"], {"f3_width": 5})["f1_width"], 5)
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            sections15.revise(b, {"f3_width": "f1_width"})
        tampered = copy.deepcopy(a)
        tampered["trace"]["choices"] = []
        with self.assertRaises(ValueError):
            sections15.replay(tampered)

    def test_neural_disagreement_needs_confirmation(self):
        with patch("cadbench.model15.reference_scores", return_value={0: 0.1, 1: 0.9}):
            a = sections15.predict(PLATE)
        self.assertTrue(any(c["key"] == "f3_y" and c["required"] for c in a["trace"]["choices"]))
        b = sections15.revise(a, {"f3_y": "f1_y"})
        self.assertFalse(b["questions"])

    def test_reject_lossy_inputs(self):
        for original, replacement in [
            ("27 mm", "27"),
            ("27 mm", "27 mm\nradius = 2 mm"),
            ("27 mm", "27 inches"),
            ("match the horizontal slot", "match the diameter"),
            ("match the horizontal slot", "match feature 1 plus 2 mm"),
            ("a boss", "a tapered boss"),
            ("a boss", "two bosses"),
            ("y = 16 mm", "x = 16 mm"),
            ("width = 168 mm", "width = 168 mm\nwidth = 167 mm"),
        ]:
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                sections15.predict(PLATE.replace(original, replacement))

    def test_partial_review(self):
        labels = dict(
            operations=["slot_x", "boss", "rectangle"], counts=[1, None, 1], sources={"f3_y": 1}
        )
        rows = human15.examples(PLATE, labels)
        self.assertEqual(
            rows[1]["references"],
            [dict(phrase="match the horizontal slot", candidates=[0, 1], source=0)],
        )
        self.assertEqual(len(human15.examples(PLATE, labels | dict(sources={}))), 1)
        for key, value in [("f3_y", 2), ("f3_width", 1), ("f1_y", 3), ("f8_y", None)]:
            with self.assertRaises(ValueError):
                human15.examples(PLATE, labels | dict(sources={key: value}))

    def test_absolute_ordinal_cannot_skip_incompatible_feature(self):
        fs = [dict(kind="hole", diameter=True), dict(kind="rectangle", length=True)]
        with self.assertRaises(ValueError):
            fields15.sources("match first feature", "length", fs)
        self.assertEqual(fields15.sources("match second feature", "length", fs), ([1], [1]))
