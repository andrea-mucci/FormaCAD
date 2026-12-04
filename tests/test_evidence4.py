"""Explicit instructions outrank a geometrically convenient reinterpretation."""

import unittest
from cadbench import evidence4, example4, gen4, search4


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = gen4.load()

    def test_trial_changes_order_but_still_asks(self):
        a = self.model.inspect(example4.PROBE)
        self.assertTrue(a["selection"]["geometry_changed"])
        self.assertTrue(a["clarification"]["required"])
        self.assertEqual(a["request"]["features"][1]["x_from"], "right")
        self.assertEqual([c["geometry"]["probe"]["ok"] for c in a["candidates"]], [True, False])
        self.assertEqual(search4.answer(a, 2)["request"]["features"][1]["x_from"], "left")

    def test_center_and_edge_are_distinct(self):
        q = "Plate width 160 mm, depth 90 mm, thickness 7 mm. Through hole, single, X 24 mm from either the center or the right edge, center Y 9 mm, diameter 5 mm."
        a = self.model.inspect(q)
        self.assertEqual(
            {v["request"]["features"][0]["x_from"] for v in a["candidates"]}, {"center", "right"}
        )
        self.assertTrue(a["clarification"])

    def test_impossible_anchor_and_depth(self):
        for text in [
            "Through hole, single, right inset 2 mm, center Y 0 mm, diameter 10 mm.",
            "Blind round pocket, single, center X 10 mm, center Y 5 mm, diameter 12 mm, recess depth 15 mm.",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.model.inspect("Plate width 160 mm, depth 90 mm, thickness 7 mm. " + text)

    def test_stepped_opening_dimensions(self):
        for s in [
            "Counterbore, mouth diameter 0.8 cm, through diameter 9 mm.",
            "Countersink, pilot diameter 0.5 in, outer diameter 12.7 mm.",
        ]:
            with self.assertRaisesRegex(ValueError, "Which diameter"):
                self.model.inspect(s)
        evidence4.check_bore("Counterbore, mouth diameter 1 cm, through diameter 8 mm.")
        evidence4.check_bore(
            "Counterbore, through diameter 15 mm. Counterbore, mouth diameter 10 mm."
        )

    def test_check_has_no_reference_input(self):
        a = dict(
            bindings=[dict(field="x", parameter="offset")],
            request=dict(features=[dict(kind="hole", x="offset", x_from="right")]),
        )
        with self.assertRaisesRegex(ValueError, "center reference"):
            evidence4.check("center X 12 mm", a)
        evidence4.check("X inset 12 mm from the right edge", a)
