import unittest
from cadbench import axis_check as ac, frame as f, unified as u


def swapped(x=12, y=4):
    prompt = (
        f"Plate width 100 mm, depth 60 mm, thickness 10 mm. Hole X {x} mm, Y {y} mm, diameter 5 mm."
    )
    clauses = f.g.parse(prompt)
    a = u.assemble(
        clauses,
        [
            (dict(kind="plate"), u.STOCK),
            (
                dict(kind="hole", x_from="center", y_from="center", mirror="none"),
                ("y", "x", "diameter"),
            ),
        ],
    )
    return dict(prompt=prompt, encoder="transformer", warnings=[], questions=[], repairs=[], **a)


class AxisTests(unittest.TestCase):
    def test_corrects_both_bindings_without_mutating_input(self):
        a = swapped()
        b = ac.check(a)
        self.assertEqual(a["request"]["parameters"]["f1_x"], 4)
        self.assertEqual(b["request"]["parameters"]["f1_x"], 12)
        self.assertEqual(b["bindings"][3]["field"], "x")
        self.assertEqual(b["bindings"][4]["parameter"], "f1_y")
        self.assertTrue(b["questions"])
        self.assertEqual(ac.check(b)["request"], b["request"])

    def test_equal_values_still_need_distinct_edit_bindings(self):
        a = swapped(7, 7)
        b = ac.check(a)
        self.assertEqual(a["request"], b["request"])
        self.assertNotEqual(a["bindings"], b["bindings"])

    def test_invalid_correction_refuses(self):
        with self.assertRaisesRegex(ValueError, "conflict"):
            ac.check(swapped(4, 39))

    def test_ambiguous_hints_do_not_reassign(self):
        for text in (
            "x and y 5 mm",
            "top diameter 5 mm, left 10 mm",
            "x 5 mm y 10 mm",
            "x 5 mm, x 4 mm, y 3 mm",
            "rotate about X 20 degrees, Y 4 mm",
        ):
            self.assertEqual(list(ac.axes(text)), [])

    def test_compound_reference_edit_stays_measurable(self):
        from cadbench import frame_data, unified_eval

        row = next(r for r in frame_data.data() if r["id"] == "frames0018")
        refs = unified_eval.references(row)
        self.assertEqual(len(refs), 4)
        self.assertGreater(abs(refs[2].Volume() - refs[0].Volume()), 5)
        # An absent proposal still fails despite valid reference geometry.
        self.assertFalse(unified_eval.assess((row, {}), refs=refs)["final"]["all_states"])
