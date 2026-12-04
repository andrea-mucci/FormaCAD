import unittest

from cadbench.unified_transfer import score, sources, stats, transfer


class TransferTests(unittest.TestCase):
    def test_frozen_inputs_and_denominator(self):
        cases = list(sources())
        self.assertEqual(len(cases), 328)
        failed = [score((*case, None, "rejected")) for case in cases]
        totals = stats(failed)
        self.assertEqual(totals["total"], 328)
        self.assertEqual(totals["specialist_both"], 291)
        self.assertEqual(totals["both"], 0)
        self.assertEqual(totals["losses"], 291)
        self.assertEqual(totals["rejections"], {"rejected": 328})

    def test_edit_uses_first_occurrence_even_when_values_match(self):
        row = dict(bindings=["a", "b", "a"], request=dict(edits=[{"a": 9}]))
        pred = dict(bindings=[dict(parameter=k) for k in ("second", "first", "third")])
        self.assertEqual(transfer(row, pred), {"second": 9})
        pred["bindings"].pop()
        with self.assertRaises(ValueError):
            transfer(row, pred)

    def test_right_shape_wrong_binding_fails_edited_check(self):
        row = dict(
            id="fixture",
            split="test",
            prompt="fixture",
            bindings=["width", "depth", "thickness", "x", "y", "diameter"],
            request=dict(
                parameters=dict(width=80, depth=60, thickness=8, x=10, y=10, diameter=6),
                openings=[dict(kind="hole", x="x", y="y", diameter="diameter")],
                edits=[{"x": 20}],
            ),
        )
        pred = dict(
            request=dict(
                parameters=row["request"]["parameters"],
                features=[
                    dict(
                        row["request"]["openings"][0],
                        x_from="center",
                        y_from="center",
                        mirror="none",
                    )
                ],
            ),
            bindings=[
                dict(parameter=k) for k in ("width", "depth", "thickness", "y", "x", "diameter")
            ],
        )
        result = score(("position-plus", row, dict(both=True), pred, None))
        self.assertTrue(result["nominal"])
        self.assertFalse(result["edited"])
        self.assertFalse(result["both"])
        self.assertEqual(result["mapped_edit"], {"y": 20})
