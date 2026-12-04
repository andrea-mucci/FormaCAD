from pathlib import Path
import tempfile
import unittest

from cadbench.relative import DEMO, centers, compile_graph, export, parse
from cadbench.relative_data import data
from cadbench.relative_eval import transfer


class RelativeTests(unittest.TestCase):
    def setUp(self):
        self.r = dict(
            parameters=dict(width=120, depth=80, thickness=8, diameter=7, x=15, y=12),
            pattern=dict(x_from="left", y_from="bottom", mirror="both"),
            edits=[],
        )

    def test_resize_and_signed_center(self):
        self.assertEqual(centers(self.r), [(-45, -28), (-45, 28), (45, -28), (45, 28)])
        self.assertEqual(centers(self.r, {"width": 140, "depth": 90})[0], (-55, -33))
        self.r["pattern"].update(x_from="center", y_from="top", mirror="y")
        self.r["parameters"]["x"] = -7
        compile_graph(self.r)
        self.assertEqual(centers(self.r, {"width": 140}), [(-7, 28), (-7, -28)])

    def test_reject_collisions_and_bad_edits(self):
        for edit in [
            {"width": 30},
            {"x": 2},
            {"y": 40},
            {"diameter": 25},
            {"z": 10},
            {"width": 120},
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                compile_graph(dict(self.r, edits=[edit]))
        for bad in [
            DEMO + " except one",
            DEMO.replace("7 mm", "7"),
            DEMO.replace("8 mm", "1/2 in"),
        ]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_held_out_order_and_edit_identity(self):
        seen = set()
        orders = set()
        for r in data():
            text = tuple(r["words"])
            self.assertNotIn(text, seen)
            seen.add(text)
            order = tuple(r["bindings"])
            if r["split"] in ("train", "validation"):
                orders.add(order)
            if r["split"] == "order":
                self.assertNotIn(order, orders)
        row = dict(bindings=["depth", "width"], request={"edits": [dict(width=130, depth=76)]})
        pred = dict(bindings=[dict(parameter="width"), dict(parameter="depth")])
        self.assertEqual(transfer(row, pred), dict(width=76, depth=130))

    def test_native_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            result = export(dict(self.r, edits=[{"width": 140}, {"x": 18}]), Path(d) / "plate")
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["checks"]), 3)
            self.assertAlmostEqual(
                result["checks"][0]["volume_mm3"], result["checks"][2]["volume_mm3"], places=6
            )
