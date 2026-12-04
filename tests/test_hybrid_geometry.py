import itertools
import math
from pathlib import Path
import tempfile
import unittest

from cadbench import hybrid_geometry as geo
from cadbench.design import build, compare_shapes, resolve
from cadbench.import_cq import extract


def representative_recipes():
    dimensions = dict(
        plate=[80, 60, 12],
        disk=[80, 12],
        bore=[10],
        square=[10],
        boss=[10, 5],
        pocket=[10, 4],
        xholes=[6],
        yholes=[6],
        xposts=[6, 3],
        yposts=[6, 3],
        corners=[5],
        studs=[5, 6],
    )
    for ops in itertools.product(geo.ZONES[0], *[(None, *zone) for zone in geo.ZONES[1:]]):
        tokens = []
        values = []
        for op in filter(None, ops):
            tokens.append(op)
            for dim in dimensions[op]:
                tokens.append(f"@{len(values)}")
                values.append(dim)
        yield tokens, values


class HybridGeometryTests(unittest.TestCase):
    def test_every_operation_combination_compiles(self):
        examples = list(representative_recipes())
        self.assertEqual(len(examples), 150)
        for tokens, values in examples:
            graph = geo.compile_graph(tokens, values)
            resolved, _ = resolve(graph)
            self.assertEqual(resolved[-1]["id"], graph["final"])
            self.assertGreater(geo.analytical_volume(tokens, values), 0)

    def test_slot_permutation_and_shared_edit_survive_cadquery(self):
        tokens = "plate @3 @2 @1 bore @0 xposts @0 @4 corners @0".split()
        values = [6, 10, 60, 80, 4]
        graph = geo.compile_graph(tokens, values)
        nominal, code = build(graph)
        self.assertAlmostEqual(nominal.Volume(), 80 * 60 * 10 + math.pi * 9 * (2 * 4 - 5 * 10))
        self.assertTrue(compare_shapes(geo.oracle(tokens, values), nominal)["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.py"
            path.write_text(code)
            rebuilt = extract(path)
        edited = [8, 10, 60, 96, 4]
        for g in (graph, rebuilt):
            part, _ = build(g, {"p0": 8, "p3": 96})
            self.assertTrue(compare_shapes(geo.oracle(tokens, edited), part)["ok"])

    def test_blind_and_additive_features(self):
        for recipe, values in [
            ("disk @0 @1 pocket @2 @3 yposts @4 @3 studs @4 @3", [72, 12, 10, 4, 6]),
            ("disk @0 @1 square @2 xholes @3 studs @4 @5", [78, 11, 9, 5, 4, 8]),
            ("plate @0 @1 @2 boss @3 @4 yholes @5", [82, 64, 12, 10, 4, 6]),
        ]:
            tokens = recipe.split()
            part, _ = build(geo.compile_graph(tokens, values))
            self.assertTrue(compare_shapes(geo.oracle(tokens, values), part)["ok"])

    def test_wrong_axis_same_volume_rejected(self):
        values = [64, 12, 6]
        wrong, _ = build(geo.compile_graph("disk @0 @1 xholes @2".split(), values))
        target = geo.oracle("disk @0 @1 yholes @2".split(), values)
        self.assertAlmostEqual(wrong.Volume(), target.Volume())
        self.assertFalse(compare_shapes(target, wrong)["ok"])

    def test_reject_malformed_recipes(self):
        for tokens, values in [
            ("disk @0 @1 bore @0;f()", [20, 5]),
            ("plate @0 @0 @0", [True]),
            ("disk @0 @1", [10, math.nan]),
            ("disk @0 @1", [10, math.inf]),
            ("disk @0 @1", [12, 4, 3]),
            ("disk @00 @1", [12, 4]),
            ("disk @0 @2", [12, 4]),
            ("disk @0 @1 bore", [12, 4]),
            ("disk @0 @1 corners @1 bore @1", [60, 4]),
            ("disk @0 @1 xholes @1 yholes @1", [60, 4]),
            ("disk @0 @1 bore @1 bore @1", [60, 4]),
            ("disk @0 @1 pocket @1 @1", [60, 4]),
            ("disk @0 @1 studs @2 @1", [60, 4, 18]),
            ("disk @0 @1 square @2", [40, 4, 30]),
            ("plate @0 @0 @1 square @2 xholes @3", [40, 4, 14, 6]),
            ("plate @0 @0 @1 bore @2 xholes @3", [40, 4, 14, 5.999]),
        ]:
            with self.subTest(tokens=tokens, values=values), self.assertRaises(ValueError):
                geo.validate(tokens.split(), values)

    def test_graph_guards_survive_edits(self):
        geo.validate(["disk", "@0", "@1"], [1000, 0.1])
        graph = geo.compile_graph(
            "plate @0 @1 @2 pocket @3 @4 xholes @5".split(), [80, 60, 10, 12, 4, 6]
        )
        for change in [dict(p0=35), dict(p1=10), dict(p4=10), dict(p5=0.01), dict(p2=1001)]:
            with self.assertRaises(ValueError):
                resolve(graph, change)
