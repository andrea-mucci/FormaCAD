import json
from pathlib import Path
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.machining import compile_graph, export, oracle
from cadbench.phase1 import read_shape


def sample():
    return dict(
        parameters=dict(width=80, depth=48, thickness=10, gap=22, bore=6, mouth=14, recess=3),
        holes=[
            dict(
                kind="counterbore", x="-gap", y=0, diameter="bore", mouth="mouth", recess="recess"
            ),
            dict(kind="countersink", x="gap", y=0, diameter="bore", mouth="mouth"),
            dict(kind="countersink", x=0, y=0, diameter="bore", mouth="mouth", recess="recess"),
        ],
        edits=[{"gap": 18}, {"bore": 8}, {"recess": 5}],
    )


class MachiningTests(unittest.TestCase):
    def test_reject_invalid_depth_margin_and_overlap(self):
        for edit in [
            {},
            {"unknown": 1},
            {"gap": 22},
            {"gap": 12},
            {"gap": 33},
            {"mouth": 6},
            {"bore": 0},
            {"recess": 0},
            {"recess": 10},
            {"thickness": 4},
            {"bore": True},
            {"gap": float("nan")},
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                compile_graph(dict(sample(), edits=[edit]))
        graph = compile_graph(sample())
        with self.assertRaises(ValueError):
            resolve(graph, {"gap": 14})

    def test_reject_unsupported_or_unused_input(self):
        for field, value in [
            ("x", "gap*2"),
            ("y", 2),
            ("kind", "threaded"),
            ("recess", "unknown"),
            ("angle", 90),
        ]:
            r = sample()
            r["holes"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compile_graph(r)
        r = sample()
        del r["holes"][0]["recess"]
        with self.assertRaises(ValueError):
            compile_graph(r)
        r = sample()
        r["parameters"]["unused"] = 1
        with self.assertRaises(ValueError):
            compile_graph(r)

    def test_seat_sections_and_tied_edits(self):
        request = sample()
        graph = compile_graph(request)
        for edit in [{}, {"bore": 8}, {"recess": 5}]:
            shape = build(graph, edit or None)[0]
            self.assertTrue(compare_shapes(shape, oracle(request, edit))["ok"])
            solid = shape.Solids()[0]
            # Two millimetres below top the fixed-angle seat radius stays 5.
            self.assertFalse(solid.isInside((22 + 4.9, 0, 8)))
            self.assertTrue(solid.isInside((22 + 5.1, 0, 8)))
            # At the same depth the flat seat retains its entire mouth radius.
            self.assertFalse(solid.isInside((-22 + 6.9, 0, 8)))
            # Four millimetres down the flat seat is open only for the deeper edit.
            self.assertEqual(solid.isInside((-22 + 6, 0, 6)), edit.get("recess") != 5)
            # Changing the named depth changes the taper of the central seat.
            self.assertEqual(solid.isInside((5.2, 0, 8)), edit.get("recess") != 5)

    def test_native_and_source_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plate"
            result = export(sample(), out)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["checks"]), 4)
            native = json.loads((out / "native.json").read_text())
            self.assertEqual(len(native["sketches"]), 3)
            self.assertTrue(all(s["fully_constrained"] for s in native["sketches"]))
            for graph in [
                import_cq.extract(out / "part.py"),
                import_fc.extract(out / "part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                for probe in result["checks"]:
                    prefix = "Param_" if "Param_width" in graph["parameters"] else ""
                    edit = {prefix + k: v for k, v in probe["edit"].items()}
                    rebuilt = build(graph, edit or None)[0]
                    self.assertTrue(compare_shapes(rebuilt, read_shape(out / probe["step"]))["ok"])
            with self.assertRaises(FileExistsError):
                export(sample(), out)
