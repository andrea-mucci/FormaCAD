"""Exterior finish scope, independent geometry, edit guards and native persistence."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import (
    constraints2,
    finish4 as f,
    finish4_eval as e,
    import_cq,
    import_fc,
    unified_geometry as u,
)
from cadbench.design import build, compare_shapes
from cadbench.phase1 import read_shape


def request(phrase):
    base = dict(
        parameters=dict(width=80, depth=60, thickness=9, f1_x=-12, f1_y=8, f1_diameter=6),
        features=[
            dict(
                kind="hole",
                x="f1_x",
                y="f1_y",
                diameter="f1_diameter",
                x_from="center",
                y_from="center",
                mirror="none",
            )
        ],
    )
    a = f.apply(dict(request=base), f.split(e.BODY + " " + phrase)[1])
    return a["request"]


class Finish(unittest.TestCase):
    def test_phrases_and_units(self):
        for kind, edge, phrase in e.PHRASES:
            with self.subTest(phrase=phrase):
                prompt, s = f.split(e.BODY + " " + phrase)
                self.assertEqual(prompt, e.BODY)
                self.assertEqual((s["kind"], s["edges"], s["size"]), (kind, edge, 2))
        s = f.split(e.BODY + " Fillet the top rim to radius .125 inches.")[1]
        self.assertEqual(s["size"], 3.175)
        self.assertIsNone(f.split("Round opening 10 mm from the left edge.")[1])
        self.assertIsNone(f.split("Cut a rounded slot.")[1])
        c = next(constraints2.cases())
        self.assertEqual(f.split(c["prompt"] + " " + e.PHRASES[1][2])[0], c["prompt"])

    def test_reject_underspecified_or_unsupported(self):
        for phrase in (
            "Fillet the edges.",
            "Chamfer the hole by 2 mm.",
            "Do not fillet the top rim.",
            "Fillet the top rim by 0 mm.",
            "Chamfer the top rim to radius 2 mm.",
            "Fillet the bottom edges by 2 mm. Chamfer the top rim by 1 mm.",
        ):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                f.split(e.BODY + " " + phrase)

    def test_all_profiles(self):
        for kind, edge, phrase in e.PHRASES:
            with self.subTest(kind=kind, edge=edge):
                r = request(phrase)
                edit = {"finish_size": 3.25}
                graph = u.compile_graph(r | dict(edits=[edit]))
                ref = e.reference(kind, edge, edit)
                self.assertTrue(compare_shapes(ref, build(graph, edit)[0])["ok"])
                self.assertTrue(compare_shapes(ref, u.oracle(r, edit))["ok"])

    def test_clearance_at_every_edit(self):
        for kind, edge, phrase in e.PHRASES:
            with self.subTest(kind=kind, edge=edge):
                r = request(phrase)
                graph = u.compile_graph(r)
                with self.assertRaisesRegex(ValueError, "finish"):
                    build(graph, dict(f1_x=36.9, f1_y=26.9))
                with self.assertRaises(ValueError):
                    u.compile_graph(r | dict(edits=[dict(finish_size=30)]))
                if edge != "vertical":
                    with self.assertRaises(ValueError):
                        build(graph, dict(thickness=1))
        r = request(e.PHRASES[0][2])
        with self.assertRaises(ValueError):
            u.compile_graph(r | dict(finish=dict(kind="fillet", edges="all", size="finish_size")))

    def test_native_with_dependencies(self):
        r = next(constraints2.cases())["target"] | dict(edits=[dict(finish_size=3)])
        spec = f.split(e.BODY + " Chamfer the top exterior edges by 2 mm.")[1]
        r = f.apply(dict(request=r), spec)["request"]
        edit = dict(f1_height=14, finish_size=3.5)
        ref = u.oracle(r, edit)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "finished"
            self.assertTrue(u.export(r, d)["ok"])
            g = import_cq.extract(d / "part.py")
            self.assertEqual(g["metadata"]["plate_finish"], r["finish"])
            self.assertEqual(g["metadata"]["relations"], r["relations"])
            self.assertTrue(compare_shapes(ref, build(g, edit)[0])["ok"])
            launcher = Path(__file__).resolve().parents[1] / "scripts/freecad-python"
            changed = d / "changed.FCStd"
            subprocess.run(
                [
                    launcher,
                    "-c",
                    "import FreeCAD as App,sys; d=App.openDocument(sys.argv[1]); d.Dimensions.Param_f1_height=14; d.Dimensions.Param_finish_size=3.5; d.recompute(); d.saveAs(sys.argv[2]); App.closeDocument(d.Name)",
                    d / "part.FCStd",
                    changed,
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            graph = import_fc.extract(changed, d / "changed.brep")
            self.assertEqual(graph["metadata"]["plate_finish"], r["finish"])
            self.assertEqual(graph["metadata"]["relations"], r["relations"])
            self.assertTrue(compare_shapes(ref, read_shape(d / "changed.brep"))["ok"])
            self.assertTrue(compare_shapes(ref, build(graph)[0])["ok"])
