"""Affine dependencies must remain live through both project export formats."""

from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.unified_geometry import (
    compile_graph,
    expand_parameters,
    export,
    oracle,
    restore_frames,
)


def link(source, scale=1, offset=0):
    return dict(source=source, scale=scale, offset=offset)


def feature(kind, x=0, y=0, **dims):
    return dict(kind=kind, x=x, y=y, x_from="center", y_from="center", mirror="none", **dims)


def sample():
    return dict(
        parameters=dict(width=180, depth=100, thickness=10, outer=36, rise=12),
        relations=dict(
            bore=link("pilot", 0.5, -1),
            pilot=link("outer", 0.5),
            floor_depth=link("rise", 0.5, 2),
            other=link("width", -0.25),
        ),
        features=[
            feature("boss", "other", diameter="outer", height="rise"),
            feature("hole", "-other", diameter="pilot"),
            feature("boss_pocket", parent=1, diameter="bore", recess="floor_depth"),
        ],
        edits=[dict(outer=40), dict(rise=8), dict(width=200)],
    )


class AffineTests(unittest.TestCase):
    def test_chain_edited_against_explicit_dimensions(self):
        r = sample()
        old = deepcopy(r)
        graph = compile_graph(r)
        self.assertEqual(r, old)
        self.assertEqual(expand_parameters(r)["bore"], 8)
        self.assertEqual(graph["metadata"]["relations"], r["relations"])
        p = r["parameters"] | dict(
            outer=40, rise=8, width=200, pilot=20, bore=9, floor_depth=6, other=-50
        )
        target = oracle(dict(parameters=p, features=r["features"]), {})
        actual = build(graph, dict(outer=40, rise=8, width=200))[0]
        self.assertTrue(compare_shapes(target, actual)["ok"])
        with self.assertRaises(ValueError):
            restore_frames(graph, r["features"], r["relations"] | dict(bore=link("pilot", 0.5)))

    def test_reject_invalid_or_stale_links(self):
        for change in [
            dict(bore=link("bore")),
            dict(pilot=link("bore")),
            dict(bore=link("missing")),
            dict(outer=link("width")),
            dict(bore=link("pilot", 0)),
            dict(bore=link("pilot", True)),
            dict(bore=link("pilot", float("nan"))),
            dict(bore=link("pilot", 1, float("inf"))),
            dict(bore=link("pilot", 1, 1001)),
            dict(bore=link("pilot", 1, 20)),
            dict(bore=dict(source="pilot", scale=1)),
            dict(unused=link("outer")),
        ]:
            r = sample()
            r["relations"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compile_graph(r)
        graph = compile_graph(sample())
        for edit in [dict(bore=7), dict(outer=3), dict(outer=140), dict(rise=-6), dict(width=30)]:
            with self.assertRaises(ValueError):
                resolve(graph, edit)
        r = sample()
        r["relations"].update(temp=link("outer", 20), pilot=link("temp", 0.025))
        with self.assertRaises(ValueError):
            resolve(compile_graph(r), dict(outer=51))

    def test_angle_units_and_operator_names(self):
        r = dict(
            parameters=dict(width=100, depth=100, thickness=10, bore=4, t=10),
            relations=dict(x=link("t", -2), circle=link("bore", 1, 1)),
            features=[feature("tilted_x", diameter="circle", angle="x")],
        )
        graph = compile_graph(r)
        self.assertEqual(graph["metadata"]["degrees"], ["t"])
        self.assertEqual(graph["nodes"][1]["axis"], "x")
        with self.assertRaises(ValueError):
            resolve(graph, dict(t=24))
        r["relations"]["x"] = link("bore", -2)
        del r["parameters"]["t"]
        with self.assertRaisesRegex(ValueError, "angle cannot"):
            compile_graph(r)

    def test_profile_expressions(self):
        r = dict(
            parameters=dict(width=100, depth=100, thickness=10, bore=6),
            relations=dict(span=link("bore", 2, 1), circle=link("width", 0.2)),
            features=[feature("slot_y", "circle", length="span", width="bore")],
        )
        graph = compile_graph(r)
        edit = dict(bore=8, width=120)
        self.assertTrue(compare_shapes(oracle(r, edit), build(graph, edit)[0])["ok"])

    def test_native_and_program_round_trip(self):
        r = sample()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "part"
            self.assertTrue(export(r, folder)["ok"])
            for g in (
                import_cq.extract(folder / "part.py"),
                import_fc.extract(folder / "part.FCStd", folder / "ref.brep"),
            ):
                self.assertEqual(g["metadata"]["relations"], r["relations"])
                self.assertEqual(g["parameters"], r["parameters"])
                edit = dict(outer=38, rise=9, width=160)
                self.assertTrue(compare_shapes(oracle(r, edit), build(g, edit)[0])["ok"])
                with self.assertRaises(ValueError):
                    resolve(g, dict(outer=3))

            # Save a real FreeCAD edit, then recover the same relationships at the new nominal size.
            launcher = Path(__file__).resolve().parents[1] / "scripts/freecad-python"
            changed = folder / "changed.FCStd"
            subprocess.run(
                [
                    launcher,
                    "-c",
                    "import FreeCAD as App,sys; d=App.openDocument(sys.argv[1]); d.Dimensions.Param_outer=38; d.recompute(); d.saveAs(sys.argv[2]); App.closeDocument(d.Name)",
                    folder / "part.FCStd",
                    changed,
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            recovered = import_fc.extract(changed, folder / "changed.brep")
            self.assertEqual(recovered["metadata"]["relations"], r["relations"])
            self.assertTrue(compare_shapes(oracle(r, dict(outer=38)), build(recovered)[0])["ok"])
