"""Multi-source dimensions, language, edit guards and native round trips."""

from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import import_fc, import_cq
from cadbench.constraints2 import cases, parse, apply
from cadbench.constraints2_eval import reference, weighted
from cadbench.design import build, compare_shapes, resolve
from cadbench.unified_geometry import compile_graph, expand_parameters, export, restore_frames


class Constraints(unittest.TestCase):
    def test_language_and_single_source_passthrough(self):
        for s in [
            "Set feature 3 x to half the diameter of feature 2.",
            "Link feature 4 diameter to feature 2 diameter.",
            "Make feature 4 recess half the height of its parent.",
        ]:
            self.assertIsNone(parse(s))
        v = parse(
            "Set the X coordinate of the third feature to the midpoint between feature 1 X and feature 2 X minus 0.2 cm."
        )
        self.assertEqual((v["target"], v["field"], v["offset"]), (3, "x", -2))
        self.assertEqual(v["terms"], [dict(source=i, source_field="x", scale=0.5) for i in (1, 2)])
        v = parse(
            "feature 4 diameter = 1/2 * feature 1 diameter + 0.25 times parent height - plate thickness + 0.5 in"
        )
        self.assertEqual([t["scale"] for t in v["terms"]], [0.5, 0.25, -1])
        self.assertEqual(v["offset"], 12.7)
        v = parse(
            "Set feature 3 angle to the mean of feature 1 angle and feature 2 tilt plus 5 degrees"
        )
        self.assertEqual(v["offset"], 5)
        for bad in [
            "Set feature 3 x to the midpoint of feature 1 x",
            "Set feature 3 x to the sum of feature 1 x and feature 2 x except Sundays",
            "Set feature 3 x to feature 1 x plus feature 2 x minus 3 degrees",
            "Set feature 3 x to 1/0 times feature 1 x plus feature 2 x",
        ]:
            with self.subTest(text=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_all_bindings_and_contrasts(self):
        by_layout = {}
        for c in cases():
            a = dict(request=deepcopy(c["base"]), questions=[])
            for text in c["commands"]:
                apply(a, parse(text))
            self.assertEqual(a["request"], c["target"] | dict(edits=[]))
            self.assertEqual(expand_parameters(a["request"]), c["base"]["parameters"])
            nominal, variants = by_layout.setdefault(c["layout"], (c["base"], set()))
            self.assertEqual(c["base"], nominal)
            variants.add(
                tuple(
                    tuple(sorted(expand_parameters(a["request"], patch).items()))
                    for patch in c["target"]["edits"]
                )
            )
        self.assertEqual([len(v) for _, v in by_layout.values()], [6] * 4)

    def test_atomic_failure_and_alias(self):
        c = next(cases())
        a = dict(request=deepcopy(c["base"]), questions=[])
        for text in [
            "Set feature 3 x to the midpoint of feature 1 x and feature 1 x",
            "Set feature 3 x to the midpoint of feature 1 x and feature 4 x",
            "Set feature 3 x to the midpoint of feature 1 x and feature 2 x plus 1 mm",
            "Set feature 3 x to the midpoint of feature 1 x and parent x",
            "Set feature 3 x to the midpoint of feature 1 x and feature 2 angle",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                apply(a, parse(text))
            self.assertEqual(a, dict(request=c["base"], questions=[]))
        # A shared, already-negated X parameter must contribute with its actual sign.
        f = a["request"]["features"]
        f[1]["x"] = "-f1_x"
        del a["request"]["parameters"]["f2_x"]
        apply(a, parse("Set feature 3 x to feature 2 x minus 4 times feature 1 height"))
        self.assertEqual(a["request"]["relations"]["f3_x"], weighted("f1_x", -1, "f1_height", -4))

    def test_malformed_conflicting_and_cyclic(self):
        r = next(cases())["target"]
        for v in [
            dict(terms=[], offset=0),
            dict(terms=[{}] * 9, offset=0),
            dict(terms=[None, None], offset=0),
            weighted("f1_x", 1, "f1_x", 2),
            weighted("f1_x", 0, "f2_x", 1),
            weighted("f1_x", True, "f2_x", 1),
            weighted("f1_x", 1, "missing", 1),
            weighted("f1_x", 1, "f3_x", 1),
            weighted("f1_x", 1, "f2_x", 1, float("nan")),
        ]:
            bad = deepcopy(r)
            bad["relations"]["f3_x"] = v
            with self.subTest(value=v), self.assertRaises(ValueError):
                compile_graph(bad)
        graph = compile_graph(r)
        for patch in [dict(f3_x=0), dict(f1_x=48), dict(thickness=80), dict(f1_height=70)]:
            with self.subTest(edit=patch), self.assertRaises(ValueError):
                resolve(graph, patch)
        bad = deepcopy(r["relations"])
        bad["f3_x"]["terms"][0]["scale"] = 0.4
        with self.assertRaises(ValueError):
            restore_frames(graph, r["features"], bad)

    def test_propagated_units(self):
        r = dict(
            parameters=dict(width=120, depth=80, thickness=10, angle1=10, angle2=20, bore=6),
            relations=dict(tilt=weighted("angle1", 0.5, "angle2", 0.5)),
            features=[
                dict(
                    kind="tilted_x",
                    x=0,
                    y=0,
                    x_from="center",
                    y_from="center",
                    mirror="none",
                    angle="tilt",
                    diameter="bore",
                )
            ],
        )
        self.assertEqual(compile_graph(r)["metadata"]["degrees"], ["angle1", "angle2"])
        r["relations"]["tilt"]["terms"][1]["source"] = "bore"
        del r["parameters"]["angle2"]
        with self.assertRaisesRegex(ValueError, "angle cannot"):
            compile_graph(r)

    def test_native_and_program_round_trip(self):
        c = next(cases())
        r = c["target"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "part"
            self.assertTrue(export(r, folder)["ok"])
            edit = dict(f1_height=14, thickness=12, f2_x=42)
            expected = reference(c, edit)
            for graph in (
                import_fc.extract(folder / "part.FCStd", folder / "ref.brep"),
                import_cq.extract(folder / "part.py"),
            ):
                self.assertEqual(graph["metadata"]["relations"], r["relations"])
                self.assertTrue(compare_shapes(expected, build(graph, edit)[0])["ok"])
            launcher = Path(__file__).resolve().parents[1] / "scripts/freecad-python"
            changed = folder / "changed.FCStd"
            subprocess.run(
                [
                    launcher,
                    "-c",
                    "import FreeCAD as App,sys; d=App.openDocument(sys.argv[1]); d.Dimensions.Param_f1_height=14; d.Dimensions.Param_thickness=12; d.Dimensions.Param_f2_x=42; d.recompute(); d.saveAs(sys.argv[2]); App.closeDocument(d.Name)",
                    folder / "part.FCStd",
                    changed,
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            reopened = import_fc.extract(changed, folder / "changed.brep")
            self.assertEqual(reopened["metadata"]["relations"], r["relations"])
            self.assertTrue(compare_shapes(expected, build(reopened)[0])["ok"])
