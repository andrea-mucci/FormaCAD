from pathlib import Path
import subprocess
import tempfile
import unittest
from cadbench import import_cq, import_fc
from cadbench.unified_geometry import compile_graph, oracle, export
from cadbench.design import build, compare_shapes, resolve


def sample():
    p = dict(
        width=160,
        depth=120,
        thickness=16,
        angle=25,
        dia=7,
        outer=20,
        height=9,
        recess=13,
        inset=24,
        row=28,
        col=32,
    )
    base = dict(x_from="center", y_from="center", mirror="none")
    return dict(
        parameters=p,
        features=[
            base
            | dict(kind="bored_boss", diameter="outer", height="height", bore="dia", x=0, y="row"),
            base
            | dict(
                kind="tilted_x",
                diameter="dia",
                angle="angle",
                x="inset",
                x_from="left",
                y="row",
                mirror="y",
            ),
            base
            | dict(
                kind="recessed_boss",
                diameter="outer",
                height="height",
                bore="dia",
                recess="recess",
                x=0,
                y="-row",
            ),
            base | dict(kind="tilted_y", diameter="dia", angle="angle", x="col", y=0, mirror="x"),
        ],
        edits=[dict(angle=-20), dict(height=12, dia=8, width=170), dict(thickness=20, recess=8)],
    )


class AdvancedGeometry(unittest.TestCase):
    def test_directions_and_dependent_cuts(self):
        req = sample()
        graph = compile_graph(req)
        part = build(graph)[0]
        self.assertTrue(compare_shapes(part, oracle(req, {}))["ok"])
        for sign in (-1, 1):
            self.assertFalse(part.isInside((-56, sign * 35, 1)))
            self.assertTrue(part.isInside((-56, sign * 21, 1)))
            self.assertFalse(part.isInside((sign * 25, 0, 1)))
            self.assertTrue(part.isInside((sign * 39, 0, 1)))
        self.assertFalse(part.isInside((0, 28, 1)))
        self.assertFalse(part.isInside((0, -28, 13)))
        self.assertTrue(part.isInside((0, -28, 11)))

    def test_guards(self):
        r = sample()
        graph = compile_graph(r)
        for patch in [
            dict(angle=46),
            dict(angle=-46),
            dict(dia=20),
            dict(recess=25),
            dict(col=5),
            dict(row=48, angle=45),
            dict(thickness=60, angle=45),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(graph, patch)
        for angle in [-45, 0, 45]:
            resolve(graph, dict(angle=angle))
        r["features"][1]["angle"] = "dia"
        with self.assertRaisesRegex(ValueError, "angle cannot"):
            compile_graph(r)

    def test_export(self):
        req = sample()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "part"
            report = export(req, out)
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["checks"]), 4)
            cq = import_cq.extract(out / "part.py")
            fc = import_fc.extract(out / "part.FCStd", Path(tmp) / "ref.brep")
            for patch in req["edits"]:
                target = oracle(req, patch)
                self.assertTrue(compare_shapes(target, build(cq, patch)[0])["ok"])
                self.assertTrue(
                    compare_shapes(
                        target, build(fc, {"Param_" + k: v for k, v in patch.items()})[0]
                    )["ok"]
                )

            # Save an actual edit, then recover the changed native file.
            launcher = Path(__file__).resolve().parents[1] / "scripts/freecad-python"
            changed = out / "changed.FCStd"
            subprocess.run(
                [
                    launcher,
                    "-c",
                    "import FreeCAD as App, sys; d=App.openDocument(sys.argv[1]); "
                    "d.Dimensions.Param_angle=-20; d.recompute(); d.saveAs(sys.argv[2]); App.closeDocument(d.Name)",
                    out / "part.FCStd",
                    changed,
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            recovered = import_fc.extract(changed, Path(tmp) / "edited.brep")
            self.assertEqual(recovered["parameters"]["Param_angle"], -20)
            self.assertTrue(compare_shapes(oracle(req, dict(angle=-20)), build(recovered)[0])["ok"])
