import ast
from pathlib import Path
import tempfile
import unittest

from cadbench import sweeps
from cadbench.design import build
from cadbench.fixtures import write_rows
from cadbench.phase1 import ROOT, run
from cadbench.roundtrip import verify

SINGLE = """import cadquery as cq
length = 12
radius = 2
path = cq.Workplane("XZ").lineTo(0, length)
part = cq.Workplane("XY").circle(radius).sweep(path)
show_object(part)
"""
MULTI = """import cadquery as cq
length = 12
radius = 2
path = cq.Workplane("XZ").lineTo(length, 0)
part = (cq.Workplane("YZ").circle(radius).workplane(offset=length)
    .circle(radius / 2).sweep(path, multisection=True))
"""


class SweepTests(unittest.TestCase):
    def test_reject_unsupported_paths_or_calls(self):
        for source in (
            SINGLE + "open('ignored')",
            SINGLE.replace(".sweep(path)", ".sweep(path, makeSolid=False)"),
            SINGLE.replace(".lineTo(0, length)", ".spline([(0,0),(1,unknown),(2,12)])"),
            SINGLE.replace("radius = 2", "radius = dangerous()"),
            MULTI.replace("multisection=True", "multisection=False"),
            MULTI.replace("offset=length", "offset=0"),
            MULTI + "another=cq.Workplane('XY').circle(2).sweep(path)",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                sweeps.extract(ast.parse(source))

    def test_scale_changes_circle_on_fixed_spline(self):
        source = SINGLE.replace(".lineTo(0, length)", ".spline([(0,0),(0.2,6),(1,12)])")
        graph = sweeps.extract(ast.parse(source))
        a, _ = build(graph)
        b, _ = build(graph, {"radius": 1.5})
        self.assertGreater(a.Volume(), b.Volume())
        with self.assertRaises(ValueError):
            build(graph, {"radius": 0})

    def test_native_and_reimport_against_analytic_solids(self):
        import cadquery as cq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = []
            for name, code in [("single", SINGLE), ("multi", MULTI)]:
                source = root / (name + ".py")
                source.write_text(code)
                tests = []
                for i, patch in enumerate([{}, {"length": 16}, {"radius": 2.5}]):
                    r, h = patch.get("radius", 2), patch.get("length", 12)
                    solid = (
                        cq.Solid.makeCylinder(r, h)
                        if name == "single"
                        else cq.Solid.makeCone(r, r / 2, h, (0, 0, 0), (1, 0, 0))
                    )
                    path = root / f"{name}-{i}.brep"
                    solid.exportBrep(str(path))
                    tests.append(dict(set=patch, reference=path.name))
                specs.append(
                    dict(source=source.name, reference=tests[0]["reference"], edits=tests[1:])
                )
            write_rows(root / "manifest.jsonl", specs)
            report = run(specs, root, root / "converted", 2)
            self.assertEqual(
                report["grades"], {"A": 2}, (root / "converted/records.jsonl").read_text()
            )
            replay = verify(root)
            self.assertEqual(replay["comparisons_passed"], 12, replay)

    def test_editable_interpolation_path(self):
        import cadquery as cq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            targets = []
            for i, patch in enumerate([{}, {"height": 14}, {"bend": 1.6}]):
                h, b = patch.get("height", 12), patch.get("bend", 1)
                path = cq.Workplane("XZ").spline([(0, 0), (b / 5, h / 2), (b, h)])
                ref = root / f"rod-{i}.brep"
                cq.Workplane("XY").circle(1).sweep(path).val().exportBrep(str(ref))
                targets.append(dict(set=patch, reference=ref.name))
            specs = [
                dict(
                    source=str(ROOT / "examples/spatial/bent_rod.py"),
                    reference=targets[0]["reference"],
                    edits=targets[1:],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            report = run(specs, root, root / "converted", timeout=240)
            self.assertEqual(report["grades"], {"A": 1})
            self.assertEqual(verify(root)["comparisons_passed"], 6)
