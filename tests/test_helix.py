import ast
from pathlib import Path
import tempfile
import unittest

from cadbench import helix, plates
from cadbench.fixtures import write_rows
from cadbench.phase1 import run
from cadbench.roundtrip import verify

COIL = """import cadquery as cq
r=1
p=2
h=0.75
w=cq.Wire.makeHelix(p,h,r)
path=cq.Workplane(obj=w)
part=cq.Workplane("XZ").center(r,0).polyline([(-.2,.1),(0,.05),(0,.35),(-.2,.3)]).close().sweep(path,isFrenet=True)
show_object(part)
"""
FACE = """import cadquery as cq
rim=[(0,0,0),(0,10,0),(0,10,10),(0,0,10)]
points=[(4,5,5)]
face=cq.Workplane("XY").interpPlate(rim,points,0)
face=face.translate((0,3*12,-1))
show_object(face)
"""


class HelixTests(unittest.TestCase):
    def test_reject_unsupported_paths_and_calls(self):
        for source in [
            COIL.replace("True", "False"),
            COIL.replace("p,h,r", "p,h,r,lefthand=True"),
            COIL.replace("p=2", "p=.2"),
            COIL.replace("r=1", "r=.15"),
            COIL.replace("h=0.75", "h=1000"),
            COIL.replace("obj=w", "obj=other"),
            COIL + "print(part)",
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                helix.extract(ast.parse(source))

    def test_volume_proof_requires_two_agreeing_integrations(self):
        import cadquery as cq
        from cadbench.design import metrics
        from cadbench.phase1 import volume_change

        box = cq.Solid.makeBox(10, 10, 10)
        hole = box.cut(cq.Solid.makeCylinder(3, 10, (5, 5, 0)))
        a, b = metrics(box), metrics(hole)
        self.assertEqual(a["bounds_mm"], b["bounds_mm"])
        proof = volume_change(box, hole, a, b)
        self.assertEqual(proof["status"], "different_volumes")
        self.assertFalse(proof["ok"])  # Never certifies equality.
        self.assertIsNone(volume_change(box, box, a, a))
        self.assertIsNone(volume_change(box, box, a, b))  # contradictory ordinary estimate
        tiny = box.cut(cq.Solid.makeCylinder(0.1, 10, (5, 5, 0)))
        self.assertIsNone(volume_change(box, tiny, a, metrics(tiny)))

    def test_live_spine_and_reimport(self):
        import cadquery as cq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "coil.py").write_text(COIL)
            for name, height in [("base", 0.75), ("edit", 1)]:
                path = cq.Wire.makeHelix(2, height, 1)
                part = (
                    cq.Workplane("XZ")
                    .center(1, 0)
                    .polyline([(-0.2, 0.1), (0, 0.05), (0, 0.35), (-0.2, 0.3)])
                    .close()
                    .sweep(cq.Workplane(obj=path), isFrenet=True)
                )
                part.val().exportBrep(str(root / f"{name}.brep"))
            specs = [
                dict(
                    source="coil.py",
                    reference="base.brep",
                    edits=[dict(set=dict(h=1), reference="edit.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            report = run(specs, root, root / "converted", timeout=300)
            self.assertEqual(
                report["grades"], {"A": 1}, (root / "converted/records.jsonl").read_text()
            )
            self.assertIn("PCURVE(", (root / "converted/00000/native/edit-0.step").read_text())
            self.assertEqual(verify(root)["comparisons_passed"], 4)

    def test_open_plate_is_separate_and_placed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "face.py"
            path.write_text(FACE)
            report = plates.run(path, root / "out")
            self.assertIsNone(report["solid_grade"])
            self.assertEqual(report["shift_mm"], (0, 36, -1))
            self.assertLess(report["records"][0]["step"]["max_pole_error_mm"], 1e-6)
            for source in [
                FACE + "print(face)",
                FACE.replace("points,0", "points,1"),
                FACE.replace("3*12", "unknown()"),
            ]:
                with self.assertRaises(ValueError):
                    plates.extract(ast.parse(source))
