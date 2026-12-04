import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import import_fc, import_cq
from cadbench.phase1 import ROOT, read_shape, run
from cadbench.design import build, compare_shapes, resolve


SOURCE = """
import FreeCAD as App, Part, Sketcher, sys
v=App.Vector
doc=App.newDocument()
body=doc.addObject("PartDesign::Body","Body")
sk=body.newObject("Sketcher::SketchObject","Sketch")
sk.addGeometry(Part.Circle(v(3,2,0),v(0,0,1),2),False)
sk.Placement=App.Placement(v(4,5,6),App.Rotation(v(1,0,0),35))
pad=body.newObject("PartDesign::Pad","Pad")
pad.Profile=sk
pad.Length=8
doc.recompute()
doc.saveAs(sys.argv[1])
sk.Placement=App.Placement(v(4,5,6)+sk.Placement.Rotation.multVec(v(0,0,3)),sk.Placement.Rotation)
doc.recompute()
body.Shape.exportBrep(sys.argv[2])
"""


class AttachedPlaneTests(unittest.TestCase):
    def test_legacy_pattern_count_is_not_assumed(self):
        from cadbench.fc_planes import pattern, LINEAR

        with self.assertRaisesRegex(ValueError, "legacy pattern"):
            pattern({"Overlap": None}, LINEAR, "Pocket", {})

    def test_tilted_pad_normal_shift_and_reimport_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.FCStd"
            ref = root / "shift.brep"
            subprocess.run(
                [ROOT / "scripts/freecad-python", "-", src, ref],
                input=SOURCE,
                text=True,
                check=True,
                capture_output=True,
                timeout=60,
            )
            edit = {"Sketch_NormalShift": 3}
            report = run(
                [dict(source=src.name, edits=[dict(set=edit, reference=ref.name)])],
                root,
                root / "converted",
            )
            self.assertEqual(
                report["grades"], {"B": 1}, (root / "converted/records.jsonl").read_text()
            )
            out = root / "converted/00000"
            self.assertTrue(
                all(c["passed"] for c in json.loads((out / "record.json").read_text())["checks"])
            )
            for g in [
                import_fc.extract(out / "native/part.FCStd", root / "saved.brep"),
                import_cq.extract(out / "part.py"),
            ]:
                self.assertEqual(g["metadata"]["history_scope"], "profile_snapshot")
                self.assertTrue(compare_shapes(build(g, edit)[0], read_shape(ref))["ok"])
                with self.assertRaises(ValueError):
                    resolve(g, {"Pad_Length": -1})
                g["nodes"][0]["steps"][0]["q"] = [1, 1, 1, 1]
                with self.assertRaises(ValueError):
                    resolve(g)
