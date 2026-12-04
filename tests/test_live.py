"""Exercise cross-sketch edge projection without depending on the pinned corpus."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.phase1 import ROOT, read_shape, run


SOURCE = """
import FreeCAD as App, Part, Sketcher, sys
doc=App.newDocument()
body=doc.addObject("PartDesign::Body","Body")
body.Origin.OriginFeatures
def profile(name,r):
    sk=body.newObject("Sketcher::SketchObject",name)
    sk.AttachmentSupport=[(doc.XY_Plane,[""])]
    sk.MapMode="FlatFace"
    sk.addGeometry(Part.Circle(App.Vector(4,2,0),App.Vector(0,0,1),r),False)
    sk.addConstraint(Sketcher.Constraint("Radius",0,r))
    return sk
a=profile("Sketch",8.0)
a.addConstraint(Sketcher.Constraint("DistanceX",0,3,4.0))
a.addConstraint(Sketcher.Constraint("DistanceY",0,3,2.0))
pad=body.newObject("PartDesign::Pad","Pad")
pad.Profile=a
pad.Length=10
doc.recompute()
b=profile("Sketch001",2.0)
b.addExternal(a.Name,"Edge1")
b.addConstraint(Sketcher.Constraint("Coincident",0,3,-3,3))
cut=body.newObject("PartDesign::Pocket","Pocket")
cut.Profile=b
cut.Reversed=True
cut.Length=5
doc.recompute()
assert a.FullyConstrained and b.FullyConstrained and body.Shape.isValid()
doc.saveAs(sys.argv[1])
a.setDatum(1,App.Units.Quantity("6 mm"))
doc.recompute()
assert abs(b.Geometry[0].Center.x-6)<1e-7
body.Shape.exportBrep(sys.argv[2])
"""

EDIT = """
import FreeCAD as App, Part, Sketcher, sys
doc=App.openDocument(sys.argv[1])
doc.Dimensions.Param_Sketch_C1=6
doc.recompute()
assert doc.Sketch001.ExternalGeometry[0][0]==doc.Sketch
assert abs(doc.Sketch001.Geometry[0].Center.x-6)<1e-7
doc.saveAs(sys.argv[2])
"""


def native(script, *args):
    result = subprocess.run(
        [ROOT / "scripts/freecad-python", "-", *args],
        input=script,
        text=True,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise AssertionError(result.stderr[-1500:])


class LiveSketchTests(unittest.TestCase):
    def test_external_projection_survives_native_edit_and_resave(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, reference = root / "source.FCStd", root / "edit.brep"
            native(SOURCE, source, reference)
            snapshot = import_fc.extract(source, root / "snapshot.brep", snapshot=True)
            self.assertEqual(snapshot["metadata"]["history_scope"], "profile_snapshot")
            spec = dict(
                source=source.name, edits=[dict(set={"Sketch_C1": 6}, reference=reference.name)]
            )
            report = run([spec], root, root / "converted")
            out = root / "converted/00000"
            record = json.loads((out / "record.json").read_text())
            # One edit without a full source audit must not promote this example.
            self.assertEqual(report["grades"], {"B": 1}, record.get("error"))
            self.assertEqual(record["history_scope"], "original_constraints")
            g = import_cq.extract(out / "part.py")
            self.assertEqual(g["metadata"]["history_scope"], "original_constraints")
            g["nodes"][0]["steps"][1]["external"][0][0] = "Sketch001"
            with self.assertRaisesRegex(ValueError, "external edge"):
                resolve(g)
            edited = root / "edited.FCStd"
            native(EDIT, out / "native/part.FCStd", edited)
            g = import_fc.extract(edited, root / "stored.brep")
            self.assertEqual(g["parameters"]["Sketch_C1"], 6)
            self.assertTrue(compare_shapes(build(g)[0], read_shape(reference))["ok"])
