"""Independent FreeCAD source, generated locally without the reconstruction writer."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as ET
import zipfile

from cadbench.design import build, compare_shapes, resolve
from cadbench.import_fc import extract
from cadbench.phase1 import ROOT, read_shape

FIXTURE = r"""
import sys
import FreeCAD as A, Part, Sketcher
V=A.Vector
d=A.newDocument()
b=d.addObject("PartDesign::Body","Body")
s=b.newObject("Sketcher::SketchObject","Sketch")
pts=[V(0,5,0),V(20,5,0),V(20,-5,0),V(0,-5,0)]
for i,v in enumerate(pts):
    s.addGeometry(Part.LineSegment(v,pts[(i+1)%4]),False)
for x in (5,15):
    s.addGeometry(Part.Circle(V(x,0,0),V(0,0,1),1),False)
s.addGeometry(Part.Circle(V(10,0,0),V(0,0,1),3),True)
C=Sketcher.Constraint
for i in range(4):
    s.addConstraint(C("Coincident",i,2,(i+1)%4,1))
    s.addConstraint(C("Horizontal" if i%2==0 else "Vertical",i))
s.addConstraint(C("Symmetric",0,1,2,2,-1,1))
s.addConstraint(C("DistanceX",0,2,20.0))
s.addConstraint(C("DistanceY",1,2,1,1,10.0))
s.addConstraint(C("Diameter",4,2.0))
s.addConstraint(C("Equal",4,5))
for i,x in ((4,5.0),(5,15.0)):
    s.addConstraint(C("DistanceX",i,3,x))
    s.addConstraint(C("PointOnObject",i,3,-1))
p=b.newObject("PartDesign::Pad","Pad")
p.Profile=s
p.Length=6
p.Reversed=True
d.recompute()
assert p.isValid() and s.isValid() and abs(p.Shape.Volume-1162.300888)<1e-4
d.saveAs(sys.argv[1])
s.setDatum(10,A.Units.Quantity("14 mm"))
s.setDatum(11,A.Units.Quantity("3 mm"))
d.recompute()
assert p.isValid() and s.isValid()
b.Shape.exportStep(sys.argv[2])
"""


class PartDesignImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = cls.root / "fixture.FCStd"
        subprocess.run(
            [ROOT / "scripts/freecad-python", "-", cls.source, cls.root / "edited.step"],
            input=FIXTURE,
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        cls.original = extract(cls.source, cls.root / "saved.brep")

    def test_reversed_pad_with_construction_and_constraint_edits(self):
        graph = self.original
        pd = graph["metadata"]["partdesign"]
        self.assertTrue(pd["features"][0]["reversed"])
        info = pd["sketches"]["Sketch"]
        self.assertTrue(info["geometry"][-1]["construction"])
        self.assertEqual(info["constraints"][11]["kind"], "Diameter")
        self.assertEqual(info["frozen_coordinate_indices"], [])
        self.assertTrue(compare_shapes(build(graph)[0], read_shape(self.root / "saved.brep"))["ok"])
        edited = build(graph, {"Sketch_C10": 14, "Sketch_C11": 3})[0]
        self.assertTrue(compare_shapes(edited, read_shape(self.root / "edited.step"))["ok"])

    def test_invalid_profile_edits(self):
        for patch in ({"Sketch_C9": 15}, {"Sketch_C10": 1}, {"Sketch_C11": 12}, {"Sketch_C13": 15}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(self.original, patch)

    def test_reject_inconsistent_or_unsupported_history(self):
        with zipfile.ZipFile(self.source) as z:
            files = {n: z.read(n) for n in z.namelist()}
        for object_name, field, attribute, value in (
            ("Sketch", "Constraints", "Type", "5"),
            ("Sketch", "Constraints", "Second", "999"),
            ("Pad", "Suppressed", "value", "true"),
            ("Pad", "Type", "value", "1"),
            ("Body", "Tip", "value", "Sketch"),
            ("Sketch", "Placement", "Q0", "0.5"),
        ):
            with self.subTest(field=field, attribute=attribute):
                root = ET.fromstring(files["Document.xml"])
                prop = root.find(
                    f"ObjectData/Object[@name='{object_name}']/Properties/Property[@name='{field}']"
                )
                element = prop[0][0] if field == "Constraints" else prop[0]
                element.set(attribute, value)
                path = self.root / "broken.FCStd"
                with zipfile.ZipFile(path, "w") as z:
                    for n, data in files.items():
                        z.writestr(n, ET.tostring(root) if n == "Document.xml" else data)
                with self.assertRaises(ValueError):
                    extract(path, self.root / "rejected.brep")
                self.assertFalse((self.root / "rejected.brep").exists())
