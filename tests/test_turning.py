import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from cadbench.design import build, compare_shapes, resolve
from cadbench.import_fc import extract
from cadbench.phase1 import ROOT, read_shape
from cadbench.turning import chains, segment

# The source is built from our own local test code, without the graph writer.
SOURCE = r"""
import sys
import FreeCAD as A, Part, Sketcher
v=A.Vector
doc=A.newDocument()
body=doc.addObject("PartDesign::Body","Body")
sk=body.newObject("Sketcher::SketchObject","Sketch")
sk.Placement=A.Placement(v(),A.Rotation(v(1,0,0),90))
sk.addGeometry(Part.LineSegment(v(0,0,0),v(3,0,0)),False)
sk.addGeometry(Part.Arc(v(3,0,0),v(4,1,0),v(3,2,0)),False)
sk.addGeometry(Part.LineSegment(v(0,2,0),v(3,2,0)),False)
sk.addGeometry(Part.LineSegment(v(0,2,0),v(0,0,0)),False)
sk.addGeometry(Part.LineSegment(v(0,1,0),v(4,1,0)),True)
sk.addConstraint(Sketcher.Constraint("Horizontal",0))
doc.recompute()
r=body.newObject("PartDesign::Revolution","Turn")
r.Profile=sk
r.ReferenceAxis=(sk,["V_Axis"])
r.Angle=360
doc.recompute()
assert r.isValid() and body.Shape.isValid()
doc.saveAs(sys.argv[1])
"""


class TurningTests(unittest.TestCase):
    def test_real_native_profile_and_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.FCStd"
            subprocess.run(
                [ROOT / "scripts/freecad-python", "-", source],
                input=SOURCE,
                text=True,
                capture_output=True,
                timeout=45,
                check=True,
            )
            ref = root / "saved.brep"
            graph = extract(source, ref)
            self.assertEqual(graph["metadata"]["history_scope"], "profile_snapshot")
            self.assertEqual(len(graph["metadata"]["constraints"]), 1)
            self.assertTrue(graph["metadata"]["geometry"][-1]["construction"])
            baseline = read_shape(ref)
            self.assertTrue(compare_shapes(baseline, build(graph)[0])["ok"])
            self.assertTrue(
                compare_shapes(baseline.scale(2), build(graph, {"ProfileScale": 2})[0])["ok"]
            )
            half = build(graph, {"SweepDegrees": 180})[0]
            self.assertAlmostEqual(half.Volume(), baseline.Volume() / 2, places=5)
            self.assertGreater(half.BoundingBox().ymin, -1e-6)
            with self.assertRaises(ValueError):
                resolve(graph, {"ProfileScale": -1})
            with ZipFile(source) as z:
                document = ET.fromstring(z.read("Document.xml"))
            axis = document.find(
                "ObjectData/Object[@name='Turn']/Properties/Property[@name='ReferenceAxis']/LinkSub/Sub"
            )
            axis.set("value", "H_Axis")
            with ZipFile(root / "bad.FCStd", "w") as z:
                z.writestr("Document.xml", ET.tostring(document))
            with self.assertRaisesRegex(ValueError, "vertical sketch axis"):
                extract(root / "bad.FCStd", root / "bad.brep")

    def test_open_or_ambiguous_chains_rejected(self):
        a, b, c, d = (0, 0), (2, 0), (2, 2), (0, 2)
        edges = [(a, (), b), (c, (), b), (c, (), d), (a, (), d)]
        self.assertEqual(len(chains(edges)[0]), 5)
        for malformed in (edges[:-1], edges + [(a, (), c)]):
            with self.assertRaises(ValueError):
                chains(malformed)

    def test_arc_normal_and_plane(self):
        arc = ET.Element(
            "ArcOfCircle",
            dict(
                CenterX="0",
                CenterY="0",
                CenterZ="0",
                NormalX="0",
                NormalY="0",
                NormalZ="-1",
                Radius="1",
                AngleXU="0",
                StartAngle="0",
                EndAngle=str(math.pi),
            ),
        )
        self.assertAlmostEqual(segment(arc)[1][1], -1)
        arc.set("CenterZ", "1")
        with self.assertRaises(ValueError):
            segment(arc)
