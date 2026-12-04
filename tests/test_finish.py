"""Check immediate native edits against a separately regenerated PartDesign Body."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from cadbench.design import compare_shapes
from cadbench.fixtures import write_rows
from cadbench.import_fc import extract
from cadbench.phase1 import ROOT, read_shape, run
from cadbench.roundtrip import verify

SOURCE = """
import FreeCAD as App, Part, PartDesign, Sketcher, sys

v = App.Vector
d = App.newDocument()
b = d.addObject("PartDesign::Body", "Body")
s = b.newObject("Sketcher::SketchObject", "Plate")
pts = [v(x, y, 0) for x, y in [(-9, -7), (9, -7), (9, 7), (-9, 7), (-9, -7)]]
for a, c in zip(pts, pts[1:]):
    s.addGeometry(Part.LineSegment(a, c), False)
p = b.newObject("PartDesign::Pad", "Pad")
p.Profile = s
p.Length = 8
d.recompute()


def top(shape):
    return "Face" + str(
        next(i for i, f in enumerate(shape.Faces, 1) if f.CenterOfGravity.z > 7.999)
    )


h = b.newObject("Sketcher::SketchObject", "Hole")
h.AttachmentSupport = (p, [top(p.Shape)])
h.MapMode = "FlatFace"
h.addGeometry(Part.Circle(v(0, 0, 0), v(0, 0, 1), 2), False)
k = b.newObject("PartDesign::Pocket", "Pocket")
k.Profile = h
k.Length = 3
d.recompute()
c = b.newObject("PartDesign::Chamfer", "Chamfer")
c.Base = (k, [top(k.Shape)])
c.Size = 0.4
d.recompute()
f = b.newObject("PartDesign::Fillet", "Fillet")
bottom = next(i for i, face in enumerate(c.Shape.Faces, 1) if abs(face.CenterOfGravity.z) < 1e-7)
f.Base = (c, [f"Face{bottom}"])
f.Radius = 0.5
d.recompute()
assert all(o.isValid() for o in d.Objects)
d.saveAs(sys.argv[1])
for x, f in zip([7.6, 8.4], sys.argv[2:]):
    p.Length = x
    d.recompute()
    assert all(o.isValid() for o in d.Objects)
    b.Shape.exportBrep(f)
"""


class FinishTests(unittest.TestCase):
    def test_reopened_chained_finishes_follow_attached_pocket(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "plate.FCStd"
            references = [root / "down.brep", root / "up.brep"]
            fc = ROOT / "scripts/freecad-python"
            subprocess.run(
                [fc, "-", src, *references], input=SOURCE, text=True, check=True, timeout=90
            )
            edits = [
                dict(set={"Pad_Length": x}, reference=p.name)
                for x, p in zip([7.6, 8.4], references)
            ]
            specs = [dict(source=src.name, edits=edits)]
            write_rows(root / "manifest.jsonl", specs)
            out = root / "converted"
            report = run(specs, root, out, timeout=180)
            self.assertEqual(report["grades"], {"B": 1}, (out / "records.jsonl").read_text())
            self.assertEqual(verify(root)["comparisons_passed"], 6)
            folder = out / "00000"
            g = json.loads((folder / "design.json").read_text())
            self.assertIn(
                "Pad_Length", g["metadata"]["attached_frames"]["Hole"]["tracked_cap_motion"]
            )
            # Apply the first edit immediately after reopening, without touching
            # unrelated features or doing a preparatory nominal recompute.
            for edit, ref in zip(edits, references):
                actual = root / ("native-" + ref.name)
                subprocess.run(
                    [
                        fc,
                        ROOT / "scripts/community-edits.py",
                        "--native",
                        folder,
                        actual,
                        "Pad_Length",
                        str(edit["set"]["Pad_Length"]),
                    ],
                    check=True,
                    timeout=90,
                )
                self.assertTrue(compare_shapes(read_shape(ref), read_shape(actual))["ok"])

            # An identical stored plane with an invalid face link is insufficient.
            bad = root / "wrong-face.FCStd"
            with ZipFile(src) as original, ZipFile(bad, "w") as modified:
                for name in original.namelist():
                    data = original.read(name)
                    if name == "Document.xml":
                        xml = ET.fromstring(data)
                        link = xml.find(
                            "ObjectData/Object[@name='Hole']/Properties/Property[@name='AttachmentSupport']//Link"
                        )
                        link.set("sub", "Face999")
                        data = ET.tostring(xml)
                    modified.writestr(name, data)
            frozen = extract(bad, root / "frozen.brep")
            self.assertIsNone(frozen["metadata"]["attached_frames"]["Hole"]["tracked_cap_motion"])
