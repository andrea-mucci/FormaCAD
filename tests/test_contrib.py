"""Synthetic programs exercise static lowering without importing community code."""

from pathlib import Path
import tempfile
import unittest
import cadquery as cq
from cadbench.import_cq import extract
from cadbench.design import build, compare_shapes
from cadbench.contrib_refs import cavity, evidence
from cadbench.fixtures import write_rows
from cadbench.phase1 import run
from cadbench.roundtrip import verify

HELPERS = """import cadquery as cq
pitch=6
diameter=2
drill=True
def bore(d,x):
    radius=d/2
    return cq.Workplane("XY").cylinder(9,radius).translate((x,0,0))
plate=cq.Workplane("XY").box(32,10,4)
for i in range(3):
    plate=plate.cut(bore(x=(i-1)*pitch,d=diameter))
if drill:
    plate=plate.cut(bore(diameter,12))
show_object(plate)
"""

ARRAY = """import cadquery as cq
import numpy as n
dx=-3
dy=2
w=7
points=n.array([(0,0),(w,0),(w,10),(0,10)])+[dx,dy]
part=(cq.Workplane().polyline(points).close().extrude(4)
      .faces("+Z").workplane(centerOption="CenterOfMass").circle(1).extrude(2))
"""
RIM = """import cadquery as cq
wall=0.3
bevel=0.1
part=(cq.Workplane().box(3,4,2).faces(">Z").shell(-wall)
      .faces(">Z").edges("not(<X or >X or <Y or >Y)").chamfer(bevel))
"""
ARC = """import cadquery as cq
span=16
h=4
part=(cq.Workplane().center(-span/2,0).vLine(h)
      .threePointArc((span/2,h+1),(span,h)).vLine(-h).mirrorX().extrude(6,True))
"""


class ContributionTests(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.py"
            path.write_text(text)
            return extract(path)

    def test_loop_helper_and_boolean(self):
        graph = self.read(HELPERS)
        self.assertEqual(len(graph["metadata"]["inlined_calls"]), 4)
        self.assertEqual(graph["metadata"]["expanded_ranges"][0]["values"], [0, 1, 2])
        self.assertEqual(graph["metadata"]["fixed_switches"], dict(drill=True))
        for pitch in (6, 8):
            shape, _ = build(graph, dict(pitch=pitch))
            ref = (
                cq.Workplane()
                .box(32, 10, 4)
                .faces(">Z")
                .workplane()
                .pushPoints([(x, 0) for x in (-pitch, 0, pitch, 12)])
                .hole(2)
            )
            self.assertTrue(compare_shapes(ref.val(), shape)["ok"])

    def test_array_offset_and_mirror(self):
        shape, _ = build(self.read(ARRAY), dict(dx=5, w=9))
        ref = cq.Solid.makeBox(9, 10, 4, (5, 2, 0)).fuse(cq.Solid.makeCylinder(1, 2, (9.5, 7, 4)))
        self.assertTrue(compare_shapes(ref, shape)["ok"])
        shape, _ = build(self.read(ARC), dict(h=3))
        ref = (
            cq.Workplane()
            .moveTo(-8, 0)
            .lineTo(-8, 3)
            .threePointArc((0, 4), (8, 3))
            .lineTo(8, 0)
            .mirrorX()
            .extrude(6)
        )
        self.assertTrue(compare_shapes(ref.val(), shape)["ok"])

    def test_checked_inner_chamfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rim.py").write_text(RIM)
            for name, d in [("base", 0.3), ("edit", 0.4)]:
                cavity(dict(size1=3, size2=4, size4=d, size5=0.1)).exportBrep(
                    str(root / (name + ".brep"))
                )
            specs = [
                dict(
                    source="rim.py",
                    reference="base.brep",
                    edits=[dict(set=dict(wall=0.4), reference="edit.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            self.assertEqual(run(specs, root, root / "converted", timeout=180)["grades"], {"A": 1})
            self.assertEqual(verify(root)["comparisons_passed"], 4)

    def test_reject_dynamic_or_mismatched_programs(self):
        self.assertEqual(evidence(dict(sha256="unreviewed"), Path(".")), {})
        for text in [
            HELPERS.replace("range(3)", "range(33)"),
            HELPERS.replace("range(3)", "range(pitch)"),
            HELPERS.replace("radius=d/2", 'radius=open("file")'),
            HELPERS.replace("radius=d/2", "radius=pitch/2"),
            HELPERS.replace("def bore", "@wrapper\ndef bore"),
            HELPERS.replace("return cq.Workplane", "return bore(d,x).Workplane"),
            HELPERS + "late=i",
            HELPERS + 'open("ignored")',
            ARRAY.replace("[dx,dy]", "[dx,dy,0]"),
            ARRAY.replace("(w,10)", "(w+1,10)"),
            ARC.replace("span/2,h+1", "span/3,h+1"),
            ARC.replace("vLine(-h)", "vLine(-4)"),
            RIM.replace("not(<X or >X or <Y or >Y)", ">X"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.read(text)
