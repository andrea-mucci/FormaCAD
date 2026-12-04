import ast
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench import import_cq
from cadbench.design import build, compare_shapes
from cadbench.fixtures import write_rows
from cadbench.phase1 import run
from cadbench.roundtrip import verify
from cadbench.split_sweeps import split

TILT = """import cadquery as cq
angle=15
base=cq.Workplane('XY').box(25,25,3).faces('>Z').workplane(offset=1)
part=base.transformed(rotate=(0,angle,0),offset=(0,0,3)).rect(8,7,forConstruction=True).vertices().hole(2)
show_object(part)
"""
SWEEPS = """import cadquery as cq
path=cq.Workplane('XZ').lineTo(0,6)
a=cq.Workplane('XY').circle(1).sweep(path)
path=cq.Workplane('XZ').lineTo(0,9)
b=cq.Workplane('XY').circle(2).sweep(path)
show_object(a.translate((-3,2,1)))
show_object(b)
"""


class SpatialTests(unittest.TestCase):
    def test_decomposition_tracks_assignment_versions_and_display_only_translations(self):
        parts = split(SWEEPS.encode())
        self.assertEqual([t for _, t, _ in parts], [[-3, 2, 1], [0, 0, 0]])
        from cadbench.sweeps import extract

        for (_, _, program), length, r in zip(parts, [6, 9], [1, 2]):
            graph = extract(ast.parse(program))
            solid, _ = build(graph, {"section_scale": 1.2})
            self.assertTrue(compare_shapes(cq.Solid.makeCylinder(1.2 * r, length), solid)["ok"])
        for source in [
            SWEEPS + "ignored=7",
            SWEEPS.replace("(-3,2,1)", "(fn(),2,1)"),
            SWEEPS + "show_object(a)",
            SWEEPS.replace("circle(2)", "circle(fn())"),
        ]:
            with self.assertRaises(ValueError):
                split(source.encode())

    def test_y_tilt_and_offset_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tilt.py").write_text(TILT)
            for name, angle in [("original", 15), ("edit", -20)]:
                wp = cq.Workplane("XY").box(25, 25, 3).faces(">Z").workplane(offset=1)
                solid = (
                    wp.transformed(rotate=(0, angle, 0), offset=(0, 0, 3))
                    .rect(8, 7, forConstruction=True)
                    .vertices()
                    .hole(2)
                )
                solid.val().exportBrep(str(root / (name + ".brep")))
            specs = [
                dict(
                    source="tilt.py",
                    reference="original.brep",
                    edits=[dict(set={"angle": -20}, reference="edit.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            self.assertEqual(run(specs, root, root / "converted")["grades"], {"A": 1})
            self.assertEqual(verify(root)["comparisons_passed"], 4)
            for source in [
                TILT.replace("0,angle,0", "1,angle,0"),
                TILT.replace("hole(2)", "hole(2,1)"),
                TILT + "open('x')",
            ]:
                (root / "tilt.py").write_text(source)
                with self.assertRaises(ValueError):
                    import_cq.extract(root / "tilt.py")

    def test_fixed_switch_and_bottom_shell(self):
        source = """import cadquery as cq
thin=True
if thin:
    h=3
else:
    h=7
s=cq.Workplane('XY').box(12,10,h).faces('<Z').shell(-1)
show_object(s)
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.py"
            path.write_text(source)
            g = import_cq.extract(path)
            self.assertEqual(g["metadata"]["fixed_switches"], {"thin": True})
            self.assertAlmostEqual(build(g, {"h": 5})[0].Volume(), 12 * 10 * 5 - 10 * 8 * 4)
            with self.assertRaises(ValueError):
                build(g, {"thin": 0})
            path.write_text(source.replace("h=7", "h=fn()"))
            with self.assertRaises(ValueError):
                import_cq.extract(path)
