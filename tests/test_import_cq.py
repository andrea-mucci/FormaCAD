from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench.design import build, compare_shapes
from cadbench.geometry import validate
from cadbench.import_cq import extract


class TestCadQueryImport(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.py"
            path.write_text(text, encoding="utf-8")
            return extract(path)

    def same(self, graph, expected):
        actual, _ = build(graph)
        report = compare_shapes(expected.val(), actual)
        self.assertTrue(report["ok"], report)

    def test_named_plate_edits(self):
        root = Path(__file__).resolve().parents[1]
        g = extract(root / "examples/phase1/mounting_plate.py")
        self.assertEqual(g["parameters"]["margin"], 5)
        self.assertFalse(g["metadata"]["source_executed"])
        self.assertEqual(g["metadata"]["calls"][-1]["method"], "hole")
        for width in (60, 80, 90):
            shape, _ = build(g, {"w": width})
            report = validate(dict(kind="plate", w=width, d=40, t=5, m=5, h=4), shape)
            self.assertTrue(report["ok"], report)

    def test_named_points_blind_and_construction_holes(self):
        g = self.read("""import cadquery as cq
# Two blind holes on a centred plate
w=40
dx=w/2-5
pts=[(-dx,0),(dx,0)]
base=cq.Workplane("XY").box(w,20,5)
result=base.faces(">Z").workplane().pushPoints(pts).hole(3,depth=2)
show_object(result)
""")
        self.assertEqual(g["metadata"]["comments"][0]["line"], 2)
        self.assertNotIn("dx", g["parameters"])
        self.same(
            g,
            cq.Workplane("XY")
            .box(40, 20, 5)
            .faces(">Z")
            .workplane()
            .pushPoints([(-15, 0), (15, 0)])
            .hole(3, 2),
        )
        g = self.read("""from cadquery import Workplane as W
result=W("front").box(20,20,5).faces(">Z").workplane().rect(14,14,forConstruction=True).vertices().hole(3)
""")
        self.same(
            g,
            cq.Workplane("XY").box(20, 20, 5).faces(">Z").workplane().rarray(14, 14, 2, 2).hole(3),
        )

    def test_annulus_translation_and_boolean(self):
        g = self.read("""import cadquery as cq
w=40
h=20
t=5
result=cq.Workplane("XY").circle(w/2).circle(h/2).extrude(t).translate((0,0,-t/2))
""")
        self.same(g, cq.Workplane("XY").workplane(offset=-2.5).circle(20).circle(10).extrude(5))
        g = self.read("""import cadquery as cq
wp=cq.Workplane()
base=wp.box(20,15,5,centered=False)
cut=wp.box(5,5,6).translate((4,4,2.5))
boss=wp.cylinder(4,2).translate((15,10,5))
result=base.cut(cut).union(boss)
""")
        wp = cq.Workplane()
        self.same(
            g,
            wp.box(20, 15, 5, centered=False)
            .cut(wp.box(5, 5, 6).translate((4, 4, 2.5)))
            .union(wp.cylinder(4, 2).translate((15, 10, 5))),
        )
        self.assertGreater(len(g["metadata"]["generated_parameters"]), 0)

    def test_rectangular_profile_and_pocket(self):
        g = self.read("""import cadquery as cq
result=cq.Workplane().workplane(offset=-2).rect(20,15).extrude(4).faces(">Z").workplane().rect(15,10).cutBlind(-3)
""")
        self.same(
            g, cq.Workplane().box(20, 15, 4).faces(">Z").workplane().rect(15, 10).cutBlind(-3)
        )

    def test_reject_unsupported_or_ambiguous(self):
        for body in [
            "import os",
            "def build(): pass",
            "for i in range(2): pass",
            "b=cq.Workplane('XZ').box(1,2,3)",
            "result=cq.Workplane().box(1,2,3,combine=False)",
            "result=cq.Workplane().box(1,2,3).edges(123).fillet(1)",
            "result=cq.Workplane().circle(2).extrude(-1)",
            "result=cq.Workplane().rect(1,2,False).extrude(1,taper=2)",
            "result=cq.Workplane().box(1,2,3).faces('>Z').workplane().rarray(1,1,100,100).hole(1)",
            "a=cq.Workplane().box(1,2,3)\nb=cq.Workplane().box(4,5,6)",
            "x=1/0",
            "x=1e999",
            "x=2**3",
            "x=True",
            "#" * 65536,
        ]:
            with self.subTest(body=body[:80]), self.assertRaises(ValueError):
                self.read("import cadquery as cq\n" + body)

    def test_does_not_execute_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "side-effect"
            with self.assertRaises(ValueError):
                self.read(
                    f"import cadquery as cq\nx=cq.Workplane().box(1,2,3)\nopen({str(marker)!r},'w').close()"
                )
            self.assertFalse(marker.exists())

    def test_emitted_script_round_trip(self):
        root = Path(__file__).resolve().parents[1]
        g = extract(root / "examples/phase1/mounting_plate.py")
        _, code = build(g)
        restored = self.read(code)
        self.assertEqual(restored["parameters"], g["parameters"])
        self.assertEqual(restored["nodes"][-1]["op"], "cut")
        self.assertEqual(build(restored)[1], code)
        edited = self.read(code.replace("'w': 60.0", "'w': 80"))
        for graph, change, width in [(edited, None, 80), (restored, {"w": 90}, 90)]:
            actual, _ = build(graph, change)
            report = validate(dict(kind="plate", w=width, d=40, t=5, m=5, h=4), actual)
            self.assertTrue(report["ok"], report)

    def test_emitted_union_and_negative_parameter(self):
        g = self.read("""import cadquery as cq
offset=-2
base=cq.Workplane().box(10,10,3)
top=cq.Workplane().cylinder(4,2).translate((offset,0,2))
result=base.union(top)
""")
        expected, code = build(g)
        restored = self.read(code)
        self.assertEqual(restored["parameters"]["offset"], -2)
        actual, _ = build(restored)
        self.assertTrue(compare_shapes(expected, actual)["ok"])

    def test_emitted_reject_extra_or_modified_code(self):
        root = Path(__file__).resolve().parents[1]
        _, code = build(extract(root / "examples/phase1/mounting_plate.py"))
        variants = [
            code + "\nprint(result)",
            code.replace("import cadquery as cq", "import os as cq"),
            code.replace("cq.Solid.makeBox", "other.makeBox"),
            code.replace("s0 = ", "ignored = "),
            code.replace("s0.cut(s1)", "s0.cut(s8)"),
            code.replace("p['w']", "open('x')"),
            code.replace("'w': 60.0", "'w': 60.0, 'w': 70.0"),
            code.replace("'w': 60.0", "'w': open('x')"),
            code.replace("show_object(result)", "print(result)"),
            code.replace("newObject([s8])", "newObject([s0])"),
        ]
        for variant in variants:
            self.assertNotEqual(variant, code)
            with self.assertRaises(ValueError):
                self.read(variant)

    def test_mixed_profiles_center_and_points(self):
        g = self.read("""import cadquery as cq
radius=5
p=cq.Workplane().circle(radius).center(1,0).rect(1,1)
p=p.center(-1,0).pushPoints([(-2,0),(0,2)]).circle(.3)
result=p.extrude(2)
""")
        self.same(
            g,
            cq.Workplane()
            .circle(5)
            .center(1, 0)
            .rect(1, 1)
            .center(-1, 0)
            .pushPoints([(-2, 0), (0, 2)])
            .circle(0.3)
            .extrude(2),
        )
        with self.assertRaisesRegex(ValueError, "inside outer"):
            build(g, {"radius": 2})

    def test_counterbores_and_rounded_stock(self):
        g = self.read("""import cadquery as cq
length=24
r=1
part=cq.Workplane().box(length,18,5).faces(">Z").workplane().rarray(length-12,8,2,2).cboreHole(2,4,1).edges("|Z").fillet(r)
""")
        for length in (24, 30):
            shape, _ = build(g, {"length": length})
            ref = (
                cq.Workplane()
                .box(length, 18, 5)
                .faces(">Z")
                .workplane()
                .rarray(length - 12, 8, 2, 2)
                .cboreHole(2, 4, 1)
                .edges("|Z")
                .fillet(1)
            )
            self.assertTrue(compare_shapes(shape, ref.val())["ok"])
        with self.assertRaisesRegex(ValueError, "inside outer"):
            build(g, {"r": 5})

    def test_mirrored_orthogonal_profile(self):
        g = self.read("""import cadquery as cq
(H,t)=(6,1)
points=[(0,H),(2,H),(2,H-t),(1,H-t),(1,0),(0,0)]
part=cq.Workplane().polyline(points).mirrorY().extrude(3)
""")
        for t in (1, 2):
            shape, _ = build(g, {"t": t})
            self.assertAlmostEqual(shape.Volume(), (4 * t + 2 * (6 - t)) * 3)
        with self.assertRaisesRegex(ValueError, "ordering"):
            build(g, {"t": 7})

    def test_y_split_and_vertex_through_cut(self):
        for chain, ref in [
            (
                '.faces(">Z").vertices("<XY").workplane(centerOption="CenterOfMass").circle(1).cutThruAll()',
                cq.Workplane()
                .box(4, 3, 2)
                .faces(">Z")
                .vertices("<XY")
                .workplane(centerOption="CenterOfMass")
                .circle(1)
                .cutThruAll(),
            ),
            (
                '.faces(">Z").workplane().circle(.5).cutThruAll().faces(">Y").workplane(-1.5).split(keepTop=True)',
                cq.Workplane()
                .box(4, 3, 2)
                .faces(">Z")
                .workplane()
                .circle(0.5)
                .cutThruAll()
                .faces(">Y")
                .workplane(-1.5)
                .split(keepTop=True),
            ),
        ]:
            self.same(self.read("import cadquery as cq\np=cq.Workplane().box(4,3,2)" + chain), ref)

    def test_reject_ambiguous_or_intersecting_features(self):
        for chain in [
            ".circle(2).rect(4,2).extrude(1)",
            ".circle(4).pushPoints([(0,0),(.5,0)]).circle(1).extrude(2)",
            '.box(10,10,4).faces(">Z").workplane().cboreHole(4,2,1)',
            '.box(10,10,4).faces(">Z").workplane().cboreHole(2,4,5)',
            '.box(10,10,4).edges(">X").fillet(1)',
            ".polyline([(0,0),(1,0),(2,1),(0,1)]).mirrorY().extrude(2)",
            ".circle(2)\na=p.center(1,0).circle(.1)\nb=p.extrude(1)",
        ]:
            with self.subTest(chain=chain), self.assertRaises(ValueError):
                self.read("import cadquery as cq\np=cq.Workplane()" + chain)
