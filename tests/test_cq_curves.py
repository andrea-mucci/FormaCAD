from pathlib import Path
import tempfile
import unittest
import cadquery as cq
from cadbench.import_cq import extract
from cadbench.design import build, compare_shapes


class CurvedCadQuery(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "shape.py"
            source.write_text(text)
            return extract(source)

    def read(self, text):
        return self.parse("import cadquery as cq\n" + text)

    def matches(self, graph, expected, patch=None):
        actual, code = build(graph, patch)
        check = compare_shapes(expected.val(), actual)
        self.assertTrue(check["ok"], check)
        rebuilt, _ = build(self.parse(code))
        self.assertTrue(compare_shapes(actual, rebuilt)["ok"])

    def test_arc_profile(self):
        g = self.read(
            "w=2\npart=cq.Workplane().lineTo(w,0).lineTo(w,1).threePointArc((1,1.5),(0,1)).sagittaArc((-.5,1),.2).radiusArc((-.7,-.2),-1.5).close().extrude(.25)"
        )
        self.matches(
            g,
            cq.Workplane()
            .lineTo(2.4, 0)
            .lineTo(2.4, 1)
            .threePointArc((1, 1.5), (0, 1))
            .sagittaArc((-0.5, 1), 0.2)
            .radiusArc((-0.7, -0.2), -1.5)
            .close()
            .extrude(0.25),
            {"w": 2.4},
        )

    def test_revolution(self):
        g = self.read('w=3\npart=cq.Workplane("XY").rect(w,5,False).revolve()')
        self.matches(g, cq.Workplane().rect(4, 5, False).revolve(), {"w": 4})
        g = self.read(
            'a=180\npart=cq.Workplane("XZ").moveTo(2,0).lineTo(4,0).lineTo(4,3).lineTo(2,3).close().revolve(a)'
        )
        self.matches(
            g,
            cq.Workplane("XZ")
            .moveTo(2, 0)
            .lineTo(4, 0)
            .lineTo(4, 3)
            .lineTo(2, 3)
            .close()
            .revolve(90),
            {"a": 90},
        )

    def test_edge_operations(self):
        for method, selector in [("fillet", ">Z"), ("chamfer", "|Z"), ("chamfer", "<Z")]:
            g = self.read(f'r=.25\npart=cq.Workplane().box(8,6,3).edges("{selector}").{method}(r)')
            self.matches(
                g, getattr(cq.Workplane().box(8, 6, 3).edges(selector), method)(0.4), {"r": 0.4}
            )
        g = self.read("part=cq.Workplane().box(8,6,3).edges().fillet(.2)")
        self.matches(g, cq.Workplane().box(8, 6, 3).edges().fillet(0.2))

    def test_shell(self):
        g = self.read('t=.05\npart=cq.Workplane().box(2,2,2).faces("+Z").shell(t)')
        self.matches(g, cq.Workplane().box(2, 2, 2).faces("+Z").shell(0.075), {"t": 0.075})

    def test_arrays_and_countersinks(self):
        g = self.read(
            'r=5\nn=4\npart=cq.Workplane(cq.Plane.XY()).box(24,24,5).faces(">Z").workplane().polarArray(r,0,360,n).cskHole(2,4,82)'
        )
        self.assertEqual(g["metadata"]["fixed_inputs"], {"n": 4})
        self.matches(
            g,
            cq.Workplane()
            .box(24, 24, 5)
            .faces(">Z")
            .workplane()
            .polarArray(7, 0, 360, 4)
            .cskHole(2, 4, 82),
            {"r": 7},
        )
        g = self.read(
            'd=4\npart=cq.Workplane().box(20,20,3).faces(">Z").workplane().rarray(d,4,2,2,center=False).hole(2)'
        )
        self.matches(
            g,
            cq.Workplane()
            .box(20, 20, 3)
            .faces(">Z")
            .workplane()
            .rarray(6, 4, 2, 2, center=False)
            .hole(2),
            {"d": 6},
        )

    def test_blind_countersink_guard(self):
        g = self.read(
            'h=4\npart=cq.Workplane().box(12,12,7).faces(">Z").workplane().cskHole(2,4,90,h)'
        )
        self.matches(g, cq.Workplane().box(12, 12, 7).faces(">Z").workplane().cskHole(2, 4, 90, 4))
        with self.assertRaisesRegex(ValueError, "cone tip"):
            build(g, {"h": 1.5})

    def test_polygon_and_unsupported_options(self):
        g = self.read(
            "n=6\nd=1\npart=cq.Workplane().box(4,4,.5).pushPoints([(0,.8),(0,-.8)]).polygon(n,d).cutThruAll()"
        )
        self.matches(
            g,
            cq.Workplane()
            .box(4, 4, 0.5)
            .pushPoints([(0, 0.8), (0, -0.8)])
            .polygon(6, 0.85)
            .cutThruAll(),
            {"d": 0.85},
        )
        for chain in [
            ".lineTo(1,0).radiusArc((2,2),.01).close().extrude(1)",
            ".rect(2,3,False).revolve(180,(2,0),(2,1))",
            '.box(2,2,2).faces(">Z").workplane().polarArray(.5,0,360,4).rect(.2,.2).cutThruAll()',
            '.box(2,2,2).edges(">Y").chamfer(.1)',
        ]:
            with self.subTest(chain=chain), self.assertRaises(ValueError):
                self.read("part=cq.Workplane()" + chain)
