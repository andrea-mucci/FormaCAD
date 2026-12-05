import math
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from cadbench import native18 as n, native18_pad as pad

DOC = """<Document><Objects>
<Object name="Sheet" type="Spreadsheet::Sheet"/>
<Object name="Sketch" type="Sketcher::SketchObject"/>
<Object name="Pad" type="PartDesign::Pad"/>
</Objects><ObjectData>
<Object name="Sheet"><Properties><Property name="cells"><Cells>
<Cell address="A1" alias="Width" content="=3 mm"/>
<Cell address="A2" alias="Depth" content="=4 mm"/>
<Cell address="B1" alias="Diagonal" content="=sqrt(Width*Width+A2*A2)"/>
</Cells></Property></Properties></Object>
<Object name="Sketch"><Properties>
<Property name="Geometry"><GeometryList><Geometry type="Part::GeomCircle">
<Circle CenterX="0" CenterY="0" CenterZ="0" NormalX="0" NormalY="0" NormalZ="1" Radius="3"/>
<Construction value="0"/></Geometry></GeometryList></Property>
<Property name="Constraints"><ConstraintList><Constrain Type="11" Name="R" Value="3" First="0" IsDriving="1"/></ConstraintList></Property>
<Property name="ExpressionEngine"><ExpressionEngine><Expression path=".Constraints.R" expression="Sheet.Width"/></ExpressionEngine></Property>
</Properties></Object>
<Object name="Pad"><Properties>
<Property name="Type"><Integer value="0"/></Property>
<Property name="Length"><Float value="5"/></Property>
<Property name="Profile" type="App::PropertyLinkSub"><LinkSub value="Sketch"/></Property>
<Property name="ExpressionEngine"><ExpressionEngine><Expression path="Length" expression="Sheet.Diagonal"/></ExpressionEngine></Property>
</Properties></Object>
</ObjectData></Document>"""


class Native(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def source(self, xml=DOC):
        path = self.root / "sample.FCStd"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("Document.xml", xml)
            z.writestr("macro.py", "raise RuntimeError")
        return path

    def test_static_graph(self):
        path = self.source()
        with patch("subprocess.run", side_effect=AssertionError):
            g = n.inspect(path, ["Sheet.Depth=0.6 cm"])
        self.assertEqual(g["summary"]["matching_cache"], 2)
        self.assertEqual(g["objects"]["Sketch"]["constraints"][0]["First"], "0")
        self.assertEqual(g["links"][0]["target"], "Sketch")
        self.assertEqual(g["baseline"]["values"]["Pad.Length"]["value"], 5)
        self.assertAlmostEqual(g["edited"]["values"]["Pad.Length"]["value"], math.sqrt(45))

    def test_rebuild_and_step(self):
        g = n.inspect(self.source(), ["Sheet.Depth=0mm"])
        result = pad.export(g, "Pad", self.root / "result")
        self.assertAlmostEqual(result["step_volume_mm3"], 27 * math.pi)
        self.assertFalse(result["full_design"])
        self.assertTrue((self.root / "result/recipe.json").is_file())

    def test_no_silent_profile_edit(self):
        g = n.inspect(self.source(), ["Sheet.Width=8mm"])
        self.assertIn("Sketch.Constraints[0]", g["edited"]["changed"])
        with self.assertRaises(ValueError):
            pad.recipe(g, "Pad")
        stale = n.inspect(self.source(DOC.replace('Float value="5"', 'Float value="9"')))
        self.assertEqual(stale["summary"]["mismatched_cache"], 1)
        with self.assertRaises(ValueError):
            pad.recipe(stale, "Pad")

    def test_unknown_formula_and_cycle(self):
        for expr in (
            "B1",
            "Unknown.Width",
            "open('file')",
            "sqrt(-4 mm)",
            "1/0",
            "Width + 1",
            "2 ** 10",
        ):
            g = n.inspect(self.source(DOC.replace("sqrt(Width*Width+A2*A2)", expr)))
            self.assertIn("Pad.Length", g["baseline"]["unresolved"])
            with self.assertRaises(ValueError):
                pad.recipe(g, "Pad")

    def test_restricted_edits(self):
        for edit in ("Sheet.Width=1", "Sheet.B1=1mm", "Sheet.Depth=open(1)", "Sheet.Depth=1e999mm"):
            with self.assertRaises(ValueError):
                n.inspect(self.source(), [edit])

    def test_unsafe_archive_or_duplicate_object(self):
        for xml in ("<!DOCTYPE Document>" + DOC, DOC.replace('name="Sheet"', 'name="Pad"')):
            with self.assertRaises(ValueError):
                n.inspect(self.source(xml))
        p = self.source()
        with zipfile.ZipFile(p, "a") as z:
            z.writestr("../outside", "bad")
        with self.assertRaises(ValueError):
            n.inspect(p)

    def test_nonplanar_and_reversed(self):
        with self.assertRaises(ValueError):
            pad.export(
                n.inspect(self.source(DOC.replace('CenterZ="0"', 'CenterZ="1"'))),
                "Pad",
                self.root / "bad",
            )
        xml = DOC.replace(
            '<Property name="Length">',
            '<Property name="Reversed"><Bool value="true"/></Property><Property name="Length">',
        )
        with self.assertRaises(ValueError):
            pad.recipe(n.inspect(self.source(xml)), "Pad")
