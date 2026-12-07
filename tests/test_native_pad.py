import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from formacad.kernel import native_pad as pad
from tests.test_native18 import DOC


DOCUMENT = DOC.replace('name="Length"', 'name="Length" type="App::PropertyLength"')


def circle(x, radius, flags="00"):
    return f"""<Geometry type="Part::GeomCircle">
    <GeoExtensions><GeoExtension type="Sketcher::SketchGeometryExtension"
    geometryModeFlags="{flags}"/></GeoExtensions>
    <Circle CenterX="{x}" CenterY="0" CenterZ="0" NormalX="0" NormalY="0"
    NormalZ="1" Radius="{radius}"/></Geometry>"""


def with_profile(geometry):
    start = DOCUMENT.index("<Geometry type=")
    end = DOCUMENT.index("</GeometryList>")
    return DOCUMENT[:start] + geometry + DOCUMENT[end:]


class NativePad(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def source(self, xml):
        path = self.root / "sample.FCStd"
        with ZipFile(path, "w") as archive:
            archive.writestr("Document.xml", xml)
            archive.writestr("macro.py", "raise RuntimeError")
        return path

    def test_reopen_hole_and_save_both_editable_versions(self):
        path = self.source(with_profile(circle(1, 1) + circle(0, 4) + circle(2, 8, "10")))
        with patch("subprocess.run", side_effect=AssertionError):
            recipes, declared = pad.extract_with_counts(path)
        self.assertEqual(declared, 1)
        (recipe,) = recipes
        self.assertAlmostEqual(pad.build(recipe).Volume(), 75 * math.pi)
        self.assertEqual(len(pad.profile(recipe).innerWires()), 1)
        output = self.root / "private"
        pad.verify_edit(recipe, output=output)
        self.assertEqual(json.loads((output / "recipe.json").read_text()), recipe)
        self.assertEqual(json.loads((output / "edited.json").read_text())["length_mm"], 5.5)
        for name in ("original.step", "edited.step"):
            self.assertTrue((output / name).is_file())
        with self.assertRaises(FileExistsError):
            pad.verify_edit(recipe, output=output)

    def test_group_ignores_source_order_placement_and_length(self):
        (first,) = pad.extract(self.source(with_profile(circle(1, 1) + circle(0, 4))))
        (second,) = pad.extract(self.source(with_profile(circle(20, 4) + circle(19, 1))))
        key = pad.profile_key(first)
        self.assertEqual(key, pad.profile_key(dict(second, length_mm=10)))
        (third,) = pad.extract(self.source(with_profile(circle(2, 1) + circle(0, 4))))
        self.assertNotEqual(key, pad.profile_key(third))

    def test_reversed_and_midplane(self):
        for field, expected in (("Reversed", (-5, 0)), ("Midplane", (-2.5, 2.5))):
            xml = DOCUMENT.replace(
                '<Property name="Type">',
                f'<Property name="{field}"><Bool value="true"/></Property><Property name="Type">',
            )
            (recipe,) = pad.extract(self.source(xml))
            self.assertEqual(pad.bounds(pad.build(recipe))[-2:], expected)
            pad.verify_edit(recipe)

    def test_scalar_driver_must_match_native_length(self):
        xml = DOCUMENT.replace('expression="Sheet.Diagonal"', 'expression="5"')
        (recipe,) = pad.extract(self.source(xml))
        self.assertEqual(recipe["driver_unit"], "scalar")
        self.assertEqual(
            pad.extract(self.source(xml.replace('expression="5"', 'expression="6"'))), []
        )
        self.assertEqual(
            pad.extract(self.source(xml.replace("App::PropertyLength", "App::PropertyFloat"))), []
        )

    def test_unsupported_features_remain_in_declared_count(self):
        for xml in (
            with_profile(circle(0, 2) + circle(10, 1)),
            with_profile(circle(0, 2) + circle(1.5, 1)),
            with_profile(
                circle(0, 2).replace("</Geometry>", '<Construction value="1"/></Geometry>')
            ),
            DOCUMENT.replace('value="Sketch"/>', 'value="Sketch"><Sub value="Edge1"/></LinkSub>'),
            DOCUMENT.replace(
                '<Property name="Type">',
                '<Property name="BaseFeature" type="App::PropertyLink"><Link value="Sheet"/></Property><Property name="Type">',
            ),
            DOCUMENT.replace(
                '<Property name="Type">',
                '<Property name="TaperAngle"><Float value="5"/></Property><Property name="Type">',
            ),
            DOCUMENT.replace(
                '<Property name="Type">',
                '<Property name="Midplane"><Unknown/></Property><Property name="Type">',
            ),
        ):
            self.assertEqual(pad.extract_with_counts(self.source(xml)), ([], 1))

    def test_corrupt_step_rejected_before_publication(self):
        (recipe,) = pad.extract(self.source(DOCUMENT))
        output = self.root / "private"
        with patch.object(pad.cq.importers, "importStep") as importer:
            importer.return_value.vals.return_value = [pad.build(dict(recipe, length_mm=7))]
            with self.assertRaises(ValueError):
                pad.verify_edit(recipe, output=output)
        self.assertEqual(list(output.iterdir()), [])
