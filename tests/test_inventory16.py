from io import BytesIO
from pathlib import Path
import stat
import struct
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from cadbench import inventory16 as inv


def archive(*pairs):
    b = BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, data in pairs:
            z.writestr(name, data)
    return b.getvalue()


MODEL = f"""<model xmlns="{inv.CORE[1:-1]}" unit="centimeter">
<resources><object id="8"><mesh><vertices>
<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>
<vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/>
</vertices><triangles>
<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/>
<triangle v1="0" v2="3" v3="2"/><triangle v1="1" v2="2" v3="3"/>
</triangles></mesh></object>
<object id="9"><components><component objectid="8" transform="1 0 0 0 1 0 0 0 1 3 7 9"/></components></object>
</resources><build><item objectid="9"/></build></model>"""
CONFIG = """<config><object id="8">
<volume firstid="0" lastid="1"><metadata key="volume_type" value="ModelPart"/></volume>
<volume firstid="2" lastid="2"><metadata key="volume_type" value="NegativeVolume"/></volume>
<volume firstid="3" lastid="3"><metadata key="volume_type" value="ParameterModifier"/></volume>
</object></config>"""
PART = "3D/thing.model"
META = "Metadata/Slic3r_PE_model.config"


class Inventory(unittest.TestCase):
    def inspect(self, data, suffix=".3mf"):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / ("fixture" + suffix)
            path.write_bytes(data)
            result = inv.inspect(path)
            self.assertEqual(list(Path(d).iterdir()), [path])
            self.assertFalse(result["training_approved"])
            return result["packages"][0]

    def test_wrapped_roles_and_transforms(self):
        inner = archive(
            (PART, MODEL),
            (META, CONFIG),
            ("_rels/.rels", '<Relationships><Relationship TargetMode="External"/></Relationships>'),
        )
        package = self.inspect(
            archive(("nested/demo.3mf", inner), ("other.txt", "ignored")), ".zip"
        )
        self.assertFalse(package["training_approved"])
        self.assertIn("external_relationship_ignored", package["flags"])
        self.assertNotIn("unresolved_volume_ranges", package["flags"])
        counts = package["slicer"]["counts"]
        self.assertEqual([counts[k] for k in ("part", "negative", "modifier")], [1, 1, 1])
        m = package["models"][0]
        self.assertEqual((m["mm_per_unit"], m["meshes"], m["objects"][0]["triangles"]), (10, 1, 4))
        self.assertEqual(m["objects"][1]["components"][0]["transform"][-3:], [3, 7, 9])
        self.assertEqual(m["build"][0]["object"], 9)

    def test_resource_only_child_and_scoped_ids(self):
        child = MODEL.replace('<build><item objectid="9"/></build>', "<build/>")
        root = f"""<model xmlns="{inv.CORE[1:-1]}" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
          <resources><object id="9"><components><component objectid="9" p:path="/3D/resources/body.model"/>
          </components></object></resources><build><item objectid="9"/></build></model>"""
        path = "3D/resources/body.model"
        for ref in ("/3D/resources/body.model", "resources/body.model"):
            pkg = self.inspect(
                archive((PART, root.replace("/3D/resources/body.model", ref)), (path, child))
            )
            parent, part = pkg["models"]
            edge = parent["objects"][0]["components"][0]
            self.assertTrue(edge["resolved"])
            self.assertEqual(edge["part"], path.lower())
            self.assertEqual(part["build"], [])
            self.assertIn("mixed_component_units", pkg["flags"])
            self.assertNotIn("unbuilt_resources", pkg["flags"])
        missing = self.inspect(archive((PART, root)))
        self.assertIn("unresolved_object_reference", missing["flags"])
        self.assertFalse(missing["models"][0]["objects"][0]["components"][0]["resolved"])
        cyclic = child.replace('objectid="8"', 'objectid="9" path="/3D/thing.model"')
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            self.inspect(archive((PART, root), (path, cyclic)))
        with self.assertRaisesRegex(ValueError, "No package build"):
            self.inspect(archive((PART, child)))
        for ref in (
            "https://invalid.example/b.model",
            "//host/b.model",
            "../b.model",
            "a/%2e%2e/b.model",
        ):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "Unsafe component"):
                self.inspect(archive((PART, root.replace("/3D/resources/body.model", ref))))

    def test_zip64_and_default_units(self):
        with patch.object(zipfile, "ZIP64_LIMIT", 25):
            raw = archive((PART, MODEL.replace(' unit="centimeter"', "")))
        package = self.inspect(raw)
        self.assertIn("volume_roles_not_declared", package["flags"])
        self.assertTrue(package["models"][0]["unit_defaulted"])

    def test_unresolved_semantics(self):
        config = CONFIG.replace("ParameterModifier", "Other").replace('firstid="0"', 'firstid="1"')
        package = self.inspect(archive((PART, MODEL), (META, config)))
        self.assertIn("unknown_volume_role", package["flags"])
        self.assertIn("unresolved_volume_ranges", package["flags"])

    def test_unsafe_archives(self):
        symlink = zipfile.ZipInfo("link")
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name in ("../a", "/tmp/a", "a\\b", "a//b", "C:/a", "%2E%2E/a", PART.upper(), symlink):
            with self.subTest(member=str(name)), self.assertRaises(ValueError):
                self.inspect(archive((PART, MODEL), (name, "unused")))
        with patch.object(inv, "TOTAL", 10), self.assertRaises(ValueError):
            self.inspect(archive((PART, MODEL)))
        with self.assertRaises(ValueError):
            self.inspect(archive(*[(str(i), "") for i in range(257)]))
        raw = bytearray(archive((PART, MODEL)))
        struct.pack_into("<I", raw, len(raw) - 10, 2**30)
        with self.assertRaises(ValueError):
            self.inspect(raw)

    def test_unsafe_xml_and_malformed_geometry(self):
        for text in (
            '<!DOCTYPE model [<!ENTITY a SYSTEM "file:///missing">]>' + MODEL,
            "<?tool run?>" + MODEL,
            "<a>" * 41 + "</a>" * 41,
            MODEL.replace('x="0"', 'x="NaN"'),
            MODEL.replace('v1="0"', 'v1="90"'),
            MODEL.replace('objectid="8"', 'objectid="9"'),
        ):
            with self.assertRaises(ValueError):
                self.inspect(archive((PART, text)))
