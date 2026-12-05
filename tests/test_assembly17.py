import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import assembly17 as a, organic16 as org, organic16_demo as demo
from tests.test_inventory16 import MODEL, archive

ROOT = "3d/main.model"
LEAF = "3d/parts/body.model"
CFG = a.CONFIG
RELS = "3d/_rels/main.model.rels"


def rel(target):
    return f'<Relationships xmlns="{a.REL[1:-1]}"><Relationship Id="r" Target="{target}" Type="{a.MODEL_REL}"/></Relationships>'


def parts():
    return {
        "_rels/.rels": rel("/" + ROOT),
        RELS: rel("parts/body.model"),
        CFG: '<config><object id="9"><part id="8" subtype="normal_part"/></object></config>',
        ROOT: f"""<model xmlns="{a.CORE[1:-1]}" xmlns:p="{a.PRODUCTION}" requiredextensions="p" unit="centimeter">
          <metadata name="License">CC0</metadata>
          <resources><object id="9"><components>
          <component objectid="9" p:path="/{LEAF}" transform="-1 0 0 0 1 0 0 0 1 0 0 0"/>
          </components></object></resources>
          <build><item objectid="9" transform="0 1 0 -1 0 0 0 0 1 10 0 0"/></build></model>""",
        LEAF: MODEL.replace('<build><item objectid="9"/></build>', "<build/>"),
    }


class Extraction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "result"
        self.src = self.root / "part.3mf"
        self.row = demo.fixture(self.root, "synthetic", demo.pod(3))
        self.row["rights"]["license"] = "CC0-1.0"

    def run_build(self, files):
        raw = archive(*files.items())
        self.src.write_bytes(raw)
        self.row.update(path=self.src.name, sha256=org.digest(raw))
        return a.build(demo.manifest(self.root, [self.row]), self.out)

    def test_placement_and_provenance(self):
        self.assertEqual(self.run_build(parts())["accepted"], 1)
        row = json.loads((self.out / "dataset/index.jsonl").read_text())
        # (3,7,9) cm -> (-3,7,9) -> (3,-3,9). Reflected axes restore winding.
        np.testing.assert_allclose(row["mesh"]["center_mm"], [25, -35, 95])
        self.assertAlmostEqual(row["mesh"]["volume_mm3"], 1000 / 6)
        r = row["provenance"]
        self.assertEqual(r["assembly17"]["package_sha256"], self.row["sha256"])
        self.assertEqual(r["assembly17"]["chain"], [[ROOT, 9], [LEAF, 9], [LEAF, 8]])
        self.assertEqual(org.digest((self.out / r["path"]).read_bytes()), r["sha256"])
        self.assertEqual(row["split"], "train")
        self.assertFalse(a.audit(self.src)["training_approved"])

    def reject(self, files):
        with self.assertRaises(ValueError):
            self.run_build(files)
        self.assertFalse(self.out.exists())

    def test_roles_and_license(self):
        for key, before, after in [
            (CFG, "normal_part", "negative_part"),
            (CFG, "normal_part", "modifier"),
            (CFG, 'id="8"', 'id="17"'),
            (CFG, 'subtype="normal_part"', ""),
            (ROOT, "CC0", "BY-NC-SA"),
            (ROOT, "CC0", "CC BY 4.0"),
            (ROOT, "License", "CopyRight"),
            (ROOT, "License", "Rights"),
            (ROOT, 'object id="9"', 'object id="9" type="support"'),
        ]:
            with self.subTest(after=after):
                f = parts()
                f[key] = f[key].replace(before, after)
                self.reject(f)
        f = parts()
        del f[CFG]
        self.reject(f)
        self.row["rights"]["local_training"] = "unknown"
        self.reject(parts())

    def test_conflict_audit(self):
        f = parts()
        f[ROOT] = f[ROOT].replace("CC0", "BY-NC-SA")
        f[CFG] = f[CFG].replace("normal_part", "negative_part")
        self.reject(f)
        report = a.audit(self.src)
        self.assertEqual(report["embedded_licenses"], ["restricted"])
        self.assertEqual(report["roles"], {"negative_part": 1})

    def test_structure_and_geometry(self):
        for key, before, after in [
            (LEAF, "centimeter", "inch"),
            (ROOT, "-1 0 0", "0 0 0"),
            (ROOT, a.PRODUCTION, "urn:unknown"),
            (ROOT, "<item ", '<item printable="0" '),
            (LEAF, 'v1="1"', 'v1="99"'),
            (LEAF, 'objectid="8"', 'objectid="9"'),
            (RELS, 'Id="r"', 'Id="r" TargetMode="External"'),
            (ROOT, "/3d/parts", "../3d/parts"),
        ]:
            with self.subTest(after=after):
                f = parts()
                f[key] = f[key].replace(before, after)
                self.reject(f)
        f = parts()
        del f[RELS]
        self.reject(f)

    def test_expansion_and_atomic_publication(self):
        f = parts()
        f[ROOT] = f[ROOT].replace("</build>", '<item objectid="9"/></build>')
        with patch.object(a, "MAX_INSTANCES", 1):
            self.reject(f)
        self.assertEqual(self.run_build(f)["accepted"], 2)
        with self.assertRaises(ValueError):
            self.run_build(f)

    def test_plain_core_and_display_colors(self):
        import xml.etree.ElementTree as et

        root = a.inv.xml(MODEL.encode())
        resources = root.find(a.CORE + "resources")
        resources.remove(resources[1])
        root.find(a.CORE + "build")[0].set("objectid", "8")
        ns = "{http://schemas.microsoft.com/3dmanufacturing/material/2015/02}"
        group = et.SubElement(resources, ns + "colorgroup", id="3")
        et.SubElement(group, ns + "color", color="#0088aaff")
        resources[0].attrib.update(pid="3", pindex="0")
        next(resources.iter(a.CORE + "triangle")).attrib.update(pid="3", p1="0")
        f = {
            "_rels/.rels": rel("/" + ROOT),
            "[Content_Types].xml": "<Types/>",
            ROOT: et.tostring(root),
        }
        self.reject({**f, "metadata/other.xml": "<unknown/>"})
        self.reject({**f, ROOT: f[ROOT].replace(b'p1="0"', b'p1="8"')})
        self.reject({**f, ROOT: f[ROOT].replace(b'object id="8"', b'object type="support" id="8"')})
        self.assertEqual(self.run_build(f)["accepted"], 1)
        row = json.loads((self.out / "inventory.jsonl").read_text())
        self.assertEqual(row["assembly17"]["role_basis"], "single_core_model")

    def test_known_project_sidecars(self):
        f = parts()
        f[ROOT] = f[ROOT].replace(">CC0<", "><")
        f[CFG] = f[CFG].replace("</config>", "<plate><model_instance/></plate></config>")
        f["Metadata/project_settings.config"] = "{}"
        f["Metadata/filament_settings_1.config"] = "{}"
        self.reject({**f, "Metadata/unknown.config": "{}"})
        self.assertEqual(self.run_build(f)["accepted"], 1)

    def test_geometry_review_never_bypasses_role_checks(self):
        f = parts()
        f[LEAF] = f[LEAF].replace('v1="1"', 'v1="99"')
        passed, rejected = a.review_components(archive(*f.items()), "CC0")
        self.assertFalse(passed)
        self.assertEqual(rejected[0]["reason"], "invalid mesh data")
        f[CFG] = f[CFG].replace("normal_part", "negative_part")
        with self.assertRaises(ValueError):
            a.review_components(archive(*f.items()), "CC0")
