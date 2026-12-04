"""Exercise the actual independent native runtime, including editable exports."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from cadbench.design import build, compare_shapes
from cadbench.import_fc import extract
from cadbench.native_graph import translate
from cadbench.phase1 import ROOT, read_shape


class NativeCurves(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, parameters, nodes, edit, scope="translated"):
        job = dict(
            parameters=parameters,
            nodes=nodes,
            final=nodes[-1]["id"],
            edits=[edit],
            history_scope=scope,
        )
        path = self.root / "job.json"
        path.write_text(json.dumps(job))
        proc = subprocess.run(
            [ROOT / "scripts/freecad-python", ROOT / "cadbench/rebuild_fc.py", path, self.root],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((self.root / "native.json").read_text())
        self.assertTrue(all(s["fully_constrained"] for s in report["sketches"]))
        source = self.root / "part.FCStd"
        graph = extract(source, self.root / "stored.brep")
        self.assertIn("embedded graph", graph["metadata"]["recovery"])
        if scope == "profile_snapshot":
            self.assertEqual(graph["metadata"]["history_scope"], scope)
        for patch, file in [(None, "part.step"), (edit, "edit-0.step")]:
            expected = build(job, patch)[0]
            actual = read_shape(self.root / file)
            self.assertTrue(compare_shapes(expected, actual)["ok"])
            remap = {f"Param_{k}": v for k, v in patch.items()} if patch else None
            self.assertTrue(compare_shapes(build(graph, remap)[0], actual)["ok"])
        return source

    def test_clockwise_arc_and_resaved_parameters(self):
        node = dict(
            id="s",
            op="extrude",
            loops=[[[0, 0], [0, "r"], ["r", "r", "r", 0], [0, 0]]],
            z=-2,
            h="h",
        )
        path = self.check(dict(r=5, h=3), [node], dict(r=7, h=4))
        edited = self.root / "edited.FCStd"
        subprocess.run(
            [ROOT / "scripts/freecad-python", "-", path, edited],
            input="""
import FreeCAD as A, Part, Sketcher, sys
doc=A.openDocument(sys.argv[1])
doc.Dimensions.Param_r=6
doc.recompute()
doc.saveAs(sys.argv[2])
""",
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        brep = self.root / "edited.brep"
        graph = extract(edited, brep)
        self.assertEqual(graph["parameters"]["Param_r"], 6)
        self.assertTrue(compare_shapes(build(graph)[0], read_shape(brep))["ok"])

    def test_revolution_axis_angle_translation_and_tampering(self):
        node = dict(
            id="s",
            op="revolve",
            plane="XZ",
            loops=[[[0, 0], ["r", 0], ["r", 10], [0, 10], [0, 0]]],
            angle="a",
            x=2,
            y=1,
            z="offset",
        )
        path = self.check(
            dict(r=5, a=180, offset=3), [node], dict(r=7, a=270, offset=4), "profile_snapshot"
        )
        solid = read_shape(self.root / "part.step")
        self.assertAlmostEqual(solid.Volume(), 125 * math.pi, places=6)
        self.assertAlmostEqual(solid.BoundingBox().ymin, 1, places=5)
        with ZipFile(path) as archive:
            raw = archive.read("Document.xml")
        root = ET.fromstring(raw)
        root.find(".//Expression").set("expression", "20 mm")
        with self.assertRaisesRegex(ValueError, "dependencies"):
            translate(root)
        root = ET.fromstring(raw)
        marker = root.find(".//Property[@name='CadbenchGraph']/String")
        data = json.loads(marker.attrib["value"])
        data["recipe"]["nodes"][0]["angle"] = 360
        marker.set("value", json.dumps(data))
        with self.assertRaisesRegex(ValueError, "embedded graph changed"):
            translate(root)

    def test_native_fillet_then_chamfer(self):
        nodes = [
            dict(id="a", op="box", x="-w/2", y=-6, z=3, w="w", d=12, h=5),
            dict(id="b", op="fillet", a="a", size="f", selector="|Z"),
            dict(id="c", op="chamfer", a="b", size="c", selector=">Z"),
        ]
        path = self.check(dict(w=20, f=2, c=0.5), nodes, dict(w=22, f=1, c=0.8))
        with ZipFile(path) as archive:
            root = ET.fromstring(archive.read("Document.xml"))
        types = {e.get("type") for e in root.findall("Objects/Object")}
        self.assertTrue({"PartDesign::Fillet", "PartDesign::Chamfer"} <= types)
