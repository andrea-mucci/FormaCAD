import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import cadquery as cq

from cadbench.design import compare_shapes
from cadbench.phase1 import read_shape
from cadbench.recovery import recover


def prop(name, value):
    return f'<Property name="{name}">{value}</Property>'


def placement(x=0, y=0, rotate=False):
    z, w = (2**-0.5, 2**-0.5) if rotate else (0, 1)
    return prop(
        "Placement",
        f'<PropertyPlacement Px="{x}" Py="{y}" Pz="0" Q0="0" Q1="0" Q2="{z}" Q3="{w}"/>',
    )


def archive(objects, shape, legacy=False):
    xml = []
    types = []
    views = []
    for name, kind, visible, properties in objects:
        types.append(f'<Object name="{name}" type="{kind}"/>')
        visibility = prop("Visibility", f'<Bool value="{str(visible).lower()}"/>')
        if legacy:
            views.append(
                f'<ViewProvider name="{name}"><Properties>{visibility}</Properties></ViewProvider>'
            )
        else:
            properties += visibility
        xml.append(f'<Object name="{name}"><Properties>{properties}</Properties></Object>')
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr(
            "Document.xml",
            "<Document><Objects>"
            + "".join(types)
            + "</Objects><ObjectData>"
            + "".join(xml)
            + "</ObjectData></Document>",
        )
        if legacy:
            z.writestr(
                "GuiDocument.xml",
                "<GuiDocument><ViewProviderData>"
                + "".join(views)
                + "</ViewProviderData></GuiDocument>",
            )
        if shape is not None:
            blob = io.BytesIO()
            shape.exportBrep(blob)
            z.writestr("cached.brp", blob.getvalue())
    return data.getvalue()


SAVED = prop("Shape", '<Part file="cached.brp"/>')


def group(child):
    return prop("Group", f'<LinkList count="1"><Link value="{child}"/></LinkList>')


class RecoveryTests(unittest.TestCase):
    def test_nested_rotation_compound_and_hidden_duplicates(self):
        # The two instances have the same dimensions. Only their world positions distinguish them.
        solid = cq.Solid.makeBox(2, 4, 6)
        offset = cq.Location(cq.Vector(1, 0, 0))
        compound = cq.Compound.makeCompound([solid, solid.translate((0, 6, 0))]).moved(offset)
        raw = archive(
            [
                ("Outer", "App::Part", True, placement(20, 30, True) + group("Inner")),
                ("Inner", "App::Part", True, placement(2) + group("Body")),
                ("Body", "PartDesign::Body", True, placement(1) + SAVED + group("Pad")),
                ("Pad", "PartDesign::Pad", True, prop("Shape", '<Part file="not-read.brp"/>')),
                ("Hidden", "Part::Feature", False, SAVED),
                ("Guide", "Sketcher::SketchObject", True, SAVED),
            ],
            compound,
            legacy=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "recovered"
            result = recover(raw, out)
            self.assertEqual(result["status"], "verified", result)
            self.assertFalse(result["training_approved"])
            self.assertNotIn("grade", result)
            self.assertEqual(result["solids"], 2)
            self.assertEqual(result["checks"], 4)
            self.assertEqual(result["skipped"], dict(body_member=1, hidden=1, auxiliary=1))
            self.assertEqual(set(json.loads((out / "mapping.json").read_text()).values()), {"Body"})
            placed = read_shape(out / "snapshot.step").Solids()
            for i, actual in enumerate(placed):
                expected = cq.Solid.makeBox(4, 2, 6, (16 - 6 * i, 33, 0))
                self.assertTrue(compare_shapes(expected, actual)["ok"])

    def test_cached_python_shape_has_no_proxy_or_original_expressions(self):
        source = (
            "Custom",
            "Part::FeaturePython",
            True,
            placement() + SAVED + prop("Proxy", '<Python module="unavailable"/>'),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "snapshot"
            result = recover(archive([source], cq.Solid.makeCylinder(2, 4)), out)
            self.assertEqual(result["classification"], "python_feature")
            self.assertEqual(result["status"], "verified", result)
            with ZipFile(out / "snapshot.FCStd") as z:
                xml = z.read("Document.xml")
                self.assertIn(b"Part::Feature", xml)
                self.assertNotIn(b"FeaturePython", xml)
                self.assertNotIn(b"unavailable", xml)

    def test_reject_ambiguous_or_partial_geometry(self):
        solid = cq.Solid.makeBox(2, 4, 6)
        edge = cq.Edge.makeLine((10, 0, 0), (11, 0, 0))
        for i, (objects, shape, reason) in enumerate(
            [
                ([("Linked", "App::Link", True, "")], None, "links"),
                ([("Box", "Part::Feature", False, SAVED)], None, "no visible"),
                (
                    [("Box", "Part::Feature", True, SAVED + placement(2))],
                    solid,
                    "placement disagree",
                ),
                (
                    [("Box", "Part::Feature", True, SAVED + placement())],
                    cq.Compound.makeCompound([solid, edge]),
                    "non-solid",
                ),
                ([("A", "App::Part", True, group("A") + SAVED)], None, "cyclic"),
            ]
        ):
            with self.subTest(case=i), tempfile.TemporaryDirectory() as tmp:
                result = recover(archive(objects, shape), Path(tmp) / "out")
                self.assertEqual(result["status"], "rejected")
                self.assertIn(reason, result["reason"])

    def test_alternate_inventory_hashes_and_exclusions(self):
        import hashlib
        from cadbench.recovery import benchmark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blob = archive([("Linked", "App::Link", True, "")], None)
            identifier = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
            (root / identifier).write_bytes(blob)
            entry = dict(
                source="freecad",
                path="example.FCStd",
                git_blob=identifier,
                bytes=len(blob),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
            inventory = root / "inventory.jsonl"
            inventory.write_text(
                json.dumps(entry) + "\n" + json.dumps(dict(source="cadquery")) + "\n"
            )
            benchmark(root, root / "run", 1, 5, inventory)
            result = json.loads((root / "run/report.json").read_text())
            self.assertEqual(
                result["inventory_sha256"], hashlib.sha256(inventory.read_bytes()).hexdigest()
            )
            self.assertEqual(result["summary"]["evaluated"], 1)
            self.assertEqual(result["summary"]["verified"], 0)
            self.assertEqual(result["records"][0]["status"], "rejected")
            (root / identifier).write_bytes(bytes(len(blob)))
            with self.assertRaisesRegex(ValueError, "source hash"):
                benchmark(root, root / "wrong", 1, 5, inventory)

    def test_real_nested_part_matches_freecad_global_placement(self):
        import subprocess
        from cadbench.phase1 import ROOT

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Only this newly authored fixture is created in FreeCAD.
            subprocess.run(
                [ROOT / "scripts/freecad-python", "-", root],
                check=True,
                timeout=60,
                text=True,
                input="""
from pathlib import Path
import sys
import FreeCAD as App, Part
out=Path(sys.argv[1])
doc=App.newDocument()
outer=doc.addObject('App::Part','Outer')
inner=outer.newObject('App::Part','Inner')
outer.Placement=App.Placement(App.Vector(3,5,1),App.Rotation(App.Vector(0,0,1),90))
inner.Placement=App.Placement(App.Vector(15,3,2),App.Rotation(App.Vector(1,0,0),90))
block=inner.newObject('Part::Feature','Imported')
block.Shape=Part.makeBox(5,7,9)
block.Placement=App.Placement(App.Vector(2,1,0),App.Rotation())
doc.recompute()
shape=block.Shape.copy()
shape.Placement=block.getGlobalPlacement()
shape.exportBrep(str(out/'reference.brep'))
doc.saveAs(str(out/'sample.FCStd'))
""",
            )
            result = recover((root / "sample.FCStd").read_bytes(), root / "out")
            self.assertEqual(result["classification"], "plain_feature")
            self.assertEqual(result["status"], "verified", result)
            check = compare_shapes(
                read_shape(root / "reference.brep"), read_shape(root / "out/snapshot.step")
            )
            self.assertTrue(check["ok"], check)
