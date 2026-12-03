"""Exercise static native extraction against the checked-in, editable plate."""

from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree as ET
import zipfile

from cadbench.design import resolve
from cadbench.import_fc import extract

PLATE = Path(__file__).resolve().parents[1] / "results/cad/artifacts/plate-000000.FCStd"


class NativeImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.ref = self.folder / "stored.brep"
        with zipfile.ZipFile(PLATE) as src:
            self.files = {n: src.read(n) for n in src.namelist()}

    def modified(self, document):
        path = self.folder / "modified.FCStd"
        with zipfile.ZipFile(path, "w") as dst:
            for name, data in self.files.items():
                dst.writestr(name, document if name == "Document.xml" else data)
        return path

    def test_plate_preserves_exact_terminal_and_edit_dependencies(self):
        graph = extract(PLATE, self.ref)
        self.assertEqual(graph["final"], "Difference003")
        self.assertEqual(self.ref.read_bytes(), self.files["Difference003.Shape.brp"])
        self.assertEqual(len(graph["nodes"]), 9)
        self.assertFalse(graph["metadata"]["source_recomputed"])
        for width in (60, 80, 90):
            nodes, _ = resolve(graph, {"SpanX": width})
            holes = [n for n in nodes if n["op"] == "cylinder"]
            self.assertEqual(len(holes), 4)
            expected = {(x, y) for x in (5 - width / 2, width / 2 - 5) for y in (-15, 15)}
            self.assertEqual({(h["x"], h["y"]) for h in holes}, expected)
            self.assertTrue(all(h["r"] == 2 for h in holes))
        with self.assertRaises(FileExistsError):
            extract(PLATE, self.ref)

    def test_literal_dimensions_become_editable(self):
        root = ET.fromstring(self.files["Document.xml"])
        for section in ("Objects", "ObjectData"):
            objects = root.find(section)
            for child in list(objects):
                if child.get("name") != "Stock":
                    objects.remove(child)
            objects.set("Count", "1")
        root.find("ObjectData/Object/Properties/Property/ExpressionEngine").clear()
        graph = extract(self.modified(ET.tostring(root)), self.ref)
        self.assertEqual(graph["parameters"], dict(Stock_Length=60, Stock_Width=40, Stock_Height=5))
        self.assertEqual(graph["nodes"][0]["x"], -30)
        self.assertEqual(self.ref.read_bytes(), self.files["Stock.Shape.brp"])

    def test_declaration_order_does_not_choose_terminal(self):
        root = ET.fromstring(self.files["Document.xml"])
        for section in ("Objects", "ObjectData"):
            objects = root.find(section)
            objects[:] = list(reversed(objects))
        graph = extract(self.modified(ET.tostring(root)), self.ref)
        self.assertEqual(resolve(graph)[0][-1]["id"], "Difference003")

    def test_unsupported_or_broken_history_rejects_before_reference_write(self):
        xml = self.files["Document.xml"]
        cases = [
            (b"<Document ", b"<!DOCTYPE Document><Document "),
            (b"Part::Box", b"PartDesign::Body"),
            (b'Link value="Stock"', b'Link value="Unavailable"'),
            (b'expression="Dimensions.SpanX"', b'expression="danger(2)"'),
            (b'expression="Dimensions.SpanX"', b'expression="Dimensions.SpanX + 2 cm"'),
            (b'Q3="1.0000000000000000"', b'Q3="0.9"'),
            (b'file="Difference003.Shape.brp"', b'file="missing.brp"'),
            (b"360.0000000000000000", b"180.0000000000000000"),
        ]
        for old, new in cases:
            with self.subTest(change=new):
                self.assertIn(old, xml)
                with self.assertRaises(ValueError):
                    extract(self.modified(xml.replace(old, new)), self.ref)
                self.assertFalse(self.ref.exists())

    def test_multifuse_preserves_operand_order_and_rejects_broken_lists(self):
        # Exercise graph translation only. The stored plate BREP remains untouched
        # and would fail a subsequent geometry comparison with this altered graph.
        root = ET.fromstring(self.files["Document.xml"])
        keep = {"Dimensions", "Stock", "Drill", "Drill001", "Difference003"}
        for section in ("Objects", "ObjectData"):
            objects = root.find(section)
            for child in list(objects):
                if child.get("name") not in keep:
                    objects.remove(child)
            objects.set("Count", str(len(keep)))
        root.find("Objects/Object[@name='Difference003']").set("type", "Part::MultiFuse")
        props = root.find("ObjectData/Object[@name='Difference003']/Properties")
        for name in ("Base", "Tool"):
            props.remove(props.find(f"Property[@name='{name}']"))
        link_prop = ET.SubElement(props, "Property", name="Shapes", type="App::PropertyLinkList")
        links = ET.SubElement(link_prop, "LinkList", count="3")
        for value in ("Stock", "Drill001", "Drill"):
            ET.SubElement(links, "Link", value=value)
        graph = extract(self.modified(ET.tostring(root)), self.ref)
        left, right = resolve(graph)[0][-2:]
        self.assertEqual((left["op"], left["a"], left["b"]), ("union", "Stock", "Drill001"))
        self.assertEqual(right, dict(id="Difference003", op="union", a=left["id"], b="Drill"))
        self.ref.unlink()
        for count, last in (("3", "Drill001"), ("2", "Drill"), ("3", "Missing")):
            links.set("count", count)
            links[-1].set("value", last)
            with self.assertRaises(ValueError):
                extract(self.modified(ET.tostring(root)), self.ref)
