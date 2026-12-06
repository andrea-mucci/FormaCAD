from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cadquery as cq

from cadbench import intake41 as m


class NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "source.FCStd"
        self.stl = self.root / "mesh.stl"
        self.shape = cq.Workplane().box(30, 20, 6).faces(">Z").workplane().hole(5).val()
        self.shape.exportStl(str(self.stl), tolerance=0.01, angularTolerance=0.08)
        self.write()

    def write(self, n=1, member="PartShape.brp", shape=None):
        obj = "".join(f'<Object type="PartDesign::Body" name="Body{i}"/>' for i in range(n))
        data = "".join(
            f'<Object name="Body{i}"><Properties><Property name="Shape" type="Part::PropertyPartShape"><Part file="{member}"/></Property></Properties></Object>'
            for i in range(n)
        )
        buf = BytesIO()
        (self.shape if shape is None else shape).exportBrep(buf)
        with zipfile.ZipFile(self.file, "w") as z:
            z.writestr(
                "Document.xml",
                f"<Document><Objects>{obj}</Objects><ObjectData>{data}</ObjectData></Document>",
            )
            z.writestr("PartShape.brp", buf.getvalue())

    def test_match_remains_quarantined(self):
        r = m.inspect_local(self.file, self.stl, 0.1)
        self.assertEqual(r["status"], "unique_candidate")
        self.assertFalse(r["training"])
        self.assertEqual(r["candidates"]["Body0"]["genus"], 1)
        self.assertTrue(r["review_required"])

    def test_ambiguous_duplicates(self):
        self.write(2)
        r = m.inspect_local(self.file, self.stl, 0.1)
        self.assertEqual(r["status"], "ambiguous")

    def test_no_implicit_translation_or_missing_hole(self):
        self.write(shape=self.shape.translate((2, 0, 0)))
        r = m.inspect_local(self.file, self.stl, 0.1)
        self.assertEqual(r["matches"], [])
        self.assertIn("surface_skipped", r["candidates"]["Body0"])
        self.assertAlmostEqual(r["candidates"]["Body0"]["maximum_bound_error_mm"], 2, places=5)
        self.write(shape=cq.Workplane().box(30, 20, 6).val())
        r = m.inspect_local(self.file, self.stl, 100)
        self.assertEqual(r["matches"], [])
        self.assertEqual(r["candidates"]["Body0"]["genus"], 0)

    def test_reject_unsafe_member_and_tolerance(self):
        self.write(member="../PartShape.brp")
        with self.assertRaisesRegex(ValueError, "shape member"):
            m.inspect_local(self.file, self.stl, 0.1)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            m.inspect_local(self.file, self.stl, float("nan"))

    def test_changed_archive(self):
        graph = m.native18.inspect(self.file)
        self.write(2)
        with self.assertRaisesRegex(ValueError, "changed document"):
            m.candidates(self.file.read_bytes(), graph)

    def test_moved_hole_requires_surface_check(self):
        shifted = cq.Workplane().box(30, 20, 6).faces(">Z").workplane().center(4, 0).hole(5)
        self.write(shape=shifted.val())
        row = m.inspect_local(self.file, self.stl, 0.1)["candidates"]["Body0"]
        self.assertEqual(row["genus"], row["mesh_genus"])
        self.assertLess(row["maximum_bound_error_mm"], 0.1)
        self.assertLess(row["relative_volume_error"], 0.01)
        self.assertGreater(row["mesh_to_cad_mm"]["maximum"], 0.1)
        self.assertFalse(row["passed"])

    def test_worker_failure_has_no_host_fallback(self):
        out = self.root / "result.json"
        with patch.object(m.sandbox34, "launch", side_effect=OSError("missing sandbox")):
            with self.assertRaisesRegex(OSError, "missing sandbox"):
                m.inspect(self.file, self.stl, out, 0.1)
        self.assertFalse(out.exists())
        out.write_text("keep")
        with self.assertRaisesRegex(ValueError, "fresh output"):
            m.inspect(self.file, self.stl, out, 0.1)
        self.assertEqual(out.read_text(), "keep")
