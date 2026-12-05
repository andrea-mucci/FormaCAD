import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import demo23, loft19_eval as scan, smooth24 as smooth


class SmoothTests(unittest.TestCase):
    def test_handle_and_edit(self):
        t = demo23.fixture("handle") + np.array([7.0, -2.0, 11.0])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cad"
            mesh, g = smooth.recover(t, folder)
            self.assertEqual(g, 1)
            self.assertGreater(scan.compare(t, dict(cad=mesh), 48)["cad"]["iou"], 0.99)
            r = json.loads((folder / "recipe.json").read_text())
            self.assertEqual((r["mode"], r["axis"]), ("stack", "y"))
            original = cq.importers.importStep(str(folder / "part.step")).val()
            self.assertIn("BSPLINE", {e.geomType() for e in original.Edges()})
            levels = r["profile"]["levels_mm"]
            levels[-1] += 2
            changed = smooth.build(r)
            self.assertAlmostEqual(
                changed.BoundingBox().ymax, original.BoundingBox().ymax + 2, places=4
            )
            self.assertAlmostEqual(changed.Volume(1e-6) / original.Volume(1e-6), 14 / 12, places=5)
            with self.assertRaises(ValueError):
                smooth.export(r, folder)

    def test_smooth_hollow_loft(self):
        t = demo23.fixture("cup")
        r = smooth.extract(t)
        self.assertEqual((r["mode"], r["axis"]), ("loft", "z"))
        self.assertEqual(len(r["profile"]["openings"]), 1)
        with tempfile.TemporaryDirectory() as tmp:
            mesh, g = smooth.export(r, Path(tmp) / "cad")
            self.assertEqual(g, 0)
            self.assertGreater(scan.compare(t, dict(cad=mesh), 48)["cad"]["iou"], 0.95)

    def test_box_stays_sharp_all_axes(self):
        shape = cq.Workplane().box(10, 8, 6).translate((20, 3, 4)).val()
        t = scan.triangles(shape)
        for axis in "xyz":
            with self.subTest(axis=axis):
                r = smooth.extract(t, axis)
                rebuilt = smooth.build(r)
                self.assertEqual({e.geomType() for e in rebuilt.Edges()}, {"LINE"})
                self.assertAlmostEqual(rebuilt.Volume(), shape.Volume())
                np.testing.assert_allclose(
                    rebuilt.Center().toTuple(), shape.Center().toTuple(), atol=1e-7
                )

    def test_bad_input_and_failed_publication(self):
        t = scan.triangles(cq.Workplane().box(10, 8, 6).val())
        with self.assertRaises(ValueError):
            smooth.extract(t[:-1])
        with self.assertRaises(ValueError):
            smooth.extract(t, "diagonal")
        r = smooth.extract(t)
        r["profile"]["levels_mm"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "bad"
            with self.assertRaises(ValueError):
                smooth.export(r, folder)
            self.assertFalse(folder.exists())
