import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from cadbench.geometry import build, compare, validate


PLATE = dict(id="plate-60", kind="plate", w=60, d=40, t=5, m=5, h=4)


class GeometryTests(unittest.TestCase):
    def test_rebuild_across_widths(self):
        for width in (60, 80, 90):
            row = dict(PLATE, w=width)
            shapes = [build(row, backend) for backend in ("occt", "cadquery")]
            for shape in shapes:
                report = validate(row, shape)
                self.assertTrue(report["ok"], report)
                self.assertAlmostEqual(report["volume"], width * 200 - 80 * math.pi)
                self.assertEqual(len(report["cylinders"]), 4)
                json.dumps(report, allow_nan=False)
            result = compare(*shapes)
            self.assertTrue(result["ok"], result)

    def test_shifted_hole_same_volume(self):
        ref = build(PLATE, "occt")
        changed = (
            cq.Workplane("XY")
            .box(60, 40, 5)
            .faces(">Z")
            .workplane()
            .pushPoints([(24, 15), (-25, 15), (25, -15), (-25, -15)])
            .hole(4)
            .val()
        )
        report = validate(PLATE, changed)
        self.assertAlmostEqual(ref.Volume(), report["volume"])
        self.assertFalse(report["ok"])
        self.assertIn("location", report["error"])
        result = compare(ref, changed)
        self.assertEqual(result["status"], "fail")
        self.assertGreater(result["relative_difference"], 0)

    def test_all_families_and_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("tray", "block", "washer", "tube", "plate"):
                with self.subTest(kind=kind):
                    row = dict(PLATE, kind=kind, m=3)
                    a, b = build(row, "cadquery"), build(row, "occt")
                    path = str(Path(tmp, kind + ".step"))
                    a.exportStep(path)
                    restored = cq.importers.importStep(path).val()
                    for shape in (a, b, restored):
                        result = validate(row, shape)
                        self.assertTrue(result["ok"], result)
                    result = compare(restored, b)
                    self.assertTrue(result["ok"], result)

    def test_failed_boolean_inconclusive(self):
        shape = build(PLATE, "occt")
        with patch("cadbench.geometry._cut", side_effect=RuntimeError("cut failed")):
            result = compare(shape, shape)
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(result["relative_difference"])
        self.assertFalse(result["ok"])

    def test_invalid_input_and_placement(self):
        with self.assertRaises(ValueError):
            build(dict(PLATE, m=0), "cadquery")
        shape = build(PLATE, "occt").translate((0, 0, 1))
        self.assertFalse(validate(PLATE, shape)["ok"])
        self.assertFalse(compare(None, shape)["ok"])


if __name__ == "__main__":
    unittest.main()
