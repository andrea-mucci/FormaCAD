import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench.inspect34 import inspect


class Inspection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.spec = dict(width=40, length=24, thickness=4, diameter=6)
        self.box = cq.Workplane("XY").box(40, 24, 4)

    def bored(self, x=0):
        return self.box.faces(">Z").workplane().center(x, 0).hole(6)

    def export(self, obj, suffix="stl"):
        cq.exporters.export(obj, str(self.work / ("part." + suffix)))

    def check(self, expected):
        report = inspect(self.work, self.spec)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["ok"], expected, report)
        return report

    def test_valid_both_and_solid(self):
        for diameter in (6, 0):
            self.spec["diameter"] = diameter
            for suffix in ("step", "stl"):
                self.export(self.bored() if diameter else self.box, suffix)
            report = self.check(True)
            self.assertEqual(report["stl"]["genus"], int(bool(diameter)))
            self.assertAlmostEqual(report["step"]["difference_mm3"], 0)

    def test_equal_volume_displaced_hole_in_each_export(self):
        self.export(self.bored(2))
        self.assertIn("STL bore position or radius", self.check(False)["errors"])
        self.export(self.bored())
        self.check(True)
        self.export(self.bored(2), "step")
        self.assertIn("STEP symmetric difference", self.check(False)["errors"])

    def test_missing_tunnel_and_translation(self):
        self.export(self.box)
        self.assertIn("STL tunnel count", self.check(False)["errors"])
        self.export(self.bored().translate((0, 0, 2)))
        self.assertIn("STL placement", self.check(False)["errors"])

    def test_open_stl(self):
        self.export(self.bored())
        path = self.work / "part.stl"
        binary = bytearray(path.read_bytes()[:-50])
        binary[80:84] = ((len(binary) - 84) // 50).to_bytes(4, "little")
        path.write_bytes(binary)
        self.assertIn("open mesh", self.check(False)["errors"][0])

    def test_missing_malformed_and_nonfinite(self):
        self.check(False)
        (self.work / "part.stl").write_bytes(b"broken")
        self.check(False)
        self.export(self.bored())
        (self.work / "part.step").write_bytes(b"broken")
        self.check(False)
        self.spec["width"] = float("nan")
        self.check(False)
