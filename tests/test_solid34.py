"""Exercise trusted source generation and actual STEP round trips."""

import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import cadquery as cq

from cadbench.solid34 import command


PLATE = dict(width=50, length=38, thickness=4, diameter=14)


class SolidAdapters(unittest.TestCase):
    def test_bad_inputs_never_become_program_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for change in (
                dict(width="1; print('injected')"),
                dict(length=True),
                dict(thickness=math.inf),
                dict(width=math.nan),
                dict(diameter=-1),
                dict(diameter=38),
                dict(thickness=0),
                dict(script="print(1)"),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    command("cadquery", PLATE | change, work)
            with self.assertRaises(ValueError):
                command("shell", PLATE, work)
            with self.assertRaises(ValueError):
                command("occt", PLATE, Path("."))
            self.assertEqual(list(work.iterdir()), [])
            command("occt", PLATE, work)
            with self.assertRaises(FileExistsError):
                command("cadquery", PLATE, work)

    def check_export(self, tool, diameter):
        with tempfile.TemporaryDirectory(prefix="solid 34 ") as tmp:
            work = Path(tmp)
            argv = command(tool, PLATE | dict(diameter=diameter), work)
            subprocess.run(argv, cwd=work, check=True, timeout=60, stdout=subprocess.DEVNULL)
            self.assertGreater((work / "part.stl").stat().st_size, 84)
            shape = cq.importers.importStep(str(work / "part.step")).val()
            self.assertTrue(shape.isValid())
            self.assertEqual(len(shape.Solids()), 1)
            self.assertAlmostEqual(shape.Volume(), (50 * 38 - math.pi * (diameter / 2) ** 2) * 4)
            self.assertLess(shape.Center().Length, 1e-7)
            bounds = shape.BoundingBox()
            for actual, expected in zip((bounds.xlen, bounds.ylen, bounds.zlen), (50, 38, 4)):
                self.assertAlmostEqual(actual, expected, places=5)
            if tool == "freecad" and diameter:
                subprocess.run(
                    [argv[0], "-P", "-c", _EDIT_REOPENED],
                    cwd=work,
                    check=True,
                    timeout=60,
                    stdout=subprocess.DEVNULL,
                )

    def test_cadquery_and_direct_occt(self):
        for tool in ("cadquery", "occt"):
            for diameter in (0, 14):
                with self.subTest(tool=tool, diameter=diameter):
                    self.check_export(tool, diameter)

    @unittest.skipUnless(
        os.getenv("FREECAD_PYTHON")
        or (
            Path(os.getenv("FREECAD_SNAP", "/snap/freecad/current")) / "usr/lib/FreeCAD.so"
        ).exists(),
        "optional FreeCAD runtime unavailable",
    )
    def test_freecad_editable_round_trip(self):
        for diameter in (0, 14):
            with self.subTest(diameter=diameter):
                self.check_export("freecad", diameter)


_EDIT_REOPENED = """
import math
from pathlib import Path
import FreeCAD as App
import Part
doc = App.openDocument(str(Path.cwd() / "part.FCStd"))
doc.PlateBase.Height = 12
doc.PlateBase.Length = 57
doc.PlateBase.Width = 44
doc.Bore.Radius = 5
doc.recompute()
s = doc.PlateCut.Shape
if not s.isValid() or len(s.Solids) != 1 or s.Solids[0].CenterOfMass.Length > 1e-7:
    raise ValueError("edited plate lost centering or validity")
if abs(s.Volume - 12 * (57 * 44 - math.pi * 25)) > 1e-6:
    raise ValueError("edited plate lost its through bore")
"""
