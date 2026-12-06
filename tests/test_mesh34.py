"""Exercise trusted templates, including a second export after a native edit."""

import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from cadbench.mesh34 import blender_binary, command
from cadbench.organic16_mesh import inspect, read_mesh


SPEC = dict(width=45, length=30, thickness=4, diameter=12)


class MeshTools(unittest.TestCase):
    def test_numeric_inputs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            for tool in ("blender", "openscad"):
                with self.assertRaises(ValueError):
                    command(tool, dict(SPEC, script="unexpected"), Path(tmp))
                with self.assertRaises(ValueError):
                    command(tool, SPEC, Path("."))
                for d in (True, "0; import os", math.nan, math.inf, -2, 30):
                    with self.assertRaises(ValueError):
                        command(tool, dict(SPEC, diameter=d), Path(tmp))
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_editable_templates(self):
        for tool, script in (("blender", "part.py"), ("openscad", "part.scad")):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                argv = command(tool, dict(SPEC, diameter=0), p)
                self.assertIn(script, argv)
                self.assertIn("diameter = 0.0", (p / script).read_text())
                with self.assertRaises(FileExistsError):
                    command(tool, SPEC, p)

    def check_plate(self, path, diameter):
        info = inspect(read_mesh(path.read_bytes(), ".stl"))[0]
        np.testing.assert_allclose(info["center_mm"], 0, atol=1e-5)
        np.testing.assert_allclose(info["extent_mm"], [45, 30, 4])
        expected = 4 * (45 * 30 - math.pi * diameter**2 / 4)
        self.assertLess(abs(info["volume_mm3"] - expected), expected * 0.0002)
        # For a closed triangular surface, chi = V - F/2.
        self.assertEqual(info["vertices"] - info["faces"] // 2, 0 if diameter else 2)

    def roundtrip(self, tool):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)

            def run(argv):
                r = subprocess.run(
                    argv,
                    cwd=p,
                    env={"HOME": tmp, "PATH": os.environ["PATH"]},
                    capture_output=True,
                    timeout=90,
                )
                self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])

            run(command(tool, SPEC, p))
            self.check_plate(p / "part.stl", 12)
            if tool == "openscad":
                run(["openscad", "-D", "diameter=0", "-o", "edited.stl", "part.scad"])
            else:
                # Open the saved file and resize the live bore cutter.
                run(
                    [
                        blender_binary(),
                        "-b",
                        "--factory-startup",
                        "--disable-autoexec",
                        "part.blend",
                        "--python-exit-code",
                        "1",
                        "--python-expr",
                        "import bpy, os; "
                        "bpy.data.objects['Through bore'].scale=(0.5,0.5,1); bpy.context.view_layer.update(); "
                        "bpy.ops.wm.stl_export(filepath=os.path.abspath('edited.stl'), "
                        "export_selected_objects=True, apply_modifiers=True, use_scene_unit=False)",
                    ]
                )
            self.check_plate(p / "edited.stl", 0 if tool == "openscad" else 6)

    @unittest.skipUnless(shutil.which("openscad"), "OpenSCAD unavailable")
    def test_openscad(self):
        self.roundtrip("openscad")

    @unittest.skipUnless(shutil.which(blender_binary()), "Blender unavailable")
    def test_blender(self):
        self.roundtrip("blender")
