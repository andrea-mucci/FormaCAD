import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import cadquery as cq


class NativeReconstruction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.job = dict(
            parameters={"w": 60, "height": 5},
            nodes=[
                dict(id="base", op="box", x="-w/2", y=0, z=0, w="w", d=40, h="height"),
                dict(id="tool", op="cylinder", x=0, y=20, z=-1, r=2, h="height + 2"),
                dict(id="body", op="cut", a="base", b="tool"),
            ],
            final="body",
            edits=[{"w": 80}, {"height": 6}],
        )

    def invoke(self):
        job = self.root / "job.json"
        job.write_text(json.dumps(self.job))
        return subprocess.run(
            ["scripts/freecad-python", "cadbench/rebuild_fc.py", job, self.root],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_saved_baseline_and_independent_edits(self):
        proc = self.invoke()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((self.root / "native.json").read_text())
        self.assertEqual(report["parameters"]["w"], "Dimensions.Param_w")
        self.assertEqual(len(report["probes"]), 3)
        self.assertTrue((self.root / "part.FCStd").is_file())
        for name, w, h in [("part", 60, 5), ("edit-0", 80, 5), ("edit-1", 60, 6)]:
            shape = cq.importers.importStep(str(self.root / f"{name}.step")).val()
            self.assertAlmostEqual(shape.Volume(), (w * 40 - 4 * math.pi) * h, places=5)
            self.assertAlmostEqual(shape.BoundingBox().xmin, -w / 2, places=5)
        self.assertNotEqual(self.invoke().returncode, 0)

    def test_fuse(self):
        self.job["nodes"][-1]["op"] = "union"
        proc = self.invoke()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        shape = cq.importers.importStep(str(self.root / "part.step")).val()
        self.assertAlmostEqual(shape.Volume(), 60 * 40 * 5 + 8 * math.pi, places=5)

    def test_reject_native_expression_calls(self):
        self.job["nodes"][0]["w"] = "abs(w)"
        proc = self.invoke()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unsupported arithmetic", proc.stderr)
        self.assertFalse((self.root / "native.json").exists())

    def test_invalid_edit_cannot_publish_success(self):
        self.job["edits"] = [{"height": -1}]
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse((self.root / "native.json").exists())
