import subprocess
import unittest
import tempfile
import json
from pathlib import Path
from cadbench.bench import run
from cadbench.fixtures import generate
from cadbench.forecast import estimate
from cadbench.inventory import inspect_python


class Pipeline(unittest.TestCase):
    def test_reproducible_and_balanced(self):
        cases = list(generate())
        self.assertEqual(cases, list(generate()))
        self.assertEqual(len(set(r["id"] for r in cases)), 1000)
        self.assertEqual([r["w"] for r in cases[:15:5]], [60, 80, 90])
        self.assertEqual(len(set(r["kind"] for r in cases)), 5)
        with self.assertRaises(ValueError):
            list(generate(0))

    def test_static_source_survey(self):
        r = inspect_python(b'import cadquery as cq\nraise RuntimeError()\ncq.Workplane("XY")')
        self.assertTrue(r["cadquery_import"])
        self.assertEqual(r["method_counts"], {"Workplane": 1})

    def test_cost_guards(self):
        c = dict(
            accepted=10, freecad_exit=0, cpu_seconds_per_accepted=5, total_artifact_bytes=10000
        )
        self.assertIsNone(estimate(c)["gpu"])
        with self.assertRaises(ValueError):
            estimate(c, {"device": "cpu"})
        g = dict(
            device="cuda",
            parameters=97536768,
            context=2048,
            checkpoint_verified=True,
            tokens=10000000,
            warmup_steps=1,
            tokens_per_second=50000,
        )
        self.assertAlmostEqual(estimate(c, g)["gpu"]["hours"], 50000 / 3600)
        with self.assertRaises(ValueError):
            estimate(c, utilization=0)

    def test_native_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cad"
            self.assertEqual(run(p, 5, 17, 120), 0)
            self.assertEqual(json.loads((p / "summary.json").read_text())["accepted"], 5)
            self.assertEqual(len(list((p / "artifacts").glob("*.FCStd"))), 5)
            probe = """
import FreeCAD as app, Part, sys
doc = app.openDocument(sys.argv[1])
for width in (60, 80, 90):
    doc.Dimensions.SpanX = width
    doc.recompute()
    shape = doc.getObject("Difference003").Shape
    holes = [f.Surface for f in shape.Faces if isinstance(f.Surface, Part.Cylinder)]
    actual = {(round(h.Center.x,6),round(h.Center.y,6),round(h.Radius,6)) for h in holes}
    expected = {(x,y,2) for x in (5-width/2,width/2-5) for y in (-15,15)}
    if len(holes)!=4 or actual!=expected:
        raise RuntimeError("native plate lost a protected dimension")
app.closeDocument(doc.Name)
"""
            subprocess.run(
                ["scripts/freecad-python", "-c", probe, p / "artifacts/plate-000000.FCStd"],
                check=True,
                timeout=60,
            )
            with self.assertRaises(FileExistsError):
                run(p, 5, 17, 120)
