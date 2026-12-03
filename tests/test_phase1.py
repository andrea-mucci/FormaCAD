import json
from pathlib import Path
import runpy
import tempfile
import unittest

import cadquery as cq

from cadbench.design import build, compare_shapes, expression, resolve
from cadbench.phase1 import ROOT, run, read_shape
from cadbench import import_fc


class DesignTests(unittest.TestCase):
    def test_restricted_arithmetic_and_graph(self):
        self.assertEqual(expression("-(a/2)+3", {"a": 8})[0], -1)
        for expr in ["f()", "a.b", "1e400", "True", "a**2", "unknown", "a[0]"]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                expression(expr, {"a": 2})
        with self.assertRaises(ValueError):
            resolve(dict(parameters={}, nodes=[dict(id="x", op="cut", a="x", b="y")], final="x"))
        with self.assertRaises(ValueError):
            build(
                dict(
                    parameters={},
                    nodes=[
                        dict(id="a", op="box", x=0, y=0, z=0, w=5, d=5, h=5),
                        dict(id="b", op="box", x=8, y=0, z=0, w=5, d=5, h=5),
                        dict(id="c", op="cut", a="a", b="b"),
                    ],
                    final="c",
                )
            )

    def test_tiny_displaced_bore(self):
        stock = cq.Solid.makeBox(100, 100, 5)

        def bored(x):
            return stock.cut(cq.Solid.makeCylinder(0.01, 7, (x, 20, -1)))

        self.assertFalse(compare_shapes(bored(5), bored(8))["ok"])

    def test_batch_evidence_and_reimport(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = ROOT / "examples/phase1/mounting_plate.py"

            def plate(w, name):
                part = (
                    cq.Workplane("XY")
                    .box(w, 40, 5)
                    .faces(">Z")
                    .workplane()
                    .rect(w - 10, 30, forConstruction=True)
                    .vertices()
                    .hole(4)
                )
                part.val().exportStep(str(base / name))

            plate(60, "original.step")
            plate(80, "wide.step")
            (base / "unsupported.py").write_text('raise RuntimeError("must never run")')
            original = dict(source=str(src), reference="original.step")
            edit = dict(set={"w": 80}, reference="wide.step")
            specs = [
                original | dict(edits=[edit]),
                original,
                dict(source=str(src)),
                original | dict(edits=[edit | dict(reference="original.step")]),
                original | dict(edits=[dict(set={"w": 60})]),
                dict(source="unsupported.py"),
                original | dict(reference="out/00000/native/part.step"),
            ]
            out = base / "out"
            report = run(specs, base, out, 2)
            self.assertEqual(report["grades"], {"A": 1, "B": 1, "C": 1, "D": 4})
            rows = [json.loads(s) for s in (out / "records.jsonl").read_text().splitlines()]
            self.assertTrue(all(r["training_approved"] is False for r in rows))
            self.assertIn("outside this run", rows[-1]["error"])
            # Only run the compiler's own generated output for this known local test.
            emitted = runpy.run_path(str(out / "00000/part.py"))["result"].val()
            self.assertTrue(compare_shapes(read_shape(base / "original.step"), emitted)["ok"])
            graph = import_fc.extract(out / "00000/native/part.FCStd", base / "roundtrip.brep")
            edited, _ = build(graph, {"Param_w": 80})
            self.assertTrue(compare_shapes(read_shape(base / "wide.step"), edited)["ok"])
            with self.assertRaises(FileExistsError):
                run(specs, base, out)
