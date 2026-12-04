import json
from pathlib import Path
import tempfile
import unittest

from cadbench.compare_coverage import paired
from cadbench.design import build, compare_shapes
from cadbench.import_fc import extract
from cadbench.phase1 import ROOT, read_shape, run


class PartDesignOutputTests(unittest.TestCase):
    def test_constrained_plate_and_reimport(self):
        base = ROOT / "examples/phase1"
        spec = json.loads((base / "demo.jsonl").read_text().splitlines()[1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run([spec | dict(partdesign=True)], base, root / "run")
            self.assertEqual(result["grades"], {"A": 1})
            folder = root / "run/00000/native"
            native = json.loads((folder / "native.json").read_text())
            self.assertEqual(native["backend"], "PartDesign")
            self.assertEqual(len(native["sketches"]), 5)
            self.assertTrue(all(s["fully_constrained"] for s in native["sketches"]))
            graph = extract(folder / "part.FCStd", root / "stored.brep")
            for width in (80, 90):
                edited, _ = build(graph, {"Param_w": width})
                target = read_shape(base / f"width{width}.step")
                self.assertTrue(compare_shapes(target, edited)["ok"])

    def test_paired_comparison_detects_loss_and_input_change(self):
        row = dict(source="freecad", path="x", sha256="abc", status="translated")
        first = dict(inventory_sha256="a", records=[row])
        second = dict(inventory_sha256="a", records=[row | dict(status="rejected")])
        self.assertEqual(paired(first, second)["all"]["lost"], ["x"])
        second["records"][0]["sha256"] = "different"
        with self.assertRaises(ValueError):
            paired(first, second)
