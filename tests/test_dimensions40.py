import json
from pathlib import Path
import tempfile
import unittest

from cadbench import dimensions40 as d


class DimensionTests(unittest.TestCase):
    def test_controlled_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "original.json"
            r = dict(d.organic28.design(1), through=1, aspect=1.0, radius_mm=30.0, height_mm=50.0)
            src.write_text(json.dumps(dict(recipe=r)))
            target = dict(span_x=65.0, span_y=62.0, height=54.0, floor_z=8.0, top_width_x=9.0)
            out = root / "checked"
            report = d.run(src, target, 0.01, out)
            self.assertTrue(report["review_required"])
            self.assertEqual(report["measured"]["genus"], 1)
            self.assertEqual(len(report["signed_errors_mm"]["top_width_x"]), 2)
            self.assertTrue(
                all(abs(v) <= 0.01 for row in report["signed_errors_mm"].values() for v in row)
            )
            edited = d.revise(out, 0, root / "edited")
            self.assertEqual(edited["measured"]["genus"], 0)
            self.assertEqual(edited["requested_mm"], target)
            with self.assertRaisesRegex(ValueError, "no blind floor"):
                d.revise(out, 2, root / "incompatible")
            self.assertFalse((root / "incompatible").exists())
            (out / "part.step").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed dimensioned"):
                d.revise(out, 0, root / "stale")
            with self.assertRaises(ValueError):
                d.run(src, target, 0.01, out)
            with self.assertRaises(ValueError):
                d.run(src, dict(target, floor_z=99), 0.01, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_invalid_dimensions(self):
        for target in ({}, {"height": True}, {"floor_z": float("inf")}, {"diameter": 3}):
            with self.assertRaises(ValueError):
                d.validate(target, 0.01)
        with self.assertRaises(ValueError):
            d.validate({"height": 2}, 0)
