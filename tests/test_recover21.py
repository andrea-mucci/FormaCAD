import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cadquery as cq

from cadbench import loft19, recover21


class MeshRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.mesh = root / "source.stl"
        self.input = root / "proposal.json"
        self.output = root / "result"
        cq.Solid.makeCylinder(10, 25).exportStl(str(self.mesh))
        self.recipe = dict(
            schema=loft19.CIRCLES,
            height_mm=25,
            levels=[0, 1],
            floor_index=0,
            outer=[[0, 0, 10]] * 2,
            openings=[],
            source=dict(local_order=[0, 1, 2], origin_in_permuted_mm=[0, 0, 0]),
        )

    def run_case(self, **kwargs):
        raw = json.dumps(self.recipe)
        self.input.write_text(raw)
        result = recover21.recover(self.mesh, self.input, self.output, **kwargs)
        self.assertEqual(self.input.read_text(), raw)
        self.assertEqual(json.loads((self.output / "decision.json").read_text()), result)
        return result

    def test_refit_aligned_to_source(self):
        self.recipe["source"]["origin_in_permuted_mm"] = [40, 0, 0]
        report = self.run_case()
        self.assertEqual(report["candidate"], "refit")
        self.assertGreater(report["candidates"]["refit"]["iou"], 0.98)
        self.assertEqual(report["candidates"]["proposal"]["iou"], 0)
        with self.assertRaises(ValueError):
            self.run_case()

    @patch("cadbench.recover21.organic20.fit", side_effect=ValueError("unsupported contour"))
    def test_refit_failure(self, _):
        report = self.run_case()
        self.assertEqual(report["candidate"], "proposal")
        self.assertIn("failure", report["candidates"]["refit"])

    @patch("cadbench.recover21.organic20.fit", side_effect=ValueError("unsupported contour"))
    def test_ask_on_poor_fit(self, _):
        self.recipe["height_mm"] = 5
        report = self.run_case()
        self.assertEqual(report["action"], "ask")
        self.assertIsNone(report["candidate"])
        self.assertTrue(report["question"])

    @patch("cadbench.recover21.organic20.fit", side_effect=ValueError("unsupported contour"))
    def test_invalid_frame(self, _):
        self.recipe["source"]["local_order"] = [0, 0, 1]
        report = self.run_case()
        self.assertEqual(report["action"], "ask")
        self.assertIn("failure", report["candidates"]["proposal"])

    @patch("cadbench.recover21.loft19_eval.compare", side_effect=ValueError("bad crossings"))
    def test_invalid_measurement_asks_even_at_zero(self, _):
        report = self.run_case(threshold=0)
        self.assertEqual(report["action"], "ask")
        for row in report["candidates"].values():
            self.assertTrue(row["step_reopened"])
            self.assertEqual(row["failure"], "bad crossings")
            self.assertNotIn("iou", row)

    def test_permuted_frame(self):
        cq.Solid.makeCylinder(10, 25, (3, 5, 7), (1, 0, 0)).exportStl(str(self.mesh))
        self.recipe["source"] = dict(local_order=[1, 2, 0], origin_in_permuted_mm=[5, 7, 3])
        report = self.run_case(axis="x")
        self.assertGreater(report["candidates"]["proposal"]["iou"], 0.98)
        self.assertGreater(report["candidates"]["refit"]["iou"], 0.98)

    def test_reject_open_source_before_selection(self):
        # Remove one triangle from a binary STL while preserving its file structure.
        data = self.mesh.read_bytes()
        count = int.from_bytes(data[80:84], "little")
        self.mesh.write_bytes(data[:80] + (count - 1).to_bytes(4, "little") + data[84:-50])
        with self.assertRaises(ValueError):
            self.run_case()
        self.assertFalse(self.output.exists())
