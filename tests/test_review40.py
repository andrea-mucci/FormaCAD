from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import aperture39_benchmark as bench, replay40, review40


class ReviewTests(unittest.TestCase):
    def test_shifted_channel_same_counts(self):
        a = np.ones((64,) * 3, bool)
        a[:, 12:18, 20:25] = False
        b = a[:, ::-1].copy()
        result = review40.inspect_field(a, b, 1)
        self.assertEqual(result["field"], result["draft"])
        self.assertGreater(result["iou"], 0.98)
        self.assertEqual(result["openings"]["z"]["missed"], 1)
        self.assertTrue(result["conflict"])
        self.assertFalse(review40.inspect_field(a, a, 1)["conflict"])

    def test_review_precedence(self):
        proposal = dict(status="ask", section_conflict=False)
        ok = dict(conflicting_views=[], conflict=False)

        def status(raw=ok):
            return review40.decision(proposal, ok, raw, ok, ok)

        self.assertEqual(status(), "clarify_edit")
        proposal["status"] = "proposal"
        self.assertEqual(status(), "review_draft")
        self.assertEqual(status(dict(conflict=True)), "inspect_sections")
        proposal["section_conflict"] = True
        self.assertEqual(status(), "inspect_sections")
        with self.assertRaises(ValueError):
            review40.run(None, None, None, None, None, False)

    def test_replay_capture_has_no_reference_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.npz"
            recipe, key = replay40.capture(7300000, path)
            self.assertIn("through", recipe)
            self.assertEqual(len(key), 64)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(
                    set(arrays.files),
                    {"points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm"},
                )
                self.assertEqual(arrays["points_mm"].shape, (512, 3))
            with self.assertRaises(FileExistsError):
                replay40.capture(7300000, path)

    def test_conversion_arms(self):
        for bad in ([], ["../step"], ["weights"], ["projected"] * 2):
            with self.assertRaises(ValueError):
                bench.selected(bad)
        arms = bench.selected(["coarse", "projected"])
        self.assertEqual(arms, dict(coarse=32, projected=64))
        case = dict(
            score=dict(iou=0.9, same_genus=True),
            edit=dict(passed=True),
            review=dict(conflicting_views=["x"], views={}),
        )
        rows = [dict(mesh="one", project="p", coarse=dict(score=None), projected=case)]

        def passed():
            return bench.summarize(rows, arms)["projected"]["verified_openings_and_genus"]

        self.assertEqual(passed(), 0)
        case["review"]["conflicting_views"] = []
        self.assertEqual(passed(), 1)
        case["edit"]["passed"] = False
        self.assertEqual(passed(), 0)
