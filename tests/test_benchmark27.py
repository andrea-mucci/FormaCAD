import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import benchmark27 as bench, generate27, loft19_eval


class Benchmark27(unittest.TestCase):
    def test_failed_cases_count_in_denominator(self):
        score = dict(iou=0.8, same_genus=True, sections=7)
        rows = [
            dict(scores=dict(selected=score), choice="fine", warning=True),
            dict(scores={}, choice=None, warning=True),
        ]
        report = bench.summarize(rows)
        selected = report["methods"]["selected"]
        self.assertEqual(selected["mean_all"], 0.4)
        self.assertEqual(selected["mean_valid"], 0.8)
        self.assertEqual(selected["exact_profiles"], 0)
        self.assertIsNone(report["methods"]["previous"]["mean_valid"])
        self.assertEqual(report["fine_selected"], 1)
        with self.assertRaises(ValueError):
            bench.summarize([])

    def test_reference_frame_preserves_missing_height_and_hole(self):
        part = cq.Workplane("XY").box(10, 10, 10).faces(">Z").workplane().hole(4)
        mesh = loft19_eval.triangles(part.val())
        low, span = np.full(3, -5.0), np.full(3, 10.0)
        self.assertEqual(bench.profile(mesh, low, span), [[1, 1]] * 8)
        shifted = bench.profile(mesh + [0, 0, 5], low, span)
        self.assertEqual(shifted[0], [0, 0])
        self.assertEqual(shifted[-1], [1, 1])

    def test_replay_consistency_and_reopened_genus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score = dict(project="demo", choice="adaptive", scores=dict(adaptive={}, selected={}))
            decision = dict(candidate="adaptive", genus=dict(adaptive=0))
            (root / "score.json").write_text(json.dumps(score))

            def save():
                (root / "decision.json").write_text(json.dumps(decision))

            save()
            bench.verify_case(root, "demo")
            with self.assertRaisesRegex(ValueError, "order"):
                bench.verify_case(root, "other")
            folder = root / "adaptive"
            folder.mkdir()
            (folder / "recipe.json").write_text("{}")
            cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(folder / "part.step"))
            _, meshes = generate27.replay(root, root / "ok")
            self.assertIn("adaptive", meshes)
            decision["genus"]["adaptive"] = 1
            save()
            with self.assertRaisesRegex(ValueError, "invalid replay"):
                generate27.replay(root, root / "bad")
            decision["genus"]["loft"] = 0
            save()
            with self.assertRaisesRegex(ValueError, "candidates"):
                bench.verify_case(root, "demo")
            decision["candidate"] = "loft"
            save()
            with self.assertRaisesRegex(ValueError, "selection"):
                bench.verify_case(root, "demo")
