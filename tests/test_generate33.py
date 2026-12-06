import tempfile
import unittest
from pathlib import Path

import cadquery as cq
import numpy as np

from cadbench import benchmark33, cut33, generate33, hull32, loft19_eval, organic16, repair29
from cadbench.generate28 import read
from cadbench.organic16_mesh import targets


class Refinement(unittest.TestCase):
    def test_local_repair_edit_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            box = cq.Solid.makeBox(40, 32, 20, (7, -12, 3))
            tri = loft19_eval.triangles(box)
            prior = d / "prior"
            prior.mkdir()
            recipe = hull32.infer(targets(tri)[1])
            hull32.export(recipe, prior / "part.step")
            organic16.write(prior / "recipe.json", recipe)
            organic16.write(prior / "decision.json", dict(candidate="hull"))
            truth = loft19_eval.triangles(box.cut(cq.Solid.makeBox(12, 10, 30, (18, -3, 0))))
            dest = d / "fit"
            result = generate33.select(targets(truth)[1], prior, dest)
            self.assertEqual(result["candidate"], "cuts")
            self.assertEqual(result["tunnels"], 1)
            self.assertTrue(result["review_required"])
            self.assertEqual(read(dest / "recipe.json")["base"], recipe)
            self.assertGreater(benchmark33.measure(truth, dest)["iou"], 0.98)
            self.assertEqual(benchmark33.exercise(dest, "cuts"), "passed")
            self.assertAlmostEqual(
                repair29.reopen(dest / "previous/part.step").Volume(), box.Volume(), places=3
            )
            with self.assertRaises(ValueError):
                cut33.propose(read(dest / "recipe.json"), "increase cut 2 by 10%")
            with self.assertRaises(ValueError):
                generate33.select(targets(truth)[1], prior, dest)

    def test_section_recovery_without_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            box = cq.Solid.makeBox(40, 32, 20)
            truth = loft19_eval.triangles(box.cut(cq.Solid.makeBox(12, 10, 14, (18, 3, -1))))
            arrays = targets(truth)[1]
            original = generate33.select(arrays, None, d / "original")
            self.assertIsNone(original["candidate"])
            extra = generate33.observe(truth, arrays)
            result = generate33.select(arrays, d / "original", d / "fit", extra)
            self.assertEqual(result["candidate"], "sections")
            self.assertEqual(len(result["comparisons"]["sections"]["views"]), 9)
            self.assertGreater(benchmark33.measure(truth, d / "fit")["iou"], 0.999)
            self.assertEqual(benchmark33.exercise(d / "fit", "sections"), "passed")

    def test_guard_and_metrics(self):
        prior = dict(loss=0.1, views=[0.01] * 3, support=dict(error=0.03))
        candidate = dict(prior, loss=0.05, eligible=True)
        self.assertTrue(generate33.improves(candidate, prior))
        self.assertFalse(generate33.improves(dict(candidate, views=[0.1, 0, 0]), prior))
        self.assertFalse(generate33.improves(dict(candidate, eligible=False), None))
        d = np.zeros((3, 64, 64))
        with self.assertRaises(ValueError):
            generate33.errors((d, d.astype(bool)), (d, d.astype(bool)), 1)
        score = dict(iou=0.8, f1=0.7, p95=0.1, mean=0.05, same_genus=True)
        rows = [
            dict(
                project="a",
                baseline=score,
                original=score,
                extended=dict(score, iou=0.7, same_genus=False),
            ),
            dict(project="b", baseline=None, original=None, extended=score),
        ]
        result = benchmark33.summarize(rows)
        self.assertEqual(result["baseline"]["mean_all"], 0.4)
        self.assertEqual(result["extended"]["lost_genus"], 1)
        self.assertEqual(result["extended"]["lost_overlap"], 1)
        with self.assertRaises(ValueError):
            benchmark33.summarize(rows * 2)
