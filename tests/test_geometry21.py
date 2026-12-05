import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from cadbench import (
    geometry21 as g,
    geometry21_data as data,
    geometry21_decode as fitting,
    geometry21_eval as evaluation,
    geometry21_train as train,
    loft19,
)
from cadbench.organic16_mesh import inspect


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.label, cls.a = data.example(3, test=True)

    def test_split_and_closed_geometry(self):
        for i in range(10):
            for test in (False, True):
                r, label = data.design(i, test)
                self.assertEqual(label["operation"], g.KINDS[i % 5])
                self.assertEqual(label["harmonic"] % 2, int(test))
                self.assertEqual(label["thin"], i in (6, 7))
                self.assertGreater(inspect(data.mesh(r))[0]["volume_mm3"], 0)

    def test_mask_and_gradients(self):
        model = g.Model()
        x = torch.randn(2, 2, 5, g.WIDTH)
        m = torch.tensor([[True, False], [False, True]])
        a = model(x, m)
        x[~m] = torch.nan
        b = model(x, m)
        for u, v in zip(a, b, strict=True):
            torch.testing.assert_close(u, v)
        sum(t.sum() for t in b).backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(sum(p.numel() for p in g.Model("large").parameters()), 1_000_000)

    def test_modalities(self):
        for bad in [(), ("views", "views"), ("words",)]:
            with self.assertRaises(ValueError):
                g.observe(self.a, bad)
        x, m, f = g.observe({"points_mm": self.a["points_mm"]}, ("points",))
        self.assertFalse(x[1].any())
        self.assertEqual(m.tolist(), [True, False])
        delta = np.array([17.0, -31.0, 49.0])
        moved = {"points_mm": self.a["points_mm"].astype(float) + delta}
        y, _, other = g.observe(moved, ("points",))
        np.testing.assert_allclose(y, x, atol=1.0e-5)
        np.testing.assert_allclose(other["origin"], np.array(f["origin"]) + delta, atol=1.0e-5)

    def test_two_rotated_blind_openings(self):
        clouds, frame = g.frame(self.a, ("points", "views"))
        args = (self.label["operation"], train.labels(self.r, frame), self.label["ratio"], 0.15)
        recipe, report = fitting.decode(clouds, frame, self.a["normals"], *args)
        loft19.validate(recipe)
        inspect(data.mesh(recipe))
        self.assertEqual(len(recipe["openings"]), 2)
        self.assertEqual(recipe["floor_index"], 1)
        self.assertAlmostEqual(recipe["levels"][1], self.label["floor"], places=4)
        self.assertTrue(report["oriented_refinement"])

        # Compare center directions up to permutation and sign.
        def direction(r):
            a, b = np.asarray(r["openings"])[:, 0].mean(1)
            return (a - b) / np.linalg.norm(a - b)

        self.assertGreater(abs(direction(recipe) @ direction(self.r)), 0.95)
        with self.assertRaises(ValueError):
            fitting.decode(clouds, frame, np.zeros_like(self.a["normals"]), *args)
        _, report = fitting.decode(clouds, frame, None, *args)
        self.assertFalse(report["oriented_refinement"])

    def test_thin_shell_fit(self):
        ref, label, a = data.example(7, test=True)
        clouds, f = g.frame(a, ("points",))
        recipe, report = fitting.decode(
            clouds, f, a["normals"], "through", train.labels(ref, f), 0.95, 0
        )
        loft19.validate(recipe)
        inspect(data.mesh(recipe))
        self.assertEqual(recipe["floor_index"], 0)
        self.assertEqual(len(recipe["outer"][0]), 40)
        self.assertAlmostEqual(report["opening_scale"], label["ratio"], delta=0.01)

    def test_checkpoint_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save({"schema": "wrong"}, path)
            with self.assertRaises(ValueError):
                g.load(path)
            model = g.Model()
            with torch.no_grad():
                model.op.weight.zero_()
                model.op.bias.zero_()
                model.op.bias[0] = 1
            torch.save(
                dict(schema=g.SCHEMA, kinds=g.KINDS, size="small", model=model.state_dict()), path
            )
            recipe, report = g.generate(g.load(path), self.a)
            self.assertEqual(recipe["openings"], [])
            self.assertTrue(report["review_required"])
            self.assertAlmostEqual(sum(report["uncalibrated_scores"].values()), 1, places=6)

    def test_paired_differences(self):
        rows = []
        for small, large in [(0.9, 0.7), (0, 0.6), (0.9, 0.91), (0, 0)]:
            methods = {}
            for key in ("network", "joint"):
                methods[key] = dict(iou=small)
                methods["large_" + key] = dict(iou=large)
            rows.append(dict(methods=methods))
        for comparison in evaluation.compare21.compare(dict(rows=rows)).values():
            self.assertEqual(comparison["wins"], [1, 2])
            self.assertEqual(comparison["ties"], 1)
            self.assertAlmostEqual(comparison["second_minus_first"], 0.41 / 4)
            low, high = comparison["paired_bootstrap_95"]
            self.assertLess(low, 0)
            self.assertGreater(high, 0)

    def test_rejections_stay_in_denominator(self):
        rows = [
            dict(thin=True, operation="through", methods={"m": value})
            for value in (
                dict(failure="invalid", correct=False, iou=0.0),
                dict(correct=True, iou=0.8),
            )
        ]
        result = evaluation.aggregate(rows)["m"]
        self.assertEqual(
            result["all"], dict(n=2, scored=1, correct=1, mean_iou=0.4, median_iou=0.4)
        )
        self.assertNotIn("double", result)
        selected = [
            dict(index=i, methods={"joint": r["methods"]["m"]})
            for i, r in zip((4, 6), rows, strict=True)
        ]
        self.assertEqual(evaluation.skipped_exports(selected), [dict(index=4, failure="invalid")])
