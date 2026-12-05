from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import loft19_eval, topology23 as t, topology23_train as train


class SectionPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ring = loft19_eval.fixture("through")

    def test_reference(self):
        self.assertEqual(t.reference(self.ring), [[1, 1]] * 8)
        cup = t.reference(loft19_eval.fixture("cup"))
        self.assertEqual(cup, [[1, 0]] + [[1, 1]] * 7)
        self.assertEqual(t.reference(self.ring * [3, 2, 1] + 4), [[1, 1]] * 8)
        with self.assertRaises(ValueError):
            t.reference(self.ring * np.nan)

    def test_connectivity_and_clipping(self):
        self.assertEqual(t.counts(np.eye(6, dtype=bool)), [3, 0])
        self.assertEqual(t.counts(~np.eye(6, dtype=bool)), [2, 0])
        m = np.ones((12, 12), bool)
        m[1::3, 1::3] = False
        self.assertEqual(t.counts(m), [1, 3])

    def test_view_axes_and_missing_rays(self):
        front = np.ones((3, 62, 62))
        front[0] = 0.5
        front[1] = 0.25
        front[2] = 0.375
        actual = t.view_masks(front)
        expected = np.zeros((8, 32, 32), bool)
        expected[:3, :16, :8] = True
        np.testing.assert_array_equal(expected, actual)
        front[2, :31, :31] = -np.inf
        self.assertFalse(t.view_masks(front).any())
        with self.assertRaises(ValueError):
            t.features(np.ones((4, 3)), np.ones((4, 3)), front)
        with self.assertRaises(ValueError):
            t.features(np.ones((5, 3)), np.ones((5, 3)), np.full_like(front, np.nan))

    def test_modal_mask(self):
        model = t.Model().eval()
        x = torch.randn(2, 2, 8, t.WIDTH, requires_grad=True)
        mask = torch.tensor([[True, False], [False, True]])
        out = model(x, mask)
        out.square().sum().backward()
        self.assertTrue((x.grad[~mask] == 0).all())
        self.assertTrue((x.grad[mask].abs().sum(-1) > 0).all())
        hidden = x.detach().clone()
        hidden[~mask] = float("nan")
        torch.testing.assert_close(out, model(hidden, mask))
        with self.assertRaises(ValueError):
            model(x, torch.zeros_like(mask))

    def test_replay_without_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            torch.save(dict(schema=t.SCHEMA, model=t.Model().state_dict(), modal=[4] * 8), path)
            model = t.load(path)
            self.assertEqual(t.baseline(path), [[1, 0]] * 8)
            with patch.object(t, "reference", side_effect=AssertionError):
                rows = t.predict_all(model, self.ring)
                self.assertEqual(rows["network"], t.predict(model, self.ring))
                self.assertEqual(rows["points"], t.predict(model, self.ring, ("points",)))
                self.assertEqual(rows["views"], t.predict(model, self.ring, ("views",)))
                self.assertEqual(np.asarray(list(rows.values())).shape, (5, 8, 2))
                with self.assertRaises(ValueError):
                    t.predict(model, self.ring, ())
            torch.save(dict(schema="wrong"), path)
            with self.assertRaises(ValueError):
                t.load(path)

    def test_split_and_fit(self):
        seen = set()
        x, y, f = train.data("train", 5, seen)
        test = train.data("shift", 5, seen)
        self.assertEqual(len(seen), 10)
        self.assertEqual(tuple(f), train.FAMILIES)
        self.assertTrue(torch.isfinite(x).all())
        with self.assertRaises(ValueError):
            train.data("train", 1, seen)
        report = train.evaluate(train.fit(x, y, 23, 2), y.mode(0).values, *test)
        self.assertEqual(
            set(report), {"train_mode", "points_proxy", "views_proxy", "points", "views", "both"}
        )
        self.assertEqual(report["both"]["all"]["designs"], 5)
        self.assertLessEqual(report["both"]["all"]["correct_sections"], 40)
