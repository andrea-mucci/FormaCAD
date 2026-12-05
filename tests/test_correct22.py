from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import correct22 as c, correct22_train as train, geometry21_data as data, loft19


class Correction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe, _, cls.arrays = data.example(6)
        cls.model = c.Model()
        for parameter in cls.model.parameters():
            torch.nn.init.zeros_(parameter)

    def test_editable_and_nonmutating(self):
        r = deepcopy(self.recipe)
        arrays = {k: self.arrays[k] for k in ("points_mm", "normals")}
        result, report = c.correct(self.model, arrays, r)
        self.assertTrue(report["applied"])
        self.assertEqual(r, self.recipe)
        self.assertEqual(r["levels"], result["levels"])
        self.assertEqual(r["source"], result["source"])
        self.assertEqual(len(r["openings"]), len(result["openings"]))
        loft19.validate(result)

    def test_registration(self):
        origin = np.array([2.0, -7.0, 19.0])
        r = deepcopy(self.recipe)
        r["source"]["origin_in_permuted_mm"] = origin.tolist()
        shifted = dict(self.arrays, points_mm=self.arrays["points_mm"].astype(float) + origin)
        a, _ = c.correct(self.model, self.arrays, self.recipe)
        b, _ = c.correct(self.model, shifted, r)
        np.testing.assert_allclose(a["outer"], b["outer"], atol=1e-5)

    def test_unsupported_observations(self):
        bad = dict(self.arrays, normals=np.zeros_like(self.arrays["normals"]))
        with self.assertRaises(ValueError):
            c.correct(self.model, bad, self.recipe)
        with self.assertRaises(ValueError):
            c.correct(self.model, {}, self.recipe)
        r = deepcopy(self.recipe)
        r["source"]["local_order"] = [2, 1, 0]
        with self.assertRaises(ValueError):
            c.correct(self.model, self.arrays, r)

    def test_no_side_support(self):
        normals = np.tile([0.0, 0.0, 1.0], (len(self.arrays["points_mm"]), 1))
        result, report = c.correct(self.model, dict(self.arrays, normals=normals), self.recipe)
        self.assertFalse(report["applied"])
        self.assertEqual(result, self.recipe)

    def test_reload(self):
        rows = c.features(self.arrays, self.recipe)
        x, y = next(train.labels(self.recipe, self.recipe, rows))
        self.assertGreater(len(y), 10)
        self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
        m = train.fit(torch.from_numpy(x), torch.from_numpy(y), steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.pt"
            torch.save(dict(schema=c.SCHEMA, model=m.state_dict()), path)
            restored = c.load(path)
            inputs = torch.from_numpy(x[:10])
            torch.testing.assert_close(m(inputs), restored(inputs))
            torch.save(dict(schema="wrong"), path)
            with self.assertRaises(ValueError):
                c.load(path)

    def test_backtracks_before_openings_cross(self):
        class Opposed(torch.nn.Module):
            def forward(self, x):
                return torch.where(x[..., 0, 9] > 0.5, 0.35, -0.35)

        result, report = c.correct(Opposed(), self.arrays, self.recipe)
        self.assertLess(report["step_fraction"], 1)
        loft19.validate(result)

    def test_failed_proposals_count_in_both_arms(self):
        from cadbench.correct22_eval import summarize

        names = [
            mode + suffix for mode in ("raw", "refined") for suffix in ("", "_learned", "_uniform")
        ]
        rows = [
            dict(thin=False, double=True, methods={name: dict(failure="invalid") for name in names})
        ]
        groups = summarize(rows)
        self.assertEqual(groups["double"]["refined"]["baseline"]["failed"], [1, 1])
        self.assertEqual(groups["all"]["raw"]["uniform"]["mean"], [0.0, 0.0])
        self.assertNotIn("thin", groups)
