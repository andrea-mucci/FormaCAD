from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import generate20 as g, generate20_data as data, generate20_eval as evaluation
from cadbench import generate20_train as train, loft19
from cadbench.organic16_mesh import inspect


class Generation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.ratio, _, cls.arrays = data.example(1)

    def test_geometry_and_split(self):
        for i in range(3):
            ref, _, a = data.design(i)
            other, _, b = data.design(i, test=True)
            self.assertIn(a, (2, 4, 6))
            self.assertIn(b, (3, 5))
            for r in [ref, other]:
                self.assertGreater(inspect(data.mesh(r))[0]["volume_mm3"], 0.0)
            self.assertEqual(len(ref["openings"]), int(i != 0))
            self.assertEqual(ref["floor_index"], int(i == 1))
        self.assertTrue(
            set(group[2] for group in g.PHRASES).isdisjoint(
                s for group in g.PHRASES for s in group[:2]
            )
        )

    def test_input_validation(self):
        self.assertEqual(g.words("  Make SOLID. "), g.words("make solid"))
        for s in ["not solid", "cut through and fill the opening"]:
            with self.assertRaises(ValueError):
                g.words(s)
        for modes in [(), ("views", "views"), ("text",)]:
            with self.assertRaises(ValueError):
                g.observe(self.arrays, modes)
        for patch in [
            dict(points_mm=np.zeros((30, 3)) + np.nan),
            dict(pitch_mm=0),
            dict(mask=np.zeros((3, 64, 64), bool)),
        ]:
            with self.assertRaises(ValueError):
                g.observe(self.arrays | patch)

    def test_pose_scale_and_axes(self):
        a = self.arrays
        xyz = g.xyz(a, "views")
        p = np.concatenate([xyz, a["points_mm"]])
        np.testing.assert_allclose(p.max(0)[2] - p.min(0)[2], self.r["height_mm"], rtol=1e-5)
        delta = np.array([27.0, 43.0, 17.0])
        moved = a | dict(
            points_mm=2 * a["points_mm"] + delta,
            center_mm=2 * a["center_mm"] + delta,
            pitch_mm=2 * a["pitch_mm"],
            depth_mm=2 * a["depth_mm"],
        )
        x, mask, f = g.observe(a)
        y, _, h = g.observe(moved)
        np.testing.assert_allclose(x, y, atol=1e-5)
        np.testing.assert_allclose(h["origin"], 2 * np.array(f["origin"]) + delta)
        self.assertEqual(evaluation.rule(x, mask), "cavity")
        self.assertEqual(data.radial_target(self.r, f).shape, (5, 12))

    def test_hidden_modality_and_word_gradients(self):
        model = g.Generator()
        x = torch.randn(1, 2, 5, 40)
        m = torch.tensor([[True, False]])
        w = torch.tensor([g.words("make solid")])
        a = model(x, m, w)
        x = x.clone()
        x[:, 1] = torch.nan
        b = model(x, m, w)
        for u, v in zip(a, b, strict=True):
            torch.testing.assert_close(u, v)
        sum(t.sum() for t in b).backward()
        for layer in [model.word, model.project, model.ratio, model.radius, model.operation]:
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0.0)

    def test_single_modalities_and_edits(self):
        model = g.Generator().eval()
        for mode, keys in [
            ("points", ["points_mm"]),
            ("views", ["depth_mm", "mask", "pitch_mm", "center_mm"]),
        ]:
            r, p = g.generate(model, {k: self.arrays[k] for k in keys}, "cut through", (mode,))
            self.assertTrue(p["review_required"])
            loft19.validate(r)
        r = evaluation.edited(self.r, self.ratio, "through")
        self.assertEqual(r["floor_index"], 0)
        self.assertEqual(len(r["openings"][0]), 5)

    def test_training_and_export(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with torch.random.fork_rng(devices=[]):
                train.train(root / "fit", 6, 2)
            model = g.load(root / "fit/model.pt")
            r, _ = g.generate(model, self.arrays)
            self.assertTrue(loft19.export(r, root / "part")["step_reopened"])
            torch.save({"schema": "invalid"}, root / "wrong.pt")
            with self.assertRaises(ValueError):
                g.load(root / "wrong.pt")

    def test_dimensional_edits(self):
        from cadbench.generate20_edit import edit

        r = edit(self.r, height=100, opening_scale=0.6, floor_mm=44)
        idx = r["floor_index"]
        self.assertEqual(r["levels"][idx], 0.44)
        self.assertEqual(len(r["outer"]), 6)
        np.testing.assert_allclose(r["openings"][0], 0.6 * np.asarray(r["outer"])[idx:])
        self.assertEqual(edit(r, floor_mm=0)["floor_index"], 0)
        filled = edit(r, opening_scale=0)
        self.assertEqual(filled["openings"], [])
        self.assertEqual(len(edit(filled, opening_scale=0.7)["openings"]), 1)
        for patch in [dict(height=-1), dict(opening_scale=1), dict(floor_mm=100)]:
            with self.assertRaises(ValueError):
                edit(r, **patch)
        r["openings"][0][0][0][0] += 0.01
        with self.assertRaises(ValueError):
            edit(r, height=120)
