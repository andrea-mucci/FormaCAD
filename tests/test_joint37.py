from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import joint37 as q, joint37_generate as g


class Joint37Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = q.data.organic28.design(91)
        _, cls.arrays = q.data.organic28.sample(cls.recipe)

    def test_language_and_shapes_disjoint(self):
        train = q.curriculum()
        self.assertEqual(sum(map(len, train)), 398)
        self.assertTrue(q.e.phrases(train).isdisjoint(q.e.phrases(q.TEST)))
        ids = q.data.indices()
        self.assertEqual(len(ids["train"]), 3328)
        self.assertEqual(len(set().union(*ids.values())), 3488)

    def test_effect_loss_marginalizes_and_trains_both_predictions(self):
        table = q.effects("cpu")
        a = torch.zeros(1, 5, requires_grad=True)
        s = torch.zeros(1, len(q.j.STATES), requires_grad=True)
        loss = q.result_loss(a, s, torch.tensor([0]), torch.tensor([0]), table)
        self.assertAlmostEqual(loss.item(), -np.log((table.numpy() == 1).mean()), places=6)
        loss.backward()
        for t in (a, s):
            self.assertGreater(t.grad.abs().sum().item(), 0)

    def test_partial_needs_no_triangles_and_legacy_is_exact(self):
        arrays = q.data.degraded(self.arrays, np.random.default_rng(7))
        x = q.data.observe(arrays, True)
        expected = q.j.observe(arrays)[0].numpy()
        expected[8:] = 0
        self.assertTrue(np.array_equal(q.legacy([(x, None)])[0][0], expected))
        del arrays["triangles_mm"]
        self.assertTrue(np.array_equal(x, q.data.observe(arrays, True)))
        self.assertTrue(x[0, 8:].any())

    def test_wall_signature_tracks_frequency(self):
        theta = np.arange(96) * 2 * np.pi / 96
        xy = np.column_stack((np.cos(theta), np.sin(theta)))
        p = np.vstack(
            [
                np.column_stack((xy * (1 + 0.08 * np.cos(6 * theta[:, None])), np.full(96, z)))
                for z in range(7)
            ]
        )
        n = np.tile(np.column_stack((xy, np.zeros(96))), (7, 1))
        sig = q.data.signature(p, n).reshape(6, 20)
        self.assertTrue((np.argmax(abs(sig[:, 8:14]), axis=1) == 3).all())
        with self.assertRaisesRegex(ValueError, "flat"):
            q.data.signature(p[:96], n[:96])

    def test_shared_training_updates_attention_geometry_and_language(self):
        rows = [(q.data.observe(self.arrays), self.recipe)]
        net = q.j.Joint("small")
        params = [
            net.blocks.layers[0].self_attn.in_proj_weight,
            net.geometry.weight,
            net.text.weight,
            net.action.weight,
        ]
        initial = [p.detach().clone() for p in params]
        q.fit(net, dict(clean=rows, partial=rows), 37, 1, "cpu")
        for p, old in zip(params, initial, strict=True):
            self.assertFalse(torch.equal(p, old))

    def test_export_and_unknown_instruction(self):
        net = q.j.Joint("small").eval()
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "draft"
            record = q.j.reconstruct(
                net, self.arrays, dest, features_fn=g.features, origin="joint37_estimate"
            )
            self.assertEqual(record["origin"], "joint37_estimate")
            self.assertTrue(record["review_required"])
            self.assertTrue((dest / "part.stl").is_file())
        self.assertEqual(g.propose(None, None, None, "polish it")["status"], "ask")
