from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import (
    geometry21_data,
    topology23 as top,
    unified22 as base,
    unified24 as u,
    unified24_data as data,
    unified24_train as train,
)


class Unified(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.model = u.Model().eval()
        self.x = torch.rand(2, 2, 8, top.WIDTH)
        self.mask = torch.ones(2, 2, dtype=torch.bool)

    def test_shared_attention(self):
        weight = self.model.encoder.layers[0].self_attn.in_proj_weight
        self.model.sections(self.x, self.mask).square().mean().backward()
        self.assertGreater(weight.grad.abs().sum().item(), 0)
        self.model.zero_grad()
        y = self.model(torch.rand(2, 2, 5, base.g.WIDTH), self.mask, torch.rand(2, 3, base.WIDTH))
        (y[0].square().sum() + y[-1].square().sum()).backward()
        self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_hidden_modality(self):
        for i in (0, 1):
            mask = self.mask.clone()
            mask[:, i] = False
            expected = self.model.sections(self.x, mask)
            x = self.x.clone()
            x[:, i] = torch.nan
            torch.testing.assert_close(expected, self.model.sections(x, mask))
        with self.assertRaises(ValueError):
            self.model.sections(self.x, ~self.mask)

    def test_history_causality(self):
        history = torch.zeros(2, 8, dtype=torch.long)
        a = self.model.sections(self.x, self.mask, history)
        history[:, 4:] = 7
        b = self.model.sections(self.x, self.mask, history)
        torch.testing.assert_close(a[:, :5], b[:, :5])
        self.assertFalse(torch.equal(a[:, 5:], b[:, 5:]))
        torch.testing.assert_close(
            self.model.sections(self.x, self.mask),
            self.model.sections(self.x, self.mask, torch.full_like(history, -1)),
        )

    def test_ablation_and_history_checks(self):
        a = self.model.sections(self.x, self.mask, feedback=False)
        b = self.model.sections(
            self.x, self.mask, torch.ones(2, 8, dtype=torch.long), feedback=False
        )
        torch.testing.assert_close(a, b)
        raw = self.model.sections(self.x, self.mask, feedback=False, prior_bias=False)
        torch.testing.assert_close((a - raw).sum(-1), torch.full((2, 8, 2), 1.5))
        with self.assertRaises(ValueError):
            self.model.sections(self.x, self.mask, torch.full((2, 8), 16))

    def test_new_combinations(self):
        for i in range(3):
            x, y, _, key = data.sample(("mixed", i))
            self.assertEqual(x.shape, (2, 8, top.WIDTH))
            self.assertTrue(all(0 <= v < 16 for v in y))
            self.assertNotEqual(key, data.sample(("novel", i))[3])
        with self.assertRaises(ValueError):
            data.sample(("invalid", 0))

    def test_joint_step_and_replay(self):
        teacher = base.Model().eval()
        inputs = (
            torch.rand(2, 2, 5, base.g.WIDTH),
            self.mask,
            torch.tensor([0, 1]),
            torch.rand(2, 2),
            torch.rand(2, 5, 12),
        )
        model = train.fit(teacher, inputs, (self.x, torch.ones(2, 8, dtype=torch.long)), 24, 1)
        self.assertFalse(
            torch.equal(
                model.encoder.layers[0].linear1.weight, teacher.encoder.layers[0].linear1.weight
            )
        )
        recipe, _, arrays = geometry21_data.example(0, test=True)
        mesh = geometry21_data.mesh(recipe)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(
                dict(
                    schema=u.SCHEMA,
                    kinds=base.g.KINDS,
                    intents=base.INTENTS,
                    model=model.state_dict(),
                ),
                path,
            )
            replay = u.load(path)
            self.assertEqual(u.predict(model, mesh), u.predict(replay, mesh))
            self.assertEqual(np.shape(u.predict_registered(replay, arrays)), (8, 2))
            with self.assertRaises(ValueError):
                base.load(path)
