from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import adaptive25 as a, adaptive25_data as data, adaptive25_train as train
from cadbench import geometry21_data, unified24


class Adaptive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        self.model = a.Model().eval()
        self.x = torch.rand(3, 2, 8, 18)
        self.mask = torch.ones(3, 2, dtype=torch.bool)

    def test_masks_and_normalization(self):
        for hidden in (0, 1):
            present = self.mask.clone()
            present[:, hidden] = False
            probs, w = self.model.explain(self.x, present)
            torch.testing.assert_close(probs.sum(-1), torch.ones(3, 8, 2))
            torch.testing.assert_close(w.sum(-1), torch.ones(3, 8, 2))
            self.assertEqual(float(w[..., hidden * 2].detach().sum()), 0.0)
            x = self.x.clone()
            x[:, hidden] = torch.nan
            torch.testing.assert_close(self.model.explain(x, present)[0], probs)
        with self.assertRaises(ValueError):
            self.model.sections(self.x, ~self.mask)

    def test_raw_counts(self):
        x = torch.zeros(1, 8, 18)
        x[:, :, :4] = 0.1
        x[:, :, 5] = 2 / 3
        x[:, :, 7] = 0.1
        self.assertEqual(a.direct(x).argmax(-1)[0, 0].tolist(), [3, 1])
        self.assertEqual(a.direct(x, True).argmax(-1)[0, 0].tolist(), [2, 0])

    def test_train_replay_and_freeze(self):
        parent = unified24.Model().eval()
        model = train.fit(parent, self.x, torch.zeros(3, 8, dtype=torch.long), steps=2)
        for k, v in parent.state_dict().items():
            self.assertTrue(torch.equal(v, model.state_dict()[k]))
        self.assertTrue(
            all(
                p.requires_grad == k.startswith("attention25.") for k, p in model.named_parameters()
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.pt"
            torch.save(dict(schema=a.SCHEMA, sources=a.SOURCES, model=model.state_dict()), path)
            replay = a.load(path)
            _, _, obs = geometry21_data.example(0, test=True)
            self.assertEqual(
                a.predict_registered(model, obs), a.explain_registered(replay, obs)["predicted"]
            )
            with self.assertRaises(ValueError):
                unified24.load(path)

    def test_data_repeatability(self):
        x, y, key = data.sample(7)
        x2, y2, key2 = data.sample(7)
        self.assertEqual((y, key), (y2, key2))
        self.assertTrue(np.array_equal(x, x2))
        self.assertEqual(x.shape, (2, 8, 18))
        self.assertTrue(all(0 <= i < 16 for i in y))
        self.assertNotEqual(data.sample(7, True)[2], key)
