import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from formacad.data import compound_examples as data
from formacad.eval import cut_study as study
from formacad.models import cut_recognition as model


class TestCutStudy(unittest.TestCase):
    def test_release_and_tampering(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "release"
            counts = dict.fromkeys(data.COUNTS, 1)
            data.create(root, workers=1, counts=counts)
            program, obs = data.load(root, "train", 0)
            self.assertEqual(data.signature(program), (1, 3))
            tokens = model.regions(obs)
            self.assertEqual(model.solve(tokens)[0], (1, 3))
            np.testing.assert_array_equal(
                tokens, model.regions(dict(obs, points_mm=None, normals=None))
            )
            with self.assertRaises(ValueError):
                model.regions({k: v for k, v in obs.items() if not k.startswith("negative_")})
            with (root / "train" / "0.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed observation"):
                data.verify(root, counts)

    def test_separation(self):
        keys = {
            data.identity(data.recipe(split, i))
            for split, n in data.COUNTS.items()
            for i in range(n)
        }
        self.assertEqual(len(keys), sum(data.COUNTS.values()))
        with self.assertRaisesRegex(ValueError, "test excluded"):
            study.supervised(None, "test")
        with self.assertRaises(ValueError):
            data.recipe("test", 128)

    def test_attention_order_and_training(self):
        features = np.arange(1, 2 * model.WIDTH + 1, dtype=np.float32).reshape(2, -1) / 10
        row = model.padded(features)[None]
        batch = row, torch.tensor([[0, 1, -100]])
        state = study.fit(batch, batch, 4601, epochs=1)
        net = model.CutEncoder().eval()
        net.load_state_dict(state["weights"])
        torch.testing.assert_close(net(row)[:, [1, 0]], net(row[:, [1, 0, 2]])[:, :2])
        controls = study.Controls((row, torch.tensor([[0, 2, -100]])), [(0, 2)])
        pair = controls.predict(np.empty((0, model.WIDTH)), [net, net])
        results = study.evaluate([((0, 2), pair)])
        self.assertEqual(results["rungs"]["median"]["exact"], 1)
        self.assertEqual(results["rungs"]["network"]["missing"], 2)
        self.assertEqual(results["rungs"]["network"]["exact"], 0)
        self.assertIn("2/2", study.render(results))
        self.assertEqual(study.evaluate(json.loads(json.dumps([((0, 2), pair)]))), results)
        del pair[0]["box"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            study.evaluate([((0, 2), pair)])
