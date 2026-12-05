import base64
import unittest

import numpy as np
import torch

from cadbench import gallery19 as g


class Gallery(unittest.TestCase):
    def test_offline_queries(self):
        groups, words = g.vocabulary()
        self.assertEqual(tuple(words.shape), (81, 4))
        index = 2 * 27 + 9 + 2
        self.assertEqual(
            words[index].tolist(),
            g.u.tokens(" ".join(group[i] for group, i in zip(groups, [2, 1, 0, 2], strict=True))),
        )
        model = g.u.Unified().eval()
        stats = torch.randn(1, 2, 52)
        with torch.no_grad():
            vectors = g.embed(model, stats, words, ["points", "text"])
            decoded = (
                np.frombuffer(base64.b64decode(g.packed(vectors)), dtype="<i2").reshape(81, -1)
                / 32767
            )
            np.testing.assert_allclose(decoded, vectors.numpy(), atol=2e-5)
            self.assertFalse(torch.equal(vectors[0], vectors[-1]))
        with self.assertRaises(ValueError):
            g.packed(torch.tensor([float("nan")]))

    def test_reserved_geometry_cannot_be_fit(self):
        from cadbench.unified19_data import observations

        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            observations((True, 0, None, {"intended_use": "evaluation_only"}))
