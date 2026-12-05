from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cadbench import multi17 as m
from cadbench import multi17_shapes as s
from cadbench import multi17_train as train
from cadbench.organic16_mesh import targets


class Retrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.load()
        cls.meta, cls.arrays = targets(s.mesh("pear", "tall", "twisted", 3), n=256)

    def test_split_and_language(self):
        self.assertEqual(len(s.CLASSES), 54)
        self.assertEqual(sum(map(s.unseen, s.CLASSES)), 18)
        seen = [s.caption(k, v) for k in s.CLASSES if not s.unseen(k) for v in range(3)]
        held = [s.caption(k, 3) for k in s.CLASSES]
        train_tokens = self.model.tokens(seen)
        test_tokens = self.model.tokens(held)
        self.assertTrue(train_tokens.sum(0).gt(0).all())
        self.assertEqual(len(torch.unique(test_tokens, dim=0)), len(held))
        self.assertFalse((train_tokens[:, None] == test_tokens[None]).all(2).any())
        with self.assertRaisesRegex(ValueError, "No supported"):
            self.model.encode_text(["a completely unknown object"])

    def test_radial_dimensions_and_edit(self):
        width, height = s.dimensions("tall", 3)
        x, y, z = self.meta["extent_mm"]
        self.assertAlmostEqual(max(x, y), width)
        self.assertAlmostEqual(z, height)
        edited, _ = targets(s.radial("pear", "twisted", width, 40, sectors=48))
        self.assertAlmostEqual(edited["extent_mm"][2], 40)
        with self.assertRaises(ValueError):
            s.radial("pear", "twisted", width, -10)

    def test_frame_validation_and_scale(self):
        a = self.arrays.copy()
        cloud, views = m.features(a)
        for key in ("points_mm", "center_mm", "pitch_mm", "depth_mm"):
            a[key] = 2.0 * a[key]
        for key in ("points_mm", "center_mm"):
            a[key] = a[key] + np.array([15.0, -10.0, 25.0])
        actual = m.features(a)
        torch.testing.assert_close(cloud, actual[0])
        torch.testing.assert_close(views, actual[1])
        for key, invalid in [
            ("pitch_mm", 0.0),
            ("center_mm", [0.0, np.nan, 0.0]),
            ("mask", np.zeros((3, 64, 64), dtype=bool)),
            ("normals", np.zeros((256, 3))),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.features({**a, key: invalid})

    def test_npz_retrieval_and_point_order(self):
        with TemporaryDirectory() as tmp:
            first, second = [Path(tmp) / name for name in ("a.npz", "b.npz")]
            np.savez(first, **self.arrays)
            np.savez(
                second,
                **{
                    **self.arrays,
                    "points_mm": self.arrays["points_mm"][::-1],
                    "normals": self.arrays["normals"][::-1],
                },
            )
            vectors = {
                mode: self.model.encode_geometry([first, second], mode) for mode in m.MODALITIES
            }
        for values in vectors.values():
            torch.testing.assert_close(values[0], values[1])
            torch.testing.assert_close(values.norm(dim=1), torch.ones(2))
        torch.testing.assert_close(
            vectors["fused"], torch.nn.functional.normalize(vectors["points"] + vectors["views"])
        )
        text = self.model.encode_text(["tall twisted pear", "squat smooth ball"])
        scores = text @ vectors["fused"][0]
        self.assertGreater(scores[0], scores[1])

    def test_metrics_and_checkpoint(self):
        n = len(s.CLASSES)
        self.assertEqual(train.scores(torch.eye(n))["all"]["top1"], n)
        self.assertEqual(train.scores(torch.zeros(n, n))["all"]["top5"], 0)
        report = json.loads((m.DEFAULT.parents[1] / "results/gen17/multi.json").read_text())
        self.assertEqual(report["sha256"], sha256(m.DEFAULT.read_bytes()).hexdigest())
        self.assertEqual(report["parameters"], sum(p.numel() for p in self.model.parameters()))
        self.assertGreater(
            report["trained"]["fused"]["text_to_shape"]["all"]["top1"],
            report["untrained"]["fused"]["text_to_shape"]["all"]["top1"],
        )
