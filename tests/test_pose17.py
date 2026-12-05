from hashlib import sha256
import json
import unittest

import numpy as np
import torch

from cadbench import multi17 as m
from cadbench import multi17_pose as p


class Pose(unittest.TestCase):
    def test_proper_rotations_and_true_occlusion(self):
        self.assertEqual(len(set(p.ROTATIONS)), 24)
        self.assertEqual(p.ROTATIONS[0], ((0, 1, 2), (1, 1, 1)))
        tri = p.mesh("pear", "balanced", "twisted", 3)
        clouds, views = p.augment(tri)
        for i, rotation in enumerate(p.ROTATIONS):
            with self.subTest(rotation=rotation):
                self.assertEqual(np.linalg.det(p.turn(np.eye(3), rotation)), 1)
                cloud, view = p.render(p.turn(tri, rotation))
                torch.testing.assert_close(clouds[i], cloud)
                torch.testing.assert_close(views[i], view)

    def test_optional_checkpoint_and_baseline(self):
        root = m.DEFAULT.parents[1]
        path = root / "weights/pose17.pt"
        results = root / "results/gen17"
        report = json.loads((results / "pose.json").read_text())
        original = json.loads((results / "multi.json").read_text())
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), report["sha256"])
        self.assertEqual(original["sha256"], report["default_sha256"])
        self.assertEqual(report["scores"]["default"]["upright"], original["trained"])
        self.assertEqual(report["scores"]["default"]["sideways"], original["rotated_x_90"])
        self.assertEqual(m.load(path).vocab, m.load().vocab)
        self.assertIn("oblique_x_35", report["scores"]["augmented"])

        def sideways(label):
            return report["scores"][label]["sideways"]["fused"]["text_to_shape"]["all"]["top1"]

        self.assertGreater(sideways("augmented"), sideways("matched_upright"))
