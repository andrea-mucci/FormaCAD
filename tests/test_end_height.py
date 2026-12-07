import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formacad.cli import end_height as command
from formacad.data import camera
from formacad.eval import end_height as study
from formacad.models import height_probe
from formacad.solvers import end_height


def box():
    obs = dict(center_mm=np.array([34.0, -29.0, 171.0]), pitch_mm=np.asarray(1.0))
    for prefix, sign in zip(camera.VIEWS, (1, -1)):
        mask = np.zeros((3, 64, 64), bool)
        mask[:, 22:42, 22:42] = True
        obs[prefix + "mask"] = mask
        obs[prefix + "depth_mm"] = mask * (sign * 10.0)
    return obs


class EndHeight(unittest.TestCase):
    def test_tilt_offset_and_review(self):
        obs = box()
        for prefix in camera.VIEWS:
            mask = obs[prefix + "mask"][2]
            obs[prefix + "depth_mm"][2] += (np.arange(64) - 31.5) * 0.01 * mask
        result = end_height.measure(dict(obs, points_mm=np.nan, normals=None))
        self.assertAlmostEqual(result["height_mm"], 20 / np.hypot(1, 0.01))
        self.assertTrue(result["review_required"])
        self.assertFalse(result["approved"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "capture.npz", **obs)
            command.run(root / "capture.npz", root / "out")
            record = json.loads((root / "out/height.json").read_text())
            self.assertEqual(record["camera_sha256"], camera.camera_digest(obs))
            self.assertEqual(record["height_mm"], result["height_mm"])

    def test_no_fallback_for_missing_ends_or_misleading_floor(self):
        obs = box()
        obs["depth_mm"][2, 25:39, 25:39] -= 5
        self.assertAlmostEqual(end_height.measure(obs)["height_mm"], 20)
        original = camera.camera_digest(obs)
        for condition in study.OUTAGES:
            with self.assertRaises(ValueError):
                end_height.measure(study.outage(obs, condition))
        self.assertEqual(original, camera.camera_digest(obs))
        with self.assertRaises(ValueError):
            end_height.measure({k: v for k, v in obs.items() if not k.startswith("negative_")})
        obs["mask"][0, 0, 30] = True
        with self.assertRaises(ValueError):
            end_height.measure(obs)

    def test_sparse_end_and_invalid_pair(self):
        obs = box()
        obs["mask"][2, 23:] = False
        obs["depth_mm"][~obs["mask"]] = 0
        with self.assertRaises(ValueError):
            end_height.measure(obs)
        with self.assertRaises(ValueError):
            study.run(None, None)

    def test_pooling_only_removes_within_tile_variation(self):
        depth = np.zeros((64, 64))
        depth[0, [0, 1, 8]] = [1, 3, 9]
        mask = depth > 0
        depth[~mask] = 123
        np.testing.assert_array_equal(height_probe.samples(depth, mask, "native"), [1, 3, 9])
        np.testing.assert_array_equal(height_probe.samples(depth, mask, "pooled"), [2, 2, 9])
        np.testing.assert_array_equal(
            height_probe.features(box(), "pooled"), height_probe.features(box(), "native")
        )

    def test_paired_failures_and_frozen_split(self):
        values = dict(
            median=[20],
            box=[19],
            nearest=[21],
            solver=[None],
            network=[19, 20],
            network_solver=[None, None],
            native=[20, 20],
            pooled=[20, 21],
        )
        values.update({key: [None] for key in study.OUTAGES})
        summary = study.summarize([dict(truth=20, values=values)])
        self.assertEqual(summary["estimates"]["solver"]["attempts"], 1)
        self.assertEqual(summary["estimates"]["network"]["passed"], 1)
        self.assertEqual(summary["paired"]["native_minus_pooled"]["mae_interval"], [-0.5] * 3)
        self.assertIsNone(summary["paired"]["solver_minus_box"]["mae_interval"])
        self.assertEqual(summary["paired"]["solver_minus_network"]["pass_interval"], [-0.5] * 3)
        ids = [*study.TRAIN, *(i for panel in study.PANELS.values() for i in panel)]
        self.assertEqual(len(set(ids)), 736)
        protocol = Path(__file__).resolve().parents[1] / "HEIGHT_PROTOCOL.md"
        self.assertEqual(hashlib.sha256(protocol.read_bytes()).hexdigest(), study.PROTOCOL)
