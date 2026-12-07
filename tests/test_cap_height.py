import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.cli import review_height
from formacad.data import fluted
from formacad.eval import cap_height as study
from formacad.solvers import cap_height


def cloud():
    xy = np.tile(np.indices((6, 6)).reshape(2, -1).T * 4, (2, 1))
    z = np.repeat([0.0, 31.0], 36)
    points = np.column_stack((xy, z))
    normals = np.zeros_like(points)
    normals[:, 2] = np.sign(z - 15)
    rotate = Rotation.from_euler("x", 1, degrees=True)
    return dict(points_mm=rotate.apply(points) + [40, -20, -74], normals=rotate.apply(normals))


class CapHeight(unittest.TestCase):
    def test_translation_tilt_and_noisy_normals(self):
        obs = cloud()
        obs["normals"] = Rotation.from_euler("y", 8, degrees=True).apply(obs["normals"])
        result = cap_height.measure(obs)
        self.assertAlmostEqual(result["height_mm"], 31)
        self.assertFalse(result["approved"])
        self.assertEqual(result["support"], [36, 36])

    def test_refuse_missing_or_collinear_ends_and_bad_values(self):
        for key, value in (("normals", 0), ("points_mm", np.nan), ("points_mm", 0)):
            obs = cloud()
            obs[key][:, 0] = value
            if key == "normals":
                obs[key][:36] = obs[key][36:]
            with self.assertRaises(ValueError):
                cap_height.measure(obs)

    def test_original_capture_binding_and_separate_candidate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "obs.npz"
            review = root / "review.json"
            np.savez(source, **cloud())
            record = dict(
                recipe=fluted.design(1), capture=hashlib.sha256(source.read_bytes()).hexdigest()
            )
            review.write_text(json.dumps(record))
            review_height.run(review, source, root / "result")
            result = json.loads((root / "result/height.json").read_text())
            self.assertEqual(result["source_review"], record)
            self.assertAlmostEqual(result["candidate"]["height_mm"], 31)
            np.savez(source, **cloud(), extra=1)
            with self.assertRaises(ValueError):
                review_height.run(review, source, root / "changed")
            self.assertFalse((root / "changed").exists())

    def test_refusals_count_and_legacy_requires_opt_in(self):
        with self.assertRaises(ValueError):
            study.one(None, None, None, legacy=False)
        values = dict(
            median=[10],
            box=[10],
            nearest=[10],
            solver=[None],
            network=[10, 11],
            network_solver=[None, None],
            missing_lower=[None],
        )
        rows = study.summarize([dict(truth=10, values=values)])
        self.assertEqual(rows["network"]["passed"], 1)
        self.assertEqual(rows["network_solver"]["attempts"], 2)
        self.assertIsNone(rows["solver"]["mae"])
