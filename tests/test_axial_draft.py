import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.cli import axial_draft
from formacad.data import axial_examples
from formacad.models import axial


class AxialDraftTests(unittest.TestCase):
    def test_untrained_export_is_review_only(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            torch.manual_seed(44)
            checkpoint = root / "network.pt"
            torch.save(
                dict(schema=axial.SCHEMA, private=True, weights=axial.AxialEncoder().state_dict()),
                checkpoint,
            )
            _, obs = axial_examples.generate("validation", 0)
            source = root / "obs.npz"
            np.savez_compressed(source, **obs)
            with patch.object(axial_draft.axial_fit, "refine", side_effect=AssertionError):
                axial_draft.run(checkpoint, source, root / "raw")
            axial_draft.run(checkpoint, source, root / "fit", refine=True)
            for key, stage in (("raw", "raw network"), ("fit", "after solver")):
                out = root / key
                review = json.loads((out / "review.json").read_text())
                self.assertTrue(review["review_required"])
                self.assertFalse(review["approved"])
                self.assertEqual(review["stage"], stage)
                self.assertTrue((out / "draft/part.step").is_file())
                self.assertEqual(
                    json.loads((out / "draft/verification.json").read_text())["stage"],
                    "STEP round-trip",
                )
            self.assertEqual(
                json.loads((root / "fit/raw_network.json").read_text()),
                json.loads((root / "raw/draft/program.json").read_text()),
            )
            with self.assertRaises(FileExistsError):
                axial_draft.run(checkpoint, source, root / "raw")

    def test_strict_input(self):
        with TemporaryDirectory() as tmp:
            _, obs = axial_examples.generate("validation", 1)
            path = Path(tmp) / "obs.npz"
            for fields in (
                dict(program="forbidden"),
                dict(center_mm=[1, 2, np.nan]),
                dict(points_mm=np.ones((2, 3))),
                dict(normals=np.zeros((512, 3))),
                dict(pitch_mm=0),
                dict(mask=obs["mask"].astype(float)),
                dict(depth_mm=np.full((3, 64, 64), np.inf)),
            ):
                np.savez_compressed(path, **{**obs, **fields})
                with self.assertRaises(ValueError):
                    axial_draft.read_observation(path)
            np.savez_compressed(path, points_mm=obs["points_mm"])
            with self.assertRaises(ValueError):
                axial_draft.read_observation(path)

    def test_visible_only_excludes_hidden_points(self):
        from formacad.data import visible_samples

        _, obs = axial_examples.generate("validation", 1)
        fields = {k: v for k, v in obs.items() if k not in ("points_mm", "normals")}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rays.npz"
            np.savez_compressed(path, **fields)
            restored = axial_draft.read_observation(path, rays_only=True)
            expected = visible_samples.from_rays(obs, 4404)
            np.testing.assert_array_equal(restored["points_mm"], expected["points_mm"])
            np.testing.assert_array_equal(restored["normals"], expected["normals"])
            np.savez_compressed(path, **obs)
            with self.assertRaises(ValueError):
                axial_draft.read_observation(path, rays_only=True)

    def test_unprojection_axis_and_normal(self):
        from formacad.data import visible_samples

        for axis in range(3):
            mask = np.zeros((3, 64, 64), bool)
            mask[axis, 30:34, 30:34] = True
            obs = visible_samples.from_rays(
                dict(center_mm=np.array([3, 7, 11]), pitch_mm=2.0, depth_mm=mask * 4.0, mask=mask),
                123,
            )
            np.testing.assert_allclose(obs["points_mm"][:, axis], [3, 7, 11][axis] + 4)
            np.testing.assert_allclose(obs["normals"], np.tile(np.eye(3)[axis], (512, 1)))

    def test_solver_cli_needs_no_weights(self):
        with TemporaryDirectory() as tmp, patch.object(axial, "load", side_effect=AssertionError):
            root = Path(tmp)
            _, obs = axial_examples.generate("validation", 2)
            np.savez(root / "obs.npz", **obs)
            axial_draft.main(["--solver-only", str(root / "obs.npz"), str(root / "result")])
            review = json.loads((root / "result/review.json").read_text())
            self.assertFalse(review["neural_draft"])
            self.assertFalse(review["approved"])
            self.assertEqual(review["stage"], "after solver")
