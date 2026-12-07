import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.data import reviewed_shapes as release
from formacad.eval import shape_calibration as study


class ReviewedShapes(unittest.TestCase):
    def test_alias_bridge_through_unselected_training_and_near_surface(self):
        tags = {
            "candidate": {("credit", "a")},
            "bridge": {("credit", "a"), ("credit", "b")},
            "protected": {("credit", "b")},
            "similar": {("credit", "c")},
            "other": {("credit", "d")},
        }
        rows = [
            dict(
                mesh=dict(normalized_sha256=k),
                provenance=dict(intended_use="evaluation_only" if k == "protected" else "training"),
            )
            for k in tags
        ]
        signatures = {k: np.full(38, float(i)) for i, k in enumerate(tags)}
        signatures["similar"] = signatures["protected"]
        owners, reasons = release.excluded(
            rows, ["candidate", "similar", "other"], tags, signatures
        )
        self.assertEqual(owners["candidate"], owners["protected"])
        self.assertEqual(reasons, dict(candidate="protected", similar="similar_surface"))

    def test_refuse_before_opening_unapproved_geometry(self):
        row = dict(split="train", provenance=dict(intended_use="evaluation_only", rights={}))
        with self.assertRaises(ValueError):
            release.reviewed(row, {})

    def test_grid_digest_and_digital_topology(self):
        grid = np.zeros((32,) * 3, bool)
        for invalid in (grid, grid[0], grid.astype(float)):
            with self.assertRaises(ValueError):
                release.grid_hash(invalid)
        grid[1:10, 1:10, 1:10] = True
        changed = grid.copy()
        changed[4, 4, 4] = False
        self.assertNotEqual(release.grid_hash(grid), release.grid_hash(changed))
        self.assertEqual(study.measure(grid, grid), [1.0, 1.0])
        self.assertEqual(study.measure(grid, changed)[1], 0.0)

    def test_axis_order_depth_carving_and_truth_independence(self):
        cameras = np.ones((3, 62, 62))
        cameras[0] = 0.5
        cameras[1, :31, 31:] = -np.inf
        with patch.object(study.observations, "frame", return_value=(None, None, cameras)):
            x = study.features({})
            np.testing.assert_equal(x, study.features({"truth": None}))
            carved = x[..., 0] >= 0
            expected = np.zeros((32,) * 3, bool)
            expected[:, :16, :] = True
            expected[16:, :16, :] = False
            np.testing.assert_equal(carved, expected)
            before = torch.get_rng_state()
            try:
                first = study.fit([dict(truth=expected)], 1)
                second = study.fit([dict(truth=expected)], 1)
                self.assertEqual(sum(p.numel() for p in first.parameters()), 61)
                for a, b in zip(first.parameters(), second.parameters(), strict=True):
                    self.assertTrue(torch.equal(a, b))
            finally:
                torch.set_rng_state(before)

    def test_matched_contrast_averages_seeds_and_refuses_group_reordering(self):
        first = dict(groups=["a", "b"], values=[[0] * 8] * 2)
        second = dict(groups=["a", "b"], values=[[0, 0, 1, 0, 0, 1, 0, 0]] * 2)
        result = study.contrast(first, second)
        self.assertEqual(result["exact_betti"], [0.5] * 3)
        second["groups"].reverse()
        with self.assertRaises(ValueError):
            study.contrast(first, second)

    def test_cli_redacts_inputs(self):
        args = sum(
            [
                ["--" + key, "private-value"]
                for key in (
                    "index-list",
                    "training",
                    "standing",
                    "cache",
                    "extension",
                    "extra",
                    "bindings",
                    "output",
                )
            ],
            [],
        )
        error = io.StringIO()
        with (
            patch.object(study, "run", side_effect=ValueError("private-error")),
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit),
        ):
            study.main(args)
        self.assertNotIn("private-", error.getvalue())
