import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.eval import section_balance as study
from formacad.models import section_residual


class Balance(unittest.TestCase):
    def test_equal_weight_over_groups(self):
        owners = ["a", "a", "a", "b"]
        self.assertEqual(section_residual.weights(owners, False).tolist(), [1.0] * 4)
        balanced = section_residual.weights(owners, True)
        self.assertAlmostEqual(float(balanced[:3].sum()), float(balanced[-1]))
        self.assertAlmostEqual(float(balanced.mean()), 1)
        with self.assertRaises(ValueError):
            section_residual.weights([], True)

    def test_split_is_order_invariant_and_grouped(self):
        names = list("abcdefghij") * 3
        held = study.split(names)
        self.assertEqual(held, study.split(names[::-1])[::-1])
        self.assertEqual(sum(held), 6)
        self.assertEqual(len(set(zip(names, held))), 10)

    def test_initial_head_preserves_decisions(self):
        planes = torch.rand(3, 8, 32, 32)
        planes[0, :2] = 0.5
        self.assertTrue(torch.equal(section_residual.Residual()(planes) >= 0, planes[:, :2] >= 0.5))

    def test_paired_counts_use_failed_meshes_and_creator_means(self):
        row = np.ones((2, 4, 6, 2))
        row[:, 0] *= 0.5
        result = study.summary(["a", "a", "b"], [row.tolist(), None, None])
        self.assertEqual(result["missing"], 2)
        self.assertEqual(result["section_iou"]["paired"]["balanced_minus_raw"]["mean"], 0.125)
        self.assertEqual(result["exact_sections"]["paired"]["balanced_minus_uniform"]["high"], 0)
        with self.assertRaises(ValueError):
            study.summary(["a", "b"], [[], None])

    def test_reference_mismatch_fails(self):
        previous = dict(
            groups=["a"], records=[dict(raw=[[dict(section_iou=1.0, exact_sections=1.0)] * 6] * 2)]
        )
        row = np.ones((2, 4, 6, 2))
        study.compare_raw(previous, [("a", row.tolist())])
        row[1, 0, 3, 0] = 0
        with self.assertRaises(ValueError):
            study.compare_raw(previous, [("a", row.tolist())])

    def test_wrong_training_grid_fails_before_encoding(self):
        with patch.object(
            study.fusion_examples, "read", return_value={"truth": np.ones((32,) * 3, bool)}
        ):
            with self.assertRaises(ValueError):
                study.released_case(None, {"grid": "bad"})


class Extension(unittest.TestCase):
    def test_exposure_and_permissions(self):
        from formacad.eval import section_extension, real

        rows = []
        for i in range(210):
            value = str(i)
            info = dict(
                creator_credit=value,
                creator_id=value,
                intended_use="evaluation_only",
                rights={"local_evaluation": "allow"},
                project_id=value,
            )
            rows.append(
                dict(mesh={"normalized_sha256": value}, provenance=info, root="", split="test")
            )
        rows[2]["provenance"]["project_id"] = "1"
        rows[3]["provenance"]["rights"]["local_evaluation"] = "deny"
        rows[4]["provenance"]["creator_credit"] = "0"
        with (
            patch.object(real, "frozen", return_value=[{"key": "0"}]),
            patch.object(real, "read", return_value={"groups": {}, "test_meshes": ["1"]}),
        ):
            extra = section_extension.select_extra(rows, [None], None)
        self.assertEqual({r["key"] for r in extra}, set(map(str, range(5, 210))))
