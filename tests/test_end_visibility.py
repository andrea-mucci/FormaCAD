"""Independent unit cases for review and matched design accounting."""

import unittest

import numpy as np

from formacad.eval import end_visibility as study
from formacad.solvers import end_height


def capture():
    mask = np.zeros((3, 64, 64), bool)
    mask[:, 22:42, 22:42] = True
    return dict(
        center_mm=np.array([-32, 15, 93]),
        pitch_mm=np.asarray(1.0),
        mask=mask,
        depth_mm=mask * 10.0,
        negative_mask=mask.copy(),
        negative_depth_mm=mask * -10.0,
    )


class Visibility(unittest.TestCase):
    def test_acceptance_never_changes_estimate_and_scale_can_fool_both(self):
        obs = capture()
        for key in ("depth_mm", "negative_depth_mm", "pitch_mm"):
            obs[key] *= 1.1
        result = end_height.review(dict(obs, points_mm=None, normals=None))
        self.assertFalse(result["approved"])
        self.assertAlmostEqual(result["height_mm"], 22)
        self.assertEqual(result["height_mm"], end_height.measure(obs)["height_mm"])
        self.assertEqual(result["opposing_overlap_xyz"], [1] * 3)
        self.assertEqual(result["side_excess_mm"], 0)

    def test_one_sided_and_concealed_end_loss(self):
        obs = capture()
        obs["mask"][2, 22:28] = False
        obs["depth_mm"][~obs["mask"]] = 0
        self.assertAlmostEqual(end_height.measure(obs)["height_mm"], 20)
        with self.assertRaisesRegex(ValueError, "shared support"):
            end_height.review(obs)
        for prefix in ("", "negative_"):
            obs = capture()
            obs[prefix + "depth_mm"][2] *= 0.92
            self.assertAlmostEqual(end_height.measure(obs)["height_mm"], 19.2)
            with self.assertRaisesRegex(ValueError, "side rays"):
                end_height.review(obs)

    def test_design_counts_and_missing_or_changed_attempts(self):
        correct = dict(original=0.2, review=0.2, capture="a")
        removed = dict(original=0.8, review=None, capture="b")
        row = dict(complete=correct, upper=removed, lower=removed)
        result = study.summarize([row], True)
        self.assertEqual(result["reduction"]["count"], 1)
        self.assertEqual(result["loss"]["count"], 0)
        review = result["conditions"]["lower"]["review"]
        self.assertEqual(review["attempted"], 1)
        self.assertEqual(review["correct"], 0)
        self.assertIsNone(review["risk"])
        self.assertIsNone(review["mae_mm"])
        for rows in ([row, row], [dict(row, lower=dict(removed, review=0.1))], [{}], []):
            with self.assertRaises(ValueError):
                study.summarize(rows, True)
        self.assertLess(study.interval(1, 192, "less")["upper"], 0.025)
        self.assertGreater(study.interval(16, 192, "greater")["lower"], 0.05)
        self.assertLess(study.interval(15, 192, "greater")["lower"], 0.05)

    def test_development_rail_and_invalid_view(self):
        row = study.evaluate(("rail", 18419, False))
        self.assertEqual(set(row), set(study.BASIC + study.STRESS))
        self.assertEqual(len({v["capture"] for v in row.values()}), len(row))
        obs = capture()
        obs["mask"][2] = False
        obs["depth_mm"][2] = 0
        bad = study.score(20, obs)
        self.assertIsNone(bad["original"])
        self.assertIsNone(bad["review"])
