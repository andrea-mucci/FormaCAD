"""Regression tests for local six-view checks and noise-adaptive limits."""

import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera, sensor
from formacad.eval import mixed_review
from formacad.solvers import end_height, stock_family
from scripts import check_stock


class StockReview(unittest.TestCase):
    def test_connected_contradiction_in_each_view(self):
        _, obs, _ = mixed_review.example("single", 1, 8230000)
        program, _, measurement = stock_family.reconstruct(obs)
        for prefix in camera.VIEWS:
            for axis in range(3):
                with self.subTest(prefix=prefix, axis=axis):
                    modified = {k: v.copy() for k, v in obs.items()}
                    mask = modified[prefix + "mask"][axis]
                    points = np.argwhere(mask[:, :-1] & mask[:, 1:])
                    row, col = points[len(points) // 2]
                    modified[prefix + "depth_mm"][axis, row, col : col + 2] += -6 if prefix else 6
                    with self.assertRaises(ValueError):
                        stock_family.agreement(modified, program, measurement)

    def test_joint_void_refused_even_with_many_consistent_rays(self):
        _, obs, _ = mixed_review.example("single", 1, 8230000)
        program, _, measurement = stock_family.reconstruct(obs)
        for prefix in camera.VIEWS:
            obs[prefix + "mask"][0, 30:34, 30:34] = False
            obs[prefix + "depth_mm"][0, 30:34, 30:34] = 0
        with self.assertRaisesRegex(ValueError, "opening"):
            stock_family.agreement(obs, program, measurement)

    def test_noise_inferred_from_rays(self):
        for level in (0.1, 0.3, 0.5):
            with patch.dict(sensor.SETTINGS, depth_sigma_mm=level):
                target, obs, _ = mixed_review.example("single", 1, 8230000)
            with self.subTest(level=level):
                measurement = end_height.review(obs)
                self.assertAlmostEqual(measurement["estimated_noise_mm"], level, delta=0.08)
                self.assertAlmostEqual(measurement["height_mm"], target["height"], delta=0.5)
                result = stock_family.reconstruct(obs)[0]
                self.assertLess(max(mixed_review.errors(target, result).values()), 1)

    def test_challenges_and_denominator(self):
        self.assertEqual(
            tuple(map(len, (check_stock.FIRST, check_stock.SECOND, check_stock.EXTRA))), (18, 20, 4)
        )
        self.assertEqual(len(list(check_stock.jobs(32))), 1504)
        with self.assertRaises(ValueError):
            check_stock.summarize([], 32)
        for kind in ("underside pocket", "top chamfer", "rear counterbore", "side hole 4"):
            with self.subTest(kind=kind):
                row = check_stock.trial((1, kind, 0))
                self.assertFalse(row["runs"]["depth_sigma_mm=0.1"]["accepted"])
