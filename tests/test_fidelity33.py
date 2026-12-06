import json
import unittest

import numpy as np

from cadbench.fidelity33 import score


class SurfaceFidelity(unittest.TestCase):
    tri = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0]]], dtype=float)

    def test_distances_to_faces_ignore_tessellation_and_winding(self):
        a, b, c = self.tri[0]
        m = (a + b) / 2
        split = [[m, a, c], [b, m, c], [[50, 0, 0]] * 3]
        result = score(self.tri, split, samples=128)
        self.assertLess(result["p95"], 1e-12)
        self.assertEqual(result["f1"], 1)
        self.assertEqual(result, json.loads(json.dumps(score(self.tri, split, samples=128))))

    def test_registered_parallel_surfaces(self):
        for offset, expected in [(0.049, 1), (0.051, 0)]:
            shifted = self.tri + [0, 0, offset]
            result = score(self.tri * 10 + 80, shifted * 10 + 80, samples=100)
            self.assertAlmostEqual(result["mean"], offset / 5)
            self.assertAlmostEqual(result["p95"], offset / 5)
            self.assertEqual(result["f1"], expected)

    def test_missing_or_extra_area(self):
        small = self.tri / 2 + [0, 0, 5]
        pair = np.concatenate([self.tri, small])
        result = score(pair, self.tri, samples=1000)
        self.assertEqual(result["recall"], 0.8)
        self.assertEqual(result["precision"], 1)
        self.assertAlmostEqual(result["f1"], 8 / 9)
        self.assertAlmostEqual(result["p95"], 1 / np.sqrt(2))
        self.assertAlmostEqual(result["mean"], 0.1 / np.sqrt(2))
        reverse = score(self.tri, pair, samples=1000)
        self.assertEqual(reverse["precision"], 0.8)
        self.assertEqual(reverse["recall"], 1)
        self.assertAlmostEqual(reverse["p95"], 1)

    def test_invalid_inputs(self):
        for invalid in ([], np.zeros_like(self.tri), self.tri + np.nan, self.tri[0]):
            with self.assertRaises(ValueError):
                score(self.tri, invalid)
        for n in (0, True, 1.5, 10**9):
            with self.assertRaises(ValueError):
                score(self.tri, self.tri, samples=n)
