"""Use only development designs for the review router's regression cases."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import axial_examples, camera, compound_examples, opposing
from formacad.kernel import axial_program, compound_stock
from formacad.solvers import route_stock


class RouteStock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = axial_examples.recipe("train", 4)
        _, obs = opposing.capture(cls.target, 124)
        cls.obs = {key: obs[key] for key in camera.CAMERA_FIELDS}

    def test_centered_through_link_without_samples_or_weights(self):
        with patch("torch.load", side_effect=AssertionError("unexpected checkpoint")):
            program = route_stock.predict(self.obs)
        self.assertTrue(program["through"])
        self.assertEqual(program["depth"], program["height"])
        for key in axial_program.DIMENSIONS:
            self.assertAlmostEqual(program[key], self.target[key], delta=1)
        self.assertEqual(program, route_stock.from_labels(self.obs, (1,)))
        with self.assertRaises(ValueError):
            route_stock.from_labels(self.obs, (0,))
        # Reject a breakthrough hypothesis if the supposed rim return is central.
        bad = deepcopy(self.obs)
        row, col = np.rint(
            (np.array(program["center"][:2]) - bad["center_mm"][:2])[::-1] / bad["pitch_mm"] + 31.5
        ).astype(int)
        bad["mask"][2, row, col] = True
        bad["depth_mm"][2, row, col] = program["center"][2] - bad["center_mm"][2]
        with self.assertRaises(ValueError):
            route_stock.predict(bad)

    def test_compound_links_and_translation(self):
        expected, obs = compound_examples.generate("train", 1)
        program = route_stock.predict(obs)
        self.assertEqual(
            compound_examples.signature(program), compound_examples.signature(expected)
        )
        self.assertEqual(program["solid"], expected["solid"])
        self.assertEqual(len(list(compound_stock.cuts(program))), 3)
        shift = np.array([12, 38, -56])
        moved = route_stock.predict(dict(obs, center_mm=obs["center_mm"] + shift))
        np.testing.assert_allclose(moved["center"], program["center"] + shift)
        for group, cut in moved["groups"].items():
            np.testing.assert_allclose(cut["offsets"], program["groups"][group]["offsets"])

    def test_refuse_missing_end_or_corrupted_side(self):
        with self.assertRaises(ValueError):
            route_stock.predict({k: v for k, v in self.obs.items() if not k.startswith("negative")})
        for prefix in camera.VIEWS:
            bad = deepcopy(self.obs)
            bad[prefix + "mask"][2, :32] = False
            bad[prefix + "depth_mm"][2, :32] = 0
            with self.assertRaises(ValueError):
                route_stock.predict(bad)
        bad = deepcopy(self.obs)
        bad["depth_mm"][0][bad["mask"][0]] *= -1
        with self.assertRaises(ValueError):
            route_stock.predict(bad)
