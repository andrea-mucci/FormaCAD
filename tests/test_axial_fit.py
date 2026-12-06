"""Sensor-space controls on public, hand-specified synthetic fixtures."""

import unittest
import numpy as np

from formacad.eval.bench_v1.sensor import observe
from formacad.kernel.axial_program import DIMENSIONS, build, validate
from formacad.solvers.axial_fit import Controls, confidence, envelope, refine


def fixture(solid, through, index):
    program = dict(
        solid=solid,
        through=through,
        width=59.0,
        length=59.0 if solid == "cylinder" else 77.0,
        height=32.0,
        diameter=21.0,
        depth=32.0 if through else 11.0,
        center=[-14.0, 7.0, -49.0],
    )
    vertices, faces = build(program).tessellate(0.01, 0.13)
    obs = observe(np.array([p.toTuple() for p in vertices])[np.asarray(faces)], 200 + index)
    return program, obs


class AxialFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = [
            fixture(solid, through, index)
            for index, (solid, through) in enumerate(
                (("box", False), ("box", True), ("cylinder", False), ("cylinder", True))
            )
        ]
        cls.controls = Controls(cls.pairs)

    def test_controls_and_ties(self):
        median = self.controls.median({})
        self.assertEqual((median["solid"], median["through"]), ("box", False))
        median["center"][0] = 1e4
        self.assertEqual(self.controls.median({})["center"][0], -14.0)
        for original, obs in self.pairs:
            box = validate(self.controls.box(obs))
            np.testing.assert_allclose([box[k] for k in DIMENSIONS[:3]], envelope(obs)[1])
            found = validate(self.controls.nearest(obs))
            self.assertEqual(
                (found["solid"], found["through"]), (original["solid"], original["through"])
            )
            np.testing.assert_allclose(found["center"], envelope(obs)[0])
        single = Controls([self.pairs[0]])
        self.assertEqual(single.nearest(self.pairs[-1][1])["solid"], "box")

    def test_fit_changes_wrong_stock_or_cut(self):
        for original, obs in self.pairs:
            wrong = next(
                p
                for p, _ in self.pairs
                if p["solid"] != original["solid"] and p["through"] != original["through"]
            )
            fit = validate(refine(obs, wrong))
            self.assertEqual(
                (fit["solid"], fit["through"]), (original["solid"], original["through"])
            )
            for key in DIMENSIONS:
                self.assertAlmostEqual(fit[key], original[key], delta=0.35)
            self.assertGreater(confidence(obs, fit), confidence(obs, wrong))
            # In this well-observed case the draft is irrelevant.
            self.assertEqual(fit, refine(obs, self.controls.median(obs)))

    def test_translation_and_point_order(self):
        shift = np.array([42.0, -12.0, 120.0])
        for original, obs in self.pairs:
            draft = self.controls.median(obs)
            fit = refine(obs, draft)
            moved = dict(
                obs,
                points_mm=obs["points_mm"][::-1] + shift,
                normals=obs["normals"][::-1],
                center_mm=obs["center_mm"] + shift,
            )
            other = refine(moved, draft)
            np.testing.assert_allclose(other["center"], np.array(fit["center"]) + shift, atol=1e-7)
            for key in DIMENSIONS:
                self.assertAlmostEqual(fit[key], other[key], places=7)
            self.assertAlmostEqual(confidence(moved, other), confidence(obs, fit), places=7)

    def test_missing_bore_wall_samples(self):
        program, obs = self.pairs[0]
        # Removing bore normals forces a radius estimate from the depth map.
        center = envelope(obs)[0]
        inward = ((obs["points_mm"][:, :2] - center[:2]) * obs["normals"][:, :2]).sum(1) < 0
        normals = obs["normals"].copy()
        normals[inward & (abs(normals[:, 2]) < 0.5)] = 0
        fit = refine(dict(obs, normals=normals), self.controls.median(obs))
        self.assertAlmostEqual(
            fit["diameter"], program["diameter"], delta=2 * float(obs["pitch_mm"])
        )
        self.assertFalse(fit["through"])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Controls([])
        with self.assertRaises(ValueError):
            envelope(dict(points_mm=np.zeros((8, 3))))
        program, obs = self.pairs[0]
        with self.assertRaises(ValueError):
            refine(dict(obs, normals=np.full((512, 3), np.nan)), program)
        with self.assertRaises(ValueError):
            confidence(dict(obs, pitch_mm=-1), program)
