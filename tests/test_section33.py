import copy
import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import edit32, loft19_eval, region32, section33, sections23


class RegisteredSections(unittest.TestCase):
    def test_hidden_floor_rebuild_and_local_edit(self):
        block = cq.Solid.makeBox(20, 16, 10, (30, -50, 5))
        pocket = cq.Solid.makeBox(8, 6, 4, (35, -46, 4))
        tri = loft19_eval.triangles(block.cut(pocket))
        obs = section33.observe(tri, "z", 2)
        self.assertEqual(obs["levels_mm"], [5, 8, 15])
        self.assertEqual(set(obs), {"schema", "axis", "levels_mm", "planes"})
        recipe = section33.infer(json.loads(json.dumps(obs)))
        self.assertEqual([len(layer[0]["holes"]) for layer in recipe["layers"]], [1, 0])
        edited = edit32.propose(recipe, "increase layer 1 by 10%")
        self.assertEqual(edited["layers"], recipe["layers"])
        self.assertTrue(np.allclose(np.diff(edited["levels_mm"]), [3.3, 7]))
        with tempfile.TemporaryDirectory() as tmp:
            shape = region32.export(recipe, Path(tmp) / "measured.step")
            changed = region32.export(edited, Path(tmp) / "edited.step")
            self.assertEqual(sections23.genus(shape), 0)
            self.assertAlmostEqual(shape.Volume(), 3200 - 48 * 3, places=4)
            self.assertAlmostEqual(changed.Volume() - shape.Volume(), 0.3 * (320 - 48), places=4)

    def test_all_frames_preserve_offset_and_opening(self):
        block = cq.Solid.makeBox(20, 16, 10, (-6, 3, -2))
        slot = cq.Solid.makeBox(6, 8, 16, (0, 6, -4))
        expected = block.cut(slot)
        tri = loft19_eval.triangles(expected)
        for axis in (None, 0, 1, 2):
            obs = section33.observe(tri, axis, 4)
            part = region32.build(section33.infer(obs))
            self.assertEqual(sections23.genus(part), 1)
            self.assertAlmostEqual(part.Volume(), expected.Volume(), delta=0.02)
            self.assertLess((part.Center() - expected.Center()).Length, 0.0001)

    def test_repeated_curved_walls_share_budget_and_vertices(self):
        t = np.arange(240) * (2 * np.pi / 240)
        ring = np.column_stack((np.cos(t), np.sin(t)))
        reduced = section33.simplify([ring] * 9, 1e-6)
        self.assertLessEqual(sum(map(len, reduced)), section33.BUDGET)
        self.assertGreater(len(reduced[0]), 32)
        self.assertTrue(all(np.array_equal(p, reduced[0]) for p in reduced))

    def test_reject_invalid_observations_and_open_source(self):
        tri = loft19_eval.triangles(cq.Solid.makeBox(10, 10, 10))
        obs = section33.observe(tri)
        with self.assertRaises(ValueError):
            section33.observe(tri[:-1])
        for options in (dict(count=1), dict(count=10), dict(axis=True), dict(axis="xy")):
            with self.assertRaises(ValueError):
                section33.observe(tri, **options)
        for bad in (
            dict(height_mm=obs["levels_mm"][0]),
            dict(loops_mm=[]),
            dict(loops_mm=[[[0, 0], [1, 0], [0, float("nan")]]]),
            dict(loops_mm=[[[0, 0], [0, 1], [1, 0]]]),
            dict(loops_mm=[[[0, 0], [1, 1], [0, 1], [1, 0]]]),
        ):
            malformed = copy.deepcopy(obs)
            malformed["planes"][0].update(bad)
            with self.assertRaises(ValueError):
                section33.infer(malformed)
