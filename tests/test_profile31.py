import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cadbench import loft19_eval, profile31, repair29


def rectangle(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def example():
    return dict(
        schema=profile31.SCHEMA,
        axes=Rotation.from_rotvec([0.3, -0.6, 0.2]).as_matrix().tolist(),
        origin_mm=[37, -9, 4],
        height_mm=6,
        outer_mm=rectangle(-20, -12, 40, 24),
        holes_mm=[rectangle(-13, -5, 6, 10), rectangle(6, -4, 8, 8)],
    )


class ProfileTests(unittest.TestCase):
    def test_tilted_two_opening_recovery_and_edit(self):
        source = profile31.build(example())
        p, n = repair29.sample(loft19_eval.triangles(source), 2048)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            result, tri = profile31.recover(
                dict(points_mm=p, normals=n), path, np.full(len(p), 0.75)
            )
            self.assertEqual(result.get("tunnels"), 2, result)
            self.assertTrue(result["weighted"])
            self.assertIsNotNone(tri)
            recipe = json.loads((path / "recipe.json").read_text())
            restored = repair29.reopen(path / "part.step")
            self.assertAlmostEqual(restored.Volume() / source.Volume(), 1, places=2)
            recipe["height_mm"] *= 1.25
            edited = profile31.export(recipe, path / "edited.step")
            self.assertAlmostEqual(edited.Volume() / restored.Volume(), 1.25)
            with self.assertRaises(FileExistsError):
                profile31.export(recipe, path / "edited.step")

    def test_bad_recipes(self):
        for changes in [
            dict(height_mm=-1),
            dict(axes=(-np.eye(3)).tolist()),
            dict(origin_mm=[np.inf, 0, 0]),
            dict(holes_mm=[rectangle(30, 0, 2, 2)]),
            dict(holes_mm=[rectangle(-1, 0, 5, 5), rectangle(0, 1, 5, 5)]),
            dict(outer_mm=[[0, 0], [4, 3], [0, 4], [2, 0]]),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                profile31.build(dict(example(), **changes))

    def test_reject_cloud_without_caps_and_invalid_weights(self):
        rng = np.random.default_rng(38)
        p = repair29.unit(rng.normal(size=(1024, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            result, tri = profile31.recover(dict(points_mm=p, normals=p), path)
            self.assertIsNone(tri)
            self.assertIsNone(result["candidate"])
            self.assertEqual(list(path.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "probabilities"):
            profile31.infer(p, p, np.full(len(p), np.nan))
