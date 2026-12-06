import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import region32, region32_eval, repair29, sections23
from cadbench.organic16_mesh import targets


class Regions(unittest.TestCase):
    def test_tilted_blind_floor_and_local_edit(self):
        obs = targets(region32_eval.fixture(5, 32080)[1])[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report, tri = region32.recover(obs, folder)
            self.assertEqual(report.get("tunnels"), 0, report)
            self.assertIsNotNone(tri)
            recipe = json.loads((folder / "recipe.json").read_text())
            self.assertEqual(len(recipe["layers"]), 2)
            self.assertEqual(sum(len(r["holes"]) for layer in recipe["layers"] for r in layer), 1)
            levels = recipe["levels_mm"]
            altered = copy.deepcopy(recipe)
            altered["levels_mm"][1] = (levels[0] + levels[2]) / 2
            new = region32.export(altered, folder / "deeper.step")
            old = repair29.reopen(folder / "part.step")
            self.assertEqual(sections23.genus(new), 0)
            self.assertNotAlmostEqual(old.Volume(), new.Volume())
            region32_eval.edit(folder)
            with self.assertRaises(FileExistsError):
                region32.recover(obs, folder)

    def test_fork_has_separate_arms(self):
        obs = targets(region32_eval.fixture(1, 32080)[1])[1]
        p, n = (np.asarray(obs[k], float) for k in ("points_mm", "normals"))
        recipe = region32.infer(p, n, np.eye(3))
        self.assertEqual(list(map(len, recipe["layers"])), [1, 2])
        self.assertEqual(sections23.genus(region32.build(recipe)), 0)
        original = copy.deepcopy(recipe)
        taller = region32.scaled(recipe, 1.25)
        self.assertEqual(taller["layers"], original["layers"])
        self.assertTrue(
            np.allclose(np.diff(taller["levels_mm"]), np.diff(original["levels_mm"]) * 1.25)
        )
        taller["layers"].clear()
        self.assertEqual(recipe, original)
        for factor in (0, -1, float("inf"), True):
            with self.assertRaises(ValueError):
                region32.scaled(recipe, factor)
        for changes in (
            dict(axes=(-np.eye(3)).tolist()),
            dict(levels_mm=[0, 1, 1]),
            dict(layers=[]),
        ):
            with self.assertRaises(ValueError):
                region32.build(dict(recipe, **changes))

    def test_inconsistent_depth_abstains_without_artifacts(self):
        obs = targets(region32_eval.fixture(0, 32080)[1])[1]
        obs["depth_mm"] -= 8
        with tempfile.TemporaryDirectory() as tmp:
            report, tri = region32.recover(obs, Path(tmp))
            self.assertIsNone(tri)
            self.assertIn("inconsistent registered views", report["reasons"])
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_summary_keeps_abstentions(self):
        report = region32_eval.summary([None, dict(iou=0.8, same_genus=False)])
        self.assertEqual(report["mean_all"], 0.4)
        self.assertEqual(report["mean_returned"], 0.8)
        self.assertEqual(report["same_genus"], 0)
