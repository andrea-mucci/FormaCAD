import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import revolve18 as r
from cadbench.multi17_shapes import radial
from cadbench.organic16_mesh import targets


class Recovery(unittest.TestCase):
    def test_fit_and_split(self):
        _, a = targets(radial("pear", "smooth", 48, 76))
        pts = a["points_mm"]
        recipe, report = r.fit(pts)
        self.assertLess(report["envelope"]["mean_mm"], report["cylinder"]["mean_mm"])
        held = np.random.default_rng(18).permutation(len(pts))[::5]
        changed = pts.copy()
        changed[held] += 10
        other, metric = r.fit(changed)
        self.assertEqual(recipe, other)
        self.assertGreater(metric["envelope"]["mean_mm"], report["envelope"]["mean_mm"])
        turned = pts[:, [2, 0, 1]]
        self.assertAlmostEqual(r.fit(turned, "x")[0]["height_mm"], recipe["height_mm"])
        self.assertGreater(r.fit(turned, "pca")[0]["height_mm"], 70)

    def test_no_internal_axis_and_invalid_inputs(self):
        recipe = dict(height_mm=40, radii_mm=[10] * 3, wall_mm=0, floor_mm=0)
        self.assertAlmostEqual(r.errors(np.array([[0, 0, 20]]), recipe, 40)["mean_mm"], 10)
        for changes in [
            dict(wall_mm=10, floor_mm=2),
            dict(floor_mm=1),
            dict(height_mm=float("nan")),
            dict(radii_mm=[True, 1, 1]),
        ]:
            with self.assertRaises(ValueError):
                r.body(dict(recipe, **changes))
        with self.assertRaises(ValueError):
            r.fit(np.zeros((500, 3)))

    def test_hollow_native_edits(self):
        recipe = dict(height_mm=60, radii_mm=[15, 22, 16, 10, 14], wall_mm=2, floor_mm=3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "part"
            report = r.export(recipe, root, native=True)
            self.assertEqual(len(report["native_checks"]), 3)
            self.assertEqual(recipe, json.loads((root / "recipe.json").read_text()))
            self.assertTrue((root / "part.FCStd").is_file())
            with self.assertRaises(ValueError):
                r.export(recipe, root)
