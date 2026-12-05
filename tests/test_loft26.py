import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import loft26 as loft, sections23 as cad, spline25


def ring(radius, x=0):
    t = np.arange(20) * np.pi / 10
    return np.column_stack((x + radius * np.cos(t), radius * np.sin(t))).tolist()


def recipe(*holes):
    return dict(
        schema=cad.SCHEMA,
        levels_mm=[0.0, 2.0, 7.0, 9.0],
        layers=[
            [dict(outer=ring(r), holes=h)] for r, h in zip((5.0, 6.0, 5.5), holes, strict=True)
        ],
    )


class ContinuousLoft(unittest.TestCase):
    def test_match_reordered_holes_and_shifted_seam(self):
        a, b = map(loft.sample, [ring(1, -2), ring(0.8, 2)])
        outer = loft.sample(ring(5))
        matched = loft.match([[outer, a, b]], [[outer, np.roll(b, 4, 0), np.roll(a, -3, 0)]])
        np.testing.assert_allclose(matched[0], [outer, a, b])
        self.assertIsNone(loft.match([[outer, a]], [[outer]]))

    def test_nonuniform_heights_through_hole_and_edit(self):
        data = recipe(*[[ring(2)] for _ in range(3)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "first"
            mesh, g = loft.generate(data, path, 1)
            self.assertEqual(g, 1)
            checked = json.loads((path / "checks.json").read_text())
            self.assertEqual(checked["run_lengths"], [3])
            self.assertTrue((path / "part.step").exists())
            edited = json.loads((path / "recipe.json").read_text())
            edited["levels_mm"] = [2 * z for z in edited["levels_mm"]]
            rebuilt, _ = loft.export(edited, Path(tmp) / "second")
            self.assertAlmostEqual(
                spline25.measured(rebuilt) / spline25.measured(mesh), 2, delta=0.01
            )

    def test_blind_opening_changes_run(self):
        data = recipe([], [ring(2)], [ring(2)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cup"
            loft.generate(data, path, 0)
            self.assertEqual(json.loads((path / "checks.json").read_text())["run_lengths"], [1, 2])

    def test_topology_failure_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rejected"
            with self.assertRaises(ValueError):
                loft.generate(recipe([], [], []), path, 1)
            self.assertFalse(path.exists())
