import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cadbench import generate25 as g, benchmark25, demo23, organic16_mesh


class Preservation(unittest.TestCase):
    def test_horizontal_tunnel_and_disconnected(self):
        x = np.ones((5, 9, 9), bool)
        x[1:-1, 3:6, :] = False
        self.assertEqual(g.tunnels(x), 1)
        x[2] = False
        with self.assertRaises(ValueError):
            g.tunnels(x)

    def test_uncapped_openings(self):
        x = np.ones((4, 15, 15), bool)
        x[:, 2:14:3, 6] = False
        self.assertEqual(g.tunnels(x), 4)
        self.assertEqual(g.signature(x[0]), (1, 4))

    def test_unsupported_gap(self):
        x = np.ones((8, 10, 10), bool)
        x[4] = False
        self.assertEqual(g.stacks(x, x, [[1, 0]] * 8), [])

    def test_reopened_polygon_and_spline_rollback(self):
        arrays = organic16_mesh.targets(demo23.fixture("cup"))[1]
        mask = np.zeros((8, 32, 32), bool)
        mask[:, 3:24, 6:26] = True
        mask[:, 9:17, 10:22] = False
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(g.top, "point_masks", return_value=mask),
            patch.object(g.top, "view_masks", return_value=mask),
            patch("cadbench.spline25.generate", return_value=(None, 0)),
        ):
            dest = Path(t) / "out"
            report, meshes = g.generate(arrays, [[1, 1]] * 8, object(), dest)
            self.assertEqual(report["candidate"], "polygon")
            self.assertEqual(report["genus"], 1)
            self.assertEqual(set(meshes), {"polygon"})
            self.assertTrue((dest / "polygon/part.step").exists())
            self.assertFalse((dest / "spline").exists())

    def test_failure_costs_coverage(self):
        rows = [
            dict(scores={}, sections={}),
            dict(scores={"selected": dict(iou=0.8, same_genus=True, sections=8)}, sections={}),
        ]
        result = benchmark25.summarize(rows)["methods"]["selected"]
        self.assertEqual(result["mean_all"], 0.4)
        self.assertEqual(result["mean_valid"], 0.8)
