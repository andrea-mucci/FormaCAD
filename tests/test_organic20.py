import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cadquery as cq
import numpy as np

from cadbench import loft19 as loft, loft19_eval as measure, organic20 as fit
from cadbench.organic20_eval import compare_exports, shell


class AdaptiveSections(unittest.TestCase):
    def test_concentrate_levels(self):
        z = np.linspace(0, 1, 101)
        values = np.maximum(z - 0.32, 0)
        self.assertEqual(fit.choose(z, values, 8), [0, 32, 100])

    def test_circle_rejects_quadrilateral(self):
        self.assertIsNone(fit.circle(np.array([[0, 0], [1, 0], [1, 1], [0, 1]])))
        angles = np.arange(96) * np.pi / 48
        ring = np.column_stack([2 + 5 * np.cos(angles), -3 + 5 * np.sin(angles)])
        np.testing.assert_allclose(fit.circle(ring), [2, -3, 5], atol=0.003)

    def test_error_counts_missing_wall_and_extra_area(self):
        q = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])
        self.assertAlmostEqual(fit.error([q], [q]), 0)
        self.assertAlmostEqual(fit.error([q], [q + [3, 0]]), 60)
        self.assertAlmostEqual(fit.error([q, q * 0.5], [q]), 25)

    def test_edited_circle_and_boundary_checks(self):
        r = dict(
            schema=loft.CIRCLES,
            height_mm=30,
            levels=[0, 0.1, 1],
            floor_index=1,
            outer=[[0, 0, 9], [0, 0, 10], [1, 0, 11]],
            openings=[[[0, 0, 8], [1, 0, 9]]],
        )
        v = loft.body(r).Volume()
        r["height_mm"] *= 1.1
        with tempfile.TemporaryDirectory() as d:
            report = loft.export(r, Path(d) / "part")
            self.assertAlmostEqual(report["volume_mm3"] / v, 1.1, places=6)
        for ring in ([4, 0, 9], [0, 0, 0], [0, np.inf, 2], [1, 2]):
            bad = copy.deepcopy(r)
            bad["openings"][0][-1] = ring
            with self.assertRaises(ValueError):
                loft.validate(bad)

    def test_thin_shell_material(self):
        t = shell("neck")
        r = fit.fit(t, sections=5, sides=16)
        self.assertEqual(r["schema"], loft.CIRCLES)
        self.assertEqual(r["floor_index"], 1)
        self.assertAlmostEqual(r["height_mm"] * r["levels"][1], 2)
        prior = loft.fit(t, sections=5, sides=16)
        scores = measure.compare(
            measure.source_frame(t, r),
            {
                "adaptive": measure.triangles(loft.body(r)),
                "baseline": measure.triangles(loft.body(prior)),
            },
            64,
        )
        self.assertGreater(scores["adaptive"]["iou"], scores["baseline"]["iou"] + 0.2)

    def test_polygon_and_topology(self):
        r = fit.fit(measure.fixture("cup"), sections=4, sides=16)
        self.assertEqual(r["schema"], "formacad.loft19.v1")
        self.assertEqual(len(r["openings"]), 1)
        with self.assertRaises(ValueError):
            fit.fit(measure.fixture("sealed"))

    def test_force_polygon(self):
        # Round input can still be consumed by tools that only support polygon nodes.
        shape = cq.Solid.makeCylinder(6, 12)
        t = np.round(measure.triangles(shape), 9)
        r = fit.fit(t, sections=3, sides=12, circular=False)
        self.assertEqual(r["schema"], "formacad.loft19.v1")
        self.assertEqual(r["openings"], [])

    def test_invalid_first_build_tries_next_candidate(self):
        t = measure.fixture("solid")
        real = loft.body
        calls = []

        def build(r):
            calls.append(r)
            if len(calls) == 1:
                raise ValueError("simulated invalid first build")
            return real(r)

        with patch.object(loft, "body", side_effect=build):
            r = fit.fit(t, sections=3, sides=12)
        self.assertEqual(len(r["source"]["rejected_builds"]), 1)
        self.assertGreaterEqual(len(calls), 2)

    def test_export_comparison_restores_original_frame(self):
        shape = cq.Solid.makeBox(8, 10, 12, cq.Vector(14, -7, 21))
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "input.stl"
            shape.exportStl(str(src))
            r = fit.fit(loft.read(src), axis="x", sections=3, sides=8)
            root = Path(d) / "fit"
            loft.export(r, root)
            report = compare_exports(src, [root])
            self.assertAlmostEqual(report["320"]["0"]["iou"], 1, places=6)
