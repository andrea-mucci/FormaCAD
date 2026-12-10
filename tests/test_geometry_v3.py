"""Geometry calibration has no access to program fields during scoring."""

from copy import deepcopy
import unittest

import numpy as np

from formacad.eval import geometry_v3, scan_frame
from formacad.kernel import program
from scripts import calibrate_geometry as calibration


BOX = [["box", 60, 45, 22], ["blind", "top", 11, 4, 12, 8], ["move", 10, -5, 2]]


class GeometryV3(unittest.TestCase):
    def test_floor_and_opposing_walls_share_a_dimension_tolerance(self):
        target = program.triangles(BOX)
        for field in (-1, -2):
            for delta, expected in ((1, 1), (2, 0)):
                code = deepcopy(BOX)
                code[1][field] += delta
                moved = program.triangles(code)
                result = geometry_v3.geometry(target, moved)
                self.assertEqual(result[:2], scan_frame.geometry(target, moved))
                self.assertEqual(result[-1], expected)
                self.assertAlmostEqual(
                    geometry_v3.spread(target, moved), geometry_v3.spread(moved, target), places=7
                )

    def test_truth_removal_clipping_and_invalid_mesh(self):
        target = program.triangles(BOX)
        self.assertEqual(
            geometry_v3.grade(BOX, BOX, target),
            dict(executable=1, exact=1, complete=1, geometry=1, geometry3=1, geometry_v3=1),
        )
        stock = program.triangles([BOX[0], BOX[-1]])
        self.assertEqual(geometry_v3.geometry(target, stock)[-1], 0)
        self.assertEqual(geometry_v3.geometry(target, target + 100), (0, 0, 0))
        self.assertEqual(geometry_v3.grade(None, None, target)["geometry_v3"], 0)
        with self.assertRaises(ValueError):
            geometry_v3.spread(target, np.full_like(target, np.nan))

    def test_paired_edits_use_one_field_without_mutating_the_program(self):
        code = deepcopy(BOX)
        field, meshes = calibration.edits(code)
        self.assertEqual(code, BOX)
        self.assertEqual(field, "depth")
        self.assertEqual(set(meshes), set(map(str, calibration.DELTAS)))
        target = program.triangles(code)
        for amount, mesh in meshes.items():
            self.assertAlmostEqual(geometry_v3.spread(target, mesh), float(amount), places=5)

    def test_four_control_boundaries_and_full_denominator(self):
        counts = dict(truth=495, removed=25)
        counts.update({"1.0": 450, "2.0": 50})
        rows = [
            dict(
                field="depth",
                scores={k: [1, 0, 1.5 if i < counts.get(k, 0) else 1.6] for k in calibration.CASES},
            )
            for i in range(500)
        ]
        self.assertTrue(calibration.summarize(rows, 1.5)["passed"])
        with self.assertRaises(ValueError):
            calibration.summarize(rows[:-1], 1.5)
        for key, n in counts.items():
            changed = deepcopy(rows)
            if key in ("truth", "1.0"):
                changed[n - 1]["scores"][key][2] = None
            else:
                changed[n]["scores"][key][2] = 0
            self.assertFalse(calibration.summarize(changed, 1.5)["passed"])

    def test_control_binding_changes_even_if_total_passes_are_identical(self):
        indices = list(range(calibration.START, calibration.START + 500))
        row = dict(
            field="depth",
            source="a",
            scorer=calibration.digest(geometry_v3.__file__),
            scores={key: [0, 1, 1.0] for key in calibration.CASES},
        )
        rows = [row] * 500
        first = calibration.aggregate(indices, rows)
        rows[1] = dict(row, source="b")
        second = calibration.aggregate(indices, rows)
        self.assertEqual(first["counts"], second["counts"])
        self.assertNotEqual(first["binding"], second["binding"])
        rows[1]["scorer"] = "stale"
        with self.assertRaises(ValueError):
            calibration.aggregate(indices, rows)
