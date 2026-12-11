"""Regression tests for the supplied-structure resolution control and K7."""

import unittest
import numpy as np
from formacad.eval import resolution
from formacad.kernel import program


class Resolution(unittest.TestCase):
    def test_native_quadrants_and_depth_origin(self):
        # Off-grid faces span the seams of all four quadrants in every view.
        center = np.array([4.0, -7.0, 3.0])
        shift = np.array([1.2, 2.12, -3.3])
        span = np.array([10.1, 14.2, 18.1])
        tri = program.triangles([["box", *span.tolist()], ["move", *(center + shift).tolist()]])
        high = resolution.native256(tri, dict(center_mm=center, pitch_mm=0.8))
        self.assertAlmostEqual(float(high["pitch_mm"]), 0.4)
        line = (np.arange(256) - 127.5) * 0.4
        inside = [abs(line - c) < w / 2 for c, w in zip(shift, span, strict=True)]
        for axis in range(3):
            mask = inside[(axis + 2) % 3][:, None] & inside[(axis + 1) % 3]
            for prefix, sign in (("", 1), ("negative_", -1)):
                np.testing.assert_array_equal(high[prefix + "mask"][axis], mask)
                np.testing.assert_allclose(
                    high[prefix + "depth_mm"][axis],
                    mask * (shift[axis] + sign * span[axis] / 2),
                    atol=5e-6,
                )

    def test_no_deadband_and_invisible_ties(self):
        def hit(x):
            return np.array([x]), np.array([True])

        self.assertEqual(resolution.compare(hit(1), hit(1), hit(1)), dict(margin=0.0, rays=0))
        self.assertEqual(resolution.compare(hit(1), hit(1), hit(1.001)), dict(margin=1.0, rays=1))
        self.assertLess(resolution.compare(hit(2), hit(1), hit(1.8))["margin"], 0)

    def test_inclusive_rule_five_strict_margin_and_denominator(self):
        def cases(low, high):
            rows = [
                dict(
                    family="step",
                    size="<8",
                    **{
                        k: dict(rays=1, margin=0.2 if i < n else 0.0)
                        for k, n in (("128", low), ("256", high))
                    },
                )
                for i in range(19)
            ]
            rows.append(dict(family="step", size="<8", failed="invalid"))
            return [rows] + [[] for _ in range(499)]

        result = resolution.summary(cases(14, 17))
        self.assertTrue(result["matched_pair"])
        self.assertEqual(result["bins"]["step/<8"]["256_strong"], 0)
        self.assertFalse(resolution.summary(cases(15, 17))["matched_pair"])
        self.assertFalse(resolution.summary(cases(12, 16))["matched_pair"])
        with self.assertRaises(ValueError):
            resolution.summary(cases(14, 17)[:-1])

    def test_match_once_by_face_and_location_even_if_wrong_kind(self):
        truth = [
            ["counterbore", "top", 0, 0, 3, 14, 7, 3],
            ["linear", 2, 12, 0],
            ["counterbore", "top", 24, 0, 3, 14, 7, 3],
        ]
        draft = [
            ["countersink", "top", 12, 0, 3, 14, 7, 1],
            ["counterbore", "bottom", 24, 0, 3, 14, 7, 3],
        ]
        result = resolution.features(truth, draft, 1)
        self.assertEqual(
            result["step/<8"],
            dict(
                n=2,
                right=0,
                matched=1,
                sibling=1,
                sibling_right=0,
                shoulder_n=1,
                shoulder_abs_mm=2.0,
                shoulder_over_mm=1,
            ),
        )
        self.assertEqual(result["step/<8"], result["counterbore/<8"])
        self.assertEqual(resolution.features(truth, None, 1)["step/<8"]["n"], 2)
        self.assertEqual(resolution.features(None, draft, 1), {})
        self.assertEqual(resolution.features(truth, truth, 0.5)["step/8-16"]["sibling_right"], 2)
        self.assertEqual(resolution.features(truth, truth, 0.25)["step/16+"]["right"], 2)

    def test_ordered_seal_detects_swapped_designs_with_unchanged_tally(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from scripts import resolution_oracle

        item = {"margin": 0.3, "rays": 2}
        rows = [[{"family": "step", "size": "<8", "128": item, "256": item}], []]
        with tempfile.TemporaryDirectory() as tmp, patch.object(resolution, "COUNT", 2):
            folder = Path(tmp)
            paths = [folder / f"{resolution.START + i}.json" for i in range(2)]
            for path, row in zip(paths, rows, strict=True):
                path.write_text(json.dumps(row))
            tally = resolution.summary(rows)
            (folder / "summary.json").write_text(json.dumps(tally))
            resolution_oracle.freeze_inputs(folder)
            self.assertEqual(resolution_oracle.verified(folder), tally)
            for path, row in zip(paths, reversed(rows), strict=True):
                path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                resolution_oracle.verified(folder)
