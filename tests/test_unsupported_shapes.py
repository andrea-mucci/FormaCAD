"""Geometry bounds and split separation for the specialist's unsupported class."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera, unsupported_shapes as shapes
from formacad.eval import scan_frame
from formacad.kernel import program
from scripts import generate_unsupported


class UnsupportedShapes(unittest.TestCase):
    def test_six_near_classes_have_one_recess_in_the_prescribed_stock(self):
        bounds = ((8, 14), (6, 12), (6, 12), (12, 18), (9, 14), (8, 14))
        for i, (name, depth) in enumerate(zip(shapes.NEAR, bounds, strict=True)):
            with self.subTest(name=name):
                points = shapes.near(i * 20, 9331).reshape(-1, 3)
                self.assertTrue(np.isfinite(points).all())
                span = np.ptp(points, axis=0)
                self.assertTrue(np.all(span >= [62, 62, 26]))
                self.assertTrue(np.all(span <= [96, 96, 44]))
                lo, hi = points.min(axis=0), points.max(axis=0)
                inside = ((points[:, :2] > lo[:2] + 1e-5) & (points[:, :2] < hi[:2] - 1e-5)).all(1)
                cut = points[inside] - (lo + hi) / 2
                self.assertGreater(len(cut), 0)
                distance = span[2] / 2 - cut[:, 2]
                self.assertGreaterEqual(distance.max(), depth[0])
                self.assertLessEqual(distance.max(), depth[1])
                rim = cut[distance < 1e-5, :2]
                width, length = np.ptp(rim, axis=0)
                if name != "keyhole":
                    centre = (rim.min(0) + rim.max(0)) / 2
                    self.assertLessEqual(np.linalg.norm(centre), 8.01)
                if name == "near-ellipse":
                    self.assertTrue(1.11 <= width / length <= 1.26)
                elif name in ("clipped-pocket", "tapered-slot"):
                    self.assertTrue(25.99 <= width <= 36.01)
                    self.assertEqual(len(np.unique(rim, axis=0)) == 5, name == "clipped-pocket")
                elif name == "eccentric-counterbore":
                    floor = cut[distance > distance.max() - 1e-5, :2]
                    offset = (floor.min(0) + floor.max(0)) / 2 - centre
                    self.assertTrue(0.19 < np.linalg.norm(offset) / (width / 4) < 0.36)
                elif name == "filleted-bottom":
                    self.assertGreater(len(np.unique(distance.round(3))), 3)
                elif name == "keyhole":
                    self.assertTrue(1.09 <= width / length <= 1.41)

    def test_exposures_group_by_opening_outline_and_exclude_the_near_panel(self):
        for group in ("D-hole", "D-pocket", "triangle", "hex-pocket", "diamond-pocket"):
            self.assertTrue(shapes.exposed(group))
        for group in (*shapes.NEAR, "D-shaft", "draft-12", "island-pocket", "prism"):
            self.assertFalse(shapes.exposed(group))
        for i in (-1, 120):
            with self.assertRaises(ValueError):
                shapes.near(i, 9331)
        with self.assertRaises(ValueError):
            shapes.other(113_000_000)

    def test_clean_training_windows_are_generated_from_the_true_cutter(self):
        with patch.object(generate_unsupported.common, "cool"):
            rows = list(generate_unsupported.examples(0, 4))
        for i, row in enumerate(rows):
            with self.subTest(family=i):
                label = json.loads(row.pop("program"))
                self.assertEqual(label[1][:2], ["blind", "top"])
                camera.validate_observation(row)
                tri, proxy = shapes.other(i)
                self.assertAlmostEqual(proxy[1][4], label[1][4])
                # The circular proxy is used for localisation only.
                seed = [62, 117_000_000 + i]
                _, _, actual = scan_frame.capture(proxy, tri, seed)
                self.assertEqual(camera.camera_digest(row), camera.camera_digest(actual))
                _, _, circular = scan_frame.capture(proxy, program.triangles(proxy), seed)
                self.assertNotEqual(camera.camera_digest(row), camera.camera_digest(circular))
