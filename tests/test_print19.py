from pathlib import Path
import tempfile
import unittest
import numpy as np
from cadbench import print19 as p


def box():
    vertices = np.array(
        [[0, 0, 0], [2, 0, 0], [2, 3, 0], [0, 3, 0], [0, 0, 5], [2, 0, 5], [2, 3, 5], [0, 3, 5]],
        float,
    )
    return vertices[
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    ]


class Print(unittest.TestCase):
    def test_repair_and_reimport(self):
        tri = box()
        for count in (0, 1, 7, 12):
            bad = tri.copy()
            bad[:count] = bad[:count, ::-1]
            fixed, n = p.orient(bad)
            self.assertEqual(n, count)
            np.testing.assert_array_equal(fixed, tri)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.obj"
            path.write_bytes(p.obj(bad))
            result = p.run(path, Path(tmp) / "out", [10] * 3, 45, True)
            self.assertEqual(result["flipped_triangles"], 12)
            self.assertEqual(path.read_bytes(), p.obj(bad))

    def test_reject(self):
        for bad in [
            box()[:-1],
            np.concatenate([box(), box()[:1]]),
            np.concatenate([box(), box() + 20]),
        ]:
            with self.assertRaises(ValueError):
                p.orient(bad)

    def test_orientation(self):
        tri = box() + 13
        result = p.screen(tri, [5, 3, 2])
        self.assertIn(result["suggested_up"], ["+X", "-X"])
        best = result["orientations"][0]
        self.assertAlmostEqual(best["flat_contact_mm2"], 15)
        self.assertEqual(best["flagged_area_mm2"], 0)
        rotated = tri @ np.array(best["rotation"]).T + best["translation_mm"]
        np.testing.assert_allclose(rotated.min((0, 1)), 0)
        np.testing.assert_allclose(rotated.max((0, 1)), [5, 3, 2])
        self.assertIsNone(p.screen(tri, [1] * 3)["suggested_up"])
