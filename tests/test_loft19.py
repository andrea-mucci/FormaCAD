import copy
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import loft19 as l, loft19_eval as e


class Lofts(unittest.TestCase):
    def test_bidirectional_error(self):
        box = e.triangles(cq.Solid.makeBox(10, 10, 10))
        scores = e.compare(box, {"same": box, "shift": box + [2, 0, 0]}, 32)
        self.assertAlmostEqual(scores["same"]["iou"], 1)
        self.assertAlmostEqual(scores["shift"]["missing_mm3"], 200)
        self.assertAlmostEqual(scores["shift"]["extra_mm3"], 200)
        self.assertAlmostEqual(scores["shift"]["iou"], 2 / 3)

    def test_off_center_opening(self):
        tri = e.fixture("through")
        r = l.fit(tri, sections=3, sides=16)
        self.assertEqual(len(r["openings"]), 1)
        self.assertEqual(r["floor_index"], 0)
        self.assertGreater(
            np.mean(r["outer"][-1], axis=0)[0] - np.mean(r["outer"][0], axis=0)[0], 8
        )
        shape = l.body(r)
        score = e.compare(e.source_frame(tri, r), {"fit": e.triangles(shape)}, 48)["fit"]
        self.assertGreater(score["iou"], 0.9)

    def test_cavity_floor_edit_and_step(self):
        r = l.fit(e.fixture("cup"), sections=3, sides=12)
        self.assertEqual(r["floor_index"], 1)
        self.assertAlmostEqual(r["height_mm"] * r["levels"][1], 4)
        with tempfile.TemporaryDirectory() as d:
            result = l.export(r, Path(d) / "model")
            self.assertTrue(result["step_reopened"])
            r["height_mm"] *= 1.2
            self.assertAlmostEqual(l.body(r).Volume() / result["volume_mm3"], 1.2, places=5)

    def test_reject_bad_topology(self):
        with self.assertRaises(ValueError):
            l.fit(e.fixture("sealed"))
        with self.assertRaises(ValueError):
            l.fit(e.fixture("solid")[:-1])
        # A horizontal tunnel splits intermediate sections along Z.
        sideways = e.fixture("through")[:, :, [1, 2, 0]]
        with self.assertRaises(ValueError):
            l.fit(sideways)
        self.assertEqual(len(l.fit(sideways, axis="y")["openings"]), 1)

    def test_invalid_edits(self):
        original = l.fit(e.fixture("cup"), sections=3, sides=12)
        for key, value in [("height_mm", -2), ("floor_index", 2), ("levels", [0, 1, 0, 1])]:
            with self.assertRaises(ValueError):
                l.body(dict(original, **{key: value}))
        r = copy.deepcopy(original)
        r["openings"][0][0] = r["outer"][1]
        with self.assertRaises(ValueError):
            l.body(r)
        r = copy.deepcopy(original)
        r["outer"][0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            l.body(r)
