from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import precision40 as p


def tube(radius=3, depth=None):
    w = cq.Workplane("XY").circle(10).extrude(15).faces(">Z").workplane()
    return w.circle(radius).cutBlind(-depth).val() if depth else w.circle(radius).cutThruAll().val()


class Precision(unittest.TestCase):
    def test_reopened_bore_change_fails_despite_equal_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / s for s in ("a.step", "b.step")]
            tube().exportStep(str(a))
            tube(3.2).exportStep(str(b))
            result = p.audit(a, b, [0.1, 0.5])
            self.assertEqual(result["summary"]["spans_passed"]["0.1"], 1)
            self.assertEqual(result["summary"]["passed"], {"0.1": 0, "0.5": 1})
            self.assertAlmostEqual(result["result"]["largest_matched_error_mm"], 0.4, places=5)

    def test_floor_depth_and_missing_opening(self):
        a = p.measure(tube(depth=4))
        b = p.measure(tube(depth=5))
        self.assertAlmostEqual(a["floors"][0][2], 11, places=5)
        self.assertAlmostEqual(p.compare(a, b)["largest_matched_error_mm"], 1, places=5)
        mismatch = p.compare(a, p.measure(tube()))
        self.assertFalse(p.passes(mismatch, 100))
        self.assertEqual(mismatch["signed_delta"]["floors"]["missing"], 1)
        self.assertEqual(mismatch["signed_delta"]["bottom"]["extra"], 1)

    def test_registered_translation_is_detected(self):
        s = tube()
        r = p.compare(p.measure(s), p.measure(s.translate((3, 0, 0))))
        self.assertFalse(p.passes(r, 1))
        self.assertAlmostEqual(r["largest_matched_error_mm"], 3, places=5)
        for bad in (0, -1, np.inf, np.nan, True):
            with self.assertRaises(ValueError):
                p.passes(r, bad)

    def test_permutation_and_abstentions(self):
        a = p.measure(tube())
        a["top"].append([4, 5, 15, 1, 1])
        b = dict(a, top=a["top"][::-1])
        r = p.compare(a, b)
        self.assertTrue(p.passes(r, 0.01))
        summary = p.totals([None, r], p.BANDS)
        self.assertEqual((summary["attempts"], summary["measured"]), (2, 1))
        self.assertEqual(summary["passed"]["0.01"], 1)
        self.assertEqual(p.totals([None], p.BANDS)["passed"]["0.01"], 0)

    def test_unsupported_shape_and_smooth_reference(self):
        with self.assertRaises(ValueError):
            p.measure(cq.Workplane("XY").box(2, 3, 4).val())
        recipe = p.organic28.design(2)
        result = p.nominal(recipe)
        self.assertEqual(len(result["top"]), recipe["channels"])
        self.assertEqual(len(result["floors"]), recipe["channels"] - recipe["through"])
        self.assertAlmostEqual(result["spans"][2], recipe["height_mm"], places=5)
