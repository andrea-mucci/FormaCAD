from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import audit32, loft19_eval
from cadbench.organic16_mesh import targets


class Audit(unittest.TestCase):
    def test_subpixel_handle_survives_projection_but_needs_review(self):
        block = cq.Workplane("XY").box(62, 62, 10)
        arrays = targets(loft19_eval.triangles(block.val()))[1]
        drilled = block.faces(">Z").workplane().hole(0.25).val()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.step"
            drilled.exportStep(str(path))
            report = audit32.review(arrays, path)
        self.assertTrue(report["projection"]["accepted"])
        self.assertFalse(report["accepted"])
        self.assertEqual(report["reasons"], ["unconfirmed_tunnels"])
        self.assertEqual(report["tunnels"], 1)

    def test_missing_and_supported_opening(self):
        block = cq.Workplane("XY").box(62, 62, 10)
        drilled = block.faces(">Z").workplane().rect(10, 10).cutThruAll().val()
        tri = loft19_eval.triangles(drilled)
        arrays = targets(tri)[1]
        self.assertTrue(audit32.inspect(arrays, tri)["accepted"])
        report = audit32.inspect(arrays, loft19_eval.triangles(block.val()))
        self.assertIn("possible_missing_tunnels", report["reasons"])
        self.assertFalse(audit32.inspect(arrays, tri[:-1])["accepted"])
        self.assertFalse(audit32.inspect({}, tri)["accepted"])

    def test_ambiguous_pixel_contacts_and_repeated_views(self):
        mask = np.ones((10, 10), bool)
        mask[1:4, 1:4] = False
        masks = np.stack([mask] * 3)
        support = audit32.evidence(masks)
        self.assertEqual((support["suggested_min"], support["suggested_max"]), (1, 3))
        masks[:, 0, 0] = False
        support = audit32.evidence(masks)
        self.assertEqual((support["suggested_min"], support["suggested_max"]), (0, 3))

    def test_paired_denominators(self):
        row = dict(
            project="synthetic",
            same_genus=False,
            audit=dict(accepted=False, projection=dict(accepted=True)),
        )
        result = audit32.summarize([row])
        self.assertEqual(result["projection"]["missed_wrong"], 1)
        self.assertEqual(result["combined"]["flagged_wrong"], 1)
        with self.assertRaises(ValueError):
            audit32.summarize([row, row])
