from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import view38 as v, view38_generate as g, view38_eval as ev


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, a = v.data.organic28.sample(v.data.organic28.design(17))
        depth, mask = v.data.underside(a.pop("triangles_mm"))
        cls.a = a
        cls.bottom = dict(depth_mm=depth, mask=mask, pitch_mm=a["pitch_mm"])
        cls.net = v.q.j.Joint("small").eval()

    def test_threshold_uses_both_outcomes_and_charges_for_views(self):
        scores = [0.2, 0.3, 0.9]
        self.assertEqual(v.threshold(scores, [True, False, False], [False, False, True]), 0.2)
        self.assertEqual(
            v.threshold(scores, [True, False, False], [False, False, True], cost=1), -1
        )
        self.assertEqual(v.threshold([0.4, 0.4], [True, False], [False, True]), -1)
        with self.assertRaises(ValueError):
            v.threshold([np.nan], [True], [False])

    def test_request_without_view_does_not_export(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "draft"
            result = g.generate(((self.net, 1.0, 0.0), 1.0), self.a, dest)
            self.assertEqual(result["status"], "ask")
            self.assertFalse(dest.exists())

    def test_export_and_unknown_request(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "draft"
            result = g.generate(
                ((self.net, 1.0, 0.0), 1.0), self.a, dest, self.bottom, instruction="unrecognized"
            )
            self.assertEqual(result["edit"]["status"], "ask")
            self.assertTrue(result["review_required"])
            self.assertTrue((dest / "part.stl").is_file())
            from cadbench.revise38 import revise

            (dest / "part.stl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed draft"):
                revise(dest, dest.parent / "revision", 1)

    def test_no_unrequested_evidence(self):
        x, info = g.select(self.net, -1, self.a, {})
        self.assertFalse(info["requested"])
        self.assertEqual(x[0, 1, 8].item(), 0)
        y, _ = g.select(self.net, 1, self.a, self.bottom)
        self.assertEqual(y[0, 1, 8].item(), 1)
        y[0, 1, 8:82] = 0
        self.assertTrue(torch.equal(x, y))

    def test_reject_bad_capture(self):
        for patch in (
            dict(pitch_mm=99),
            dict(depth_mm=np.full((64, 64), 1e6)),
            dict(mask=~self.bottom["mask"]),
            dict(depth_mm=np.full((64, 64), np.nan)),
            dict(mask=np.ones((3, 3), bool)),
        ):
            with self.assertRaises(ValueError):
                g.select(self.net, 1, self.a, dict(self.bottom, **patch))

    def test_split_separation_and_selective_pairing(self):
        ids = [set(v.data.ids(k)) for k in ("train", "cal", "test")]
        self.assertEqual(len(set.union(*ids)), sum(map(len, ids)))
        self.assertTrue(set.union(*ids).isdisjoint(set().union(*v.q.data.indices().values())))
        self.assertEqual(ev.choose(dict(initial=[1, 2], extra=[3, 4]), [True, False]), [3, 2])

    def test_rim_features_respond_to_real_depth(self):
        x = np.zeros((11, 130))
        for n in (0, 1, 2):
            tri = v.data.organic28.mesh(
                dict(v.data.organic28.design(17), through=n, bore_fraction=0.2)
            )
            y = v.data.augment(x, *v.data.underside(tri))
            self.assertAlmostEqual(y[1, 9], n / 3)
        self.assertFalse(x.any())
