import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import organic37_capture, topology40 as t, topology40_eval as ev


class TopologyReview(unittest.TestCase):
    def test_axes_are_xyz_in_images_and_zxy_in_fields(self):
        for axis in range(3):
            image = np.ones((64, 64))
            image[7, 13] = -np.inf
            cams = [None] * 3
            cams[axis] = image
            clear = t.shafts(cams)
            xyz = clear.transpose(1, 2, 0)
            self.assertEqual(int(clear.sum()), 64)
            self.assertTrue(xyz.all(axis)[7, 13])
            match = t.correspondence(~clear, t.shadows(cams))
            self.assertEqual(match["xyz"[axis]]["matched"], 1)

    def test_diagonal_exterior_unknown_and_bad_rays(self):
        image = np.ones((64, 64))
        np.fill_diagonal(image, -np.inf)
        self.assertFalse(t.shafts([image, None, None]).any())
        self.assertFalse(t.shafts([None] * 3).any())
        for bad in (
            [],
            [image] * 4,
            [image, np.array([[np.nan]]), None],
            [None, None, np.ones((2, 3))],
            [None, np.array([[np.inf]]), None],
        ):
            with self.assertRaises(ValueError):
                t.shafts(bad)

    def test_camera_reopens_missing_shaft_and_keeps_it_empty(self):
        a = np.ones((64,) * 3)
        image = np.ones((32, 32))
        image[11:15, 8:10] = -np.inf
        pred, audit = t.project(a, [None, None, image])
        self.assertEqual(audit["counts"], [1, 1, 0])
        self.assertEqual(audit["adaptive_counts"], [1, 0, 0])
        self.assertEqual(audit["conflicting_views"], [])
        self.assertEqual(audit["protected_cells"], 64 * 8 * 4)
        self.assertTrue(audit["review_required"])
        self.assertFalse(pred[:, 22:30, 16:20].any())
        np.testing.assert_array_equal(t.project(a, [None] * 3)[0], a)
        self.assertTrue(a.all())

    def test_single_shell_prior_removes_fragments_and_fills_cavities(self):
        a = np.zeros((64,) * 3)
        a[6:32, 6:32, 6:32] = 1
        a[12:20, 12:20, 12:20] = 0
        a[40:52, 40:52, 40:52] = 1
        pred, audit = t.project(a, [None] * 3)
        self.assertEqual(audit["counts"], [1, 0, 0])
        self.assertEqual(audit["fragments_removed"], 1)
        self.assertGreater(audit["cavity_cells_filled"], 0)
        self.assertFalse(pred[40:].any())
        self.assertEqual(audit["observed_openings"], {})

    def test_empty_or_invalid_field_fails_closed(self):
        for bad in (
            np.ones((32,) * 3),
            np.zeros((64,) * 3),
            np.full((64,) * 3, np.nan),
            np.full((64,) * 3, 1.1),
        ):
            with self.assertRaises(ValueError):
                t.project(bad, [None] * 3)

    def test_wrong_location_despite_correct_counts(self):
        a = np.ones((64,) * 3, bool)
        a[:, 10:13, 10:13] = False
        b = np.roll(a, 15, axis=1)
        result = ev.scores(b, a, [1, 1, 0])
        self.assertEqual(result["source_exact"], 1)
        self.assertEqual(result["matched"], 0)
        self.assertEqual(result["observed"], 1)
        self.assertEqual(result["rendered"], 1)
        summary = ev.aggregate([dict(key="a", scores=dict(projected=result))] * 2)
        self.assertEqual(summary["designs"], 1)
        self.assertEqual(summary["methods"]["projected"]["opening_f1"], 0)

    def test_private_export_roundtrip_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights, obs, out = [Path(tmp) / k for k in ("weights", "capture.npz", "out")]
            weights.write_bytes(b"example")
            np.savez(obs, center_mm=np.zeros(3), span_mm=np.ones(3))

            def write(w, capture, path):
                t.r.archive(
                    path,
                    np.ones((64,) * 3),
                    np.zeros(3),
                    np.ones(3),
                    [False] * 3,
                    t.o.digest(w.read_bytes()),
                )

            with patch.object(t.r, "export", side_effect=write):
                t.export(weights, obs, out)
                with self.assertRaises(ValueError):
                    t.export(weights, obs, out)
                with patch.object(t, "project", side_effect=ValueError):
                    with self.assertRaises(ValueError):
                        t.export(weights, obs, out / "bad")
                self.assertFalse((out / "bad").exists())
            review = json.loads((out / "review.json").read_text())
            self.assertEqual(review["capture"], t.o.digest(obs.read_bytes()))
            for name in ("adaptive", "projected"):
                _, _, _, meta = organic37_capture.archive(out / (name + ".npz"))
                self.assertEqual(meta["weights"], review["weights"])
