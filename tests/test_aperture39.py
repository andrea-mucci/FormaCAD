from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import aperture39 as a, aperture39_benchmark as bench, organic16_mesh


class ApertureTests(unittest.TestCase):
    def test_same_count_wrong_place(self):
        x = np.ones((20, 20), bool)
        x[4:8, 4:8] = False
        self.assertEqual(a.match(x, x)["matched"], 1)
        shifted = a.match(x, x[::-1])
        self.assertEqual(shifted["missed_boxes"], [[[4, 8], [4, 8]]])
        self.assertEqual(shifted["extra_boxes"], [[[12, 16], [4, 8]]])
        self.assertEqual((shifted["matched"], shifted["extra"], shifted["missed"]), (0, 1, 1))

    def test_diagonal_vent_and_empty(self):
        x = ~np.eye(7, dtype=bool)
        self.assertEqual(a.match(x, x)["observed"], 0)
        y = x.copy()
        y[0, 0] = y[-1, -1] = True
        self.assertEqual(a.match(y, x)["missed"], 1)
        with self.assertRaises(ValueError):
            a.match(x, x.astype(int))

    def test_merge_cannot_match_twice(self):
        x = np.ones((10, 10), bool)
        x[2:8, 2:6] = x[2:8, 7:9] = False
        y = x.copy()
        y[2:8, 6] = False
        self.assertEqual(a.match(x, y)["matched"], 1)
        self.assertEqual(a.match(x, y)["missed"], 1)

    def test_reopen_registered_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = Path(tmp) / "plate.step"
            src = step.with_suffix(".npz")
            plate = cq.Workplane().box(30, 24, 6).faces(">Z").workplane().center(6, 0).hole(6)
            cq.exporters.export(plate, str(step))
            tri = a.loft19_eval.triangles(a.repair29.reopen(step))
            arrays = organic16_mesh.targets(tri)[1]
            np.savez(src, **arrays)
            result = a.review(src, step)
            self.assertEqual(result["views"]["z"]["matched"], 1)
            self.assertIsNone(result["request"])
            self.assertTrue(result["review_required"])
            moved = a.compare(arrays, tri - [12, 0, 0])
            self.assertIn("z", moved["conflicting_views"])
            with self.assertRaises(ValueError):
                a.compare(dict(arrays, pitch_mm=0), tri)

    def test_abstentions(self):
        def row(key):
            return dict(mesh=key, project="p", **{k: dict(score=None) for k in bench.ARMS})

        rows = [row("a"), row("b")]
        rows[0]["adaptive"] = dict(
            score=dict(iou=0.8, same_genus=True),
            edit=dict(passed=True),
            review=dict(conflicting_views=[], views={}),
        )
        s = bench.summarize(rows)
        self.assertEqual(s["adaptive"]["mean_all"], 0.4)
        self.assertEqual(s["common_returns"], 0)
        self.assertIsNone(s["linear"]["mean_returned"])
        with self.assertRaises(ValueError):
            bench.summarize(rows + rows)

    def test_grid_conflict_even_with_high_overlap(self):
        from cadbench.review39 import compare

        a = np.ones((64,) * 3, bool)
        b = a.copy()
        b[:, 30:32, 30:32] = False
        r = compare(a, b, 1)
        self.assertGreater(r["iou"], 0.99)
        self.assertTrue(r["count_conflict"])
        self.assertFalse(compare(b, b, 1)["count_conflict"])
