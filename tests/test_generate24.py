import tempfile
import unittest
from pathlib import Path

import cadquery as cq
import numpy as np

from cadbench import benchmark24 as b, generate24 as g, loft19_eval as scan, recovery24, sections23


class Generation(unittest.TestCase):
    def test_count_changes_are_supported_by_observations(self):
        mask = np.zeros((32, 32), bool)
        mask[3:24, 3:24] = True
        mask[7:15, 7:15] = False
        mask[27:30, 27:30] = True
        self.assertEqual(g.top.counts(g.choose(mask, mask, [2, 1])), [2, 1])
        self.assertEqual(g.top.counts(g.choose(mask, mask, [1, 1])), [1, 1])
        self.assertEqual(g.top.counts(g.choose(mask, mask, [2, 2])), [2, 1])
        self.assertTrue(np.array_equal(g.retain(mask, 3), mask))

    def test_world_coordinates_and_replay(self):
        tri = scan.triangles(cq.Workplane().box(24, 15, 9).translate((12, -8, 40)).val())
        _, arrays = b.targets(tri, n=4096)
        with self.assertRaises(ValueError):
            g.decode(arrays, [[1, 0]] * 7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memo = {}
            a, mesh = g.generate(arrays, [[1, 0]] * 8, root / "a", reuse=memo)
            self.assertTrue(a["step_reopened"])
            self.assertGreater(scan.compare(tri, {"m": mesh}, 32)["m"]["iou"], 0.94)
            r, _ = g.generate(arrays, [[1, 0]] * 8, root / "b", reuse=memo)
            self.assertEqual(r["identical_to"], "a")
            self.assertEqual(
                (root / "a/part.step").read_bytes(), (root / "b/part.step").read_bytes()
            )

    def test_polygon_holes(self):
        mask = np.ones((32, 32), bool)
        mask[5:10, 5:10] = False
        mask[18:26, 12:18] = False
        regions = g.polygons(mask, np.zeros(3), np.ones(3))
        self.assertEqual(len(regions[0]["holes"]), 2)
        sections23.validate(dict(schema=sections23.SCHEMA, levels_mm=[0, 1], layers=[regions]))

    def test_replay_checks_measurements(self):
        import json

        tri = scan.triangles(cq.Workplane().box(12, 16, 10).val())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, _ = recovery24.recovery23.recover(tri, root / "old")
            replay, _ = recovery24.replay(tri, root / "old", root / "new")
            self.assertEqual(result, replay)
            result["candidates"]["layers"]["iou"] = 0
            (root / "old/decision.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "changed baseline"):
                recovery24.replay(tri, root / "old", root / "changed")

    def test_failures_count_as_zero(self):
        rows = [
            dict(project="a", scores=dict(previous=None, combined=0.8, smooth=0.8)),
            dict(project="b", scores=dict(previous=None, combined=None, smooth=None)),
        ]
        report = b.summarize(rows)
        self.assertEqual(report["methods"]["combined"]["scored_mean"], 0.8)
        self.assertEqual(report["paired"]["mean"], 0.4)
        with self.assertRaises(ValueError):
            b.summarize(rows * 2)

    def test_xy_order(self):
        mask = np.zeros((32, 32), bool)
        mask[:10, 18:30] = True
        ring = g.polygons(mask, np.zeros(3), np.ones(3))[0]["outer"]
        x, y = np.mean(ring, axis=0)
        self.assertLess(x, 0)
        self.assertGreater(y, 0)

    def test_private_fit_preserves_shared_paths(self):
        import torch
        from cadbench import adapt24, unified22, unified24

        model = unified24.Model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        data = torch.randn(3, 2, 8, 18), torch.zeros(3, 8, 2, dtype=torch.long)
        adapt24.fit(model, data, data, steps=2)
        for k in unified22.Model().state_dict():
            self.assertTrue(torch.equal(before[k], model.state_dict()[k]))
        self.assertFalse(torch.equal(before["count.weight"], model.count.weight))
