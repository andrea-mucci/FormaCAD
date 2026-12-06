import unittest
from unittest.mock import Mock

import numpy as np

from formacad.eval import height, report


class HeightStudy(unittest.TestCase):
    def test_masked_pool_preserves_offsets_and_does_not_mutate_inputs(self):
        obs = {}
        for prefix, offset in (("", 17), ("negative_", -13)):
            mask = np.zeros((3, 64, 64), bool)
            mask[:, 0, [0, 2, 8]] = True
            depth = np.zeros(mask.shape)
            depth[:, 0, [0, 2, 8]] = np.array([1, 3, 9]) + offset
            obs[prefix + "mask"] = mask
            obs[prefix + "depth_mm"] = depth
        pooled = height.pooled_caps(obs)
        for prefix, offset in (("", 17), ("negative_", -13)):
            changed = pooled[prefix + "depth_mm"]
            old = obs[prefix + "depth_mm"]
            np.testing.assert_array_equal(changed[:2], old[:2])
            np.testing.assert_array_equal(changed[2, 0, [0, 2, 8]], np.array([2, 2, 9]) + offset)
            self.assertEqual(changed[2, 0, 1], 0)
            self.assertEqual(old[2, 0, 0], 1 + offset)

    def test_count_failures_and_pair_designs_only(self):
        def case(second):
            row = {key: [10.0] for key in (*report.RUNGS, *height.EXTRAS)}
            row.update(network=[10.5, second], network_solver=[None, None])
            return dict(truth=10.0, arms=dict.fromkeys(height.ARMS, row))

        summary = height.summarize([case(None), case(11.5)])
        rows = summary["arms"]["front"]
        self.assertEqual(
            rows["network"],
            dict(
                attempts=4,
                measured=3,
                passed=2,
                mae=2.5 / 3,
                paired_designs=1,
                minus_box=[1.0, 1.0, 1.0],
            ),
        )
        self.assertIsNone(rows["network_solver"]["mae"])
        self.assertIsNone(rows["network_solver"]["minus_box"])
        self.assertEqual(len(height.render(summary).splitlines()), 8)
        broken = case(None)
        broken["arms"]["front"]["network"].pop()
        with self.assertRaises(ValueError):
            height.summarize([broken])

    def test_detects_changed_height_attribution(self):
        obs = dict(
            center_mm=np.zeros(3),
            pitch_mm=np.asarray(1.0),
            mask=np.ones((3, 64, 64), bool),
            negative_mask=np.ones((3, 64, 64), bool),
            depth_mm=np.full((3, 64, 64), 12.0),
            negative_depth_mm=np.full((3, 64, 64), 2.0),
            points_mm=np.arange(36).reshape(-1, 3),
        )
        controls = Mock()
        row = dict.fromkeys(report.RUNGS, dict(height=10.0))
        controls.predict.return_value = [row, dict(row)]
        self.assertEqual(height.estimates(obs, controls, [])["network"], [10.0, 10.0])
        row["network"] = dict(height=11.0)
        with self.assertRaisesRegex(ValueError, "attribution"):
            height.estimates(obs, controls, [])
