from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import occlusion, opposing, recapture
from formacad.eval import occlusion as study


class Occlusion(unittest.TestCase):
    def test_frozen_confirmation_and_balanced_missing_regions(self):
        self.assertEqual(occlusion.panel(), occlusion.PANEL)
        for bad in (-1, True, occlusion.COUNT):
            with self.assertRaises(ValueError):
                occlusion.recipe(bad)
        masks = np.stack([occlusion.outages(i) for i in range(occlusion.COUNT)])
        np.testing.assert_array_equal(np.bincount(masks.any(axis=(2, 3)).sum(axis=1)), [48, 96, 48])

    def test_one_image_changes_and_persistent_holes_are_paired(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = 12
            occlusion.write((root, index))
            target, arms = occlusion.load(root, index)
            self.assertEqual(target, occlusion.recipe(index))
            initial = arms["clear"][0]
            self.assertEqual(set(initial), set(opposing.CAMERA_FIELDS))
            for side, prefix in enumerate(recapture.VIEWS):
                missing = occlusion.outages(index)[side]
                self.assertFalse(initial[prefix + "mask"][2, missing].any())
                for fresh, blocked in (("clear", "persistent"), ("motion", "both")):
                    repeat = arms[fresh][side + 1]
                    self.assertTrue(repeat[prefix + "mask"][2, missing].any())
                    for field in initial:
                        if field in (prefix + "mask", prefix + "depth_mm"):
                            np.testing.assert_array_equal(initial[field][:2], repeat[field][:2])
                            expected = repeat[field].copy()
                            expected[2, missing] = 0
                        else:
                            np.testing.assert_array_equal(initial[field], repeat[field])
                            expected = initial[field]
                        np.testing.assert_array_equal(arms[blocked][side + 1][field], expected)
                self.assertFalse(
                    np.array_equal(
                        arms["clear"][side + 1][prefix + "mask"],
                        arms["motion"][side + 1][prefix + "mask"],
                    )
                )

    def test_patch_recognizes_isolated_outage_without_empty_scanline_at_matched_cost(self):
        front = np.ones((3, 64, 64), bool)
        initial = [dict(mask=front.copy(), negative_mask=front.copy()) for _ in range(3)]
        initial[1]["negative_mask"][2, 22:32, 22:32] = False
        self.assertTrue(initial[1]["negative_mask"][2].any(axis=1).all())
        self.assertEqual(study.patch_signal(initial[1])[0], 2)
        with (
            patch.object(study.view_request, "evidence", return_value=(1, 0, None)),
            patch.object(study.view_request, "decide", side_effect=[1, 0, 0]),
        ):
            choices = study.policies(initial, None, 0)
        self.assertEqual(choices["patch"], [0, 2, 0])
        self.assertEqual(choices["upper_first"], [1, 0, 0])
        self.assertEqual(choices["learned"], [1, 0, 0])
        self.assertEqual(choices["initial"], [0, 0, 0])

    def test_confirmation_and_fixture_motion_share_no_normalized_profiles(self):
        from formacad.data.compound_examples import identity
        from formacad.eval import fixture_motion

        current = {identity(occlusion.recipe(i)) for i in range(occlusion.COUNT)}
        self.assertTrue(current.isdisjoint(map(identity, fixture_motion.panel())))
