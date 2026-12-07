import unittest
from unittest.mock import patch
from copy import deepcopy

import numpy as np

from formacad.cli import review_edit
from formacad.eval import dimension_screen, spatial_edit
from formacad.inspect import cut_dimensions


class CutDimensionScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = spatial_edit.fixture("compound", 0)
        cls.obs = spatial_edit.capture(cls.program, 4771000)
        cls.request, _ = spatial_edit.intent(cls.program, 0)

    def test_policy_screen_uses_only_requested_camera_action(self):
        views = [object(), object(), object()]
        with (
            patch.object(dimension_screen.recapture, "load", return_value=(self.program, views)),
            patch("formacad.models.view_request.evidence", return_value="signal") as evidence,
            patch("formacad.models.view_request.decide", side_effect=[0, 1, 2]) as decide,
        ):
            for expected in views:
                _, arms = dimension_screen.observations(None, 0, True, ("net", {"threshold": 0.4}))
                evidence.assert_called_with(views[0])
                decide.assert_called_with("signal", "net", 0.4)
                self.assertEqual(arms, {"requested": expected})

    def test_preview_binds_all_occurrences_and_refuses_historical_confirmation(self):
        current = review_edit.spatial_proposal(self.program, self.request, self.obs)
        old = review_edit.spatial_proposal(self.program, self.request, self.obs, legacy=True)
        self.assertEqual(current["schema"], "formacad.spatial-review.v2")
        self.assertNotIn("dimension_screen", old["spatial"])
        self.assertEqual(len(current["spatial"]["matches"]), 3)
        self.assertFalse(current["approved"])
        self.assertFalse(current["spatial"]["dimensions_verified"])
        for match in current["spatial"]["matches"]:
            fields = (
                {"diameter"}
                if match["through"]
                else {"diameter", "depth", "counterbore.diameter", "counterbore.depth"}
            )
            self.assertEqual(set(match["measured_mm"]), fields)
        with self.assertRaises(ValueError):
            review_edit.check_reply(
                current, dict(export_for_review=True, preview_sha256=old["preview_sha256"])
            )

    def test_stale_other_pilot_and_floor_or_shoulder_are_blocked(self):
        for group, field, value in (
            ("single", "diameter", 7),
            ("pair", "depth", 11),
            ("pair", "counterbore", dict(diameter=11, depth=3)),
            ("pair", "counterbore", dict(diameter=13, depth=2)),
        ):
            stale = deepcopy(self.program)
            stale["groups"][group][field] = value
            review_edit.spatial_proposal(stale, self.request, self.obs, legacy=True)
            with self.assertRaisesRegex(ValueError, "cut dimension disagreement"):
                review_edit.spatial_proposal(stale, self.request, self.obs)

    def test_sparse_floor_missing_dimensions_and_one_sided_arc_fail_closed(self):
        with self.assertRaises(ValueError):
            cut_dimensions.levels(np.array([1.0, 1.1, 1.0]), 1)
        matches = [dict(group="single", through=True, counterbore=False)]
        with self.assertRaises(ValueError):
            cut_dimensions.screen(self.program, matches, [{}])
        xy = np.indices((32, 32)).transpose(1, 2, 0) - 16
        visible = xy[:, :, 0] > 0
        disk = np.linalg.norm(xy, axis=-1) < 7
        with self.assertRaises(ValueError):
            cut_dimensions.diameter(xy, visible & disk, visible & ~disk, 1.0)
