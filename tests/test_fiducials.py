import hashlib
import json
import unittest
from unittest.mock import Mock, patch

from formacad.cli import request_view

import numpy as np

from formacad.data.opposing import camera_digest
from formacad.eval import fixture_motion
from formacad.inspect import fiducials


class FixtureScreen(unittest.TestCase):
    def setUp(self):
        mask = np.ones((3, 64, 64), bool)
        self.first = dict(
            center_mm=np.array([100.0, -50.0, 35.0]),
            pitch_mm=np.array(1.0),
            mask=mask,
            negative_mask=mask,
            depth_mm=mask.astype(float),
            negative_depth_mm=-mask.astype(float),
        )
        self.second = dict(self.first, depth_mm=self.first["depth_mm"].copy())
        self.second["depth_mm"][2] += 0.1
        self.points = 50 * fiducials.CORNERS + self.first["center_mm"]
        self.record = dict(
            schema=fiducials.SCHEMA,
            initial_sha256=camera_digest(self.first),
            replacement_sha256=camera_digest(self.second),
            **{key: self.points.tolist() for key in fiducials.FIELDS},
        )

    def check(self, **changes):
        return fiducials.screen(self.first, self.second, 1, dict(self.record, **changes))

    def test_review_requires_both_absolute_and_relative_evidence(self):
        self.assertEqual(
            fiducials.screen(self.first, self.second, 1)["decision"], "obtain_fixture_readings"
        )
        good = self.check()
        self.assertEqual(good["decision"], "review")
        self.assertFalse(good["approved"])
        shifted = (self.points + [0.5, 0, 0]).tolist()
        common = self.check(initial_mm=shifted, replacement_mm=shifted)
        self.assertEqual(common["fixture"]["between_captures_mm"], 0)
        self.assertEqual(common["decision"], "repeat_or_realign")
        opposite = self.check(
            initial_mm=(self.points + [0.2, 0, 0]).tolist(),
            replacement_mm=(self.points - [0.2, 0, 0]).tolist(),
        )
        self.assertEqual(opposite["decision"], "repeat_or_realign")
        self.assertEqual(self.check(replacement_mm=shifted[::-1])["decision"], "repeat_or_realign")

    def test_reject_malformed_unsupported_and_stale(self):
        for changes in (
            dict(schema="old"),
            dict(extra=True),
            dict(replacement_sha256=camera_digest(self.first)),
            dict(initial_mm=self.points[:-1].tolist()),
            dict(initial_mm=[[True, 2, 3]] * 8),
            dict(initial_mm=[[1, 2, float("nan")]] * 8),
            dict(survey_mm=(self.points * [1, 1, 0]).tolist()),
            dict(survey_mm=(self.points + 100).tolist()),
        ):
            with self.assertRaises(ValueError):
                self.check(**changes)

    def test_cli_uses_fixture_only_for_requested_replacement(self):
        digest = Mock()
        with (
            patch.object(
                request_view.view_request, "restore", return_value=(None, {"threshold": 0.5})
            ),
            patch.object(request_view.view_request, "evidence", return_value=None),
            patch.object(request_view.view_request, "decide", return_value=1),
        ):

            def recommend(replacement, fixture):
                return request_view.recommend(self.first, None, digest, replacement, fixture)

            self.assertEqual(recommend(self.second, None)["decision"], "obtain_fixture_readings")
            self.assertEqual(recommend(self.second, self.record)["decision"], "review")
            with self.assertRaises(ValueError):
                recommend(None, self.record)

    def test_good_markers_cannot_override_bad_image(self):
        self.second["depth_mm"][2] += 1
        result = self.check(replacement_sha256=camera_digest(self.second))
        self.assertEqual(result["fixture"]["status"], "consistent")
        self.assertEqual(result["decision"], "repeat_or_realign")

    def test_frozen_both_directions(self):
        panel = fixture_motion.panel()
        self.assertEqual(
            hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
            fixture_motion.FROZEN,
        )
        for i in (0, 4):
            outcomes = fixture_motion.trial(panel[i], i)
            self.assertEqual(outcomes["common_shift"][1:], [True, False, False])
            self.assertFalse(outcomes["yaw"][-1])
            self.assertTrue(outcomes["slip"][2])
