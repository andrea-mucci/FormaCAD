import unittest

from formacad.cli import review_edit
from formacad.eval import spatial_edit
from formacad.inspect import spatial_target


class SpatialEdit(unittest.TestCase):
    def test_unique_permutation_and_refusals(self):
        expected = [("a", [0, 0], 0), ("b", [0, 4], 1)]
        associate = spatial_target.associate
        self.assertEqual(associate(expected, [[0, 4], [0, 0]], [1, 0], [0, 0]), ([1, 0], 1))
        for points, labels, target in (
            ([[0, 4]], [1], [0, 4]),
            ([[0, 0], [0, 4]], [1, 0], [0, 4]),
            ([[0, 0], [0, 2]], [0, 1], [0, 0]),
            ([[0, 0], [0, 1]], [0, 0], [0, 0]),
            ([[0, 0], [0, 4]], [0, 1], [0, 2]),
            ([[0, 0], [0, 4]], [0, 1], [9, 9]),
        ):
            with self.assertRaises(ValueError):
                associate(expected, points, labels, target)

    def test_linked_scope_and_camera_binding(self):
        program = spatial_edit.fixture("compound", 0)
        obs = spatial_edit.capture(program, 4771000)
        request, expected = spatial_edit.intent(program, 0)
        propose = review_edit.spatial_proposal
        first = propose(program, request, obs)
        self.assertEqual(first["proposed"], expected)
        self.assertEqual(len(first["spatial"]["affected_world_xy_mm"]), 2)
        self.assertFalse(first["approved"])
        for patch in (
            dict(affected_cuts=1),
            dict(affected_cuts=True),
            dict(frame="local"),
            dict(target_xy_mm=[float("nan"), 0]),
            dict(dimension="height"),
        ):
            with self.assertRaises(ValueError):
                propose(program, dict(request, **patch), obs)
        for changed in (
            dict(program, height=program["height"] + 3),
            dict(program, center=[*program["center"][:2], program["center"][2] + 8]),
        ):
            with self.assertRaises(ValueError):
                propose(changed, request, obs)
        # Different side measurements leave cap detections unchanged but invalidate review.
        obs["depth_mm"][0][obs["mask"][0]] += 0.1
        second = propose(program, request, obs)
        self.assertEqual(second["proposed"], expected)
        with self.assertRaises(ValueError):
            review_edit.check_reply(
                second, dict(export_for_review=True, preview_sha256=first["preview_sha256"])
            )

    def test_two_turn_replay_and_wrong_coordinate(self):
        result = spatial_edit.run(2)
        for row in result.values():
            self.assertEqual(row["complete"], 2)
            self.assertEqual(row["reopened"], 4)
            self.assertEqual(row["stale_blocked"], 2)
            self.assertEqual(row["errors"], 0)
        self.assertEqual(result["compound"]["wrong_coordinate_preview"], 1)
        self.assertEqual(result["compound"]["changed_target_blocked"], 1)
