import unittest

import numpy as np

from formacad.data import opposing
from formacad.kernel import axial_program


class OpposingViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = dict(
            solid="box",
            through=False,
            width=62,
            length=49,
            height=31,
            diameter=22,
            depth=8,
            center=[-13.0, 17.0, -41.0],
        )
        cls.front, cls.both = opposing.capture(cls.program, 77)

    def test_paired_replay_and_no_surface_side_channel(self):
        for key in ("center_mm", "pitch_mm", "depth_mm", "mask"):
            np.testing.assert_array_equal(self.front[key], self.both[key])
        for obs, replay in zip(
            (self.front, self.both), opposing.capture(self.program, 77), strict=True
        ):
            clean = opposing.from_views(dict(obs, points_mm=None, normals=None, target=True), 77)
            self.assertEqual(clean.keys(), obs.keys())
            for key in obs:
                np.testing.assert_array_equal(clean[key], obs[key])
                np.testing.assert_array_equal(replay[key], obs[key])
            np.testing.assert_allclose(np.linalg.norm(clean["normals"], axis=1), 1)

    def test_registration_shift_changes_only_rear_images(self):
        from formacad.kernel.section_loft import tessellate

        triangles = tessellate(axial_program.build(self.program))
        same = opposing.capture_triangles(triangles, 71)[1]
        shifted = opposing.capture_triangles(triangles, 71, rear_registration_error=True)[1]
        for key in ("mask", "depth_mm", "pitch_mm", "center_mm"):
            np.testing.assert_array_equal(same[key], shifted[key])
        self.assertFalse(np.array_equal(same["negative_depth_mm"], shifted["negative_depth_mm"]))

    def test_rear_coordinates_and_outward_normals(self):
        obs = self.both
        center = obs["center_mm"]
        depth = obs["negative_depth_mm"]
        mask = obs["negative_mask"]
        for axis, span in enumerate([62, 49, 31]):
            low = self.program["center"][axis] - span / 2
            self.assertAlmostEqual(
                center[axis] + np.median(depth[axis][mask[axis]]), low, delta=0.6
            )
            selected = obs["normals"][256:, axis] < -0.8
            self.assertGreater(selected.sum(), 5)
            xyz = obs["points_mm"][256:][selected]
            self.assertAlmostEqual(np.median(xyz[:, axis]), low, delta=0.6)
            col, row = (
                np.rint(
                    ((xyz - center) / obs["pitch_mm"] + 31.5)[:, [(axis + 1) % 3, (axis + 2) % 3]]
                )
                .astype(int)
                .T
            )
            # At least the face interior must match actual measured rear hits.
            matches = mask[axis, row, col] & np.isclose(
                depth[axis, row, col], xyz[:, axis] - center[axis]
            )
            self.assertGreater(matches.mean(), 0.8)

    def test_translated_measurements(self):
        shift = np.array([13, -8, 125])
        for obs in (self.front, self.both):
            spans, center = opposing.measure(obs)
            moved = dict(obs, center_mm=obs["center_mm"] + shift, points_mm=None, normals=None)
            size, midpoint = opposing.measure(moved)
            np.testing.assert_allclose(size, spans)
            np.testing.assert_allclose(midpoint, center + shift)
        for program in (
            self.program,
            axial_program.edit(self.program, solid="cylinder", length=62, through=True, depth=31),
        ):
            _, both = opposing.capture(program, 77)
            spans, center = opposing.measure(both)
            np.testing.assert_allclose(spans, [62, program["length"], 31], atol=0.5)
            np.testing.assert_allclose(center, program["center"], atol=0.65)

    def test_rear_hits_drive_bounds(self):
        obs = self.both
        rear = obs["negative_depth_mm"].copy()
        rear[2, obs["negative_mask"][2]] -= 2.0
        spans, center = opposing.measure(obs)
        larger, moved = opposing.measure(dict(obs, negative_depth_mm=rear))
        np.testing.assert_allclose(larger - spans, [0, 0, 2])
        np.testing.assert_allclose(moved - center, [0, 0, -1])

    def test_reject_missing_or_malformed_rays(self):
        for change in (
            dict(negative_mask=self.front["mask"]),
            dict(pitch_mm=0.0),
            dict(mask=self.front["mask"].astype(int)),
            dict(center_mm=[0, 0, np.inf]),
            dict(depth_mm=np.full((3, 64, 64), np.nan)),
        ):
            with self.assertRaises(ValueError):
                opposing.measure(dict(self.front, **change))
