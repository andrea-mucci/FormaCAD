import json
import unittest

import numpy as np

from cadbench import precision42 as fit, precision42_eval as study


class Precision42Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = dict(fit.m.organic28.design(5), through=1, bend=0.13, twist=-0.35)
        _, cls.obs = fit.m.organic28.sample(cls.recipe)

    def test_endpoint_and_diagonal_on_bore(self):
        r = self.recipe
        p = [r[k] for k in fit.wall.KEYS]
        floor = r["floor_fraction"]
        t = np.array([0, floor, 0.6, 1.0])
        center, poly = fit.wall.sections(
            fit.UNIT * r["bore_fraction"], fit.centers(3)[1], t, p, floor, inner=True
        )
        for i in (0, 1, 38, 39):
            uv = (poly[:, i] + poly[:, (i + 1) % 40]) / 2
            scale, index = fit.fractions(uv, t, 3, p, floor)
            np.testing.assert_allclose(scale, r["bore_fraction"], atol=1e-10)
            np.testing.assert_array_equal(index, np.ones(len(center), dtype=int))
        empty = np.empty(0)
        self.assertEqual(len(fit.fractions(empty, empty, 1, p, floor)[0]), 0)

    def test_cap_and_openings_under_jitter(self):
        x = fit.capture(study.perturb(self.obs, 1, 0.1))
        self.assertAlmostEqual(x["h"], self.recipe["height_mm"], delta=0.025)
        p = [self.recipe[k] for k in fit.wall.KEYS]
        choices = fit.openings(x, p, self.recipe["floor_fraction"])
        self.assertEqual(choices[0]["channels"], 3)
        self.assertGreater(choices[1]["cap_errors"], choices[0]["cap_errors"])

    def test_bad_registration_and_limited_coverage(self):
        for values in (
            dict(pitch_mm=np.nan),
            dict(center_mm=[0, 0]),
            dict(normals=np.ones((3, 3))),
            dict(mask=np.zeros_like(self.obs["mask"])),
        ):
            with self.assertRaises(ValueError):
                fit.capture(dict(self.obs, **values))
        with self.assertRaisesRegex(ValueError, "side coverage"):
            fit.wall.rays(np.zeros_like(self.obs["mask"]), self.obs["depth_mm"], [0, 0, 0], 1, 30)

    def test_plateau_fusion_requires_support_and_excludes_through_channels(self):
        r = dict(self.recipe, height_mm=50, floor_fraction=0.2)

        def evidence(count, z):
            return dict(floor_points=count, floor_points_z_mm=z, floor_rays=0, floor_rays_z_mm=None)

        obs = [evidence(50, 10.1), evidence(2, 10.2), evidence(500, 11.5)]
        self.assertEqual(fit.fuse_floor(r, obs, 0.1), (r, 0))
        obs[1] = evidence(3, 10.2)
        self.assertEqual(fit.fuse_floor(r, obs, 0.0), (r, 0))
        result, n = fit.fuse_floor(r, obs, 0.1)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(result["floor_fraction"] * 50, 10.1)

    def test_ambiguity_requests_measurement_and_retains_both_layouts(self):
        audit = study.ambiguity()
        self.assertTrue(audit["review_required"])
        self.assertTrue(audit["private"])
        self.assertEqual(audit["redistribution"], "deny")
        self.assertEqual(len(audit["candidates"]), 9)
        self.assertTrue(any("section" in q for q in audit["questions"]))
        json.dumps(audit, allow_nan=False)

    def test_wrong_discrete_seed_can_change_and_no_input_is_mutated(self):
        draft = fit.m.organic28.design(0)
        old = draft.copy()
        result, audit = fit.refine(self.obs, draft)
        self.assertEqual(old, draft)
        self.assertEqual(result, audit["candidates"][0]["recipe"])
        for k in ("channels", "through", "lobes"):
            self.assertEqual(result[k], self.recipe[k])
        for k in fit.wall.KEYS:
            self.assertAlmostEqual(result[k], self.recipe[k], delta=0.001)
