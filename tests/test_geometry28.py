import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cadquery as cq

import numpy as np

from cadbench import geometry28 as g


class Geometry(unittest.TestCase):
    def test_curved_through_opening_and_replay(self):
        z, x, y = np.indices((64,) * 3) - 31.5
        r = np.hypot(x, y)
        prob = ((r < 24 + 2 * np.cos(z / 12)) & (r > 9)).astype(float)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report, meshes = g.generate(
                prob, [4, 2, 1], [64, 64, 48], {}, {}, None, root, timeout=None
            )
            json.dumps(report)
            self.assertEqual(report["candidate"], "curved", report)
            self.assertEqual(report["genus"], dict(curved=1))
            self.assertEqual(report["tunnel_votes"], [1] * 5)
            self.assertIn("curved", meshes)
            recipe = json.loads((root / "curved/recipe.json").read_text())
            self.assertEqual(recipe["schema"], g.loft26.SCHEMA)
            self.assertEqual(recipe["expected_genus"], 1)
            self.assertEqual(recipe["mesh_policy"], g.loft26.RETRY_POLICY)
            checks = json.loads((root / "curved/checks.json").read_text())
            self.assertIn(checks["tessellation"], ("relative", "absolute"))
            self.assertTrue((root / "curved/part.step").exists())

    def test_absolute_retry_is_opt_in_and_checks_the_mesh(self):
        loft = g.loft26
        shape = cq.Workplane("XY").box(2, 3, 4).val()
        with patch.object(loft, "tessellate", side_effect=loft.MeshError("unpaired edges")):
            with self.assertRaises(loft.MeshError):
                loft.replay_mesh(shape, {})
            mesh, mode = loft.replay_mesh(shape, dict(mesh_policy=loft.RETRY_POLICY))
        self.assertEqual(mode, "absolute")
        self.assertAlmostEqual(loft.spline25.measured(mesh), 24)
        with self.assertRaises(loft.MeshError):
            loft.checked_mesh(mesh[0], np.array([[0, 1, 2]]))

    def test_sealed_void_refused(self):
        prob = np.ones((64,) * 3)
        prob[22:42, 22:42, 22:42] = 0
        with tempfile.TemporaryDirectory() as tmp:
            report, meshes = g.generate(prob, [0] * 3, [1] * 3, {}, {}, None, tmp)
            self.assertFalse(meshes)
            self.assertEqual(report["action"], "ask")
            self.assertIn("sealed cavity", report["rejections"][0])
            self.assertFalse((Path(tmp) / "curved").exists())

    def test_local_child_layout(self):
        ids = np.array([np.ravel_multi_index((5, 7, 9), (64,) * 3)])
        values = np.zeros((1, 2, 2, 2))
        values[:, :, :, 1] = 1
        delta = g.residuals((ids, values))
        self.assertEqual(np.count_nonzero(delta), 4)
        base = np.full((64, 64), 0.5)
        field = g.profile(base, base >= 0.5, delta[5])
        self.assertLess(field[14, 18], 0.5)
        self.assertGreater(field[14, 19], 0.5)
        with self.assertRaisesRegex(ValueError, "child"):
            g.residuals((ids.repeat(2), values.repeat(2, axis=0)))

    def test_section_local_fallback(self):
        mask = np.ones((16, 16), bool)
        offsets = np.zeros((16, 16, 2, 2))
        offsets[8, 8] = [[-0.5, 0.5], [-0.5, 0.5]]
        for value, expected in ((0.95, "native"), (0.62, "damped"), (0.51, "parent_sign")):
            with self.subTest(value=value):
                layer, mode = g.section(
                    np.full(mask.shape, value), mask, offsets, [0] * 3, [16] * 3
                )
                self.assertEqual(mode, expected)
                self.assertEqual(len(layer), 1)
                self.assertEqual(layer[0]["holes"], [])

    def test_shifted_opening_loses_protection(self):
        solid = np.ones((64,) * 3, bool)
        solid[:, 12:24, 12:24] = False
        protected = g.probes(solid)
        self.assertTrue(protected)
        self.assertTrue(all(g.retained(solid, protected)))
        self.assertFalse(all(g.retained(np.roll(solid, 22, axis=1), protected)))

    def test_guard_beats_high_score(self):
        prior = dict(score=0.8, overlap=0.8, tunnel_support=0.4, retained=[True, False])
        alt = dict(score=0.9, overlap=0.9, tunnel_support=1, retained=[False, True])
        metrics = dict(fine=prior, curved=alt)
        genus = dict(fine=0, curved=1)
        self.assertEqual(g.choose(metrics, genus, "fine"), "fine")
        alt.update(retained=[True, True], tunnel_support=0.8)
        self.assertEqual(g.choose(metrics, genus, "fine"), "fine")
        alt.update(tunnel_support=1)
        self.assertEqual(g.choose(metrics, genus, "fine"), "curved")
        self.assertEqual(g.choose({}, genus, "fine"), "fine")
