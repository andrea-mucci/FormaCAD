import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import reconstruct42 as r, reconstruct42_eval as e, surface42 as surface


class ReconstructionTests(unittest.TestCase):
    def test_invert_spline_frame_and_known_endpoints(self):
        v = [33, 0.7, -0.2, 0.15, 0.08, 0.9]
        t = np.linspace(0, 1, 9)
        point = 0.3 - 0.13j
        uv = surface.p.wall.xy(point, t, v)
        np.testing.assert_allclose(surface.local(uv, t, v), point, atol=1e-12)
        d, ids = surface.distance(uv, t, 1, v, None)
        np.testing.assert_allclose(d, abs(point))
        self.assertFalse(ids.any())

    def test_unobserved_floor_and_competing_layout_require_review(self):
        recipe = dict(r.c.audit.organic28.design(0), through=0)
        _, obs = r.c.audit.organic28.sample(recipe)
        v = np.array([recipe[k] for k in surface.p.wall.KEYS])
        evidence = [dict(open_rays=0, deep_points=0, floor_samples=0, floor_z_mm=None)]
        with (
            patch.object(surface, "envelope", return_value=(v, 4, dict(uncertain=False))),
            patch.object(surface, "interior", return_value=(0.15, None, evidence, 9)),
            patch.object(
                surface.p,
                "openings",
                return_value=[dict(channels=1, cap_errors=0), dict(channels=2, cap_errors=9)],
            ),
        ):
            _, fit = surface.refine(obs, recipe)
        self.assertTrue(fit["floor_placeholder"])
        self.assertTrue(fit["questions"])
        self.assertFalse(fit["floor_from_facets"])

    def test_measured_locks_are_rechecked_on_reopened_geometry(self):
        recipe = dict(r.c.audit.organic28.design(0), through=0)
        locks = dict(values_mm=dict(height=50.0, floor_z=10.0), tolerance_mm=0.001)
        revised = r.constrain(recipe, locks)
        with tempfile.TemporaryDirectory() as tmp:
            geometry = r.export(revised, Path(tmp) / "part.step")
        self.assertTrue(geometry["transfer_ok"])
        errors = r.lock_errors(geometry["measured"], locks)
        self.assertAlmostEqual(errors["floor_z"][0], 0, places=5)
        with self.assertRaises(ValueError):
            r.lock_errors(geometry["measured"], dict(locks, values_mm=dict(height=50.01)))
        with self.assertRaises(ValueError):
            r.constrain(dict(recipe, through=1), locks)

    def test_hold_decisions_and_failed_attempts(self):
        g = dict(transfer_ok=True, channels=[])
        self.assertEqual(r.screen(g, [])["status"], "review")
        self.assertEqual(r.screen(g, ["confirm"])["status"], "ask")
        self.assertFalse(r.screen(dict(transfer_ok=False), [])["retained"])
        spec = dict(
            guard_mm=0, channels=[dict(top=dict(x=[1, 2]), end="floor", terminal=dict(z=[3, 4]))]
        )
        self.assertEqual(r.screen(g, [], channels=spec)["status"], "drawing_hold")
        a = e.aggregate([dict(error="failed")])
        self.assertEqual((a["attempts"], a["transferred"], sum(a["joint"].values())), (1, 0, 0))
        self.assertTrue(
            r.questions(
                dict(channels=2, through=1), dict(section_counts=[2, 0]), dict(questions=[])
            )
        )

    def test_held_export_is_removed_and_null_drawing_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, obs, drawing = [root / k for k in ("weights", "obs", "drawing")]
            for path in (weights, obs, drawing):
                path.write_text("null")
            with self.assertRaises(ValueError):
                r.run(weights, obs, root / "bad", "smooth", drawing=drawing)
            recipe = dict(channels=1, through=1)

            def export(_, path):
                path.write_text("temporary")
                return dict(transfer_ok=True)

            class Net:
                arm = "feedback"

            proposal = (recipe, dict(section_counts=[1, 1]), dict(questions=["confirm"]))
            with (
                patch.object(r.s, "load", return_value=Net()),
                patch.object(r, "read_capture"),
                patch.object(r, "propose", return_value=proposal),
                patch.object(r, "export", side_effect=export),
            ):
                result = r.run(weights, obs, root / "held", "smooth")
                self.assertFalse(result["retained"])
                self.assertEqual([p.name for p in (root / "held").iterdir()], ["review.json"])
                report = json.loads((root / "held/review.json").read_text())
                self.assertTrue(report["review_required"])
                self.assertEqual(report["status"], "ask")
