"""Development streams only. Exercise the same private file boundary as an operator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data.private_io import read_unique
from formacad.eval import mixed_review
from formacad.inspect import reconstruct
from formacad.kernel import pedestal


class MixedReview(unittest.TestCase):
    def test_three_families_and_unsupported(self):
        for group in mixed_review.GROUPS:
            with (
                self.subTest(group=group),
                patch("torch.load", side_effect=AssertionError("weights")),
            ):
                result = mixed_review.evaluate((group, 1, 8230000))
                self.assertEqual(result["complete"], group != "unsupported")
                self.assertEqual(result["proposed"], group != "unsupported")

    def test_review_binding_and_atomic_failure(self):
        _, obs, request = mixed_review.example("pedestal", 0, 8230000)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            capture, change, reply = [root / name for name in ("capture.npz", "change", "reply")]
            np.savez(capture, **obs)
            change.write_text(json.dumps(request))
            reconstruct.run(capture, change, root / "first")
            folder = root / "first" / "review"
            self.assertFalse((folder / "source").exists())
            preview = read_unique(folder / "preview.json")
            self.assertFalse(preview["approved"])
            reply.write_text(
                json.dumps(dict(preview_sha256=preview["preview_sha256"], export_for_review=True))
            )
            change.write_text(json.dumps(dict(request, delta_mm=-request["delta_mm"])))
            with self.assertRaises(ValueError):
                reconstruct.run(capture, change, root / "stale", reply)
            change.write_text(json.dumps(request))
            with patch.object(pedestal, "export", side_effect=[{}, ValueError("bad reopen")]):
                with self.assertRaises(ValueError):
                    reconstruct.run(capture, change, root / "failed", reply)
            self.assertFalse((root / "failed" / "review").exists())
            obs["depth_mm"][0][obs["mask"][0]] += 0.001
            np.savez(capture, **obs)
            with self.assertRaisesRegex(ValueError, "current proposal"):
                reconstruct.run(capture, change, root / "stale", reply)

    def test_wrong_tier_missing_end_and_hidden_fields(self):
        target, obs, _ = mixed_review.example("pedestal", 0, 8230000)
        with self.assertRaises(ValueError):
            pedestal.check(
                dict(target, lower_height=target["lower_height"] + 1), pedestal.build(target)
            )
        req = dict(field="upper_diameter", delta_mm=1)
        with self.assertRaises(ValueError):
            reconstruct.preview(dict(obs, program=target), req)
        with self.assertRaises(ValueError):
            reconstruct.preview(obs, dict(req, delta_mm=True))
        obs["negative_mask"][2] = False
        obs["negative_depth_mm"][2] = 0
        with self.assertRaises(ValueError):
            reconstruct.preview(obs, req)

    def test_topology_and_placement_count(self):
        target, _, _ = mixed_review.example("compound", 0, 8230000)
        self.assertIsNone(mixed_review.errors(target, dict(target, groups={})))
        moved = dict(target, center=[x + 2 for x in target["center"]])
        self.assertAlmostEqual(mixed_review.errors(target, moved)["cz"], 2)

    def test_local_opening_and_unobservable_cavity(self):
        from formacad.eval.hidden_features import challenge

        result = challenge(0)
        self.assertTrue(result["solid"]["proposed"])
        self.assertEqual(result["sealed"], result["solid"])
        self.assertFalse(result["drilled"]["proposed"])
