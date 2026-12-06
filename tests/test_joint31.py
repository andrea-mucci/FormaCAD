import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import joint30, joint31, organic28


class Joint31(unittest.TestCase):
    def test_wide_load_and_legacy_grid(self):
        self.assertEqual(set(joint30.SIZES), {"small", "scaled"})
        net = joint30.Joint("wide")
        count = sum(p.numel() for p in net.parameters())
        self.assertTrue(3_000_000 < count < 3_500_000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights"
            torch.save(
                dict(
                    schema=joint30.SCHEMA,
                    size=net.size,
                    vocab=joint30.m.VOCAB,
                    actions=joint30.m.ACTIONS,
                    weights=net.state_dict(),
                    temperature=1.0,
                    threshold=0.8,
                ),
                path,
            )
            model, _, _ = joint30.load(path)
            self.assertFalse(model.training)

    def test_evidence_and_missing_samples(self):
        r = dict(organic28.design(4), channels=2, through=1, bore_fraction=0.2)
        _, obs = organic28.sample(r)
        draft = dict(r, channels=1, through=0)
        fixed, status = joint31.channels(draft, obs)
        self.assertEqual(status, "supported")
        self.assertEqual((fixed["channels"], fixed["through"]), (2, 1))
        self.assertEqual(draft["channels"], 1)
        with self.assertRaises(ValueError):
            joint31.channels(draft, dict(obs, normals=obs["normals"] * np.nan))
        empty = dict(points_mm=np.empty((0, 3)), normals=np.empty((0, 3)))
        self.assertIs(joint31.channels(draft, empty)[0], draft)
        # Remove evidence near the open end. The checker must keep the incumbent.
        keep = obs["points_mm"][:, 2] / r["height_mm"] > 0.05
        sparse = {k: obs[k][keep] for k in ("points_mm", "normals")}
        self.assertIs(joint31.channels(draft, sparse)[0], draft)

    def test_registered_reconstruction_gate(self):
        _, obs = organic28.sample(organic28.design(4))
        net = joint30.Joint("small").eval()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "draft"
            with self.assertRaisesRegex(ValueError, "require --refine"):
                joint30.reconstruct(net, obs, output, check_channels=True)
            self.assertFalse(output.exists())
            result = joint30.reconstruct(net, obs, output, refine=True, check_channels=True)
            self.assertIn("channel_evidence", result)
            self.assertTrue(result["review_required"])

    def test_followup_guards(self):
        r = dict(organic28.design(2), through=3)
        old = dict(
            status="proposal",
            before=joint31.digest(dict(r, through=2)),
            after=joint31.digest(r),
            previous_through=2,
        )
        for text, recipe, history in [
            ("one more", r, old),
            ("undo", r, None),
            ("undo", dict(r, height_mm=40), old),
            ("undo", r, dict(old, previous_through=1)),
        ]:
            self.assertEqual(joint31.followup(text, recipe, history)["status"], "ask")
        self.assertIsNone(joint31.followup("open all channels", r, old))

    def test_reviewed_sequence(self):
        r = organic28.design(2)
        meta, obs = organic28.sample(r)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "record.json").write_text(json.dumps(dict(recipe=r, mesh=meta)))
            np.savez(root / "observations.npz", **obs)
            with patch.object(
                joint30, "predict", return_value=dict(status="proposal", predicted_through=1)
            ):
                joint31.edit(None, root, "open one blind well", root / "first")
            second = joint31.edit(None, root / "first", "Another one!", root / "second")
            self.assertEqual(second["predicted_through"], 2)
            undo = joint31.edit(None, root / "second", "undo that", root / "third")
            self.assertEqual(undo["predicted_through"], 1)
            first = json.loads((root / "first/record.json").read_text())
            third = json.loads((root / "third/record.json").read_text())
            self.assertEqual(first, third)
