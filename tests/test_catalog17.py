import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import catalog17 as c, multi17, organic16 as o
from cadbench.organic16_demo import fixture, pod


class Catalog(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def data(self, key, lobes=3, scale=1, split="train", deny=False):
        mesh = fixture(self.root, key, pod(lobes) * scale, split)
        if deny:
            mesh["rights"]["local_training"] = "deny"
        manifest = self.root / (key + ".jsonl")
        manifest.write_text(json.dumps(mesh) + "\n")
        dest = self.root / key
        o.build(manifest, dest, samples=64)
        return dest, manifest

    def test_joint_rebuild_alias_credit_and_evaluation(self):
        datasets = [self.data("a"), self.data("b", scale=2), self.data("c", 5)]
        weights = self.root / "fixture.pt"
        model = multi17.Encoder()
        torch.save(
            dict(schema="formacad.multi17.v1", vocab=model.vocab, model=model.state_dict()), weights
        )
        dest = self.root / "out"
        result = c.build(datasets, dest, weights)
        self.assertEqual((result["gallery"], result["aliases"]), (2, 1))
        self.assertEqual(result["uniform_random"], dict(recall_at_1=0.5, recall_at_5=1.0))
        for direction in ["points_to_views", "views_to_points"]:
            self.assertEqual(result[direction]["top5"], 2)
        first = json.loads((dest / "catalog.jsonl").read_text().splitlines()[0])
        alias = first["aliases"][0]["entry"]["provenance"]
        self.assertEqual(alias["asset_id"], "b")
        self.assertTrue(alias["creator_credit"])
        self.assertEqual(alias["rights"]["weight_release"], "unknown")

    def test_creator_crosses_independent_builds(self):
        datasets = [self.data("a"), self.data("b", 5, split="test")]
        with self.assertRaisesRegex(ValueError, "cross splits"):
            c.audit(datasets, self.root / "audit")

    def test_denied_duplicate_stops_collection(self):
        datasets = [self.data("a"), self.data("b", deny=True)]
        with self.assertRaisesRegex(ValueError, "conflicting permissions"):
            c.audit(datasets, self.root / "audit")

    def test_forged_fingerprint(self):
        root, m = self.data("a")
        index = root / "index.jsonl"
        row = json.loads(index.read_text())
        row["mesh"]["normalized_sha256"] = "0" * 64
        index.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "rebuild mismatch"):
            c.audit([(root, m)], self.root / "audit")

    def test_array_tamper(self):
        root, m = self.data("a")
        (root / "train/a.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "array digest"):
            c.audit([(root, m)], self.root / "audit")

    def test_ties_and_baseline(self):
        self.assertEqual(c.recall(np.eye(8))["top1"], 8)
        self.assertEqual(c.recall(np.ones((8, 8)))["top5"], 0)
        with self.assertRaises(ValueError):
            c.recall(np.array([[np.nan]]))
