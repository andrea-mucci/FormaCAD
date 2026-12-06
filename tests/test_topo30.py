import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cadbench import field29, organic16, topo30, topo30_train, topo30_eval


class LearnedTopology(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((10,) * 3, bool)
        self.mask[1:8, 1:8, 1:8] = True
        self.mask[4, 4, 4] = False
        self.mask[9, 9, 9] = True
        self.prob = self.mask.astype(np.float32)
        self.ids = np.array([444])
        self.children = np.full((1, 2, 2, 2), 0.8, np.float32)

    def test_clean_fragment_and_bubble_keep_tunnel(self):
        self.mask[1:8, 2, 2] = False
        self.assertEqual(field29.signature(self.mask), [2, 1, 1])
        fixed = topo30.clean(self.mask)
        self.assertEqual(field29.signature(fixed), [1, 1, 0])
        self.assertFalse(fixed[4, 2, 2])
        self.assertTrue(fixed[4, 4, 4])

    def test_identity_matches_gen29_and_replacement_changes_topology(self):
        old, _ = field29.refine(self.prob, self.ids, self.children)
        same, _ = topo30.refine(self.prob, self.ids, self.children, self.mask)
        np.testing.assert_array_equal(old, same)
        scores, info = topo30.refine(self.prob, self.ids, self.children, topo30.clean(self.mask))
        self.assertEqual(info["topology"], [1, 0, 0])
        self.assertEqual(field29.signature(scores >= 0.5), info["topology"])
        self.assertEqual(info["original_topology"], [2, 0, 1])
        self.assertEqual(info["parent_changes"], 2)

    def test_identity_wins_ties_and_invalid_inputs_fail(self):
        ranker = topo30.Ranker()
        for p in ranker.parameters():
            p.data.zero_()
        self.assertEqual(topo30.choose(ranker, self.prob)[0], "original")
        for bad in [self.prob * np.nan, self.prob * 0, self.prob * 2, self.prob[1:]]:
            with self.assertRaises(ValueError):
                topo30.choose(ranker, bad)

    def test_training_split_binding_and_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / "field"
            weights.write_bytes(b"field")
            manifest = dict(split="train", weights=organic16.digest(weights.read_bytes()), count=1)
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            truth = topo30.clean(self.mask).repeat(2, 0).repeat(2, 1).repeat(2, 2)
            case = root / "case-00000.npz"

            def save():
                np.savez(
                    case,
                    prob=self.prob,
                    truth=truth,
                    ids=self.ids,
                    children=self.children,
                    project="400",
                )

            save()
            checkpoint = root / "ranker.pt"
            topo30_train.train(root, weights, checkpoint)
            model = topo30.load(checkpoint, weights)
            training = torch.load(checkpoint, weights_only=True)["training"]
            with self.assertRaisesRegex(ValueError, "training overlap"):
                topo30_eval.score(model, case, training)
            truth[0, 0, 0] = True
            save()
            row = topo30_eval.score(model, case, training)
            self.assertEqual(set(row["metrics"]), {"gen29", "fixed", "learned"})
            with self.assertRaisesRegex(ValueError, "repeated"):
                topo30_eval.summarize([row, row])
            path.write_text(json.dumps(dict(manifest, split="real")))
            with self.assertRaisesRegex(ValueError, "wrong split"):
                topo30_train.train(root, weights, root / "bad.pt")
            weights.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                topo30.load(checkpoint, weights)
