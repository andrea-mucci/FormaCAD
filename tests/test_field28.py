import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import adapt28, field27, field28 as f, field28_train as train


class AdaptiveField(unittest.TestCase):
    def test_expected_euler_and_gradient(self):
        y = torch.ones(5, 3, 3, 3)
        y[0] = 0
        y[2, :, 1, 1] = 0
        y[3, 1, 1, 1] = 0
        y[4, 1] = 0
        torch.testing.assert_close(train.euler(y), torch.tensor([0.0, 1.0, 0.0, 2.0, 2.0]))
        p = torch.full_like(y, 0.45, requires_grad=True)
        loss = train.topology(p, y)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(p.grad.abs().sum()), 0)
        self.assertEqual(float(train.topology(y, y)), 0)

    def test_native_child_centers(self):
        ids = np.ravel_multi_index(([0, 63, 1], [0, 63, 2], [0, 63, 3]), (64,) * 3)
        q = f.child_xyz(ids).reshape(-1, 2, 2, 2, 3)
        np.testing.assert_array_equal(q[0, 0, 0, 0], np.full(3, 0.5 / 128))
        np.testing.assert_array_equal(q[1, 1, 1, 1], np.full(3, 127.5 / 128))
        np.testing.assert_array_equal(q[2, 1, 0, 1], np.array([4.5, 7.5, 3.5]) / 128)

    def test_budget_and_local_network_queries(self):
        base = np.zeros((64,) * 3, np.float32)
        base[32:] = 1
        base[31, 6, 7] = 0.51
        model = field27.Model()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        obs = (np.eye(3).repeat(2, axis=0), np.eye(3).repeat(2, axis=0), np.ones((3, 62, 62)))
        with patch.object(f, "BUDGET", 10):
            prob, info, ids, child, fused = f.refine(model, obs, base)
            np.testing.assert_array_equal(ids, f.select(base))
        self.assertEqual(info["child_queries"], 80)
        self.assertEqual(len(np.unique(ids)), 10)
        self.assertEqual(child.shape, (10, 2, 2, 2))
        np.testing.assert_array_equal(child, 0.5)
        changed = np.flatnonzero(fused != base)
        np.testing.assert_array_equal(np.sort(ids), changed)
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())
        json.dumps(info, allow_nan=False)

    def test_empty_refinement_and_tiny_regions(self):
        base = np.zeros((64,) * 3, np.float32)
        prob, info, ids, child, _ = f.refine(None, None, base)
        self.assertEqual(len(ids), 0)
        self.assertEqual(child.shape, (0, 2, 2, 2))
        self.assertEqual(info["child_queries"], 0)
        np.testing.assert_array_equal(prob, base)
        base[32:] = 1
        base[15, 15, 15] = 1
        base[45, 45, 45] = 0
        result = f.regularize(base)
        self.assertLess(result[15, 15, 15], 0.5)
        self.assertGreater(result[45, 45, 45], 0.5)

    def test_private_label_gate(self):
        y = np.ones((8,) * 3, bool)
        y[:, 3, 3] = False

        def fake(p, n, d, q):
            return np.tile(q[:, 0, None], (1, field27.WIDTH)).astype(np.float32)

        with patch.object(field27, "evidence", fake):
            for genus, allowed in [(1, True), (2, False)]:
                (x, labels, gate), audit = adapt28.patches(
                    (None,) * 3, y, np.random.default_rng(7), genus
                )
                self.assertEqual(x.shape, (240, 27, 36))
                self.assertEqual(labels.shape, (240, 27))
                self.assertEqual(audit["topology_loss_enabled"], allowed)
                self.assertTrue((gate == allowed).all())

    def test_balanced_private_sampling(self):
        ids = adapt28.balanced_indices(7, 240, 17, torch.Generator().manual_seed(2803))
        self.assertEqual(len(ids), 17)
        counts = torch.bincount(ids // 240)
        self.assertEqual(len(counts), 7)
        self.assertEqual((int(counts.min()), int(counts.max())), (2, 3))

    def test_matched_update_and_gated_replay(self):
        generator = torch.Generator().manual_seed(200)
        x = torch.rand(5, 27, 36, generator=generator)
        y = (x[:, :, 0] > 0.5).float()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema=field27.SCHEMA, model=field27.Model().state_dict()), path)
            control = train.fit(path, x, y, 0.0, steps=2)
            primary = train.fit(path, x, y, 0.24, steps=2)
            repeated = train.fit(path, x, y, 0.24, steps=2)
            torch.testing.assert_close(primary(x), repeated(x))
            self.assertFalse(torch.equal(primary(x), control(x)))
            real = x, y, torch.zeros(len(y), dtype=torch.bool)
            replay = x, y, torch.ones(len(y), dtype=torch.bool)
            adapted = adapt28.fit(repeated, real, replay, steps=2)
            self.assertTrue(torch.isfinite(adapted(x)).all())
            self.assertFalse(torch.equal(primary(x), adapted(x)))

    def test_checkpoint_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "model.pt"
            (root / "bounded").mkdir()
            (root / "bounded/index.jsonl").write_text("changed")
            torch.save(
                dict(schema=f.SCHEMA, model=field27.Model().state_dict(), private=True), path
            )
            self.assertFalse(f.load(path).training)
            with self.assertRaises(ValueError):
                f.check_release(path, root)
            with self.assertRaises(ValueError):
                adapt28.adapt(path, root, [], root / "out")
