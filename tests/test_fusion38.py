from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import field37, fusion38 as f, fusion38_data as d, fusion38_train as train


class Fusion(unittest.TestCase):
    def test_training_alias_dedup_never_drops_an_evaluation_case(self):
        from cadbench.fusion38_prepare import manifest

        groups = dict(
            train=[dict(key="a", grid="1"), dict(key="b", grid="1")], git=[dict(key="c", grid="2")]
        )
        meta = dict(training_meshes=["a", "b"], test_meshes=["c"])
        result = manifest(groups, meta)
        self.assertEqual(result["training_meshes"], ["a"])
        self.assertEqual(result["duplicate_training_grids"], ["b"])
        groups["git"][0]["grid"] = "1"
        with self.assertRaises(ValueError):
            manifest(groups, meta)

    def test_local_euler_and_gradient(self):
        solid = np.ones((5, 5, 5), bool)
        tunnel = solid.copy()
        tunnel[:, 2, 2] = False
        cavity = solid.copy()
        cavity[2, 2, 2] = False
        diagonal = np.eye(5, dtype=bool)[None]
        for a, expected in (
            (solid, [1, 0, 0]),
            (tunnel, [1, 1, 0]),
            (cavity, [1, 0, 1]),
            (diagonal, [5, 0, 0]),
        ):
            self.assertEqual(train.signature(a), expected)
            p = torch.tensor(a, dtype=torch.float32)
            self.assertEqual(float(f.euler(p).sum()), expected[0] - expected[1] + expected[2])
        logits = torch.zeros(1, 5, 5, 5, requires_grad=True)
        y = torch.tensor(tunnel[None]).float()
        a, b = (f.objective(logits, y, enabled) for enabled in (False, True))
        self.assertGreater(b.item(), a.item())
        (b - a).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_missing_camera_parity_and_batch_alignment(self):
        rng = np.random.default_rng(42)
        p = rng.random((32, 3))
        n = np.tile([0.0, 0.0, 1.0], (32, 1))
        cams = [rng.random((7, 7)), None, np.full((4, 4), -np.inf)]
        pts, rays = d.encode(p, n, cams)
        keep = np.array([True, False, True])
        x = d.inputs(pts, rays, keep)
        ref = field37.evidence(p, n, cams, d.Q[:100])
        np.testing.assert_allclose(x[:100, :37], ref, atol=1e-6)
        self.assertFalse(np.array_equal(x, d.inputs(pts, rays, np.zeros(3, bool))))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "key.npz"
            np.savez(path, clean=pts, noisy=pts + 1, rays=rays, truth=np.zeros((32,) * 3, bool))
            row = dict(key="key", sha256=d.o.digest(path.read_bytes()))
            bank = train.Bank(root, [row], "cpu")
            batch, _ = bank.batch(torch.zeros(6, dtype=torch.long), torch.arange(6))
            for i, mask in enumerate(d.KEEP):
                np.testing.assert_allclose(
                    batch[i].numpy(), d.inputs(pts + int(i > 0), rays, mask), atol=1e-6
                )
            with path.open("ab") as file:
                file.write(b"changed")
            with self.assertRaises(ValueError):
                d.read(root, row)

    def test_shared_gradient_and_frozen_prior(self):
        model = f.Fusion()
        x = torch.randn(1, 32768, 49)
        y, tokens = model(x, return_features=True)
        self.assertEqual(tokens.shape, (1, 128, 32))
        self.assertEqual(y.shape, (1, 32, 32, 32))
        y.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in model.prior.parameters()))
        for module in (model.points, model.rays, model.attention):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)

    def test_overlap_and_private_checkpoint(self):
        a = dict(key="one", grid="same")
        with self.assertRaises(ValueError):
            train.validate({"train": [a], "test": [dict(key="two", grid="same")]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(dict(schema=f.SCHEMA, private=True, model=f.Fusion().state_dict()), path)
            with self.assertRaises(ValueError):
                f.load(path)
