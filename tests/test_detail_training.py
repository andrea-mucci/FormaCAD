"""Sensor parity, proposal resolution, local evidence and safe checkpoint restoration."""

import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from formacad.data import readable
from formacad.kernel import program as kernel
from formacad.models import detail, program
from scripts import scan_prefixes, train_detail as training


class DetailTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = [["box", 80, 60, 30], ["blind", "top", 5, 6, 9, 8], ["move", 1, 2, 3]]
        cls.obs = readable.noisy(readable.clean(kernel.triangles(cls.code), 70), 71)
        cls.depth, cls.mask = [
            torch.from_numpy(np.concatenate([cls.obs[k], cls.obs["negative_" + k]]))[None]
            for k in ("depth_mm", "mask")
        ]
        cls.center = torch.tensor(cls.obs["center_mm"], dtype=torch.float32)[None]
        cls.pitch = torch.tensor([float(cls.obs["pitch_mm"])])

    def test_batched_bank_matches_independent_noisy_numpy_reference(self):
        actual = training.measured(self.depth, self.mask, self.center, self.pitch, 8)
        expected = program._input(self.obs)
        for i, (new, old) in enumerate(zip(actual, expected, strict=True)):
            np.testing.assert_allclose(new[0].numpy(), old, atol=0.0005 if i == 0 else 0.00001)
        fine = detail.anchors(actual[1], 16).view(1, 6, 8, 2, 8, 2, 2).mean((3, 5))
        torch.testing.assert_close(fine.flatten(1, 3), actual[-1])

    def test_dropout_exact_counts_and_fresh_sensor(self):
        kept = training.dropout(self.mask, torch.tensor([0.11]), torch.Generator().manual_seed(7))
        self.assertFalse((kept & ~self.mask).any())
        counts = self.mask.sum((-1, -2))
        torch.testing.assert_close((self.mask ^ kept).sum((-1, -2)), (counts * 0.11).round().long())
        args = self.depth, self.mask, self.center, self.pitch, None, 8
        first, second = training.present(*args, 6), training.present(*args, 7)
        torch.testing.assert_close(first[0], training.present(*args, 6)[0], equal_nan=True)
        self.assertFalse(torch.equal(first[0].isfinite(), second[0].isfinite()))
        self.assertFalse(torch.equal(first[1][:, :7], second[1][:, :7]))

    def test_tile_entry_view_and_no_wrap_at_boundary(self):
        maps = torch.arange(24.0).reshape(1, 2, 1, 3, 4)
        ix = torch.tensor([[0, 0]])
        crops = detail.windows(maps, torch.tensor([[0, 1]]), ix, ix, 2, 2)
        self.assertEqual(crops[0, :, 0].tolist(), [[[0, 0], [0, 0]], [[0, 0], [0, 12]]])

    def test_arms_supervision_and_legacy_baseline_parity(self):
        for arm in ("A8", "A16", "AR"):
            torch.manual_seed(48)
            model = detail.Detail(arm)
            self.assertTrue(5_000_000 <= sum(p.numel() for p in model.parameters()) <= 8_000_000)
            args = training.measured(self.depth, self.mask, self.center, self.pitch, model.side)
            labels = torch.from_numpy(program._targets(self.code, args[1][0].numpy()))[None]
            loss = program.loss(model, *args, labels)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertEqual(model.sides.numel(), 1536 if arm == "A16" else 384)
            if arm == "AR":
                for layer in (model.cut_detail, model.rim_detail, model.fine):
                    self.assertGreater(float(layer[0].weight.grad.abs().sum()), 0)
            if arm == "A8":
                torch.manual_seed(48)
                legacy = program.Program(128, arm="A")
                with torch.no_grad():
                    for new, old in zip(model(*args), legacy(*args), strict=True):
                        torch.testing.assert_close(new, old, rtol=0, atol=0)

    def test_optional_feedback_supervises_every_state_on_one_observation(self):
        actions, depth = scan_prefixes.states(self.code, self.obs, "test")
        self.assertEqual(actions[:-1], [[], [self.code[1]], []])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefix.npz"
            np.savez(path, source="paired", actions_0_1=json.dumps(actions), depth_0_1=depth)
            args = ([1], [json.dumps(self.code)], self.pitch.numpy())
            with self.assertRaises(ValueError):
                training.all_states(path, "wrong", *args)
            extra = training.all_states(path, "paired", *args)
        inputs = training.measured(self.depth, self.mask, self.center, self.pitch, 8)
        batch = training.expand((*inputs, None), *(torch.from_numpy(a) for a in extra))
        self.assertEqual(batch[0].shape, (4, 12, 128, 128))
        self.assertTrue(batch[0][0, 6:].isnan().all())
        torch.testing.assert_close(batch[0][:, :6], inputs[0].expand(4, -1, -1, -1), equal_nan=True)
        model = detail.Detail("B")
        loss = program.loss(model, *batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.stop.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.image[1].weight.grad[:, 12:].abs().sum()), 0)

    def test_checkpoint_roundtrip(self):
        model = detail.Detail("A16").eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            record = dict(
                version=detail.VERSION,
                arm="A16",
                operations=list(program.OPS),
                weights=model.state_dict(),
            )
            torch.save(record, path)
            restored = detail.load(path)
            self.assertEqual(detail.predict(model, self.obs), detail.predict(restored, self.obs))
            torch.save(dict(record, arm="A8"), path)
            with self.assertRaises(ValueError):
                detail.load(path)
