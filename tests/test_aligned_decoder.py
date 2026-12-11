"""Small CPU probes for native crop geometry, tied passes and training-only supervision."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.models import aligned, detail, program
from scripts import train_detail


def fixture():
    values = torch.tensor([[0, 40, 50, 30, 1, 2, 3, 1, 128, 1, 2, 3] + [torch.nan] * 8]).repeat(
        2, 1
    )
    code = [
        ["box", 40, 50, 30],
        ["fillet", "top", 2],
        ["point", "top", 2, 1, 9, 10],
        ["move", 1, 2, 3],
    ]
    labels = torch.tensor(program._targets(code, values[0].numpy())).repeat(2, 1, 1)
    pixels = torch.rand(2, 6, 128, 128)
    return pixels, values, torch.zeros(2, 48, dtype=torch.long), detail.anchors(values, 8), labels


class NativeCrop(unittest.TestCase):
    def test_entry_view_projection_all_faces_and_yaw(self):
        _, values, _, _, labels = fixture()
        code = [
            ["box", 40, 50, 30],
            *[["counterbore", face, 4, 5, 6, 10, 12, 2] for face in program.FACES],
            ["move", 1, 2, 3],
        ]
        labels[0] = torch.tensor(program._targets(code, values[0].numpy()))
        labels[1] = torch.tensor(
            program._targets(code[:-1] + [["yaw", 10], code[-1]], values[1].numpy())
        )
        loc = aligned.locations(
            labels[..., 0].long(), labels[..., 1].long(), labels[..., 3 + program.ARGS :], values
        )
        self.assertEqual(loc.view[0, :6].tolist(), [2, 5, 0, 3, 4, 1])
        self.assertEqual(loc.diameter[0, :6].tolist(), [12] * 6)
        self.assertEqual(
            loc.xy[0, :6].tolist(), [[68.5, 70.5]] * 2 + [[69.5, 71.5]] * 2 + [[71.5, 68.5]] * 2
        )
        c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
        np.testing.assert_allclose(
            loc.xy[1, 0], [64.5 + 4 * c - 5 * s, 65.5 + 4 * s + 5 * c], atol=1e-5
        )
        self.assertGreater(float(loc.xy[1, 2, 0]), float(loc.xy[1, 3, 0]))

    def test_bilinear_and_ring_relative_depth_without_missing_ray_bias(self):
        images = torch.zeros(1, 6, 3, 128, 128)
        images[0, 4, 0] = 50
        images[0, 4, 1] = 1
        images[0, 4, 0, 62:66, 62:66] -= 6
        images[0, 4, 2] = torch.arange(128)[None, :]
        loc = aligned.Locations(
            torch.tensor([[4, 0, 4, 4]]),
            torch.full((1, 4, 2), 63.5),
            torch.tensor([[12.0, 12.0, 1.0, 60.0]]),
            torch.ones(1, 2),
        )
        tiles = aligned.tiles(images, torch.tensor([0.5]), loc)
        self.assertEqual(tiles.shape, (4, 3, 24, 24))
        self.assertAlmostEqual(float(tiles[0, 0, 11, 11]), -1)
        self.assertFalse(tiles[1].any())
        for tile, side in zip((tiles[0], tiles[2], tiles[3]), (24, 8, 64), strict=True):
            self.assertAlmostEqual(float(tile[2, 0, 0]), 63.5 - side * 11.5 / 24, places=4)
        images[0, 4, :, 63, 63] = 0
        shifted = loc._replace(xy=loc.xy + 0.5)
        tile = aligned.tiles(images, torch.tensor([0.5]), shifted)[0]
        self.assertAlmostEqual(float(tile[1, 11, 11]), 0.75)
        self.assertAlmostEqual(float(tile[0, 11, 11]), -1)

    def test_strips_and_half_batch_jitter(self):
        images = torch.zeros(2, 6, 3, 128, 128)
        images[:, :, 1, 20:108, 20:108] = 1
        strips = aligned.strips(images, torch.ones(2), torch.ones(2, 2))
        self.assertEqual(strips.shape, (32, 3, 8, 16))
        self.assertTrue(strips[:, 1, -1, -1].all())
        self.assertFalse(strips[:, 1, 0, 0].any())
        loc = aligned.Locations(
            torch.ones(10, 8, dtype=torch.long),
            torch.ones(10, 8, 2),
            torch.ones(10, 8),
            torch.ones(10, 2),
        )
        pred = aligned.Locations(*(torch.zeros_like(x) for x in loc))
        ops = torch.full((10, 22), aligned.BLIND)
        ops[:, -1] = ops[:, program.CUT.stop - 1] = program.NULL
        mixed = aligned.mix_locations(pred, loc, ops)
        teacher = mixed.view[:, 0].bool()
        self.assertEqual(int(teacher.sum()), 5)
        self.assertTrue(
            ((mixed.diameter[teacher, :-1] >= 0.8) & (mixed.diameter[teacher, :-1] <= 1.25)).all()
        )
        self.assertFalse(mixed.xy[:, -1].any())
        self.assertFalse(mixed.xy[~teacher].any())
        self.assertTrue((mixed.xy[teacher, 0] != 1).any())


class AlignedTraining(unittest.TestCase):
    def test_family_marginal_precedes_conditional_argmax(self):
        logits = torch.full((1, len(program.OPS)), -100.0)
        logits[0, aligned.BLIND], logits[0, aligned.POINT], logits[0, aligned.SLOT] = -0.5, -0.4, 0
        self.assertEqual(int(aligned.hierarchical(logits).argmax(-1)), aligned.POINT)

    def test_all_arms_backward_and_weight_sharing(self):
        torch.manual_seed(59)
        args = fixture()
        counts = {}
        for arm in aligned.ARMS:
            model = detail.create(arm)
            counts[arm] = sum(p.numel() for p in model.parameters())
            self.assertTrue(5_000_000 <= counts[arm] <= 8_000_000)
            with patch.object(program, "_stage_loss", wraps=program._stage_loss) as stage_loss:
                loss = program.loss(model, *args)
                self.assertEqual(stage_loss.call_count, {"P3": 3, "P4": 4}.get(arm, 2))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for layer in (model.subtype, model.delta, model.cut_local[0], model.rim_local[0]):
                self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
            if arm == "P2+DN":
                self.assertEqual(model.count_aux.out_features, 9)
                self.assertGreater(float(model.count_aux.weight.grad.abs().sum()), 0)
                self.assertGreater(float(model.proposal.weight.grad.abs().sum()), 0)
                self.assertEqual(
                    model.swap[[aligned.BLIND, aligned.SINK]].tolist(),
                    [aligned.POINT, aligned.BORE],
                )
        self.assertEqual(counts["P2"], counts["P3"])

    def test_tied_resampling_and_one_call_checkpoint_decode(self):
        torch.manual_seed(59)
        model = detail.create("P3").eval()
        args = fixture()[:-1]
        with torch.no_grad(), patch.object(model, "_locate", wraps=model._locate) as locate:
            outputs = model.stages(*args)
            self.assertEqual(len(outputs), 3)
            self.assertEqual(locate.call_count, 2)
            self.assertIs(locate.call_args_list[1].args[0], outputs[1])
        views = dict(center_mm=np.zeros(3), pitch_mm=1.0)
        for prefix in ("", "negative_"):
            views[prefix + "depth_mm"] = np.full((3, 128, 128), -10.0 if prefix else 10.0)
            views[prefix + "mask"] = np.ones((3, 128, 128), bool)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(
                dict(
                    version=detail.VERSION,
                    arm=model.arm,
                    operations=list(program.OPS),
                    weights=model.state_dict(),
                ),
                path,
            )
            restored = detail.load(path)
            with patch.object(
                restored.decoder, "forward", wraps=restored.decoder.forward
            ) as forward:
                drafts = detail.predict_passes(restored, views)
                self.assertEqual(forward.call_count, 1)
            self.assertEqual(len(drafts), 3)
            self.assertEqual(drafts[-1], detail.predict(model, views))

    def test_tail_loss_prorates_boundary_update(self):
        record = {}
        for step in range(1, 31):
            train_detail.track_tail(record, step, 30, 1.0 if step <= 28 else 0.5)
        tail = record["tail_loss"]
        self.assertEqual(tail["weights"], [1.5, 1.5])
        self.assertEqual(tail["means"], [1.25 / 1.5, 0.5])
        self.assertAlmostEqual(tail["decline_fraction"], 0.4)

    def test_warmup_and_full_decay(self):
        rates = [train_detail.cosine_rate(i, 1000) for i in range(1, 1001)]
        self.assertLess(rates[0], max(rates))
        self.assertEqual(rates[-1], 0)
        self.assertTrue(np.all(np.diff(rates[np.argmax(rates) :]) < 0))
