from pathlib import Path
import tempfile
import unittest

import torch

from cadbench import shared38 as s


class SharedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38)
        self.net = s.Shared(s.f.Fusion(), s.q.j.Joint("small"))
        self.x = torch.randn(2, 32768, 49)
        self.t = torch.zeros(1, 11, 130)
        self.t[:, :8, 0] = 1
        self.words = torch.tensor([s.q.m.tokens("open every channel")])

    def test_edit_gradient_reaches_spatial_attention_without_real_edit_labels(self):
        field, heads = self.net(self.x, self.t, self.words)
        self.assertEqual(field.shape, (2, 32, 32, 32))
        self.assertEqual(heads[0].shape, (1, 5))
        heads[0][0, 0].backward()
        for p in (
            self.net.field.attention.self_attn.in_proj_weight,
            self.net.queries,
            self.net.editor.text.weight,
        ):
            self.assertGreater(p.grad.abs().sum().item(), 0)
        self.assertIsNone(next(self.net.field.prior.parameters()).grad)

    def test_unused_slots_and_language_independence(self):
        net = self.net.eval()
        with torch.no_grad():
            a, h = net(self.x, self.t, self.words)
            b, k = net(self.x, self.t, torch.zeros_like(self.words))
        torch.testing.assert_close(a, b)
        for i in (1, 2, 3):
            torch.testing.assert_close(h[i], k[i])
        self.t[0, 9, 1] = 1
        with self.assertRaisesRegex(ValueError, "axial"):
            net(self.x, self.t, self.words)

    def test_restricted_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            state = dict(
                schema=s.SCHEMA,
                private=True,
                weight_release="deny",
                redistribution="deny",
                vocab=s.q.m.VOCAB,
                actions=s.q.m.ACTIONS,
                size="small",
                weights=self.net.state_dict(),
            )
            torch.save(state, path)
            torch.testing.assert_close(s.load(path).queries, self.net.queries)
            torch.save(dict(state, redistribution="allow"), path)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                s.load(path)

    def test_real_geometry_updates_shared_encoder(self):
        field, _ = self.net(self.x, self.t, self.words)
        s.f.objective(field[1:], torch.zeros_like(field[1:]), True).backward()
        self.assertGreater(
            self.net.field.attention.self_attn.in_proj_weight.grad.abs().sum().item(), 0
        )
        self.assertIsNone(self.net.editor.action.weight.grad)

    def test_confirm_requires_consistent_review(self):
        from cadbench.revise38 import confirm

        r = dict(channels=2, through=1)
        record = dict(recipe=r, origin="shared38_estimate")
        review = dict(
            recipe=r,
            status="proposal",
            intent=s.q.m.ACTIONS[0],
            proposed_through=2,
            review_required=True,
        )
        self.assertEqual(confirm(record, review, 2)["predicted_through"], 2)
        for patch in (
            dict(status="ask"),
            dict(proposed_through=1),
            dict(recipe={}),
            dict(intent=s.q.m.ACTIONS[1]),
        ):
            with self.assertRaises(ValueError):
                confirm(record, dict(review, **patch), 2)
        with self.assertRaises(ValueError):
            confirm(record, review, 0)
        record["origin"] = "view38_estimate"
        review["edit"] = dict(status="proposal", action=review["intent"], predicted_through=2)
        self.assertEqual(confirm(record, review, 2)["predicted_through"], 2)

        review.update(requested=True, measured_channels_and_through=[2, 0])
        with self.assertRaisesRegex(ValueError, "opening count conflict"):
            confirm(record, review, 2)
