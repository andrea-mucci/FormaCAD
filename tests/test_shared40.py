from pathlib import Path
import tempfile
import unittest

import torch

from cadbench import shared40 as m, shared40_eval as ev, shared40_train as tr
from cadbench.revise38 import confirm


class Shared40Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(40)
        self.parent = m.base.Shared(m.base.s.f.Fusion(), m.q.j.Joint("scaled"), True).eval()
        self.t = torch.randn(2, 11, 130)
        self.t[:, 8:] = 0
        self.t[:, :8, 0] = 1
        self.planes = torch.rand(2, 8, 32, 32)
        self.words = torch.tensor([m.q.m.tokens("open every channel")] * 2)

    def test_growth_preserves_geometry_and_language_and_starts_from_raw_masks(self):
        obs, _, _ = self.parent.bridge(self.t, self.planes)
        expected = self.parent.editor(obs, self.words)
        for size in (*m.SIZES, "wide3"):
            net = m.Shared(size).inherit(self.parent).eval()
            self.assertEqual(len(net.editor.blocks.layers), 5)
            x, maps, _ = net.bridge(self.t, self.planes)
            torch.testing.assert_close(x, obs)
            torch.testing.assert_close(maps.sigmoid(), self.planes[:, :2].clamp(0.015, 0.985))
            for got, want in zip(net.editor(x, self.words), expected, strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
            count = sum(p.numel() for p in net.parameters() if p.requires_grad)
            if size == "large":
                self.assertTrue(5000000 < count < 10000000)
            elif size == "wide3":
                self.assertGreater(count, 10000000)
            else:
                self.assertLess(count, 2000000)

    def test_language_cannot_change_reconstruction_and_new_depth_receives_gradients(self):
        net = m.Shared("large").inherit(self.parent).eval()
        obs, _, _ = net.bridge(self.t, self.planes)
        out = net.editor(obs, self.words)
        blank = net.editor(obs, torch.zeros_like(self.words))
        for x, y in zip(out[1:], blank[1:], strict=True):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
        sum(v.sum() for v in out).backward()
        layer = net.editor.blocks.layers[-1]
        self.assertGreater(layer.linear2.weight.grad.abs().sum(), 0)
        self.assertGreater(layer.self_attn.out_proj.weight.grad.abs().sum(), 0)
        self.assertGreater(net.stem[0].weight.grad.abs().sum(), 0)
        self.assertFalse(any(p.requires_grad for p in net.field.parameters()))

    def test_euler_handles_holes_and_diagonal_contact_and_is_differentiable(self):
        masks = torch.zeros(1, 2, 32, 32)
        masks[0, 0, 2:30, 2:30] = 1
        masks[0, 0, 8:12, 8:12] = 0
        masks[0, 1, 0, 0] = masks[0, 1, 1, 1] = 1
        self.assertEqual(tr.local_euler(masks).sum((2, 3)).tolist(), [[0, 2]])
        logits = torch.randn_like(masks, requires_grad=True)
        tr.topology_loss(logits, masks).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum(), 0)
        self.assertEqual(ev.pairs(masks).tolist(), [[1, 0]])

    def test_fit_roundtrip_and_release_restrictions(self):
        net = m.Shared("compact").inherit(self.parent)
        a = dict(planes=self.planes, truth=(self.planes[:, :2] > 0.5).float())
        tr.fit(net, dict(t=self.t, **a, **tr.prior.labels([0, 1])), a, 1, "cpu", 40)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            obj = dict(
                schema=m.SCHEMA,
                private=True,
                redistribution="deny",
                weight_release="deny",
                vocab=m.q.m.VOCAB,
                actions=m.q.m.ACTIONS,
                size="compact",
                weights=net.state_dict(),
            )
            torch.save(obj, path)
            torch.testing.assert_close(m.load(path).editor.pos, net.editor.pos)
            torch.save(dict(obj, weight_release="allow"), path)
            with self.assertRaisesRegex(ValueError, "unrestricted"):
                m.load(path)

    def test_section_guard_required_for_review(self):
        recipe = dict(channels=2, through=1)
        record = dict(recipe=recipe, origin="shared40_estimate")
        review = dict(
            recipe=recipe,
            review_required=True,
            status="proposal",
            intent=m.q.m.ACTIONS[0],
            proposed_through=2,
        )
        with self.assertRaisesRegex(ValueError, "section count"):
            confirm(record, review, 2)
        review.update(section_conflict=False, section_counts=[2, 1])
        self.assertEqual(confirm(record, review, 2)["predicted_through"], 2)

    def test_paired_report_rejects_mismatched_shapes(self):
        row = dict(iou48=0.5, channel_state_accuracy=1)
        reports = [
            dict(
                private=True,
                sources={"new": "same"},
                seed=i,
                steps=1,
                identities=dict(fresh=[1]),
                details=dict(fresh={k: [row] for k in ("compact", "large", "parent")}),
            )
            for i in (1, 2)
        ]
        result = ev.compare(reports)["results"]["fresh"]["iou48"]
        self.assertEqual(result["large_minus"]["compact"]["bounds"], [0, 0])
        reports[1]["sources"]["new"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatched"):
            ev.compare(reports)
        reports[1]["sources"]["new"] = "same"
        reports[1]["identities"]["fresh"] = [2]
        with self.assertRaisesRegex(ValueError, "mismatched"):
            ev.compare(reports)
