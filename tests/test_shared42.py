from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import shared42 as m, shared42_eval as ev, shared42_field as field
from cadbench.revise38 import confirm


class Shared42Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.t = torch.randn(2, 11, 130)
        self.t[:, :8, 0] = 1
        self.t[:, 8:] = 0
        self.planes = torch.rand(2, 8, 32, 32)
        self.x = torch.rand(2, m.WIDTH)
        self.words = torch.tensor([m.q.m.tokens("open every channel")] * 2)

    def test_split_guards_and_matched_depth_noise(self):
        groups = {k: [dict(index=i, key=k, grid=k)] for k, i in m.data.START.items()}
        m.data.validate(groups)
        groups["train"][0]["key"] = "test"
        with self.assertRaisesRegex(ValueError, "repeated"):
            m.data.validate(groups)
        obs = m.capture(42)
        noisy = m.data.jitter(obs, 42)
        np.testing.assert_array_equal(noisy["points_mm"], obs["points_mm"])
        delta = noisy["depth_mm"] - obs["depth_mm"]
        self.assertTrue((delta[~obs["mask"]] == 0).all())
        self.assertAlmostEqual(delta[obs["mask"]].std(), 0.1, delta=0.005)
        expected = m.data.d.encode(noisy)[0]
        np.testing.assert_allclose(
            field.encode(noisy, "cpu").numpy(), expected, atol=1e-6, rtol=1e-6
        )

    def test_control_cannot_read_render_or_language_for_geometry(self):
        for arm in m.ARMS:
            net = m.Shared(m.s.m.Shared("large"), arm).eval()
            x = self.x.clone()
            x[:, -53:] += 2
            a = net(self.t, self.planes, self.x, self.words)[0]
            b = net(self.t, self.planes, x, self.words)[0]
            self.assertEqual(torch.equal(a[1], b[1]), arm == "direct")
            blank = net(self.t, self.planes, self.x, torch.zeros_like(self.words))[0]
            for got, want in zip(a[1:], blank[1:], strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(a[-1], self.x[:, :9])

    def test_train_roundtrip_and_frozen_parent(self):
        net = m.Shared(m.s.m.Shared("large"), "feedback")
        prior = net.parent.editor.pos.detach().clone()
        initial = net.model.editor.pos.detach().clone()
        other = dict(planes=self.planes, truth=(self.planes[:, :2] > 0.5).float())
        paired = dict(**other, t=self.t, features=self.x, **m.s.fit.prior.labels([0, 1]))
        ev.train.train(net, paired, other, 1, "cpu", 42)
        self.assertTrue(torch.equal(prior, net.parent.editor.pos))
        self.assertFalse(torch.equal(initial, net.model.editor.pos))
        for p in (
            net.inject[0].weight,
            net.delta[-1].weight,
            net.model.stem[0].weight,
            net.model.editor.action.weight,
        ):
            self.assertGreater(float(p.grad.abs().sum()), 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            obj = dict(
                **m.PRIVATE,
                schema=m.SCHEMA,
                arm="feedback",
                weights=net.state_dict(),
                vocab=m.q.m.VOCAB,
                actions=m.q.m.ACTIONS,
            )
            torch.save(obj, path)
            loaded = m.load(path)
            with torch.inference_mode():
                expected = net(self.t, self.planes, self.x, self.words)[0]
                predict, obs = ev.adapter(loaded, paired, "cpu")
                for a, b in zip(expected, predict(obs, self.words), strict=True):
                    torch.testing.assert_close(a, b)
            torch.save(dict(obj, weight_release="allow"), path)
            with self.assertRaisesRegex(ValueError, "unrestricted"):
                m.load(path)

    def test_replay_requires_section_agreement(self):
        recipe = dict(channels=2, through=1)
        record = dict(recipe=recipe, origin="shared42_estimate")
        review = dict(
            recipe=recipe,
            review_required=True,
            status="proposal",
            intent="open_all",
            proposed_through=2,
            section_counts=[2, 1],
            section_conflict=False,
        )
        self.assertEqual(confirm(record, review, 2)["predicted_through"], 2)
        with self.assertRaisesRegex(ValueError, "section count"):
            confirm(record, dict(review, section_conflict=True), 2)

    def test_compare_requires_matched_complete_requests(self):
        n = len(m.q.base.language(m.q.TEST)[1])
        row = dict.fromkeys(ev.METRICS[:5], 0.8)
        row.update(correct=n, guarded_correct=n)
        scores = {k: {arm: dict(rows=[row.copy()]) for arm in ev.ARMS} for k in m.data.CONDITIONS}
        sections = {k: dict(iou=1, both_counts=1) for k in ("raw", *ev.ARMS)}
        reports = [
            dict(
                **m.PRIVATE,
                ids=[1],
                indexes={},
                steps=2,
                seed=i,
                weights=dict(parent=i),
                hashes=dict(dataset="same"),
                scores=deepcopy(scores),
                sections=sections,
            )
            for i in (1, 2)
        ]
        out = ev.compare(reports)
        self.assertEqual(out["metrics"]["clean"]["iou48"]["minus_direct"]["bounds"], [0, 0])
        reports[1]["scores"]["noisy"]["feedback"]["rows"][0]["correct"] = 0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ev.compare(reports)
