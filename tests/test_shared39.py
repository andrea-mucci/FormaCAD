from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import shared39 as m, shared39_data as data, shared39_train as train
from cadbench.revise38 import confirm


class SharedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        self.net = m.Shared(m.s.f.Fusion(), m.q.j.Joint("small"), True).eval()
        self.t = torch.zeros(2, 11, 130)
        self.t[:, :8, 0] = 1
        self.planes = torch.rand(3, 8, 32, 32)
        self.words = torch.tensor([m.q.m.tokens("open every channel")] * 2)

    def test_sections_ignore_padding_and_count_enclosed_voids(self):
        x = torch.zeros(2, 32, 32, 32)
        x[0, 4:20, 1:31, 1:31] = 1
        x[0, 4, 10:13, 10:13] = 0
        x[0, 19, 3, 3] = 0
        a = m.evidence(x)
        self.assertEqual(a.shape, (2, 8, 32, 32))
        torch.testing.assert_close(a[0, :2], x[0, [4, 19]])
        torch.testing.assert_close(a[0, -2:, 0, 0], torch.tensor([1 / 3, 0.0]))
        self.assertFalse(a[1].any())
        mask = np.ones((5, 5), bool)
        np.fill_diagonal(mask, False)
        self.assertEqual(m.holes(mask), 0)

    def test_disconnected_editor_is_invariant_but_maps_receive_gradients(self):
        self.net.connected = False
        obs, maps, state = self.net.bridge(self.t, self.planes)
        other = self.net.bridge(self.t, self.planes.flip(0))[0]
        torch.testing.assert_close(obs, other)
        self.assertEqual(state.shape, (2, len(m.q.j.STATES)))
        self.net.editor(obs, self.words)[1].sum().backward(retain_graph=True)
        self.assertFalse(self.net.stem[0].weight.grad.any())
        self.assertFalse(self.net.queries.grad.any())
        maps[-1].mean().backward()
        self.assertGreater(self.net.stem[0].weight.grad.abs().sum(), 0)

    def test_shared_edit_gradients_and_observation_isolation(self):
        obs, _, _ = self.net.bridge(self.t, self.planes)
        torch.testing.assert_close(
            obs, self.net.bridge(self.t, self.planes[:2])[0], atol=1e-6, rtol=1e-5
        )
        self.net.editor(obs, self.words)[1].sum().backward()
        self.assertGreater(self.net.stem[0].weight.grad.abs().sum(), 0)
        self.assertFalse(any(p.requires_grad for p in self.net.field.parameters()))
        self.t[0, 9, 0] = 1
        with self.assertRaisesRegex(ValueError, "axial"):
            self.net.bridge(self.t, self.planes)

    def test_joint_update_and_private_roundtrip(self):
        train.fit(
            self.net,
            dict(
                t=self.t, planes=self.planes[:2], truth=self.planes[:2, :2], **train.labels([0, 1])
            ),
            dict(planes=self.planes, truth=self.planes[:, :2]),
            1,
            "cpu",
            39,
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            state = dict(
                schema=m.SCHEMA,
                private=True,
                redistribution="deny",
                weight_release="deny",
                vocab=m.q.m.VOCAB,
                actions=m.q.m.ACTIONS,
                size="small",
                connected=True,
                weights=self.net.state_dict(),
            )
            torch.save(state, path)
            torch.testing.assert_close(m.load(path).queries, self.net.queries)
            torch.save(dict(state, private=False), path)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                m.load(path)

    def test_exclusions_and_review(self):
        groups = {k: [dict(index=i, key=k, grid=k)] for k, i in data.START.items()}
        data.validate(groups, {}, set())
        with self.assertRaisesRegex(ValueError, "previous"):
            data.validate(groups, {}, {"test"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            data.validate(groups, dict(old=[dict(key="a", grid="train")]), set())
        r = dict(channels=2, through=1)
        rec = dict(origin="shared39_estimate", recipe=r)
        rev = dict(
            recipe=r,
            review_required=True,
            status="proposal",
            intent=m.q.m.ACTIONS[0],
            proposed_through=2,
        )
        with self.assertRaisesRegex(ValueError, "section count"):
            confirm(rec, rev, 2)
        rev.update(section_conflict=False, section_counts=[2, 1])
        self.assertEqual(confirm(rec, rev, 2)["predicted_through"], 2)
        with self.assertRaises(ValueError):
            confirm(rec, rev, 1)

    def test_compare_pairs_designs_before_resampling(self):
        from cadbench.shared39_compare import compare

        reports = []
        for seed in (0, 1):
            row = dict(iou48=0.5, channel_state_accuracy=0.5)
            arms = {k: [row, row] for k in ("parent", "control", "swapped")}
            arms["connected"] = [dict(row, iou48=seed), dict(row, iou48=1 - seed)]
            reports.append(
                dict(
                    private=True,
                    weights=dict(connected=str(seed)),
                    identities=dict(test=[1, 2]),
                    details=dict(test=arms),
                )
            )
        effect = compare(reports)["results"]["test"]["iou48"]["connected_minus"]["control"]
        self.assertEqual(effect, dict(mean=0.0, bounds=[0.0, 0.0]))
        reports[1]["identities"]["test"].reverse()
        with self.assertRaisesRegex(ValueError, "mismatched"):
            compare(reports)

    def test_reject_changed_cache_and_missing_restrictions(self):
        import json
        from cadbench import shared39_cache as cache

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            torch.save({}, path / "train.pt")
            meta = dict(
                private=True,
                redistribution="deny",
                weight_release="deny",
                files=dict(train="wrong"),
            )
            (path / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "changed"):
                cache.read(path, "train")
            (path / "manifest.json").write_text(json.dumps(dict(meta, weight_release="allow")))
            with self.assertRaisesRegex(ValueError, "restrictions"):
                cache.read(path, "train")
