import unittest

import numpy as np
import torch

from cadbench import field27, field37 as f, field37_train as train


class PartialViews(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(0).random((512, 3))
        self.n = np.tile([0.0, 0.0, 1.0], (512, 1))
        self.front = [np.ones((8, 8)) for _ in range(3)]
        self.q = self.p[:16]

    def test_full_warm_start(self):
        x = f.evidence(self.p, self.n, self.front, self.q)
        np.testing.assert_array_equal(x[:, -1], 1.0)
        prior = field27.evidence(self.p, self.n, self.front, self.q)
        np.testing.assert_array_equal(x[:, :-1], prior)
        net = field27.Model()
        torch.testing.assert_close(net(torch.from_numpy(prior)), f.model(net)(torch.from_numpy(x)))

    def test_missing_is_distinct_from_empty(self):
        absent = f.evidence(self.p, self.n, [None] * 3, self.q)
        observed = f.evidence(self.p, self.n, [None, None, np.full((4, 4), -np.inf)], self.q)
        np.testing.assert_array_equal(absent[:, 13], 1)
        np.testing.assert_array_equal(observed[:, 13], 0)
        np.testing.assert_array_equal(absent[:, -1], 0)
        np.testing.assert_allclose(observed[:, -1], 1 / 3)

    def test_bad_observations(self):
        for cams in ([], [None, None, np.ones((2, 3))], [None, None, np.array([[np.nan]])]):
            with self.assertRaises(ValueError):
                f.evidence(self.p, self.n, cams, self.q)
        with self.assertRaises(ValueError):
            f.evidence(self.p, -self.n * 0, self.front, self.q)

    def test_matched_corruptions(self):
        cases = dict(train.cases((self.p, self.n, self.front), 12))
        self.assertEqual(set(cases), set("full sparse x y z points".split()))
        for name in ("x", "y", "z"):
            np.testing.assert_array_equal(cases[name][0], cases["points"][0])
            self.assertEqual(sum(c is not None for c in cases[name][2]), 1)
        np.testing.assert_allclose(np.linalg.norm(cases["points"][1], axis=1), 1)

    def test_topology_separate_from_overlap(self):
        a = np.ones((32,) * 3, dtype=bool)
        b = a.copy()
        b[:, 16, 16] = False
        m = train.metrics(b, a)
        self.assertGreater(m["iou"], 0.99)
        self.assertEqual(m["components_exact"], 1)
        self.assertEqual(m["section_holes_exact"], 0)
        rows = [dict(m, condition="full", model=k) for k in ("baseline", "1", "2")]
        report = train.aggregate(rows)["full"]
        self.assertEqual(report["adapted"], report["baseline"])

    def test_partial_export_preserves_registration(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, obs, out = (root / name for name in ("model.pt", "partial.npz", "result.npz"))
            torch.save(dict(schema=f.SCHEMA, private=True, model=f.model().state_dict()), weights)
            np.savez(
                obs,
                points=self.p,
                normals=self.n,
                depth_y=self.front[1],
                center_mm=[2, 3, 4],
                span_mm=[10, 20, 30],
            )
            f.export(weights, obs, out)
            with np.load(out, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["available_xyz"], [False, True, False])
                np.testing.assert_array_equal(data["span_mm"], [10, 20, 30])
                self.assertEqual(data["probability_zxy"].shape, (32, 32, 32))
                self.assertTrue(data["advisory_only"])

    def test_frozen_evaluation_rejects_changed_weights_and_missing_history(self):
        from pathlib import Path
        import tempfile
        from cadbench import field37_eval as ev, organic16 as o

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base.pt"
            torch.save(dict(schema=field27.SCHEMA, model=field27.Model().state_dict()), base)
            history = []
            for name in ("train", "test"):
                folder = root / name
                folder.mkdir()
                (folder / "index.jsonl").write_text(name)
                history.append(folder)
            hashes = [o.digest((p / "index.jsonl").read_bytes()) for p in history]
            meta = dict(
                schema=f.SCHEMA,
                private=True,
                training_indexes=hashes[:1],
                protected_indexes=hashes[1:],
                training_meshes=["a"],
                test_meshes=["b"],
                base_sha256=o.digest(base.read_bytes()),
            )
            weights = {}
            for seed in train.SEEDS:
                path = root / f"{seed}.pt"
                torch.save(dict(**meta, seed=seed, model=f.model().state_dict()), path)
                weights[str(seed)] = o.digest(path.read_bytes())
            o.write(root / "summary.json", dict(**meta, weights=weights))
            self.assertEqual(len(ev.frozen(root, base, history)[1]), 4)
            with self.assertRaisesRegex(ValueError, "history"):
                ev.frozen(root, base, history[:1])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed weights"):
                ev.frozen(root, base, history)
