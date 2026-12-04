import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import hybrid_geometry as g, hybrid_model as m
from cadbench.fixtures import write_rows


class HybridModelTests(unittest.TestCase):
    def test_language_and_coverage(self):
        self.assertEqual(tuple(tuple(k for k in zone if k) for zone in m.ZONES), g.ZONES)
        self.assertEqual({k: v for k, v in m.ARITY.items() if k}, g.ARITY)
        tokens = ["disk", "@1", "@0", "bore", "@2", "corners", "@2"]
        self.assertEqual(m.flatten(*m.parse(tokens, 3)), tokens)
        for bad, n in [
            (tokens, 4),
            (tokens, 2),
            (tokens + ["bore", "@0"], 3),
            (tokens[:-1], 3),
            (["bore", "@0"], 1),
            ([], 1),
        ]:
            self.assertFalse(m.valid(bad, n))
        for bad in ("no slots", "@1 gap", "@00", "@0 @9", "@0 " + "word " * 256):
            with self.assertRaises(ValueError):
                m.pieces(bad)

    def test_constraint_repair_and_full_capacity(self):
        ops = np.zeros((4, len(m.OPS)))
        args = np.zeros((9, 10))
        self.assertFalse(m.valid(m.decode(ops, args, False), 9))
        self.assertTrue(m.valid(m.decode(ops, args), 9))
        ops[0, m.OPS.index("disk")] = 100
        args[:, 0] = 100
        args[:2, :3] = [[0, 9, 8], [0, 10, 1]]
        self.assertEqual(m.decode(ops, args[:, :3]), ["disk", "@1", "@0"])
        args[0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.decode(ops, args)

    def test_assignment_is_global_optimum_with_reuse(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((4, len(m.OPS)))
        b = rng.standard_normal((9, 3))

        def score(o, v):
            return a[np.arange(4), o].sum() + b[np.arange(9), v].sum()

        best = -np.inf
        for ops in itertools.product(*m.ZONES):
            active = [m.START[z] + j for z, op in enumerate(ops) for j in range(m.ARITY[op])]
            labels = [m.OPS.index(op) for op in ops]
            for vals in itertools.product((1, 2), repeat=len(active)):
                if len(set(vals)) != 2:
                    continue
                args = np.zeros(9, dtype=int)
                args[active] = vals
                best = max(best, score(labels, args))
        self.assertAlmostEqual(score(*m.parse(m.decode(a, b), 2)), best)

    def test_slot_permutation_and_padding(self):
        original = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original)
        torch.set_num_threads(1)
        model = m.Predictor(m.Network(4), {"disk": 3})
        text = "disk @0 by @1 and @0"
        a, b = model.scores([text])[0]
        c, d = model.scores(
            ["disk @1 by @0 and @1", "another longer example with several extra words @0"]
        )[0]
        np.testing.assert_allclose(a, c, atol=1e-5)
        np.testing.assert_allclose(b, d[:, [0, 2, 1]], atol=1e-5)

    def test_tiny_run_reloads_and_ignores_test_vocabulary(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [
                dict(
                    id=s,
                    split=s,
                    text=f"{word} @0 by @1",
                    values=[50, 10],
                    tokens=["disk", "@0", "@1"],
                )
                for s, word in [("train", "disk"), ("validation", "round"), ("challenge", "unseen")]
            ]
            write_rows(root / "data", rows)
            report = m.train(root / "data", root / "out", threads=1, epochs=1)
            model = m.load(root / "out/model.pt")
            self.assertEqual(set(model.vocab), {"disk", "by"})
            self.assertEqual(report["metrics"]["challenge"]["valid"], 1)
            records = list(
                map(json.loads, (root / "out/predictions.jsonl").read_text().splitlines())
            )
            self.assertEqual([r["id"] for r in records], ["validation", "challenge"])
            self.assertEqual(model.predict(rows[-1]["text"]), records[-1]["tokens"])
            self.assertEqual(model.predict(rows[-1]["text"], False), records[-1]["unconstrained"])
            from cadbench.hybrid_eval import replay, index

            args = ((root / "data").read_bytes(), root / "out/model.pt", report, index(records))
            replay(*args)
            records[-1]["unconstrained"] = ["altered"]
            with self.assertRaisesRegex(ValueError, "prediction mismatch"):
                replay(*args)
