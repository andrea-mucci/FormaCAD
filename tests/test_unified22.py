import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from cadbench import (
    geometry21_data as data,
    unified22 as u,
    unified22_train as train,
    unified22_eval as ev,
)


def forced(source, action, intent):
    return [
        torch.eye(len(labels))[labels.index(value)]
        for value, labels in ((source, u.g.KINDS), (action, u.LABELS), (intent, u.INTENTS))
    ]


class Shared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.solid, _, cls.arrays = data.example(0, test=True)
        cls.cavity = data.design(1, test=True)[0]
        cls.double = data.design(3, test=True)[0]

    def test_shared_edit_gradients(self):
        torch.manual_seed(22)
        model = u.Model()
        x = torch.rand(2, 2, 5, u.g.WIDTH, requires_grad=True)
        present = torch.ones(2, 2, dtype=torch.bool)
        words = torch.rand(2, 4, u.WIDTH, requires_grad=True)
        *_, action, intent = model(x, present, words)
        (action.square().sum() + intent.square().sum()).backward()
        for v in (
            x,
            words,
            model.project.weight,
            model.text.weight,
            model.encoder.layers[0].linear1.weight,
        ):
            self.assertGreater(float(v.grad.abs().sum()), 0)

    def test_mask_and_original_independence(self):
        model = u.Model().eval()
        x = torch.rand(1, 2, 5, u.g.WIDTH)
        m = torch.tensor([[True, False]])
        words = torch.from_numpy(u.encode("switch the floor state"))[None]
        with torch.inference_mode():
            original = model(x, m)
            a = model(x, m, words)
            x[:, 1] = float("nan")
            b = model(x, m, torch.cat([words, torch.zeros(1, 2, u.WIDTH)], 1))
            for left, right in zip(a, b, strict=True):
                torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)
            for left, right in zip(original, a[:3], strict=True):
                torch.testing.assert_close(left, right)

    def test_targets_and_split(self):
        self.assertEqual(u.resolve("cavity", "toggle"), "through")
        self.assertEqual(u.resolve("through", "toggle"), "cavity")
        for source in ("solid", "double_cavity", "double_through"):
            self.assertEqual(u.resolve(source, "toggle"), "ask")
        prompts = {
            prefix + t
            for rows in train.TRAIN.values()
            for t in rows
            for prefix in ("", "please ", "can you ")
        }
        self.assertFalse(prompts.intersection(t for rows in train.PROBES.values() for t in rows))
        for text in ("", "a " * 41):
            with self.assertRaises(ValueError):
                u.encode(text)

    def test_guards(self):
        p = forced("solid", "cavity", "cavity")
        self.assertEqual(u.decide(self.solid, "make a cup", p)["action"], "ask")
        self.assertEqual(u.decide(self.solid, "make a cup", p, 0.6)["action"], "propose")
        with self.assertRaises(ValueError):
            u.decide(self.solid, "make a cup", p, float("nan"))
        for source, text, scores in [
            (self.solid, "keep the walls 8 mm", p),
            (self.cavity, "make a cup", p),
            (self.double, "make a cup", p),
            (self.solid, "make a cup", forced("solid", "through", "cavity")),
        ]:
            self.assertEqual(u.decide(source, text, scores, 0.6)["action"], "ask")
        decision = u.decide(
            self.cavity, "switch the floor state", forced("cavity", "through", "toggle")
        )
        self.assertEqual(decision["target"], "through")

    def test_ask_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            with patch.object(
                u, "route", return_value=dict(action="ask", question="Which interior?")
            ):
                u.execute(None, {}, out, before=self.solid, text="change it")
                self.assertFalse((out / "part.step").exists())
                self.assertEqual(json.loads((out / "before.json").read_text()), self.solid)
                with self.assertRaises(ValueError):
                    u.execute(None, {}, out, before=self.solid, text="change it")

    def test_train_reload_and_missing_inputs(self):
        x, m, _ = u.g.observe(self.arrays, ("points", "views"))
        inputs = (
            torch.from_numpy(x[None]),
            torch.from_numpy(m[None]),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, 2),
            torch.ones(1, 5, u.g.old.N),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            train.train(inputs, path, 22, 1)
            model = u.load(path)
            for mode in ("both", "no_geometry", "no_text"):
                result = ev.evaluate(
                    model,
                    (self.solid, "solid", self.arrays),
                    [("toggle the floor", "toggle")],
                    mode,
                )
                self.assertEqual(result[0]["target"], "ask")
            torch.save(dict(schema="wrong"), path)
            with self.assertRaises(ValueError):
                u.load(path)

    def test_consensus(self):
        p = forced("solid", "cavity", "cavity")
        proposal = u.decide(self.solid, "make a cup", p, 0.6)
        ask = u.decide(self.solid, "make a cup", p)
        self.assertEqual(u.consensus([proposal]), proposal)
        self.assertEqual(u.consensus([proposal] * 3)["action"], "propose")
        self.assertEqual(u.consensus([ask] * 3)["question"], ask["question"])
        other = dict(proposal, target="through")
        for conflict in (ask, other):
            result = u.consensus([proposal, proposal, conflict])
            self.assertEqual(result["action"], "ask")
            self.assertFalse(result["unanimous"])
            self.assertIsNone(result["target"])
            self.assertNotIn("opening_scale", result)
            self.assertEqual(len(result["votes"]), 3)

    def test_consensus_metrics(self):
        a = dict(action="propose", target="cavity")
        b = dict(action="propose", target="solid")

        def batch(votes):
            return [dict(target="cavity", decision=v) for v in votes]

        r = ev.agreement([batch([a, b, a]), batch([a, b, b])])
        self.assertEqual(
            (r["proposed_correct"], r["proposed_wrong"], r["disagreements"]), (1, 1, 1)
        )
        self.assertEqual(r["asked"], 1)
        model = u.Model()
        with self.assertRaises(ValueError):
            u.route(model, self.arrays, self.solid, "make a cup", agree=[model])
