"""Cross-feature prediction, constrained assignment and source evidence."""

from copy import deepcopy
from random import Random
import unittest

import torch

from cadbench import example9, model9 as m, model9_train as train
from cadbench.affine import expand_parameters


class PointerReader(unittest.TestCase):
    def test_delayed_fields(self):
        candidate = m.predict(example9.PART)
        self.assertEqual(candidate["request"], example9.target())
        self.assertEqual(m.replay(candidate), example9.target())
        trace = candidate["trace"]
        for key, owner in [("f2_y", 2), ("f3_y", 3), ("f3_diameter", 3)]:
            ptr = trace["pointers"][key]
            self.assertEqual((ptr["owner"], ptr["source"]), (owner, 1))
            for field in ("owners", "sources"):
                self.assertAlmostEqual(sum(ptr[field]), 1, places=4)
        p = expand_parameters(candidate["request"], dict(f1_y=-8, f1_diameter=16))
        self.assertEqual((p["f2_y"], p["f3_y"], p["f3_diameter"]), (-8, 8, 16))

    def test_unsupported_and_inconsistent(self):
        for a, b in [
            ("opposite of", "twice"),
            ("opposite of", "independent of"),
            ("linked to the hole", "linked to feature 4"),
            ("height 5", "height 5 feet"),
            ("Raise", "Do not raise"),
            ("diameter to the hole", "diameter to the window"),
            ("diameter to the hole", "diameter to the hole X"),
        ]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                m.predict(example9.PART.replace(a, b))

    def test_encoded_teacher_and_pointers(self):
        row = train.render(Random(11))
        m.validate_labels(row)
        words, labels = m.encode_row(row)
        vocab = {t: i + 2 for i, t in enumerate(sorted(set(words)))}
        x = torch.tensor([[vocab[t] for t in words]])
        gold = torch.tensor([labels])
        net = m.Reader(vocab)
        heads = net(x, gold[:, :, 0])
        self.assertEqual([h.size(-1) for h in heads], [len(m.TAGS), 4, 3, 4])
        loss = sum(
            torch.nn.functional.cross_entropy(h.transpose(1, 2), gold[:, :, i])
            for i, h in enumerate(heads)
            if gold[:, :, i].ne(-100).any()
        )
        loss.backward()
        self.assertTrue(net.query.weight.grad.abs().sum() > 0)
        self.assertTrue(net.bias[-1].weight.grad.abs().sum() > 0)
        self.assertTrue(net.encoder.layers[0].self_attn.in_proj_weight.grad.abs().sum() > 0)

    def test_explicit_source_veto(self):
        rng = Random(92)
        while True:
            row = train.render(rng)
            if any(
                v["source"].startswith("f1_") and k.startswith("f3_")
                for k, v in row["request"].get("relations", {}).items()
            ):
                break
        m.validate_labels(row)
        bad = deepcopy(row)
        for k, v in bad["request"]["relations"].items():
            if k.startswith("f3_") and v["source"].startswith("f1_"):
                v["source"] = "f2_" + v["source"][3:]
                break
        with self.assertRaises(ValueError):
            m.validate_labels(bad)

    def test_indistinguishable_owners_refused(self):
        row = train.render(Random(33))
        words, labels = m.encode_row(row)
        ts = m.scan(row["text"])
        heads = [torch.full((1, len(words), d), -15.0) for d in (len(m.TAGS), 4, 3, 4)]
        for i, label in enumerate(labels):
            for j, k in enumerate(label):
                if k >= 0:
                    heads[j][0, i, k] = 15.0
        assigned, _ = m._assign(ts, heads)
        self.assertEqual(assigned, labels)
        heads[1].zero_()
        with self.assertRaises(ValueError):
            m._assign(ts, heads)

    def test_multiple_owner_references(self):
        self.assertEqual(
            m._resolve(["ref3", "window"], ["plate", "rectangle", "boss", "rectangle"]), 3
        )
        for words in [["ref1", "ref2"], ["ref1", "boss"], ["hole"]]:
            with self.assertRaises(ValueError):
                m._resolve(words, ["plate", "hole", "boss", "hole"])

    def test_public_subset_ambiguity_filter(self):
        from cadbench.model8_train import public_rows

        kept = skipped = 0
        for row in public_rows():
            if train.ambiguous_owner(row):
                skipped += 1
            else:
                kept += 1
            if kept == 1600:
                break
        self.assertEqual((kept, skipped), (1600, 157))
