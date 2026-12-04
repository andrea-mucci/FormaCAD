"""Generation, token-copy invariants and split isolation."""

import hashlib
import json
import unittest
import torch
from cadbench import gen_model as m, gen_data as d


class Generative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = m.load()

    def test_published_weights(self):
        info = json.loads((d.OUT / "training.json").read_text())
        self.assertEqual(info["checkpoint_sha256"], m.digest(m.WEIGHTS))
        self.assertEqual(info["parameters"], sum(p.numel() for p in self.parser.model.parameters()))
        self.assertGreater(info["parameters"], 1_000_000)
        self.assertLess(info["parameters"], 2_000_000)
        self.assertEqual(
            info["selected"], min(info["history"], key=lambda r: r["validation"]["loss"])["epoch"]
        )

    def test_causal_logits(self):
        model = self.parser.model
        x = torch.tensor([[2, 3, 4, 5, 6]])
        with torch.inference_mode():
            full = model(x)
            torch.testing.assert_close(full[:, :2], model(x[:, :2]), rtol=1e-4, atol=1e-5)
            x[:, 2:] = 7
            torch.testing.assert_close(full[:, :2], model(x)[:, :2], rtol=1e-4, atol=1e-5)

    def test_typed_number_copy(self):
        text = "Set the eighth feature diameter to 3/4 times feature 6 diameter minus 0.125 in"
        words, values = m.tokenize(text, "link")
        self.assertEqual(values, dict(ref0=8, ref1=6, scalar=0.75, distance=3.175))
        program = "bind ref0 diameter ref1 diameter scalar subtract".split()
        self.assertEqual(
            m.decode("link", program, values, words),
            dict(
                target=8,
                field="diameter",
                source=6,
                source_field="diameter",
                scale=0.75,
                offset=-3.175,
            ),
        )
        for i, wrong in [(1, "ref1"), (3, "parent"), (5, "half"), (6, "zero"), (6, "add")]:
            with self.assertRaises(ValueError):
                m.decode("link", program[:i] + [wrong] + program[i + 1 :], values, words)

    def test_ambiguous_and_malformed(self):
        for text, kind in [
            ("the highest or widest boss", "selector"),
            ("not the oldest boss", "selector"),
            ("lowest and tallest boss", "selector"),
            ("set feature 9 x to 7/0 times plate width", "link"),
            ("a" * 500, "link"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parser.translate(text, kind)

    def test_generated_relationship(self):
        a = self.parser.translate("Make feature 7 diameter half the diameter of feature 5", "link")
        self.assertEqual(
            (a["target"], a["source"], a["field"], a["source_field"], a["scale"], a["offset"]),
            (7, 5, "diameter", "diameter", 0.5, 0),
        )
        self.assertEqual(a["tokens"], "bind ref0 diameter ref1 diameter half zero".split())
        self.assertTrue(0.55 <= a["confidence"] <= 1.0)

    def test_splits_and_supervision(self):
        seen = set((d.OUT / "exclude.txt").read_text().splitlines())
        info = json.loads((d.OUT / "training.json").read_text())
        for split in ("train", "validation", "test"):
            rows = list(d.data(split))
            keys = {d.fingerprint(r["text"]) for r in rows}
            self.assertEqual(len(keys), len(rows))
            self.assertFalse(seen & keys)
            seen.update(keys)
            if split in info["data"]:
                self.assertEqual(
                    hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                    info["data"][split],
                )
