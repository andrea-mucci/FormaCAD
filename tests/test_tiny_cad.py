import json
import unittest

import torch

from cadbench import tiny_cad as t


class PilotTests(unittest.TestCase):
    def test_review_scope_and_split(self):
        rows = [
            dict(
                id=f,
                source="project-authored procedural template",
                group="synthetic/" + f,
                family=f,
                split=f,
                task="design",
                prompt=f,
                completion=f,
            )
            for f in ("train", "validation", "test")
        ]
        raw = b"\n".join(json.dumps(r).encode() for r in rows)
        review = dict(
            scope="local synthetic pilot only",
            pairs_sha256=t.sha(raw),
            families={r["family"]: r["split"] for r in rows},
        )
        self.assertEqual(len(t.admitted(raw, review)["train"]), 1)
        with self.assertRaises(ValueError):
            t.admitted(raw + b" ", review)
        with self.assertRaises(ValueError):
            t.admitted(raw, dict(review, scope="global"))
        review["families"]["test"] = "train"
        with self.assertRaises(ValueError):
            t.admitted(raw, review)

    def test_tokens_mask_and_unicode(self):
        row = dict(prompt="Cut 12 × 3", completion="Cut 7")
        c = t.Codec.fit([row])
        self.assertEqual(c.words, ["Cut"])
        self.assertEqual(c.decode(c.encode("unseen ± 12.5")), "unseen ± 12.5")
        x, y = c.example(row)
        self.assertEqual(x[0], t.BOS)
        self.assertEqual(y[: x.index(t.SEP)], [-100] * x.index(t.SEP))
        self.assertEqual(y[x.index(t.SEP) :], c.encode(row["completion"]) + [t.EOS])
        a, b = next(t.batches([(x, y), ([1], [2])], 2))
        self.assertTrue((b[0, 1:] == -100).all() and (a[0, 1:] == t.PAD).all())

    def test_cache_matches_full_decoder(self):
        m = t.Decoder(t.Shape(2, 32, 4, 64, 260), 32).eval()
        sequence = [t.BOS, 65, 66, t.SEP, 67, 68]
        cache = []
        for i in range(4, len(sequence) + 1):
            x = sequence[:i]
            logits, cache = t.advance(m, x if not cache else x[-1:], cache)
            torch.testing.assert_close(logits, m(torch.tensor([x]))[0, -1], atol=1e-6, rtol=1e-5)

    def test_literal_and_geometry(self):
        code = 'import cadquery as cq\nw = 10\nresult = cq.Workplane("XY").box(w, 2, 3)\n'
        changed = code.replace("10", "11")
        prompt = (
            "Box\nStarting program:\n"
            + code
            + "\nSet w to 11 mm and preserve the remaining relationships."
        )
        self.assertEqual(t.literal_edit(prompt), changed)
        self.assertTrue(t.score(code, code, True)["geometry"])
        self.assertFalse(t.score(code, changed, True)["geometry"])
        self.assertFalse(t.score(code, code, False)["geometry"])
        self.assertFalse(t.score("raise RuntimeError()", code, True)["solid"])

    def test_reserve_whole_designs(self):
        parts = {
            "train": [
                dict(id=f"{f}-{i}-{j}", family=f, task="edit" if j else "design")
                for f in ("a", "b")
                for i in range(4)
                for j in range(3)
            ]
        }
        t.reserve_dimensions(parts)
        self.assertEqual([len(parts[k]) for k in ("train", "interpolation")], [12, 12])
        self.assertTrue(all(int(r["id"].split("-")[1]) < 2 for r in parts["train"]))

    def test_generation_masks_special_tokens(self):
        m = t.Decoder(t.Shape(1, 32, 4, 64, 260), 32).eval()
        text, ended = t.generate(m, t.Codec([]), "box", limit=3)
        self.assertIsInstance(text, str)
        self.assertIsInstance(ended, bool)
