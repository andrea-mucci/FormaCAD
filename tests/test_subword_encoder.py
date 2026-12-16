"""Word and piece arms consume exactly the same numeric positions and evidence."""

import tempfile
from pathlib import Path
import unittest

import torch

from formacad.models import design_text as text
from scripts import inspect_phrases, train_design

VOCAB = [
    *text.SPECIAL,
    "mm",
    "cm",
    "°",
    ".",
    "a",
    "at",
    "ate",
    "late",
    "plate",
    "plates",
    "plated",
    "plat",
    "slate",
    "tap",
    "taps",
    "tapless",
    "seat",
    "seats",
    "seated",
]
FLAGS = dict(extended=True, bindings=True, relations=True, grounding=True)


def codec():
    return text.Pieces(VOCAB, text.LENGTH_UNITS | text.ANGLE)


class SubwordEncoder(unittest.TestCase):
    def test_inventory_and_missing_letters(self):
        pieces = codec()
        self.assertEqual(len(pieces.ids), len(VOCAB))
        self.assertEqual(pieces.fingerprint, codec().fingerprint)
        for i, word in enumerate(text.SPECIAL):
            self.assertEqual(pieces.indices(word), (i,))
        for word in ("mm", "cm", "°"):
            self.assertEqual(len(pieces.indices(word)), 1)
            self.assertNotIn(1, pieces.indices(word))
        self.assertNotIn(1, pieces.indices("slates"))
        self.assertIn(1, pieces.indices("platé"))
        self.assertEqual(pieces.indices("centimetre"), (1,))
        self.assertNotEqual(pieces.indices("seating"), pieces.indices("plating"))
        self.assertEqual(pieces.weights(["<pad>"]).abs().sum(), 0)
        self.assertTrue(
            torch.allclose(pieces.weights(VOCAB)[1:].norm(dim=1), torch.ones(len(VOCAB) - 1))
        )
        with self.assertRaises(ValueError):
            text.Pieces(VOCAB + ["mm"], set())

    def test_no_truncation_or_number_conversion_in_tokenization(self):
        q = text.parse("slates 1.275 cm. plated -90°", bindings=True)
        self.assertEqual(q.positions, (1, 5))
        self.assertEqual(q.numbers, ("1.275", "-90"))
        self.assertEqual(text.copy_number(q, 0, "diameter"), 12.75)
        self.assertEqual(text.copy_number(q, 1, "twist"), -90)
        coverage = codec().coverage([q])
        self.assertEqual((coverage["words"], coverage["unseen"], coverage["unknown"]), (7, 1, 0))
        self.assertGreater(coverage["pieces"], 7)
        self.assertEqual(
            text.align_phrases("slates 1.275 cm. plated -90°", q, {"twist": "plated -90°"}),
            {"twist": (4, 6)},
        )
        with self.assertRaises(ValueError):
            text.parse("slates " * (1 + text.INFERENCE_LIMIT), limit=text.INFERENCE_LIMIT)

    @torch.inference_mode()
    def test_fixed_capacity_and_unseen_batch_invariance(self):
        word = text.Designer(len(VOCAB), **FLAGS).eval()
        model = text.Designer(len(VOCAB), piece_vocab=VOCAB, **FLAGS).eval()
        self.assertEqual(
            sum(p.numel() for p in word.parameters()), sum(p.numel() for p in model.parameters())
        )
        self.assertEqual(word.state_dict().keys(), model.state_dict().keys())
        q, other = (text.parse(t) for t in ("slates 20 mm", "unseen parts 0.1 cm"))
        known = text.parse("plates 20 mm")
        for encoder in (word, model):
            raw = encoder(text.encode([known], VOCAB, 4))
            observed = text.forward_batch(encoder, [known], VOCAB, 4)
            for x, y in zip(raw, observed, strict=True):
                torch.testing.assert_close(x, y)
        single = text.forward_batch(model, [q], VOCAB, 5)
        combined = text.forward_batch(model, [other, q], VOCAB, 5)
        for x, y in zip(single, combined, strict=True):
            torch.testing.assert_close(x[0], y[1], rtol=1e-4, atol=1e-5)
        self.assertFalse(torch.allclose(single.roles, model(text.encode([q], VOCAB, 5)).roles))
        self.assertEqual(len(model.pieces.lookup), len(VOCAB))
        with self.assertRaisesRegex(ValueError, "unmatched word list"):
            text.forward_batch(model, [q], VOCAB[::-1], 5)

    def test_fingerprint_bound_to_restore(self):
        model = text.Designer(len(VOCAB), piece_vocab=VOCAB, **FLAGS).eval()
        record = dict(
            schema=text.SUBWORD_SCHEMA,
            vocab=VOCAB,
            fields=text.ASSEMBLY_FIELDS,
            ops=text.ASSEMBLY_OPS,
            weights=model.state_dict(),
            metrics=dict(tokenizer="pieces", inventory=codec().fingerprint),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(record, path)
            restored, _ = text.restore(path)
            self.assertFalse(restored.training)
            torch.testing.assert_close(restored.mixing, model.mixing)
            record["metrics"]["inventory"] = "changed"
            torch.save(record, path)
            with self.assertRaisesRegex(ValueError, "inventory"):
                text.restore(path)
        self.assertEqual(
            train_design._schema(dict(FLAGS, tokenizer="pieces"), True), text.SUBWORD_SCHEMA
        )
        self.assertEqual(
            train_design._schema(dict(FLAGS, tokenizer="words"), True), text.GROUNDING_SCHEMA
        )

    def test_review_states_both_vocabulary_denominators(self):
        sentence = "slates 1.125 cm"
        q = text.parse(sentence)
        withheld = text.Proposal(None, "clarify")
        review = inspect_phrases.render(
            sentence, q, VOCAB, withheld, [], drafts=[withheld] * 3, subwords=True
        )
        self.assertIn("GEN-74", review)
        self.assertIn("Unknown tokens 1/3", review)
        self.assertIn("unknown pieces (0.00%)", review)
        self.assertIn("1.125 cm", review)
