"""Small inference-only tests. No optimizer, private inputs or downloaded weights."""

from pathlib import Path
import tempfile
import unittest

import torch

from formacad.cli import design
from formacad.data import design_grounding
from formacad.inspect import design_consensus
from formacad.models import design_text as text
from scripts import train_assemblies as train, train_design


class PhraseModel(unittest.TestCase):
    def test_literal_normalization_and_identical_values(self):
        sentence = "Shaft wall 2 mm\nShell 2mm; tolerance +/- 0.02 mm"
        req = text.parse(sentence, bindings=True)
        phrases = {
            "wall": "Shaft wall 2 mm",
            "shell": "Shell 2mm",
            "tolerance": "tolerance +/- 0.02 mm",
        }
        expected = {"wall": (0, 3), "shell": (5, 7), "tolerance": (9, 12)}
        self.assertEqual(text.align_phrases(sentence, req, phrases), expected)
        for literal in ("not stated", "2", "2 mm\nShell 2mm", "hell 2mm", "Shell"):
            with self.assertRaises(ValueError):
                text.align_phrases(sentence, req, {"wall": literal})
        with self.assertRaises(ValueError):
            text.align_phrases("OD 7, OD 7", text.parse("OD 7, OD 7"), {"diameter": "OD 7"})

    @torch.inference_mode()
    def test_endpoint_loss_and_missing_spans(self):
        item, *_, phrases = design_grounding.annotated(420_000)
        req = text.parse(item.text, bindings=True, limit=192)
        gold = text.align_phrases(item.text, req, phrases)
        scores = torch.zeros(len(req.tokens), len(text.ASSEMBLY_FIELDS), 2)
        labels = torch.full(scores.shape[1:], -100)
        for field, (a, b) in gold.items():
            col = text.ASSEMBLY_FIELDS.index(field)
            scores[a, col, 0] = scores[b, col, 1] = 50
            labels[col] = torch.tensor([a, b])
            self.assertLessEqual(a, req.positions[item.roles.index(field)])
            self.assertLessEqual(req.positions[item.roles.index(field)], b)
        self.assertEqual(text.support_spans(req, scores), gold)
        self.assertLess(float(train.endpoint_loss(scores[None], labels[None])), 1e-5)
        self.assertGreater(float(train.endpoint_loss(scores.flip(-1)[None], labels[None])), 5)
        self.assertEqual(float(train.endpoint_loss(scores[None], labels[None].fill_(-100))), 0)
        scores.zero_()
        scores[-1, :, 1] = 10
        self.assertFalse(text.support_spans(req, scores))
        with self.assertRaises(ValueError):
            text.support_spans(req, scores[:-1])

    @torch.inference_mode()
    def test_grounded_checkpoint_mask_and_decode(self):
        req = text.parse("bush wall 2 mm")
        vocab = text.vocabulary([req])
        options = dict(extended=True, bindings=True, relations=True)
        model = text.Designer(len(vocab), **options, grounding=True).eval()
        out = model(text.encode([req], vocab, 9))
        self.assertTrue(out.endpoints[:, 4:].lt(-1e6).all())
        pred = text.predictions(model, [req], out)
        legacy = text.RelationOutput(*out[:-1])
        self.assertEqual(pred, text.predictions(model, [req], legacy))
        self.assertEqual(
            text.GROUNDING_SCHEMA, train_design._schema(dict(grounding=True, **options), True)
        )
        self.assertEqual(train.GROUNDING_SEEDS, design_consensus.GROUNDING_SEEDS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            saved = dict(
                schema=text.GROUNDING_SCHEMA,
                fields=text.ASSEMBLY_FIELDS,
                ops=text.ASSEMBLY_OPS,
                vocab=vocab,
                weights=model.state_dict(),
            )
            torch.save(saved, path)
            restored, _ = text.restore(path)
            self.assertTrue(restored.grounding)
            prompt = path.with_suffix(".txt")
            prompt.write_text("bush wall 2 mm")
            with self.assertRaisesRegex(ValueError, "calibrated"):
                design.generate(prompt, path)
            torch.save({**saved, "schema": text.RELATION_SCHEMA}, path)
            with self.assertRaisesRegex(ValueError, "fields"):
                text.restore(path)

    def test_control_requires_grounding(self):
        with self.assertRaises(ValueError):
            train.release(control=True)
        with self.assertRaises(ValueError):
            text.Designer(12, grounding=True)
