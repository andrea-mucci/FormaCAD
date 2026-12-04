"""Whole-design attention, attachment semantics, and control checks."""

import hashlib
import json
import unittest
import torch
from cadbench import context as c, frame

PROMPT = (
    "Plate, width 340 mm, depth 160 mm, thickness 16 mm. "
    "Round boss, center X -80 mm, center Y 10 mm, height 9 mm, diameter 4 cm. "
    "Round boss, center X 80 mm, center Y 10 mm, height 12 mm, diameter 36 mm. "
    "Drill through the boss and plate, on the tallest boss, local X 6 mm, local Y 2 mm, diameter 4 mm. "
    "Blind pocket, attach to the earliest boss, local X -6 mm, local Y 1 mm, diameter 5 mm, recess depth 4 mm."
)


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = c.load()

    def test_selected_by_validation(self):
        report = json.loads((c.OUT / "training.json").read_text())

        def loss(r):
            return min(v["validation"]["loss"] for v in r["history"])

        best = min(report["runs"], key=loss)
        self.assertEqual(best["seed"], report["selected_seed"])
        self.assertEqual(
            hashlib.sha256(c.WEIGHTS.read_bytes()).hexdigest(), best["checkpoint_sha256"]
        )

    def test_selector_change_requires_attention(self):
        # The eligible rows and the CNN input stay fixed when the selector changes.
        other = PROMPT.replace("tallest", "shortest")
        self.assertEqual(self.model.pointers(PROMPT), {3: 2, 4: 1})
        self.assertEqual(self.model.pointers(other), {3: 1, 4: 1})
        diagonal = c.load(ablate=True)
        self.assertEqual(diagonal.pointers(PROMPT), diagonal.pointers(other))

    def test_move_stock_and_reverse_ranking(self):
        parts = PROMPT.rstrip(".").split(". ")
        moved = ". ".join(parts[1:] + parts[:1]) + "."
        proposal = self.model.inspect(moved)
        self.assertEqual(proposal["stock_clause"], 4)
        self.assertEqual(proposal["trace"][2]["pointer"]["nominal_check"], 2)
        self.assertEqual(proposal["mode"], "context")
        self.assertEqual(self.model.pointers(moved.replace("9 mm", "15 mm"))[3], 1)
        self.assertEqual(proposal["request"]["features"][2]["parent"], 2)
        self.assertTrue(proposal["questions"])

    def test_symbolic_and_ties(self):
        symbolic = c.load(symbolic=True)
        self.assertEqual(symbolic.pointers(PROMPT.replace("tallest", "widest"))[3], 1)
        for model in (self.model, symbolic):
            with self.assertRaisesRegex(ValueError, "More than one"):
                model.inspect(PROMPT.replace("9 mm", "12 mm"))
            with self.assertRaisesRegex(ValueError, "just one"):
                model.inspect(PROMPT.replace("tallest", "first tallest"))

    def test_ordinal_stays_authoritative(self):
        a = self.model.inspect(PROMPT.replace("tallest boss", "first feature"))
        self.assertEqual(a["request"]["features"][2]["parent"], 1)

    def test_padding_and_pointer_masks(self):
        net = self.model.design
        x = torch.zeros(1, 5, 48 + 9 + len(c.SELECTORS))
        valid = torch.tensor([[True, True, True, True, False]])
        eligible = torch.tensor([[False, True, True, False, False]])
        with torch.inference_mode():
            for diagonal in (False, True):
                p, d = net(x, valid, eligible, diagonal)
                self.assertTrue(p.masked_select(~eligible).isneginf().all())
                self.assertTrue(d.isfinite().all())
                short, b = net(x[:, :4], valid[:, :4], eligible[:, :4], diagonal)
                torch.testing.assert_close(short, p[:, :4], atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(b, d[:, :4], atol=2e-5, rtol=1e-5)

    def test_incompatible_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            c.Parser(dict(version=1, cnn_sha256="mismatch"))
        self.assertEqual(
            c.sha(frame.CONTROL), json.loads((c.OUT / "training.json").read_text())["cnn_sha256"]
        )
