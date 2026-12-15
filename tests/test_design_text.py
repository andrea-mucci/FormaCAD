"""Small forward-only tests of text generation, storage and review."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from formacad.cli import design as cli
from formacad.data.design_schema import Program, FIELDS, OPS
from formacad.inspect import design_review
from formacad.kernel import design
from formacad.models import design_text as text
from scripts import train_design, design_benchmark


class TextDesign(unittest.TestCase):
    def setUp(self):
        self.words = "Make a plate. length 11 cm, width 60 mm, thickness 5 mm."
        self.plate = Program(("plate",), dict(length=110, width=60, thickness=5))
        self.request = text.parse(self.words)
        self.vocab = text.vocabulary([self.request])

    def test_graph_copies_and_rejects_bad_inputs(self):
        raw = self.plate.to_dict()
        graph = Program.from_dict(raw)
        raw["values"]["length"] = 200
        self.assertEqual(self.plate, graph)
        with self.assertRaises(TypeError):
            graph.values["length"] = 1
        for bad in (True, float("nan"), -float("inf"), "123", 10**400):
            with self.assertRaises(ValueError):
                design.edit(graph, length=bad)
        with self.assertRaises(ValueError):
            Program(("drill", "plate"), graph.values)

    def test_decoder_uses_supplied_values_and_no_target(self):
        roles = torch.zeros(len(self.request.tokens), len(text.ROLES))
        for pos, role in zip(self.request.positions, self.plate.values, strict=True):
            roles[pos, text.ROLES.index(role)] = 1
        logits = [10 if op == "plate" else -10 for op in OPS]
        proposal = text.decode(self.request, logits, roles, 0.01)
        self.assertEqual(proposal.program, self.plate)
        self.assertGreater(proposal.confidence, 0.95)
        self.assertIsNone(text.decode(self.request, logits, roles, 0.5).program)
        roles[self.request.positions[1]] = roles[self.request.positions[0]]
        self.assertIsNone(text.decode(self.request, logits, roles, 0).program)

    def test_guard_does_not_ignore_extra_quantities_or_units(self):
        good = text.Proposal(self.plate, "draft", 0.999)
        self.assertEqual(design_review.guard(self.request, good, self.vocab), good)
        for word in ("cm mm", "in", "", "mm", "ft", "cm 1 mm", "cm bevel", "cm 6 corner holes"):
            req = text.parse(self.words.replace("11 cm", "11 " + word))
            self.assertIsNone(design_review.guard(req, good, text.vocabulary([req])).program)
        for confidence in (float("nan"), 0.90):
            proposal = text.Proposal(self.plate, "draft", confidence)
            self.assertIsNone(design_review.guard(self.request, proposal, self.vocab).program)
        unknown = text.parse(self.words + " dovetail")
        self.assertIsNone(design_review.guard(unknown, good, self.vocab).program)

    def test_no_training_pilot_on_local_machine(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("torch.cuda.is_available", return_value=True),
        ):
            with self.assertRaises(RuntimeError):
                train_design.require_worker(True)
        with self.assertRaises(RuntimeError):
            train_design.require_worker(False)

    @torch.inference_mode()
    def test_local_restricted_restore_and_attention_mask(self):
        model = text.Designer(len(self.vocab)).eval()
        one = model(text.encode([self.request], self.vocab))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            record = dict(
                schema=text.SCHEMA,
                fields=FIELDS,
                ops=OPS,
                vocab=self.vocab,
                weights=model.state_dict(),
            )
            torch.save(record, path)
            restored, _ = text.restore(path)
            batch = restored(text.encode([self.request, text.parse("other")], self.vocab))
            torch.testing.assert_close(batch.operations[0], one.operations[0])
            record["weights"]["copy.weight"][0, 0] = float("nan")
            torch.save(record, path)
            with self.assertRaises(ValueError):
                text.restore(path)
        with self.assertRaises(ValueError):
            text.parse("word " * 150)

    def test_graph_reopen_revision_and_stale_links(self):
        ring = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=20, height=18, wall=4, clearance=0.6, tolerance=0.05),
        )
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "one", Path(tmp) / "two"
            cli.save(ring, {}, first)
            graph = first / "draft/graph.json"
            original = graph.read_bytes()
            cli.main(["--graph", str(graph), "--set", "diameter=46", "--output", str(second)])
            self.assertEqual(original, graph.read_bytes())
            saved = json.loads((second / "draft/graph.json").read_text())
            self.assertEqual(design_review.read_graph(saved).values["diameter"], 46)
            self.assertTrue((second / "draft/seat.step").is_file())
            saved["links"][0]["value"] = 111
            with self.assertRaises(ValueError):
                design_review.read_graph(saved)
            with self.assertRaises(ValueError):
                cli.changes(["diameter=43", "diameter=45"])

    def test_sampling_and_all_attempts(self):
        panel = list(design_benchmark.panel())
        self.assertEqual(len(panel), 1950)
        self.assertEqual(sum(row[-1] for row in panel), 140)
        asked = text.Proposal(None, "clarify")
        self.assertFalse(design_benchmark.grade(asked, self.plate)["exact"])
        self.assertTrue(design_benchmark.grade(asked, None)["exact"])
        self.assertFalse(design_benchmark.grade(text.Proposal(self.plate, "draft"), None)["exact"])
