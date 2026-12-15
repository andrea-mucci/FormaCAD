"""Offline v4 inference, safety boundaries and label accounting. No optimizer steps."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from formacad.cli import design
from formacad.data.design_schema import Program, ASSEMBLY_FIELDS, ASSEMBLY_OPS
from formacad.inspect import design_consensus
from formacad.models import design_text as text
from scripts import train_assemblies as train, dialogue_benchmark as benchmark, train_design


class TestBindings(unittest.TestCase):
    def test_numeric_contracts_remain_distinct(self):
        raw = "tol +/-0.035 mm, sweep -85 degrees"
        self.assertEqual(text.parse(raw, clauses=True).numbers, ("-0.035", "-85"))
        self.assertEqual(text.parse(raw, bindings=True).numbers, ("0.035", "-85"))
        self.assertEqual(
            text.parse(raw, bindings=True), text.parse(raw.replace("+/-", "±"), bindings=True)
        )
        self.assertEqual(text.parse("x +0.3 mm", bindings=True).numbers, ("+0.3",))

    def test_direction_and_gap_copy(self):
        ops = ("planter", "spiral", "saucer")
        roles = ("diameter", "height", "wall", "floor", "ribs", "twist", "clearance")
        req = text.parse("92 mm 103 mm 3 mm 6 mm 9 80 deg 0.41 cm")
        draft = text.assemble(req, ops, roles, direction="clockwise", basis="diametral")
        self.assertEqual(draft.program.values["twist"], -80)
        self.assertEqual(draft.program.values["clearance"], 2.05)
        signed = text.parse("92 mm 103 mm 3 mm 6 mm 9 +80 deg 0.41 cm")
        self.assertIsNone(text.assemble(signed, ops, roles, direction="clockwise").program)
        ring = text.parse("22 mm 10 mm 15 mm 4 mm 0.0315 cm 0.03 mm")
        roles = ("diameter", "bore", "height", "wall", "clearance", "tolerance")
        p = text.assemble(ring, ("ring", "seat"), roles, basis="radial")
        self.assertEqual(p.program.values["clearance"], 0.63)
        self.assertEqual(train.targets(p.program, None, None, "radial"), (0, -100, 0))

    def test_missing_is_distinct_from_generic_ask(self):
        labels = train.targets(None, "flange", None, None)
        self.assertEqual(labels, (text.MISSING.index("flange"), -100, -100))
        self.assertEqual(train.targets(None, None, None, None), (-100,) * 3)
        missing = torch.zeros(len(text.MISSING))
        missing[labels[0]] = 0.9
        q = text.parse("shaft")
        for ask in (0.01, 0.99):
            p = text.decode(q, (), None, ask, extended=True, binding=(missing, None, None))
            self.assertEqual(p.reason, "missing-flange")
            self.assertIsNone(p.program)
        self.assertIn("flange", design.clarification(p.reason, 0))

    @torch.inference_mode()
    def test_restoration_and_masked_losses(self):
        vocab = [*text.SPECIAL, "shaft"]
        q = text.parse("shaft")
        with torch.random.fork_rng():
            model = text.Designer(len(vocab), extended=True, bindings=True).eval()
        out = model(text.encode([q], vocab, 1))
        self.assertEqual(out.roles.shape, (1, 1, len(ASSEMBLY_FIELDS) + 1))
        self.assertEqual(out.operations.shape, (1, len(ASSEMBLY_OPS)))
        self.assertEqual([x.shape[1] for x in out[3:]], [len(text.MISSING), 3, 2])
        loss = train.binding_loss(out, torch.full((1, 1), -100), torch.full((1, 3), -100))
        self.assertEqual(loss.item(), 0)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "6800.pt"
            saved = dict(
                schema=text.BINDING_SCHEMA,
                vocab=vocab,
                fields=ASSEMBLY_FIELDS,
                ops=ASSEMBLY_OPS,
                weights=model.state_dict(),
            )
            torch.save(saved, path)
            restored, _ = text.restore(path)
            self.assertEqual(text.predict(restored, vocab, [q]), text.predict(model, vocab, [q]))
            request = Path(name) / "query"
            request.write_text("shaft")
            with self.assertRaisesRegex(ValueError, "calibrated"):
                design.generate(request, path)
            torch.save({**saved, "schema": text.CLAUSE_SCHEMA}, path)
            with self.assertRaises(ValueError):
                text.restore(path)

    def test_approval_and_voting(self):
        self.assertEqual(train.BINDING_SEEDS, design_consensus.BINDING_SEEDS)
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(RuntimeError):
            train_design.require_worker(True)
        self.assertEqual(train_design._schema(dict(bindings=True), True), text.BINDING_SCHEMA)
        target = Program(("plate",), dict(width=30, length=60, thickness=3))
        case = benchmark.assembly.Case("ordinary", "plate", "", "plate", target)
        raw = text.Proposal(target, "draft", 0.90)
        no = text.Proposal(None, "clarify")
        n = benchmark.BINDING_DEV
        selected = benchmark.calibrate([case] * n, [[raw, raw, no]] * n, bindings=True)
        self.assertEqual(selected["votes"], 3)
        with self.assertRaises(ValueError):
            benchmark.calibrate([case] * benchmark.DEV, [[raw] * 3] * benchmark.DEV, bindings=True)


class DiagnosticTests(unittest.TestCase):
    def test_only_one_head_is_suppressed_per_variant(self):
        from scripts.check_binding_heads import _variants, _reference
        from formacad.eval import design_components

        answers = [_reference(row) for row in design_components.records()]
        self.assertEqual(sum("basis" in x for x in answers), 120)
        self.assertEqual(sum(x.get("direction") == "clockwise" for x in answers), 12)
        q = text.parse("92 mm 103 mm 3 mm 6 mm 9 80 deg 4.1 mm")
        ops = ("planter", "spiral", "saucer")
        logits = [10 if op in ops else -10 for op in ASSEMBLY_OPS]
        roles = torch.zeros((len(q.tokens), len(text.ASSEMBLY_ROLES)))
        for position, field in zip(q.positions, text.required(ops), strict=True):
            roles[position, text.ASSEMBLY_ROLES.index(field)] = 1
        missing = torch.zeros(len(text.MISSING))
        missing[0] = 1
        direction = torch.tensor([0.0, 1.0, 0.0])
        basis = torch.tensor([0.0, 1.0])
        choices = dict(_variants(q, logits, roles, 0, missing, direction, basis))
        expected = choices["ordinary"].program
        self.assertEqual(expected, choices["no_missing"].program)
        self.assertEqual((expected.values["twist"], expected.values["clearance"]), (-80, 2.05))
        self.assertEqual(choices["no_direction"].program.values, {**expected.values, "twist": 80})
        self.assertEqual(choices["no_basis"].program.values, {**expected.values, "clearance": 4.1})

    def test_replay_preserves_thresholds_and_graphs(self):
        from scripts.check_binding_heads import replay_delta

        saved = dict(draft={"width": 3.2}, confidence=0.95, exact=True, reason="draft")
        live = dict(saved, confidence=0.95000005)
        self.assertAlmostEqual(replay_delta(live, saved), 5e-8)
        self.assertEqual(saved["confidence"], 0.95)
        for changes in (
            dict(confidence=0.94999999),
            dict(confidence=0.9501),
            dict(confidence=float("nan")),
            dict(exact=False),
            dict(reason="clarify"),
            dict(draft={"width": 3.21}),
        ):
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                replay_delta({**live, **changes}, saved)
