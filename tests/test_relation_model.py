"""Offline v5 schema, ownership, refusal and clustered evaluation contracts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from formacad.cli import design
from formacad.data import design_relations, design_schema
from formacad.inspect import design_consensus
from formacad.models import design_text as text
from scripts import check_dialogue, dialogue_benchmark as bench, train_assemblies as train
from scripts import train_design

SHAFT = ("shaft", "bushings", "housing", "spacer")


class ComponentTests(unittest.TestCase):
    def test_owner_depends_on_program(self):
        for ops, role, owner in [
            (SHAFT, "wall", "bushings"),
            (SHAFT, "shell", "housing"),
            (SHAFT, "height", "bushings"),
            (SHAFT, "length", "shaft"),
            (SHAFT, "span", "housing"),
            (SHAFT, "clearance", "fit"),
            (("planter",), "wall", "planter"),
            (("planter",), "floor", "floor"),
            (("planter", "saucer"), "clearance", "saucer"),
            (("ring", "seat"), "wall", "seat"),
        ]:
            with self.subTest(role=role, owner=owner):
                self.assertEqual(text.owner_targets(ops, (role,)), (text.OWNERS.index(owner),))

    def test_ownership_preserves_group_mass(self):
        roles = torch.zeros(2, len(text.ASSEMBLY_ROLES))
        wall, shell = (text.ASSEMBLY_ROLES.index(k) for k in ("wall", "shell"))
        roles[:, [wall, shell, 0]] = torch.tensor([0.45, 0.4, 0.15])
        owner = torch.zeros(2, len(text.OWNERS))
        owner[0, text.OWNERS.index("housing")] = 12
        owner[1, text.OWNERS.index("bushings")] = 12
        new = text.component_probs(SHAFT, roles, owner)
        self.assertEqual(new.argmax(1).tolist(), [shell, wall])
        torch.testing.assert_close(new[:, 0], roles[:, 0])
        torch.testing.assert_close(new.sum(1), roles.sum(1))
        self.assertTrue(torch.equal(roles, text.component_probs(("plate",), roles, owner)))
        self.assertEqual(roles.argmax(1).tolist(), [wall, wall])

    def test_issue_precedes_spurious_missing_prediction(self):
        q = text.parse("add a keyway")
        missing = torch.zeros(len(text.MISSING))
        missing[text.MISSING.index("wall")] = 1
        for label, reason in (
            ("unsupported", "unsupported-feature"),
            ("conflict", "conflicting-instructions"),
            ("omission", "missing-wall"),
        ):
            issue = torch.zeros(len(text.ISSUES))
            issue[text.ISSUES.index(label)] = 1
            proposal = text.decode(
                q, (), None, 0.99, extended=True, binding=(missing, None, None), issue=issue
            )
            self.assertEqual(proposal, text.Proposal(None, reason))
            self.assertTrue(design.clarification(reason, 0))

    @torch.inference_mode()
    def test_labels_losses_and_checkpoint(self):
        rows = [design_relations.example(i) for i in (260000, 260001, 260007)]
        requests = [text.parse(row.text, bindings=True, limit=192) for row in rows]
        vocab = text.vocabulary(requests)
        labels = train.owner_labels(rows, requests, 192)
        self.assertTrue(labels[2].eq(-100).all())
        self.assertEqual(labels[0].ne(-100).sum().item(), len(rows[0].roles))
        for i in (0, 1):
            self.assertEqual(
                labels[i, list(requests[i].positions)].tolist(),
                list(text.owner_targets(rows[i].target.ops, rows[i].roles)),
            )
        self.assertNotEqual(
            labels[0, list(requests[0].positions)].tolist(),
            labels[1, list(requests[1].positions)].tolist(),
        )
        with torch.random.fork_rng():
            model = text.Designer(len(vocab), extended=True, bindings=True, relations=True).eval()
        out = model(text.encode(requests, vocab, width=192))
        self.assertEqual(out.issue.shape, (3, 4))
        self.assertEqual(out.owner.shape, (3, 192, len(text.OWNERS)))
        empty = torch.full_like(labels, -100)
        ignored = torch.full((3, 4), -100)
        self.assertEqual(train.relation_loss(out, empty, ignored, empty).item(), 0)
        self.assertGreater(train.relation_loss(out, empty, ignored, labels).item(), 0)
        schema = train_design._schema(dict(relations=True, bindings=True), extended=True)
        self.assertEqual(schema, text.RELATION_SCHEMA)
        self.assertEqual(train.RELATION_SEEDS, design_consensus.RELATION_SEEDS)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "6900.pt"
            saved = dict(
                schema=schema,
                vocab=vocab,
                fields=design_schema.ASSEMBLY_FIELDS,
                ops=design_schema.ASSEMBLY_OPS,
                weights=model.state_dict(),
            )
            torch.save(saved, path)
            restored, _ = text.restore(path)
            self.assertTrue(restored.relations)
            self.assertEqual(
                text.predict(restored, vocab, requests), text.predict(model, vocab, requests)
            )
            prompt = Path(name) / "input"
            prompt.write_text("shaft")
            with self.assertRaisesRegex(ValueError, "calibrated"):
                design.generate(prompt, path)
            torch.save({**saved, "schema": text.BINDING_SCHEMA}, path)
            with self.assertRaises(ValueError):
                text.restore(path)


class StudyTests(unittest.TestCase):
    def test_fresh_panel_cannot_select_threshold(self):
        panel = bench.panel(relations=True)
        self.assertEqual(len(panel), 3672)
        self.assertEqual(len({c.text for c in panel}), 3672)
        self.assertEqual(sum(c.split == "fresh" for c in panel), 384)
        self.assertEqual(sum(c.split == "components" for c in panel), 384)
        no = text.Proposal(None, "clarify")
        with self.assertRaises(ValueError):
            bench.calibrate(panel[-3288:], [[no] * 3] * 3288, relations=True)
        policy = bench.calibrate(panel[:3288], [[no] * 3] * 3288, relations=True)
        self.assertEqual(policy, dict(votes=3, threshold=0.999))

    def test_swap_pairs_are_resampled_together(self):
        rows = [c for c in bench.panel(relations=True) if c.split == "fresh"]
        shafts = [(c, {}) for c in rows if c.family == "shaft" and c.target]
        # Every twin pair has zero total effect, even though each member changes.
        ci = bench.clustered_interval([1.0, -1.0] * 48, shafts, np.random.default_rng(42))
        self.assertEqual(ci, [0.0, 0.0])
        fake = [(c, {}, dict(test=[text.Proposal(c.target, "draft")])) for c in rows]
        result = check_dialogue._twins(fake, ["test"])
        self.assertEqual(result["shaft"]["test"], dict(n=48, both=48, exchanged=48))
        self.assertEqual(result["planter"]["test"], dict(n=24, both=24, exchanged=24))
