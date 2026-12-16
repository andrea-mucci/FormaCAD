"""Fixed capacity, occurrence targets and independent selection checks."""

from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from formacad.data import design_grounding, design_retention as training
from formacad.inspect import design_consensus
from formacad.models import design_text
from scripts import dialogue_benchmark as study, train_assemblies, train_design


class RetentionStudy(unittest.TestCase):
    def test_six_variants_share_a_drawing(self):
        self.assertEqual(training.TRAIN_SIZE, design_grounding.TRAIN_SIZE)
        self.assertEqual(training.PREFIX, 468_000)
        for i in [0, training.PREFIX - 1]:
            self.assertEqual(training.annotated(i), design_grounding.annotated(i))
            self.assertEqual(training.focus(i), ())
        for index in [-1, True, 2.0, training.TRAIN_SIZE]:
            for method in (training.annotated, training.focus):
                with self.assertRaises(ValueError):
                    method(index)
        for group in (*range(70), training.GROUPS - 1):
            start = training.PREFIX + group * 6
            rows = [training.annotated(i) for i in range(start, start + 6)]
            self.assertEqual([r[4] for r in rows], ["complete"] * 4 + ["omission", "conflict"])
            self.assertEqual(len({r[0].text for r in rows}), 6)
            graph = rows[0][0].target
            field = rows[4][1]
            pos = rows[0][0].roles.index(field)
            focus = [training.focus(i) for i in range(start, start + 6)]
            self.assertEqual(focus[:2], [((pos, field),)] * 2)
            self.assertEqual(focus[2], ((pos, "ignore"), (pos + 1, field)))
            self.assertEqual(focus[3], ((pos, field), (pos + 1, "ignore")))
            self.assertEqual(focus[4:], [((pos, "ignore"),), ()])
            streams = []
            for item, _, turn, basis, issue, spans in rows:
                q = design_text.parse(item.text, bindings=True, limit=132)
                streams.append(q.numbers)
                if issue != "complete":
                    self.assertIsNone(item.target)
                    self.assertIsNone(spans)
                    continue
                a, b = design_text.align_phrases(item.text, q, spans)[field]
                self.assertIn(q.positions[item.roles.index(field)], range(a, b + 1))
                p = design_text.assemble(q, graph.ops, item.roles, direction=turn, basis=basis)
                self.assertEqual(p.program, graph)
                self.assertEqual(p.roles, item.roles)
            self.assertEqual(streams[0], streams[1])
            self.assertEqual(streams[0], streams[4])
            self.assertEqual(
                streams[3],
                streams[2][:pos] + streams[2][pos : pos + 2][::-1] + streams[2][pos + 2 :],
            )
            self.assertEqual(streams[5], streams[2 if group % 2 else 3])

    def test_loss_counts_occurrences_and_ignores_padding(self):
        scores = torch.tensor([[[6.0, -1.0], [-1.0, 6.0], [8.0, -3.0]]])
        labels = torch.tensor([[0, 1, -100]])
        self.assertLess(float(train_assemblies.focal_loss(scores, labels)), 0.001)
        self.assertGreater(float(train_assemblies.focal_loss(scores.flip(-1), labels)), 6)
        self.assertEqual(train_assemblies.focal_loss(scores, torch.full_like(labels, -100)), 0)
        self.assertEqual(train_design.schedule(training.TRAIN_SIZE)["updates"], 16128)
        self.assertEqual(train_assemblies.RETENTION_SEEDS, train_assemblies.GROUNDING_SEEDS)
        with self.assertRaises(ValueError):
            train_assemblies.release(retention=True, amendments=True)
        with self.assertRaises(ValueError):
            design_consensus.load(Path("unused"), retention=True, grounding=True)

    def test_freeze_and_holdout(self):
        cases = study.panel(retention=True)
        self.assertEqual(len(cases), 5208)
        self.assertEqual(sum(c.split == "revisions" for c in cases), 384)
        with patch.object(study, "digest", return_value="locked"):
            plan = study.freeze(cases, Path("new"), Path("old"), retention=True)
        self.assertEqual(plan["development"], 4824)
        self.assertEqual(plan["seeds"], [7100, 7101, 7102])
        self.assertEqual(plan["corrections"]["focus_weights"], [0.15, 0.0])
        self.assertIn("formacad.inspect.design_measurements", plan["source"])
        self.assertIn("formacad.data.design_retention", plan["source"])
        self.assertIn("formacad.eval.design_retention", plan["source"])
        self.assertEqual(plan["promotion"]["require_shaft_vote_gain"][-2:], ["revisions", "fresh"])
        with self.assertRaisesRegex(ValueError, "development"):
            study.calibrate(cases[1:4825], [], retention=True)

    def test_occurrence_report_and_unresolved_request(self):
        from scripts.inspect_phrases import render

        sentence = "Plate. Length 100 mm; use width 60 mm, not width 50 mm; thickness 5 mm."
        q = design_text.parse(sentence, bindings=True)
        proposal = design_text.assemble(q, ("plate",), ("length", "width", "ignore", "thickness"))
        ask = design_text.Proposal(None, "clarify")
        for decision in (proposal, ask):
            page = render(
                sentence + "<script>",
                q,
                design_text.vocabulary([q]),
                decision,
                [],
                drafts=[proposal, proposal, ask],
            )
            self.assertIn("GEN-73", page)
            self.assertNotIn("<script>", page)
            self.assertIn("Unresolved", page)
            self.assertEqual(page.count("Superseded"), 2)
            self.assertEqual(page.count("<tr>"), 5)
            self.assertIn("Unknown tokens 0/", page)
