"""Aggregate tests for exact phrase boundaries and equal-value distractors."""

import unittest
from unittest.mock import patch
from pathlib import Path
import torch

from formacad.models import design_text as text
from scripts import check_phrases, dialogue_benchmark, score_design_writers as writers


class EvidenceTests(unittest.TestCase):
    def test_blind_gold(self):
        cases = dialogue_benchmark.panel(grounding=True)[dialogue_benchmark.GROUNDING_DEV :]
        queries = dialogue_benchmark.queries(cases, bindings=True)
        gold = check_phrases.answer_key(cases, queries)
        self.assertEqual(sum(map(len, gold.values())), 864)
        self.assertTrue(all(cases[i].target.ops[0] == "shaft" for i in gold))

    def test_same_value_different_position(self):
        q = text.parse("wall 4 mm; shell 4 mm")
        scores = torch.zeros(len(q.tokens), len(text.ASSEMBLY_ROLES))
        scores[list(q.positions), text.ASSEMBLY_ROLES.index("wall")] = 10
        endpoints = torch.zeros(len(q.tokens), len(text.ASSEMBLY_FIELDS), 2)
        col = text.ASSEMBLY_FIELDS.index("wall")
        endpoints[4, col, 0] = endpoints[6, col, 1] = 10
        result = dict(check_phrases.localization(q, {"wall": (0, 2)}, scores, endpoints))
        self.assertEqual(
            result["wall"],
            dict(
                attempted=1,
                unique_role=0,
                valid=1,
                exact=0,
                gold_period=0,
                exact_without_period=0,
                correct_number=0,
                token_f1=0,
            ),
        )
        self.assertAlmostEqual(check_phrases.overlap((0, 2), (1, 2)), 0.8)
        self.assertEqual(check_phrases.overlap((0, 2), None), 0)

    def test_period_sensitivity_keeps_raw_boundary_score(self):
        q = text.parse("wall 4 mm.")
        endpoints = torch.zeros(4, len(text.ASSEMBLY_FIELDS), 2)
        col = text.ASSEMBLY_FIELDS.index("wall")
        endpoints[0, col, 0] = endpoints[2, col, 1] = 1
        scores = torch.zeros(4, len(text.ASSEMBLY_ROLES))
        result = dict(check_phrases.localization(q, {"wall": (0, 3)}, scores, endpoints))["wall"]
        self.assertEqual(
            (result["exact"], result["exact_without_period"], result["gold_period"]), (0, 1, 1)
        )

    def test_writer_quorum_and_version(self):
        rows = [("one", "private", None, "negative", "shaft")]
        with patch.object(writers.private_io, "read_unique") as read:
            self.assertEqual(
                writers.score(rows, Path(), Path(), grounding=True)["status"],
                "awaiting four completed forms",
            )
            read.assert_not_called()
        receipt = {"vocab": ["abc"]}
        with (
            patch.object(
                writers.train_assemblies, "release", return_value=([], [], receipt)
            ) as release,
            patch.object(writers.private_io, "read_unique", return_value=receipt),
            patch.object(
                writers.consensus, "load", return_value=([], receipt["vocab"], {})
            ) as load,
            patch.object(writers.train_design, "verify") as verify,
        ):
            writers._receipts(Path("current"), Path("previous"), grounding=True)
        release.assert_called_once_with(grounding=True)
        self.assertEqual(
            [x.kwargs for x in load.call_args_list], [dict(scope=True), dict(grounding=True)]
        )
        self.assertEqual(
            [x.kwargs["seeds"] for x in verify.call_args_list],
            [writers.consensus.SCOPE_SEEDS, writers.consensus.GROUNDING_SEEDS],
        )


class LocalReviewTests(unittest.TestCase):
    def test_equal_values_on_different_parts(self):
        from scripts.inspect_phrases import field_status

        q = text.parse("wall 4 mm; shell 4 mm")
        a, b = q.positions
        correct = ({"wall": (0, 2)}, {a: "wall", b: "shell"})
        self.assertEqual(field_status("wall", q, [correct] * 3), "Three matching predictions")
        wrong = ({"wall": (0, 2)}, {a: "shell", b: "wall"})
        self.assertEqual(
            field_status("wall", q, [correct, correct, wrong]), "Check number assignment"
        )
        self.assertEqual(
            field_status("wall", q, [correct, correct, ({}, {})]), "Check phrase boundaries"
        )

    def test_escaped_private_report_and_refusal(self):
        from scripts.inspect_phrases import render
        from formacad.data import design_grounding

        malicious = "<script>alert(4)</script>"
        q = text.parse(malicious)
        graph = design_grounding.example(420000).target
        page = render(
            malicious, q, text.vocabulary([q]), text.Proposal(graph, "draft"), [({}, {})] * 3
        )
        self.assertEqual(page.count("<details>"), 9)
        self.assertNotIn("<script>", page)
        self.assertIn("Content-Security-Policy", page)
        self.assertIn("&lt;script&gt;", page)
        refusal = render(malicious, q, text.vocabulary([q]), text.Proposal(None, "clarify"), [])
        self.assertIn("Clarification needed", refusal)
        self.assertNotIn("<details>", refusal)

    def test_structured_ablation_reuses_drawings_without_relabeling(self):
        from formacad.eval import design_attribution
        from scripts.check_shaft_forms import forms
        from scripts.check_shaft_swaps import shaft_twins

        self.assertEqual(len(shaft_twins(grounding=True)), 48)

        cases = list(forms(design_attribution))
        self.assertEqual(len(cases), 288)
        for i in range(0, len(cases), 3):
            block = cases[i : i + 3]
            numbers = [text.parse(c.text, bindings=True, limit=192).numbers for c in block]
            self.assertEqual(len(set(numbers)), 1)
            self.assertEqual(block[0].target, block[1].target)
            self.assertIsNone(block[2].target)
            self.assertEqual(
                text.assemble(
                    text.parse(block[0].text, bindings=True, limit=192),
                    block[0].target.ops,
                    (
                        "diameter",
                        "length",
                        "wall",
                        "height",
                        "flange",
                        "clearance",
                        "tolerance",
                        "span",
                        "shell",
                    ),
                ).program,
                block[0].target,
            )


class ReviewCounts(unittest.TestCase):
    def test_wrong_unanimous_raw_draft_stays_in_denominator(self):
        from scripts import assembly_benchmark, design_benchmark
        from formacad.data import design_grounding

        graph = design_grounding.example(420000).target
        negative = assembly_benchmark.Case("fresh", "shaft", "conflict", "", None)
        bad = design_benchmark.grade(text.Proposal(graph, "draft", 0.9), None)
        held = design_benchmark.grade(text.Proposal(None, "check-fit"), None)
        row = dict(network=[bad] * 3, review=[held] * 3, consensus=[held])
        result = check_phrases.review_effects([row], [negative], dict(votes=3, threshold=0.8))
        counts = result["counts"]["negative"]
        self.assertEqual(counts["requests"], 1)
        self.assertEqual(counts["raw_vote_wrong"], 1)
        self.assertEqual(counts["reviewed_exact"], 1)
        self.assertEqual(result["individual_reasons"]["negative_incorrect"]["check-fit"], 3)
