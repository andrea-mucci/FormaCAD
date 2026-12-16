"""Gen-71 isolation, paired controls, abstention and reporting. No checkpoints."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from formacad.inspect import design_consensus, design_scope
from formacad.models import design_text
from scripts import check_dialogue as audit, dialogue_benchmark as study, report_references
from scripts import train_assemblies
from scripts.assembly_benchmark import Case
from scripts.design_benchmark import grade


ASK = design_text.Proposal(None, "clarify")
POLICY = dict(votes=3, threshold=0.95)


class GroundingStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = study.panel(grounding=True)
        cls.fresh = cls.panel[4056:]

    def test_independent_release_and_prior_review(self):
        self.assertEqual(
            study._seeds(False, False, grounding=True), train_assemblies.GROUNDING_SEEDS
        )
        self.assertEqual(
            study._prior_seeds(False, False, grounding=True), design_consensus.SCOPE_SEEDS
        )
        self.assertEqual(len(self.panel), 4440)
        self.assertEqual(sum(c.split == "references" for c in self.panel), 384)
        self.assertTrue(all(c.split == "fresh" for c in self.fresh))
        self.assertTrue(all(c.split != "fresh" for c in self.panel[:4056]))
        with patch.object(study, "digest", return_value="fingerprint"):
            protocol = study.freeze(self.panel, Path("new"), Path("old"), grounding=True)
        self.assertIn("formacad.eval.design_attribution", protocol["source"])
        self.assertIn("formacad.data.design_grounding", protocol["source"])
        self.assertNotIn("diagnostics", protocol)
        self.assertEqual(
            protocol["promotion"]["require_shaft_vote_gain"],
            ["dialogue", "components", "pairs", "references", "fresh"],
        )
        self.assertEqual(protocol["votes"], [3])
        with self.assertRaisesRegex(ValueError, "development"):
            study.calibrate(self.panel[1:4057], [[ASK] * 3] * 4056, grounding=True)
        with self.assertRaisesRegex(ValueError, "unmatched quantities"):
            study._check_matched_numbers(
                [self.fresh[0], replace(self.fresh[1], text="Alter 1.0 mm."), *self.fresh[2:]]
            )

    def test_label_swaps_and_ambiguous_measurements(self):
        twins = [(c, {}) for c in self.fresh if c.family in {"shaft", "planter"} and c.target]
        ci = study.clustered_interval(
            [1, -1] * 72, twins, np.random.default_rng(42), grounding=True
        )
        self.assertEqual(ci, [0.0, 0.0])
        row = dict(tokens=10, prior_tokens=10, unknown=0, prior_unknown=1)
        fresh = [
            (c, row, dict(test=[design_text.Proposal(c.target, "draft") if c.target else ASK]))
            for c in self.fresh
        ]
        result = audit._twins(fresh, ["test"], grounding=True)
        self.assertEqual(result["shaft"]["test"], dict(n=48, both=48, exchanged=48))
        self.assertEqual(result["planter"]["test"], dict(n=24, both=24, exchanged=24))
        counts = audit._omissions(fresh, ["test"], grounding=True)
        self.assertEqual(counts["attempts"], 64)
        self.assertEqual(counts["arms"]["test"]["exact"], 0)

    def test_both_generations_use_the_same_reviewer(self):
        case = Case("fresh", "plate", "omission", "Plate 10 mm", None)
        vocab = design_text.vocabulary([design_text.parse(case.text)])
        row = dict(
            split="fresh",
            family="plate",
            issue="omission",
            tokens=3,
            prior_tokens=3,
            unknown=0,
            prior_unknown=0,
        )
        for arm in study.RELATION_ARMS:
            n = (
                3
                if arm
                in {"previous", "network", "review", "previous_review", "no_owner", "no_issue"}
                else 1
            )
            row[arm] = [grade(ASK, None)] * n
        with patch.object(design_scope, "decide", wraps=design_scope.decide) as decide:
            audit._review(
                case,
                row,
                study.RELATION_ARMS,
                vocab,
                vocab,
                POLICY,
                grounding=True,
                relations=True,
                bindings=True,
                prior_policy=POLICY,
            )
        self.assertEqual(decide.call_count, 2)

    def test_table_generations_and_denominators(self):
        self.assertEqual(set(report_references.GROUNDING_LABELS), set(study.RELATION_ARMS))
        group = dict(tokens=100, unknown=3, prior_tokens=100, prior_unknown=5, arms={})
        for arm in study.RELATION_ARMS:
            n = 6 if arm in {"network", "previous"} else 2
            group["arms"][arm] = dict(fields=dict(span=dict(n=n, bound=1, exact=1, mae=0.0)))
        tables = audit.dimension_tables(dict(complete=group, vocab=[517, 600]), grounding=True)
        self.assertIn("e · Gen-70 | 517 at 5.00% | 1/6", tables)
        self.assertIn("f · Gen-71 | 600 at 3.00% | 1/6", tables)
        self.assertIn("f · Gen-71 vote | 600 at 3.00% | 1/2", tables)
        for block in tables.split("\n\n"):
            if block.startswith("|"):
                self.assertEqual([r[2] for r in block.splitlines()[2:]], list("abcdef"))
