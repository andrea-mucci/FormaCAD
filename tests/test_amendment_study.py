"""Tests for Gen-72 study isolation and aggregate-only revision diagnostics."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from formacad.eval import design_revisions as panel
from formacad.inspect import design_consensus
from formacad.models import design_text
from scripts import check_amendments as amendments
from scripts import check_dialogue, check_phrases, check_shaft_forms
from scripts import dialogue_benchmark as study, train_assemblies


class AmendmentStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = study.panel(amendments=True)
        cls.fresh = cls.panel[4440:]
        cls.requests = study.queries(cls.fresh, bindings=True)

    def test_freeze_source_loss_arms_and_exposed_cases(self):
        self.assertEqual(len(self.panel), 4824)
        self.assertEqual(sum(c.split == "attribution" for c in self.panel), 384)
        self.assertEqual(sum(c.split == "fresh" for c in self.panel), 384)
        self.assertEqual(
            study._prior_seeds(False, False, amendments=True), design_consensus.GROUNDING_SEEDS
        )
        self.assertEqual(
            study._seeds(False, False, amendments=True), train_assemblies.AMENDMENT_SEEDS
        )
        with patch.object(study, "digest", return_value="locked"):
            protocol = study.freeze(self.panel, Path("new"), Path("old"), amendments=True)
        self.assertEqual(protocol["development"], 4440)
        self.assertEqual(protocol["seeds"], [7200, 7201, 7202])
        self.assertIn("formacad.eval.design_revisions", protocol["source"])
        self.assertIn("formacad.data.design_amendments", protocol["source"])
        self.assertEqual(protocol["corrections"]["paired_loss_seeds"], protocol["seeds"])
        self.assertEqual(
            protocol["promotion"]["require_shaft_vote_gain"],
            ["dialogue", "components", "pairs", "references", "attribution", "fresh"],
        )
        with self.assertRaisesRegex(ValueError, "development"):
            study.calibrate(self.panel[1:4441], [], amendments=True)
        with self.assertRaisesRegex(ValueError, "unmatched numbers"):
            study._check_revisions(
                [self.fresh[0], replace(self.fresh[1], text="7 mm"), *self.fresh[2:]], panel
            )

    def test_review_reasons_only_count_exact_complete_drafts(self):
        row = dict(
            raw=[dict(reason="draft", exact=True), dict(reason="clarify", exact=False)],
            checked=[dict(reason="unknown"), dict(reason="clarify")],
        )
        results = amendments.complete_reasons([row] * 384, self.fresh, "raw", "checked")
        self.assertEqual(set(results), {"ordinary", "retained", "corrected"})
        for group in results.values():
            self.assertEqual(group["raw"], {"draft": 64, "clarify": 64})
            self.assertEqual(group["reviewed_exact"], {"unknown": 64})
        with self.assertRaises(ValueError):
            amendments.complete_reasons([row], self.fresh, "raw", "checked")

    def test_omissions_keep_both_types_in_denominator(self):
        ask = design_text.Proposal(None, "clarify")
        rows = []
        for i, case in enumerate(self.fresh):
            p = ask
            meta = panel.metadata(i // 2)
            if i % 2 and meta["negative"] == "withdrawn":
                p = design_text.Proposal(None, "missing-" + meta["field"])
            rows.append(
                (
                    case,
                    dict.fromkeys(("tokens", "unknown", "prior_tokens", "prior_unknown"), 1),
                    {"method": [p]},
                )
            )
        counts = check_dialogue._omissions(rows, ["method"], amendments=True)
        self.assertEqual(counts["attempts"], 96)
        self.assertEqual(counts["arms"]["method"]["exact"], 48)
        self.assertEqual(counts["arms"]["method"]["wrong"], 0)

    def test_ambiguous_numbers_and_withdrawals(self):
        changes = 0
        for pair in range(192):
            meta = panel.metadata(pair)
            if meta["kind"] != "corrected":
                continue
            target = self.fresh[2 * pair].target
            q = self.requests[2 * pair]
            info = amendments.focal(q, meta, target)
            correct = design_text.Proposal(target, "draft")
            stale = replace(target, values={**target.values, meta["field"]: meta["obsolete"]})
            old = design_text.Proposal(stale, "draft")
            self.assertEqual(amendments.decision(correct, target, info, "corrected")["stale"], 0)
            self.assertEqual(amendments.decision(old, target, info, "corrected")["stale_field"], 1)
            if meta["negative"] == "withdrawn":
                for p in (correct, old):
                    self.assertEqual(amendments.decision(p, None, info, "withdrawn")["stale"], 1)
                changes += 1
        self.assertEqual(changes, 16)

    def test_equivalent_phrases_need_the_same_token_positions(self):
        q = design_text.parse("The shaft 10 mm, the shaft 10 mm.")
        self.assertEqual(amendments.boundary(q, (0, 4)), (1, 3))
        self.assertEqual(amendments.boundary(q, (4, 9)), (6, 8))
        self.assertNotEqual(amendments.boundary(q, (0, 3)), amendments.boundary(q, (5, 8)))
        self.assertIsNone(amendments.boundary(q, None))
        gold = check_phrases.answer_key(self.fresh, self.requests, source=panel)
        self.assertEqual(sum(map(len, gold.values())), 864)

    def test_structured_form_keeps_four_decimal_signatures(self):
        forms = list(check_shaft_forms.forms(panel))
        self.assertEqual(len(forms), 288)
        for case in forms[::3]:
            q = design_text.parse(case.text, bindings=True, limit=192)
            self.assertEqual(float(q.numbers[0]), case.target.values["diameter"])

    def test_ambiguous_training_release_fails_closed(self):
        with self.assertRaises(ValueError):
            train_assemblies.release(grounding=True, amendments=True)
        with self.assertRaises(ValueError):
            design_consensus.load(Path("none"), grounding=True, amendments=True)
