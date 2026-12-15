"""Small Gen-68 evidence checks. Synthetic decisions only, no model runs."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from formacad.data.design_schema import Program
from formacad.eval import design_components
from formacad.inspect import design_consensus
from formacad.models import design_text
from scripts import assembly_benchmark, check_dialogue as audit, dialogue_benchmark as study
from scripts.design_benchmark import grade


PLATE = Program(("plate",), dict(length=48, width=35, thickness=3))
DRAFT = design_text.Proposal(PLATE, "draft", 0.99)
ASK = design_text.Proposal(None, "clarify")
CURRENT = dict(votes=3, threshold=0.95)
PRIOR = dict(votes=2, threshold=0.95)


class BindingRecountTests(unittest.TestCase):
    def test_vote_lock_and_prior_review(self):
        case = assembly_benchmark.Case(
            "fresh", "plate", "complete", "Plate length 48 mm,\nwidth 35 mm, thickness 3 mm.", PLATE
        )
        request = design_text.parse(case.text, clauses=True)
        words = design_text.vocabulary([request])
        trio = [DRAFT, DRAFT, ASK]
        eligible = [(PLATE, trio)]
        self.assertEqual(audit.select_policy(eligible)["votes"], 2)
        self.assertEqual(audit.select_policy(eligible, bindings=True)["votes"], 3)
        row = dict(
            split=case.split,
            family=case.family,
            issue=case.issue,
            tokens=len(request.tokens),
            prior_tokens=len(request.tokens),
            prior_unknown=0,
            unknown=0,
            drawing=dict(direct=True, edited=True),
        )
        for arm in study.BINDING_ARMS:
            if arm == "consensus":
                proposals = [design_text.Proposal(None, "disagreement")]
            elif arm in {"previous", "network", "review", "previous_review"}:
                proposals = trio
            else:
                proposals = [DRAFT]
            row[arm] = [grade(p, PLATE) for p in proposals]

        def review(**changes):
            return audit._review(
                case,
                {**row, **changes},
                study.BINDING_ARMS,
                words,
                words,
                CURRENT,
                bindings=True,
                prior_policy=PRIOR,
            )

        decoded, checked = review()
        self.assertEqual(checked, trio)
        self.assertEqual(decoded["previous_consensus"], [DRAFT])
        self.assertIsNone(decoded["consensus"][0].program)
        for changes in (
            dict(previous_consensus=row["consensus"]),
            dict(consensus=row["previous_consensus"]),
            dict(previous_review=[grade(ASK, PLATE)] * 3),
            dict(previous_consensus=[]),
            dict(prior_tokens=len(request.tokens) - 1),
        ):
            with self.assertRaises(ValueError):
                review(**changes)

    def test_binding_token_counts(self):
        case = assembly_benchmark.Case(
            "fresh", "ring", "missing", "Ring\ntolerance +/-0.02 mm", None
        )
        old = design_text.parse(case.text, clauses=True)
        new = design_text.parse(case.text, bindings=True)
        row = dict(
            split=case.split,
            family=case.family,
            issue=case.issue,
            tokens=len(new.tokens),
            prior_tokens=len(old.tokens),
            prior_unknown=0,
            unknown=1,
        )
        words = design_text.vocabulary([old])
        self.assertEqual(audit._requests(case, row, words, words, bindings=True), (old, new))
        self.assertNotEqual(row["prior_tokens"], row["tokens"])
        with self.assertRaisesRegex(ValueError, "incorrect unknown"):
            audit._requests(case, {**row, "unknown": 0}, words, words, bindings=True)

    def test_omissions_include_all_attempts_and_require_a_precise_question(self):
        answer_key = design_components.omitted_fields()
        cases = study.panel(bindings=True)
        self.assertEqual(len(cases), 3288)
        row = dict(tokens=10, unknown=1, prior_tokens=12, prior_unknown=2)
        fresh = []
        for i, case in enumerate(cases[study.BINDING_DEV :]):
            reason = "missing-" + answer_key.get(i // 2, "other")
            named = design_text.Proposal(None, reason)
            decoded = dict(
                network=[named, replace(named, reason=reason + "-extra"), ASK],
                consensus=[named],
                previous_consensus=[replace(DRAFT, reason=reason)],
            )
            fresh.append((case, row, decoded))
        result = audit._omissions(fresh, decoded.keys())
        self.assertEqual(result["attempts"], 72)
        self.assertEqual(result["tokens"], 720)
        self.assertEqual(result["prior_unknown"], 144)
        self.assertEqual(
            result["arms"]["network"],
            dict(
                n=216,
                exact=72,
                by_seed=[72, 0, 0],
                named=144,
                wrong=72,
            ),
        )
        self.assertEqual(result["arms"]["consensus"]["exact"], 72)
        self.assertEqual(result["arms"]["previous_consensus"]["exact"], 0)
        fresh[0], fresh[2] = fresh[2], fresh[0]
        with self.assertRaisesRegex(ValueError, "misaligned"):
            audit._omissions(fresh, decoded.keys())

    def test_recount_verifies_prior_policy_binding_before_reading_grades(self):
        records = iter([{}, {}, CURRENT, {"vocab": []}, {"vocab": []}])
        with (
            patch.object(study, "freeze", return_value={}),
            patch.object(study, "snapshot", return_value={}),
            patch.object(audit.private_io, "read_unique", side_effect=lambda path: next(records)),
            patch.object(
                design_consensus, "load", side_effect=ValueError("model binding failed")
            ) as load,
            self.assertRaisesRegex(ValueError, "model binding failed"),
        ):
            audit.recount(Path("evidence"), Path("old"), Path("models"), bindings=True)
        load.assert_called_once_with(Path("old"))

    def test_dimension_ladder_labels_and_vocabularies(self):
        counts = dict(n=2, bound=1, exact=1, mae=0.0)
        group = dict(
            tokens=100,
            unknown=3,
            prior_tokens=100,
            prior_unknown=4,
            arms={arm: dict(fields=dict(length=counts)) for arm in study.BINDING_ARMS},
        )
        stats = dict(complete=group, vocab=[400, 500])
        report = audit.dimension_tables(stats, bindings=True)
        self.assertIn("e · Gen-67 | 400 at 4.00%", report)
        self.assertIn("f · Gen-68 | 500 at 3.00%", report)
        self.assertEqual(report.count("1/2, 1, 0"), 6)
        self.assertIn("e · Gen-66", audit.dimension_tables(stats))

    def test_relation_tables_separate_raw_and_voted_denominators(self):
        arms = {}
        for arm in study.RELATION_ARMS:
            n = 6 if arm in {"previous", "network"} else 2
            counts = dict(n=n, bound=1, exact=1, mae=0.0)
            arms[arm] = dict(fields=dict(length=counts))
        group = dict(tokens=100, unknown=3, prior_tokens=100, prior_unknown=4, arms=arms)
        stats = dict(complete=group, vocab=[400, 500])
        report = audit.dimension_tables(stats, relations=True)
        tables = [block for block in report.split("\n\n") if block.startswith("|")]
        self.assertEqual(len(tables), 2)
        for table in tables:
            rows = table.splitlines()[2:]
            self.assertEqual([row[2] for row in rows], list("abcdef"))
        raw, votes = tables
        self.assertIn("e · Gen-68 | 400 at 4.00% | 1/6", raw)
        self.assertIn("f · Gen-69 | 500 at 3.00% | 1/6", raw)
        self.assertIn("e · Gen-68 vote | 400 at 4.00% | 1/2", votes)
        self.assertIn("f · Gen-69 vote | 500 at 3.00% | 1/2", votes)
        self.assertIn("b · Direction retrieval", votes)
        self.assertIn("c · Fit + direction retrieval", votes)
