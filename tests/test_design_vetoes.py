"""Counterfactual shaft checks. No fitting, panel text or selected weights."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from formacad.inspect import design_consensus as consensus, design_scope
from formacad.models import design_text as text
from scripts import check_vetoes
from scripts.assembly_benchmark import Case
from tests.test_assembly_language import SHAFT, WORDS
from tests.test_design_binding_review import POT, PROMPT, swap


INSERTION = consensus.ShaftDiagnostic(skip_insertion=True)
FIT = consensus.ShaftDiagnostic(skip_fit=True)
BOTH = consensus.ShaftDiagnostic(skip_insertion=True, skip_fit=True)
DRAFT = text.Proposal(SHAFT, "draft", 0.99)
UNCLEAR = WORDS.replace("barrel length", "bushing length")


def review(sentence, diagnostic, proposal=DRAFT):
    q = text.parse(sentence, bindings=True)
    return design_scope.guard(q, proposal, text.vocabulary([q]), diagnostic=diagnostic)


class VetoIsolation(unittest.TestCase):
    def test_isolated_and_combined_diagnostics_do_not_change_release(self):
        for sentence, required, reason in (
            (UNCLEAR, INSERTION, "check-height"),
            (WORDS.replace("diametral ", ""), FIT, "check-fit"),
            (UNCLEAR.replace("diametral ", ""), BOTH, "check-height"),
        ):
            q = text.parse(sentence, bindings=True)
            vocab = text.vocabulary([q])
            self.assertEqual(design_scope.guard(q, DRAFT, vocab).reason, reason)
            for mode in (INSERTION, FIT, BOTH):
                result = review(sentence, mode)
                if mode in (required, BOTH):
                    self.assertIs(result, DRAFT)
                else:
                    self.assertIsNone(result.program)
            self.assertEqual(q, text.parse(sentence, bindings=True))
            self.assertEqual(
                design_scope.decide(q, [DRAFT] * 3, vocab, votes=3, threshold=0.8).reason, reason
            )
            with self.assertRaises(TypeError):
                design_scope.decide(q, [DRAFT] * 3, vocab, votes=3, threshold=0.8, diagnostic=BOTH)

    def test_later_checks_remain_live(self):
        for sentence in (
            UNCLEAR.replace("housing length", "length"),
            UNCLEAR.replace("housing length", "barrel length"),
            UNCLEAR.replace("housing wall", "bushing wall"),
            UNCLEAR.replace("15 mm", "16 mm"),
            UNCLEAR.replace("diametral ", "") + " Add a slot.",
            UNCLEAR.replace("diametral ", "") + " 1 mm.",
        ):
            self.assertIsNone(review(sentence, BOTH).program)
        for field in ("span", "wall", "flange", "length"):
            wrong = replace(DRAFT, program=swap(SHAFT, "height", field))
            self.assertIsNone(review(WORDS, BOTH, wrong).program)
        ask = text.Proposal(None, "clarify")
        self.assertIs(review(UNCLEAR, BOTH, ask), ask)
        self.assertEqual(review(UNCLEAR, BOTH, replace(DRAFT, confidence=0.7)).reason, "uncertain")

    def test_fit_normalization_and_other_families_are_unchanged(self):
        radial = UNCLEAR.replace("diametral clearance .4", "radial clearance .2")
        self.assertIs(review(radial, BOTH), DRAFT)
        self.assertEqual(
            review(radial.replace(".2 mm", ".3 mm"), BOTH).reason, "unaccounted-quantity"
        )
        # A bad fit in a valid draft's input escapes the label checks. A bad
        # fit in the draft itself must still fail independent CAD validation.
        switched = WORDS.replace(".4 mm, tolerance .05", ".05 mm, tolerance .4")
        self.assertEqual(review(switched, INSERTION).reason, "check-fit")
        self.assertIs(review(switched, FIT), DRAFT)
        wrong = replace(DRAFT, program=swap(SHAFT, "tolerance", "clearance"))
        self.assertEqual(review(WORDS, INSERTION, wrong).reason, "check-fit")
        self.assertEqual(review(WORDS, FIT, wrong).reason, "invalid-design")
        bad = PROMPT.replace("diametral ", "")
        self.assertEqual(review(bad, BOTH, replace(DRAFT, program=POT)).reason, "check-saucer")


class VetoAccounting(unittest.TestCase):
    def test_batch_alignment_with_prior_continuous_and_current_split_inference(self):
        # Index-only stand-ins test every boundary without loading any weights.
        cases = list(range(4824))
        observed = {}

        def load(folder, *, grounding, amendments):
            self.assertEqual((grounding, amendments), (folder == 71, folder == 72))
            models = [(folder, i) for i in range(3)]
            return models, [], dict(votes=3, threshold=0.8)

        def predict(model, vocab, batch):
            observed.setdefault(model, []).append(batch)
            return batch

        def measure(rows, queries, trios, *args, **kwargs):
            self.assertEqual(rows, queries)
            self.assertEqual(trios, [(i, i, i) for i in rows])
            return rows

        with (
            patch.object(check_vetoes.study, "panel", return_value=cases),
            patch.object(check_vetoes.study, "queries", side_effect=lambda rows, **kw: rows),
            patch.object(consensus, "load", side_effect=load),
            patch.object(check_vetoes.check_readability, "cool"),
            patch.object(text, "predict", side_effect=predict),
            patch.object(check_vetoes, "measure", side_effect=measure),
        ):
            result = check_vetoes.run(71, 72)
        for generation, segments in ((71, [cases]), (72, [cases[:4440], cases[4440:]])):
            self.assertEqual(result[f"gen{generation}"]["exposed"], cases[4056:4440])
            self.assertEqual(result[f"gen{generation}"]["fresh"], cases[4440:])
            expected = [
                rows[i : i + 48]
                for rows in segments
                for i in range(0, len(rows), 48)
                if rows[i : i + 48][-1] >= 4056
            ]
            for seed in range(3):
                self.assertEqual(observed[generation, seed], expected)

    def test_vote_can_use_a_lower_threshold_than_individual_reviews(self):
        q = text.parse(WORDS, bindings=True)
        p = replace(DRAFT, confidence=0.9)
        policy = dict(votes=3, threshold=0.8)
        checks = check_vetoes._decisions(q, [p] * 3, text.vocabulary([q]), policy)
        self.assertEqual(checks["locked"]["vote"], [p])
        self.assertEqual(checks["locked"]["eligible"], [p] * 3)
        self.assertTrue(all(x.reason == "uncertain" for x in checks["locked"]["individual"]))
        saved = {
            key: [check_vetoes.design_benchmark.grade(x, SHAFT) for x in checks[arm][level]]
            for key, arm, level in (
                ("previous", "raw", "individual"),
                ("previous_review", "locked", "individual"),
                ("previous_consensus", "locked", "vote"),
            )
        }
        check_vetoes._compare(saved, checks, SHAFT, previous=True)
        saved["previous_consensus"][0]["confidence"] += 0.01
        with self.assertRaises(ValueError):
            check_vetoes._compare(saved, checks, SHAFT, previous=True)

    def test_paired_counts_include_all_withholding_and_all_wrong_returns(self):
        # The same proposal is right for the accepted brief and wrong for its
        # matched negative. No target is sent into the diagnostic reviewer.
        cases = [
            Case("fresh", "shaft", "complete", UNCLEAR, SHAFT),
            Case("fresh", "shaft", "omission", UNCLEAR.replace("diametral ", ""), None),
        ] * 96
        queries = [text.parse(case.text, bindings=True) for case in cases]
        vocab = text.vocabulary(queries)
        ask = text.Proposal(None, "clarify")
        trios = [[DRAFT] * 3] * 2 + [[ask] * 3] * 190
        options = dict(previous=False, policy=dict(votes=3, threshold=0.8))
        groups = check_vetoes.measure(
            cases, queries, trios, vocab, metadata=lambda i: dict(negative="ambiguous"), **options
        )
        self.assertEqual(groups["ambiguous"], groups["negative"])
        self.assertEqual(groups["complete"]["raw"]["individual"]["correct"], 3)
        self.assertEqual(groups["complete"]["locked"]["vote"]["blocked_correct"], 1)
        self.assertEqual(groups["complete"]["no_insertion"]["vote"]["added_correct"], 1)
        self.assertEqual(groups["complete"]["no_fit"]["vote"]["correct"], 0)
        self.assertEqual(groups["negative"]["raw"]["vote"]["correct"], 0)
        self.assertEqual(groups["negative"]["no_insertion"]["vote"]["blocked_wrong"], 1)
        self.assertEqual(groups["negative"]["no_insertion"]["vote"]["paired_success"], 1)
        self.assertEqual(groups["negative"]["neither"]["vote"]["paired_success"], 0)
        self.assertEqual(groups["negative"]["neither"]["vote"]["added_wrong"], 1)
        self.assertEqual(groups["negative"]["neither"]["vote"]["withheld"], 95)
        self.assertEqual(groups["complete"]["locked"]["vetoes"]["correct"], {"check-height": 3})
        report = json.dumps(groups, allow_nan=False)
        for field in ("draft", "diameter", "confidence", "bushing"):
            self.assertNotIn(field, report)
        earlier = check_vetoes.measure(cases, queries, trios, vocab, **options)
        self.assertEqual(earlier["omission"], groups["ambiguous"])
        with self.assertRaises(ValueError):
            check_vetoes.measure(cases[:-2], queries[:-2], trios[:-2], vocab, **options)


class WordReplay(unittest.TestCase):
    def test_only_aggregate_counts_leave_reviewer(self):
        sentence = "Zorblax. " + WORDS
        q = text.parse(sentence, bindings=True, limit=192)
        vocabulary = text.vocabulary([text.parse(WORDS, bindings=True, limit=192)])
        policy = dict(votes=3, threshold=0.8)
        case = Case("exposed", "shaft", "complete", sentence, SHAFT)
        grade = check_vetoes.design_benchmark.grade
        raw = [DRAFT] * 3
        vote = design_scope.decide(q, raw, vocabulary, **policy)
        self.assertEqual(vote.reason, "unfamiliar-language")
        row = dict(network=[grade(p, SHAFT) for p in raw], consensus=[grade(vote, SHAFT)])
        result = check_vetoes.word_check([case], [q], [row], vocabulary, policy, previous=False)
        stats = result["groups"]["exposed_shaft_complete"]
        self.assertEqual(stats["locked_correct"], 0)
        self.assertEqual(stats["admitted_correct"], 1)
        self.assertNotIn("zorblax", json.dumps(result).lower())
        self.assertNotIn("draft", json.dumps(result).lower())
        row["consensus"] = [grade(DRAFT, SHAFT)]
        with self.assertRaisesRegex(ValueError, "locked vote"):
            check_vetoes.word_check([case], [q], [row], vocabulary, policy, previous=False)

    def test_retention_replays_selected_occurrences_and_confidence(self):
        sentence = "Plate. Length 100 mm; use width 60 mm, not width 50 mm; thickness 5 mm."
        q = text.parse(sentence, bindings=True)
        words = text.vocabulary([q])
        roles = ("length", "width", "ignore", "thickness")
        draft = text.assemble(q, ("plate",), roles, 0.9)
        case = Case("exposed", "plate", "complete", sentence, draft.program)
        grade = check_vetoes.design_benchmark.grade(draft, case.target)
        row = dict(network=[grade] * 3, consensus=[grade], source_roles=[list(roles)] * 3)

        def replay():
            return check_vetoes.word_check(
                [case],
                [q],
                [row],
                words,
                dict(votes=3, threshold=0.8),
                previous=False,
                retention=True,
            )

        stats = replay()["groups"]["exposed_complete"]
        for key in ("any_correct", "unanimous_correct", "confident_correct", "locked_correct"):
            self.assertEqual(stats[key], 1)
        row["source_roles"][0] = ["length", "ignore", "width", "thickness"]
        with self.assertRaisesRegex(ValueError, "locked vote"):
            replay()
