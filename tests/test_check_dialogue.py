"""Small synthetic audits. No checkpoints, inference, training or drawing calls."""

import unittest
from dataclasses import replace

from formacad.data.design_schema import Program
from formacad.models import design_text
from scripts import assembly_benchmark as assembly
from scripts import check_dialogue as audit
from scripts.design_benchmark import grade


PLATE = Program(("plate",), dict(length=20, width=10, thickness=2))
OTHER = Program(("plate",), dict(length=10, width=20, thickness=2))
CORRECT = design_text.Proposal(PLATE, "draft", 0.99)
SWAPPED = design_text.Proposal(OTHER, "draft", 0.999)
ASK = design_text.Proposal(None, "clarify")
YES = assembly.Case(
    "fresh", "plate", "complete", "Plate length 20 mm,\nwidth 10 mm, thickness 2 mm.", PLATE
)
NO = replace(YES, issue="missing", text="Plate length 20 mm, width 10 mm.", target=None)
POLICY = dict(votes=2, threshold=0.99)
ARMS = (*assembly.ARMS, "consensus")


def _row(case):
    old = design_text.parse(case.text, limit=192)
    new = design_text.parse(case.text, limit=192, clauses=True)
    vocab = design_text.vocabulary([old])
    row = dict(
        split=case.split,
        family=case.family,
        issue=case.issue,
        tokens=len(new.tokens),
        prior_tokens=len(old.tokens),
        prior_unknown=0,
        unknown=new.tokens.count(";"),
    )
    if case.target:
        row["drawing"] = dict(direct=True, edited=True)
    for arm in ARMS:
        proposal = CORRECT if case.target else ASK
        num = 3 if arm in ("network", "review", "previous", "previous_review") else 1
        row[arm] = [grade(proposal, case.target) for _ in range(num)]
    return row, vocab


class TestDialogueAudit(unittest.TestCase):
    def test_select_whole_program_and_ties(self):
        low = replace(CORRECT, confidence=0.90)
        self.assertIsNone(audit.winner([CORRECT, SWAPPED, low], **POLICY))
        self.assertEqual(audit.winner([CORRECT, CORRECT, SWAPPED], **POLICY), PLATE)
        # With one low-confidence vote the higher quorum wins the equal-coverage tie.
        self.assertEqual(
            audit.select_policy([(PLATE, [CORRECT, CORRECT, low])]), dict(votes=3, threshold=0.9)
        )
        # One bad return rules out that operating point even on clarification requests.
        self.assertEqual(
            audit.select_policy([(PLATE, [CORRECT] * 3), (None, [CORRECT] * 3)]),
            dict(votes=3, threshold=0.999),
        )
        self.assertEqual(
            audit.select_policy([(None, [SWAPPED] * 3)]), dict(votes=3, threshold=1.01)
        )
        self.assertEqual(audit.select_policy([(PLATE, [CORRECT, CORRECT, ASK])]), POLICY)

    def test_grades_are_rebuilt(self):
        row = grade(CORRECT, PLATE)
        self.assertEqual(audit.unpack(row, PLATE), CORRECT)
        for changes in (
            dict(exact=False),
            dict(returned=1),
            dict(operations=False),
            dict(confidence=float("nan")),
            dict(draft=OTHER.to_dict()),
        ):
            with self.assertRaises(ValueError):
                audit.unpack({**row, **changes}, PLATE)

    def test_token_drawing_and_cli_consistency(self):
        row, vocab = _row(YES)

        def verify(**changes):
            return audit._review(YES, {**row, **changes}, ARMS, vocab, vocab, POLICY)

        decoded, eligible = verify()
        self.assertEqual(decoded["consensus"], [CORRECT])
        self.assertEqual(eligible, [CORRECT] * 3)
        declined = grade(ASK, PLATE)
        for wrong in (
            dict(unknown=0),
            dict(prior_tokens=row["tokens"]),
            dict(consensus=[declined]),
            dict(previous_review=[declined] * 3),
            dict(review=[declined] * 3),
            dict(network=row["network"][:2]),
            dict(drawing=dict(direct=False, edited=True)),
        ):
            with self.assertRaises(ValueError):
                verify(**wrong)

    def test_pairs_by_seed_and_dimension_denominator(self):
        rows = []
        for case, proposals in ((YES, [CORRECT, SWAPPED, ASK]), (NO, [ASK, CORRECT, ASK])):
            row, _ = _row(case)
            row["network"] = [grade(p, case.target) for p in proposals]
            rows.append((case, row, dict(network=proposals)))
        summary = {}
        for label, (case, row, _) in zip(("complete", "negative"), rows, strict=True):
            metrics = assembly.metrics([(case, row)], "network")
            summary[label] = dict(
                attempts=1,
                arms=dict(network=metrics),
                **{k: row[k] for k in ("tokens", "prior_tokens", "unknown", "prior_unknown")},
            )
        summary["plate"] = summary["complete"]
        summary["complete"]["arms"]["network"]["pairs"] = 1
        result = audit._fresh(rows, ["network"], summary)
        graph = result["complete"]["arms"]["network"]
        self.assertEqual(graph["by_seed"], [1, 0, 0])
        self.assertEqual(
            (graph["pairs"], graph["swaps"], graph["wrong"], graph["edited"]), (1, 1, 1, 1)
        )
        self.assertEqual(
            graph["fields"]["width"], dict(n=3, exact=1, bound=2, absolute=10.0, mae=5.0)
        )
        self.assertEqual(result["negative"]["arms"]["network"]["wrong"], 1)
        summary["complete"]["arms"]["network"]["pairs"] = 2
        with self.assertRaisesRegex(ValueError, "incorrect totals"):
            audit._fresh(rows, ["network"], summary)


class CurveTests(unittest.TestCase):
    def test_denominators_include_refusals_and_wrong_returns_of_both_kinds(self):
        curve = audit.policy_curve(
            [
                (PLATE, [CORRECT, CORRECT, SWAPPED]),
                (PLATE, [SWAPPED, SWAPPED, ASK]),
                (None, [CORRECT, CORRECT, ASK]),
                (None, [ASK] * 3),
            ]
        )
        self.assertEqual(len(curve), 10)
        self.assertEqual(curve[0]["coverage"], 0.75)
        self.assertEqual(curve[0]["positive_errors"], 1)
        self.assertEqual(curve[0]["negative_errors"], 1)
        self.assertAlmostEqual(curve[0]["risk"], 2 / 3)
        self.assertIsNone(curve[-1]["risk"])

    def test_notation_probe_changes_neither_numbers_nor_the_input_contract(self):
        from scripts.check_design_notation import variants

        original = "Gap 0.6 mm, tolerance +/- .05 mm"
        self.assertEqual(
            variants(original),
            (original, "Gap 0.6 mm, tolerance ± .05 mm", "Gap 0.6 mm, symmetric tolerance .05 mm"),
        )
        for sentence in variants(original):
            self.assertEqual(design_text.parse(sentence).numbers, ("0.6", ".05"))
        self.assertEqual(variants("Length -2 mm"), ("Length -2 mm",) * 3)
