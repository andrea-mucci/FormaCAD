"""Gen-74 exposure boundaries, evaluator isolation and source occurrence replay."""

from pathlib import Path
import unittest
from unittest.mock import patch

from formacad.inspect import design_consensus
from formacad.models import design_text as text
from scripts import check_dialogue as audit, check_familiar, dialogue_benchmark as study
from scripts.assembly_benchmark import Case
from scripts.design_benchmark import grade


class SubwordStudy(unittest.TestCase):
    def test_primary_protocol_and_exposures(self):
        cases = study.panel(subwords=True)
        self.assertEqual(len(cases), 5592)
        self.assertEqual(sum(c.split == "retention" for c in cases), 384)
        self.assertTrue(all(c.split != "fresh" for c in cases[:5208]))
        self.assertTrue(all(c.split == "fresh" for c in cases[5208:]))
        self.assertEqual(
            study._prior_seeds(False, False, subwords=True), design_consensus.RETENTION_SEEDS
        )
        with patch.object(study, "digest", return_value="locked"):
            plan = study.freeze(cases, Path("new"), Path("old"), subwords=True)
        self.assertEqual(plan["seeds"], list(study.train_assemblies.SUBWORD_SEEDS))
        self.assertEqual(plan["development"], 5208)
        self.assertEqual(plan["votes"], [3])
        self.assertEqual(plan["corrections"]["tokenizers"], ["pieces", "words"])
        self.assertEqual(plan["corrections"]["focus_weights"], [0.0, 0.0])
        self.assertIn("formacad.eval.design_subwords", plan["source"])
        self.assertIn("formacad.models.subwords", plan["source"])
        self.assertIn("formacad.inspect.design_measurements", plan["source"])
        self.assertEqual(
            plan["promotion"]["require_shaft_vote_gain"],
            [
                "dialogue",
                "components",
                "pairs",
                "references",
                "attribution",
                "revisions",
                "retention",
                "fresh",
            ],
        )
        with self.assertRaisesRegex(ValueError, "development"):
            study.calibrate(cases[1:5209], [], subwords=True)
        with self.assertRaisesRegex(ValueError, "only one study"):
            study.run(None, None, None, subwords=True, retention=True)
        with self.assertRaisesRegex(ValueError, "only one study"):
            audit.recount(None, None, None, subwords=True, retention=True)

    def test_mismatched_data_or_control_is_ineligible(self):
        vocab = [*text.SPECIAL, "a", "aa", "aaa", "aaaa"]
        inventory = text.Pieces(vocab, set()).fingerprint
        shared = dict(vocab=vocab, digest="training", span_weight=0.4)
        prior = dict(**shared, retention=True, focus_weight=0.15)
        receipt = dict(**shared, subwords=True, tokenizer="pieces", inventory=inventory)
        study.check_subword_pair(prior, receipt)
        for replacement in [
            dict(digest="changed"),
            dict(inventory="changed"),
            dict(tokenizer="words"),
            dict(focus_weight=0.0),
            dict(span_weight=0.0),
            dict(vocab=vocab[::-1]),
        ]:
            with self.assertRaises(ValueError):
                study.check_subword_pair(prior, receipt | replacement)
        with self.assertRaises(ValueError):
            study.check_subword_pair(prior | {"focus_weight": 0.0}, receipt)

    def test_replay_checks_both_source_streams_and_keeps_unknown_word_veto(self):
        sentence = "Plate. Length 100mm; replace width 50mm with width 60mm; thickness 8mm."
        request = text.parse(sentence, bindings=True)
        vocab = text.vocabulary([request])
        roles = ("length", "ignore", "width", "thickness")
        draft = text.assemble(request, ("plate",), roles, 0.99)
        policy = dict(votes=3, threshold=0.95)
        for suffix in ("", " Uncatalogued."):
            case = Case("retention", "plate", "complete", sentence + suffix, draft.program)
            tokens = len(text.parse(case.text, bindings=True).tokens)
            row = dict(
                split=case.split,
                family=case.family,
                issue=case.issue,
                prior_tokens=tokens,
                tokens=tokens,
                unknown=int(bool(suffix)),
                prior_unknown=int(bool(suffix)),
            )
            for arm in study.bench.CONTROLS + ("directed", "converted"):
                row[arm] = [grade(draft, case.target)]
            with (
                patch.object(study.check_readability, "cool"),
                patch.object(text, "forward_batch"),
                patch.object(text, "predictions", return_value=[draft]),
                patch("builtins.print"),
            ):
                for current in (False, True):
                    eligible = study.infer(
                        [case],
                        [row],
                        [None] * 3,
                        vocab,
                        clauses=current,
                        subwords=True,
                        prior_policy=policy,
                    )
            row["consensus"] = [grade(design_consensus.vote(eligible[0], **policy), case.target)]

            def recount():
                return audit._review(
                    case,
                    row,
                    study.RELATION_ARMS,
                    vocab,
                    vocab,
                    policy,
                    bindings=True,
                    relations=True,
                    subwords=True,
                    prior_policy=policy,
                )

            decoded, _ = recount()
            for arm in ("consensus", "previous_consensus"):
                self.assertEqual(decoded[arm][0].program, None if suffix else case.target)
            for column in ("source_roles", "previous_source_roles"):
                self.assertEqual(row[column], [list(roles)] * 3)
                # Same values and graph, but the wrong literal is now active.
                row[column][0] = ["length", "width", "ignore", "thickness"]
                with self.assertRaisesRegex(ValueError, "review disagreement"):
                    recount()
                row[column][0] = list(roles)

    def test_shared_familiar_reviewer_has_no_placebo_substitutions(self):
        cases = check_familiar.cases(subwords=True)
        self.assertEqual(len(cases), 96)
        rows = []
        for case in cases:
            row = dict(family=case.family, unknown=0, prior_unknown=0)
            for arm in check_familiar.SHARED_ARMS:
                row[arm] = [dict(exact=True, returned=bool(case.target))] * (
                    3 if arm in {"previous", "network"} else 1
                )
            rows.append(row)
        result = check_familiar.totals(rows, subwords=True)["all"]
        self.assertEqual(set(result), set(check_familiar.ARMS) - {"updated_guard", "legacy_guard"})
        self.assertEqual(result["network"]["both"], 144)
        self.assertEqual(result["previous_consensus"]["both"], 48)
