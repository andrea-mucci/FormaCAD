"""Gen-74 diagnostic replay using only public synthetic data and fixed fixtures."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from string import ascii_lowercase
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from formacad.eval import design_subwords as source
from formacad.inspect import design_measurements, design_scope
from formacad.models import design_text as text
from scripts import check_amendments as check


def _releases():
    words = ["piece" + a + b for a in ascii_lowercase for b in ascii_lowercase]
    vocab = [*text.SPECIAL, *words[:537]]
    reference = dict(
        digest="first",
        count=516_000,
        labels=dict(grounded=48_000),
        vocab=vocab,
        length=132,
        mask_rate=0.045,
        inverse_weight=1,
        weights=[],
        owner_weight=1,
        issue_weight=1,
        span_weight=0.4,
        grounding=True,
        bindings=True,
        relations=True,
    )
    common = dict(reference, digest="updated", labels=dict(grounded=56_000))
    fingerprint = text.Pieces(vocab, text.LENGTH_UNITS | text.ANGLE).fingerprint
    return dict(
        reference=reference,
        previous=dict(common, retention=True, focus_weight=0.15),
        control=dict(common, subwords=True, tokenizer="words"),
        network=dict(common, subwords=True, tokenizer="pieces", inventory=fingerprint),
    )


def _perfect(case, query):
    if not case.target:
        return text.Proposal(None, "clarify")
    fields = {v: k for k, v in case.target.values.items()}
    roles = tuple(fields.get(float(n), "ignore") for n in query.numbers)
    return text.Proposal(case.target, "draft", 0.99, roles)


class SubwordDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [SimpleNamespace(**row) for row in source.records()]
        cls.queries = check.study.queries(cls.cases, bindings=True)
        cls.perfect = [_perfect(c, q) for c, q in zip(cls.cases, cls.queries, strict=True)]

    def test_matched_word_release_and_flags(self):
        releases = _releases()
        check._validate_releases(releases, subwords=True)
        for arm, key, wrong in (
            ("previous", "focus_weight", 0.0),
            ("control", "tokenizer", "pieces"),
            ("control", "inventory", releases["network"]["inventory"]),
            ("control", "digest", "first"),
            ("control", "focus_weight", 0.0),
            ("network", "inventory", "unmatched"),
            ("network", "length", 133),
            ("reference", "digest", "updated"),
        ):
            changed = deepcopy(releases)
            changed[arm][key] = wrong
            with self.assertRaises(ValueError):
                check._validate_releases(changed, subwords=True)
        for opts in (
            dict(subwords=True),
            dict(subwords=True, retention=True, reference=Path("unused")),
        ):
            with self.assertRaisesRegex(ValueError, "together"):
                check.run(None, None, None, None, **opts)

    def test_exact_release_binding_and_no_control_votes(self):
        releases = _releases()
        folders = list(map(Path, ("previous", "network", "control", "reference", "study")))
        seeds = (7100, 7101, 7102)
        flags = dict(network="subwords", previous="retention", reference="grounding")
        locks = {
            k: dict(votes=3, threshold=0.8, checkpoints={str(s): f"{k}/{s}.pt" for s in seeds})
            for k in flags
        }

        def read(path):
            if path.name == "release.json":
                return releases[path.parent.name]
            return (
                locks["network"] if path.name == "review.json" else locks["network"]["checkpoints"]
            )

        def load(folder, **kwargs):
            k = folder.name
            self.assertEqual(kwargs, {flags[k]: True})
            return None, releases[k]["vocab"], locks[k]

        with (
            patch.object(check.study, "read", read),
            patch.object(check.study, "digest", str),
            patch.object(check.train_design, "verify", return_value=[]) as verified,
            patch.object(check.consensus, "load", load),
        ):
            result = check._retention_models(*folders, subwords=True)
            self.assertEqual(verified.call_count, 4)
            self.assertTrue(
                all(c.kwargs == dict(seeds=seeds, extended=True) for c in verified.call_args_list)
            )
            self.assertNotIn("policy", result["control"][2])
            self.assertEqual(result["network"][2]["tokenizer"], "pieces")
            self.assertEqual(result["control"][2]["tokenizer"], "words")
            locks["previous"]["threshold"] = 0.99
            with self.assertRaisesRegex(ValueError, "locked policy"):
                check._retention_models(*folders, subwords=True)

    def test_decoded_cross_check_is_distinct_from_raw_and_graph(self):
        case, q, draft = self.cases[0], self.queries[0], self.perfect[0]
        meta = source.metadata(0)
        ref = meta["reference"]
        self.assertIsNotNone(ref)
        info = check.focal(q, meta, case.target)
        roles = dict(zip(map(float, q.numbers), draft.roles, strict=True))
        copied = {**roles, ref: "length", case.target.values["length"]: "ignore"}
        good = check.decision(draft, case.target, info, "ordinary", copied, selected=roles)
        self.assertEqual(good["labelled_reference"], 1)
        self.assertEqual(good["decoded_reference"], 0)
        self.assertEqual(good["exact_without_reference_copy"], 1)
        # Exact graph equality by itself never proves the selected occurrence.
        bad = check.decision(draft, case.target, info, "ordinary", roles, selected=copied)
        self.assertEqual(bad["reference_value"], 0)
        self.assertEqual(bad["decoded_reference"], 1)
        self.assertEqual(bad["exact_without_reference_copy"], 0)
        with self.assertRaisesRegex(ValueError, "reference"):
            check.decision(draft, case.target, info, "ordinary", roles)
        with self.assertRaisesRegex(ValueError, "reference"):
            check.focal(q, dict(meta, reference=info["active"]), case.target)

    def test_reviews_and_replayed_source_roles(self):
        case, q, draft = self.cases[0], self.queries[0], self.perfect[0]
        trio = [draft] * 3
        policy = dict(votes=3, threshold=0.8)
        words = _releases()["network"]["vocab"]
        grade = check.design_benchmark.grade
        raw = [grade(p, case.target) for p in trio]
        review = [grade(design_measurements.guard(q, p, words), case.target) for p in trio]
        vote = [grade(design_measurements.decide(q, trio, words, **policy), case.target)]
        row = dict(
            network=raw,
            previous=raw,
            review=review,
            previous_review=review,
            consensus=vote,
            previous_consensus=vote,
            source_roles=[list(p.roles) for p in trio],
            previous_source_roles=[list(p.roles) for p in trio],
        )

        def replay(arm):
            return check._retention_reviews(
                arm, [trio], words, dict(policy=policy), [case], [q], [row], source, subwords=True
            )

        with patch.object(
            design_measurements, "decide", wraps=design_measurements.decide
        ) as measurement:
            with patch.object(design_scope, "decide", wraps=design_scope.decide) as scope:
                self.assertNotIn("vote", replay("control"))
                current = replay("network")
                self.assertEqual(replay("previous")["vote"], current["vote"])
                self.assertEqual(replay("reference")["vote"], current["scope_vote"])
                self.assertEqual(measurement.call_count, 2)
                self.assertEqual(scope.call_count, 2)
        self.assertEqual(current["piece_language"]["complete"]["words"], len(q.tokens))
        self.assertNotIn(case.text, json.dumps(current))
        row["previous_source_roles"][0] = []
        with self.assertRaisesRegex(ValueError, "source roles"):
            replay("previous")

    def test_forward_path_and_occurrence_totals(self):
        vocab = _releases()["network"]["vocab"]
        gold = check.check_phrases.answer_key(self.cases, self.queries, source=source)
        captured = []
        by_query = dict(zip(self.queries, self.perfect, strict=True))

        class Fixture:
            pieces = text.Pieces(vocab, text.LENGTH_UNITS | text.ANGLE)

            def __call__(self, tokens, *, extras):
                if not extras:
                    raise AssertionError("unseen words dropped")
                return SimpleNamespace(
                    roles=torch.zeros(*tokens.shape, len(text.ASSEMBLY_ROLES)),
                    endpoints=torch.zeros(*tokens.shape, len(text.ASSEMBLY_FIELDS), 2),
                )

        def predictions(_, batch, output):
            return [by_query[q] for q in batch]

        with (
            patch.object(text, "predictions", predictions),
            patch.object(check.check_readability, "cool"),
        ):
            result = check.score_seed(
                Fixture(),
                vocab,
                self.cases,
                self.queries,
                self.queries[:24],
                gold,
                source=source,
                capture=captured,
            )
        self.assertEqual(captured, self.perfect)
        groups = result["graphs"]
        for key in ("old_first", "active_first"):
            self.assertEqual(groups[key]["exact"], 32)
            self.assertEqual(groups[key]["references"], 16)
        for label in ("with_reference", "without_reference"):
            self.assertEqual(groups[label]["n"], 96)
            self.assertEqual(groups["negative_" + label]["n"], 96)
        self.assertEqual(groups["complete"]["decoded_reference"], 0)
        self.assertEqual(groups["complete"]["exact_without_reference_copy"], 192)
        self.assertEqual(result["fields"]["all"]["attempted"], 864)

    def test_paired_field_denominator_and_stratification(self):
        perfect = self.perfect
        # A family-specific win on every shaft is constant in stratified draws.
        missing = [
            text.Proposal(None, "clarify") if c.family == "shaft" else p
            for c, p in zip(self.cases, perfect, strict=True)
        ]
        rejected = [text.Proposal(None, "clarify")] * len(perfect)
        result = check.matched(self.cases, [perfect] * 3, [missing] * 3)
        self.assertEqual(result["draws"], 2000)
        self.assertEqual(result["complete"]["ci"], [0.5, 0.5])
        self.assertEqual(result["fields"]["n"], 4320)
        self.assertEqual(result["fields"]["control"], 4320 - 864 * 3)
        self.assertEqual(result["fields"]["delta"], 0.6)
        self.assertLess(result["fields"]["ci"][0], 0.6)
        self.assertGreater(result["fields"]["ci"][1], 0.6)
        self.assertEqual(result["negative"]["ci"], [0.0, 0.0])
        wrong = list(perfect)
        first = perfect[0]
        values = {**first.program.values, "length": 1.0}
        wrong[0] = replace(first, program=replace(first.program, values=values))
        wrong[1] = first
        paired = check.matched(self.cases, [perfect] * 3, [perfect, wrong, rejected])
        self.assertEqual(paired["negative"]["control"], 575)
        self.assertEqual(paired["fields"]["by_seed"]["control"], [1440, 1439, 0])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check.matched(self.cases, [perfect] * 2, [perfect] * 3)
