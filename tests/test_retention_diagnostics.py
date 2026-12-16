"""Fresh retention diagnostics, tested with in-memory records and no checkpoints."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from formacad.eval import design_retention as source
from formacad.inspect import design_measurements, design_scope
from formacad.models import design_text as text
from scripts import check_amendments as check


def receipts():
    reference = dict(
        digest="a",
        count=516_000,
        labels=dict(grounded=48_000),
        vocab=[str(i) for i in range(540)],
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
    network = dict(
        reference, digest="b", labels=dict(grounded=56_000), retention=True, focus_weight=0.15
    )
    previous = dict(
        reference,
        digest="c",
        labels=dict(grounded=96_000),
        amendments=True,
        count=612_000,
        vocab=[str(i) for i in range(604)],
    )
    return dict(
        reference=reference,
        previous=previous,
        network=network,
        control=dict(network, focus_weight=0.0),
    )


class RetentionDiagnostics(unittest.TestCase):
    def test_require_matched_release_and_cli_flags(self):
        check._validate_releases(receipts())
        for arm, key, wrong in (
            ("reference", "vocab", list(reversed(receipts()["reference"]["vocab"]))),
            ("reference", "digest", "b"),
            ("previous", "count", 516_000),
            ("control", "span_weight", 0.0),
            ("control", "focus_weight", 0.15),
            ("control", "digest", "a"),
            ("network", "focus_weight", 0.0),
        ):
            arms = receipts()
            arms[arm][key] = wrong
            with self.assertRaises(ValueError):
                check._validate_releases(arms)
        for kwargs in (dict(retention=True), dict(reference=Path("unused"))):
            with self.assertRaisesRegex(ValueError, "together"):
                check.run(None, None, None, None, **kwargs)

    def test_all_four_seed_lists_validation_and_locked_policies(self):
        folders = list(map(Path, ("previous", "network", "control", "reference", "study")))
        releases = receipts()
        ids = {k: (7200, 7201, 7202) if k == "previous" else (7100, 7101, 7102) for k in releases}
        locks = {
            k: dict(votes=3, threshold=0.8, checkpoints={str(s): f"{k}/{s}.pt" for s in seeds})
            for k, seeds in ids.items()
            if k != "control"
        }
        calls = {}

        def read(path):
            if path.name == "release.json":
                return releases[path.parent.name]
            return (
                locks["network"] if path.name == "review.json" else locks["network"]["checkpoints"]
            )

        def verify(folder, receipt, *, seeds, extended):
            self.assertTrue(extended)
            self.assertEqual(receipt, releases[folder.name])
            calls[folder.name] = seeds
            return list(seeds)

        def load(folder, **flags):
            flag = dict(network="retention", previous="amendments", reference="grounding")[
                folder.name
            ]
            self.assertEqual(flags, {flag: True})
            return None, releases[folder.name]["vocab"], locks[folder.name]

        with (
            patch.object(check.study, "read", read),
            patch.object(check.study, "digest", str),
            patch.object(check.train_design, "verify", verify),
            patch.object(check.consensus, "load", load),
        ):
            arms = check._retention_models(*folders)
            self.assertEqual(calls, ids)
            self.assertNotIn("policy", arms["control"][2])
            self.assertEqual(arms["reference"][2]["schedule"], arms["network"][2]["schedule"])
            locks["reference"]["threshold"] = 0.99
            with self.assertRaisesRegex(ValueError, "locked policy"):
                check._retention_models(*folders)
            locks["reference"]["threshold"] = 0.8
            locks["reference"]["checkpoints"]["7100"] = locks["network"]["checkpoints"]["7100"]
            with self.assertRaisesRegex(ValueError, "unbound"):
                check._retention_models(*folders)

    def test_grade_role_order_and_reviewer_replay(self):
        item = source.records()[0]
        case = SimpleNamespace(**item)
        query = text.parse(case.text, bindings=True, limit=192)
        vocab = text.vocabulary([query])
        roles = tuple(
            next(k for k, v in case.target.values.items() if v == float(value))
            for value in query.numbers
        )
        proposal = text.Proposal(case.target, "draft", 0.99, roles)
        trio = [proposal] * 3
        policy = dict(votes=3, threshold=0.8)
        row = dict(source_roles=[list(roles) for _ in trio])
        for raw, individual, vote, reviewer in (
            ("previous", "previous_review", "previous_consensus", design_scope),
            ("network", "review", "consensus", design_measurements),
        ):
            row[raw] = [check.design_benchmark.grade(p, case.target) for p in trio]
            row[individual] = [
                check.design_benchmark.grade(reviewer.guard(query, p, vocab), case.target)
                for p in trio
            ]
            row[vote] = [
                check.design_benchmark.grade(
                    reviewer.decide(query, trio, vocab, **policy), case.target
                )
            ]

        def replay(arm, evidence):
            return check._retention_reviews(
                arm, [trio], vocab, dict(policy=policy), [case], [query], [evidence], source
            )

        current = replay("network", row)
        self.assertEqual(current["scope_vote"], replay("previous", row)["vote"])
        self.assertEqual(current["scope_vote"], replay("reference", {})["vote"])
        self.assertNotIn("vote", replay("control", {}))
        self.assertNotIn(case.text, json.dumps(current))
        changed = deepcopy(row)
        changed["source_roles"][1].reverse()
        with self.assertRaisesRegex(ValueError, "source roles"):
            replay("network", changed)
        for name in set(row) - {"source_roles"}:
            changed = deepcopy(row)
            changed[name][0]["reason"] = "changed"
            with self.assertRaisesRegex(ValueError, "evidence"):
                replay("previous" if name.startswith("previous") else "network", changed)

    def test_conflict_subtypes_and_prefix_exclusion(self):
        cases = [SimpleNamespace(**item) for item in source.records()]
        queries = check.study.queries(cases, bindings=True)
        gold = check.check_phrases.answer_key(cases, queries, source=source)
        captured = []
        prefix = queries[:24]

        # Fixed zero logits test counting and batching without a learned model.
        def fixture(tokens):
            return SimpleNamespace(
                roles=torch.zeros(*tokens.shape, len(text.ASSEMBLY_ROLES)),
                endpoints=torch.zeros(*tokens.shape, len(text.ASSEMBLY_FIELDS), 2),
            )

        def predictions(_, batch, output):
            return [text.Proposal(None, "conflicting-instructions") for q in batch]

        with (
            patch.object(text, "predictions", predictions),
            patch.object(check.check_readability, "cool"),
        ):
            result = check.score_seed(
                fixture,
                text.vocabulary(queries),
                cases,
                queries,
                prefix,
                gold,
                source=source,
                capture=captured,
            )
        self.assertEqual(len(captured), 384)
        self.assertEqual(result["fields"]["all"]["attempted"], 864)
        self.assertEqual(result["graphs"]["negative"]["false_conflict"], 0)
        for kind in ("retained", "corrected", "ordinary"):
            self.assertEqual(result["graphs"][kind]["false_conflict"], 64)
            self.assertEqual(result["graphs"][kind]["drafts"], 0)
