"""Synthetic scorer fixtures. No volunteer files, real models or training runs."""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from formacad.data.design_schema import Program
from scripts import score_design_writers as scorer

OLD, NEW = Path("prior-fixture"), Path("new-fixture")
PLATE = Program(("plate",), dict(length=64, width=55, thickness=3))
DRAFT = scorer.text.Proposal(PLATE, "draft", 0.98)
ASK = scorer.text.Proposal(None, "clarify")


class BindingWriters(unittest.TestCase):
    def test_scoring_stays_private_and_paired_for_each_writer(self):
        rows, choices = [], []
        for i in range(4):
            for j in range(6):
                long = (i, j) == (0, 5)
                prompt = "secret " * 189 + "+/-0.3 mm" if long else "test\n+/-0.3 mm"
                rows.append((f"private-{i}", prompt, PLATE if j < 4 else None))
                prior = DRAFT if j < i else ASK
                newer = DRAFT if j <= i else ASK
                choices.append(
                    {
                        name: [prior if name.startswith("previous") else newer]
                        * (3 if name in scorer.TRIPLES else 1)
                        for name in scorer.BINDING_METHODS
                        if not (long and name.startswith("previous"))
                    }
                )
        with (
            patch.object(
                scorer.private_io,
                "read_unique",
                side_effect=[
                    dict(vocab=["test"]),
                    dict(vocab=["test", "±"]),
                ],
            ),
            patch.object(scorer, "_run", return_value=choices) as run,
        ):
            results = scorer.score(rows, OLD, NEW, bindings=True)
        pairs = run.call_args.args[0]
        self.assertIn(";", pairs[0][0].tokens)
        self.assertIn(";", pairs[0][1].tokens)
        self.assertEqual(pairs[0][0].numbers, ("-0.3",))
        self.assertEqual(pairs[0][1].numbers, ("0.3",))
        self.assertIsNone(pairs[5][0])
        self.assertEqual(len(pairs[5][1].tokens), scorer.text.INFERENCE_LIMIT)
        complete, negative = results["complete"], results["negative"]
        self.assertEqual(complete["previous_consensus"]["exact"], 6)
        self.assertEqual(complete["consensus"]["exact"], 10)
        self.assertEqual(complete["network"]["n"], 48)
        self.assertEqual(
            complete["paired_consensus"], dict(exact_rate_change=0.25, writer_interval=[0.25, 0.25])
        )
        self.assertEqual(negative["previous_consensus"]["n"], 8)
        self.assertEqual(negative["previous_consensus"]["input_errors"], 1)
        self.assertEqual(negative["paired_consensus"]["exact_rate_change"], 0.125)
        self.assertEqual([x["rejected"] for x in negative["lexicons"]], [1, 0])
        self.assertEqual([x["vocabulary"] for x in complete["lexicons"]], [1, 2])
        for private in ("secret", "private-", "test", "prior-fixture", "new-fixture"):
            self.assertNotIn(private, json.dumps(results))

    def test_votes_use_their_own_calibrated_reviewer_and_checkpoint_set(self):
        old = scorer._parse("Plate", clauses=True)
        new = scorer._parse("Plate", clauses=True, bindings=True)
        previous, current = dict(vocab=["old"]), dict(vocab=["new"])
        with (
            patch.object(scorer.private_io, "read_unique", side_effect=[previous, current]),
            patch.object(
                scorer.train_assemblies,
                "release",
                return_value=([SimpleNamespace(target=PLATE)], [new], current),
            ) as release,
            patch.object(
                scorer.consensus,
                "load",
                side_effect=[
                    ([1, 2, 3], ["old"], dict(votes=3, threshold=0.8)),
                    ([4, 5, 6], ["new"], dict(votes=3, threshold=0.95)),
                ],
            ) as load,
            patch.object(scorer.train_design, "verify") as verify,
            patch.object(scorer.check_readability, "cool"),
            patch.object(scorer.text, "predict", return_value=[DRAFT]),
            patch.object(scorer.design_controls, "retrieve", return_value=[(DRAFT, ASK)]),
            patch.object(scorer.design_controls, "parse", return_value=ASK),
            patch.object(scorer.consensus, "guard", return_value=ASK),
            patch.object(scorer.design_binding_review, "guard", return_value=DRAFT),
            patch.object(scorer.consensus, "decide", return_value=ASK) as before,
            patch.object(scorer.design_binding_review, "decide", return_value=DRAFT) as after,
        ):
            (record,) = scorer._run([(old, new)], OLD, NEW, bindings=True)
        self.assertEqual(set(record), set(scorer.BINDING_METHODS))
        self.assertEqual(record["previous_review"], [ASK] * 3)
        self.assertEqual(record["review"], [DRAFT] * 3)
        self.assertEqual(record["previous_consensus"], [ASK])
        self.assertEqual(record["consensus"], [DRAFT])
        release.assert_called_once_with(bindings=True)
        self.assertEqual(load.call_args_list, [call(OLD), call(NEW, bindings=True)])
        self.assertEqual(
            verify.call_args_list,
            [
                call(OLD, previous, seeds=scorer.consensus.SEEDS, extended=True),
                call(NEW, current, seeds=scorer.consensus.BINDING_SEEDS, extended=True),
            ],
        )
        before.assert_called_once_with(old, [DRAFT] * 3, ["old"], votes=3, threshold=0.8)
        after.assert_called_once_with(new, [DRAFT] * 3, ["new"], votes=3, threshold=0.95)

    def test_default_still_uses_gen66_and_one_gen67_vote(self):
        prior, current = dict(vocab=["a"]), dict(vocab=["b"])
        with (
            patch.object(scorer.private_io, "read_unique", side_effect=[prior, current]),
            patch.object(
                scorer.train_assemblies, "release", return_value=([], [], current)
            ) as release,
            patch.object(scorer.train_design, "verify", return_value=[]) as verify,
            patch.object(scorer.consensus, "load", return_value=([], ["b"], {})) as load,
        ):
            old, new, *_ = scorer._receipts(NEW, OLD)
        self.assertIsNone(old[2])
        self.assertEqual(new[2], {})
        self.assertNotIn("previous_consensus", scorer.METHODS)
        self.assertEqual(
            verify.call_args_list,
            [
                call(OLD, prior, seeds=scorer.train_assemblies.SEEDS, extended=True),
                call(NEW, current, seeds=scorer.consensus.SEEDS, extended=True),
            ],
        )
        release.assert_called_once_with(clauses=True)
        load.assert_called_once_with(NEW)

    def test_release_mismatch_and_cli_diagnostics(self):
        with patch.object(scorer.consensus, "load", return_value=([], ["wrong"], {})):
            with self.assertRaises(ValueError):
                scorer._calibrated(NEW, dict(vocab=["other"]), bindings=True)
        output = io.StringIO()
        with (
            patch("sys.argv", ["score", "--bindings", "hidden", str(OLD), str(NEW)]),
            patch.object(scorer.private_io, "disable_crash_dumps"),
            patch.object(scorer.os, "umask"),
            patch.object(scorer.torch, "set_num_threads"),
            patch.object(scorer.design_writers, "load", return_value=[]),
            patch.object(scorer, "score", side_effect=ValueError("hidden-free-text")) as score,
            contextlib.redirect_stderr(output),
            contextlib.redirect_stdout(output),
        ):
            with self.assertRaises(SystemExit):
                scorer.main()
        score.assert_called_once_with([], OLD, NEW, bindings=True)
        for hidden in ("hidden", "prior-fixture", "new-fixture", "ValueError"):
            self.assertNotIn(hidden, output.getvalue())

    def test_minimum_and_empty_study_need_no_models(self):
        self.assertEqual(scorer.score([], OLD, NEW, bindings=True)["status"], "unmeasured")
        rows = [(str(i), "secret", None) for i in range(3)]
        self.assertEqual(
            scorer.score(rows, OLD, NEW, bindings=True),
            dict(status="awaiting four completed forms", writers=3, requests=3),
        )


class RelationWriters(unittest.TestCase):
    def test_paired_votes_retrieval_and_shared_tokenizer(self):
        rows = [
            (f"anonymous-{i}", "secret\n+/-0.3 mm", PLATE if j < 4 else None)
            for i in range(4) for j in range(6)
        ]
        rows[-1] = ("anonymous-3", "secret " * 193, None)
        previous, current = dict(vocab=["a"]), dict(vocab=["b", "±"])
        examples = [SimpleNamespace(target=PLATE)]
        query = scorer._parse("secret\n+/-0.3 mm", clauses=True, bindings=True)
        with (
            patch.object(
                scorer.private_io, "read_unique", side_effect=[previous, current] * 2
            ),
            patch.object(
                scorer.train_assemblies, "release", return_value=(examples, [query], current)
            ) as release,
            patch.object(
                scorer.consensus, "load",
                side_effect=[
                    ([1, 2, 3], ["a"], dict(votes=3, threshold=0.8)),
                    ([4, 5, 6], ["b", "±"], dict(votes=3, threshold=0.95)),
                ],
            ) as load,
            patch.object(scorer.train_design, "verify") as verify,
            patch.object(scorer.check_readability, "cool"),
            patch.object(scorer.text, "predict", return_value=[DRAFT]),
            patch.object(
                scorer.design_controls, "retrieve", return_value=[(DRAFT, ASK, DRAFT, ASK)] * 23
            ) as retrieve,
            patch.object(scorer.design_controls, "parse", return_value=ASK),
            patch.object(scorer.design_binding_review, "guard", return_value=ASK),
            patch.object(scorer.design_relations, "guard", return_value=DRAFT),
            patch.object(scorer.design_binding_review, "decide", return_value=ASK) as before,
            patch.object(scorer.design_relations, "decide", return_value=DRAFT) as after,
        ):
            results = scorer.score(rows, OLD, NEW, relations=True)
        release.assert_called_once_with(relations=True)
        self.assertEqual(
            load.call_args_list, [call(OLD, bindings=True), call(NEW, relations=True)]
        )
        self.assertEqual(
            verify.call_args_list,
            [
                call(OLD, previous, seeds=scorer.consensus.BINDING_SEEDS, extended=True),
                call(NEW, current, seeds=scorer.consensus.RELATION_SEEDS, extended=True),
            ],
        )
        retrieve.assert_called_once_with(examples, [query], [query] * 23, conventions=True)
        before.assert_called_with(query, [DRAFT] * 3, ["a"], votes=3, threshold=0.8)
        after.assert_called_with(query, [DRAFT] * 3, ["b", "±"], votes=3, threshold=0.95)
        complete, negative = results["complete"], results["negative"]
        self.assertEqual(complete["directed"]["exact"], 16)
        self.assertEqual(complete["converted"]["exact"], 0)
        self.assertEqual(complete["previous_review"]["exact"], 0)
        self.assertEqual(complete["review"]["exact"], 48)
        self.assertEqual(complete["paired_consensus"]["writer_interval"], [1, 1])
        self.assertEqual(negative["paired_consensus"]["exact_rate_change"], -7 / 8)
        self.assertEqual([x["rejected"] for x in negative["lexicons"]], [1, 1])
        self.assertEqual([x["vocabulary"] for x in negative["lexicons"]], [1, 2])
        for method in scorer.RELATION_METHODS:
            n = 3 if method in scorer.TRIPLES else 1
            self.assertEqual(negative[method]["input_errors"], n)
            self.assertEqual(negative[method]["n"], 8 * n)
        for hidden in ("anonymous-", "secret", "prior-fixture", "new-fixture"):
            self.assertNotIn(hidden, json.dumps(results))

    def test_cli_withholds_small_groups_before_reading_any_models(self):
        rows = [(str(i), "secret", None) for i in range(3)]
        output = io.StringIO()
        with (
            patch("sys.argv", ["score", "--relations", "hidden", str(OLD), str(NEW)]),
            patch.object(scorer.private_io, "disable_crash_dumps"),
            patch.object(scorer.os, "umask"),
            patch.object(scorer.torch, "set_num_threads"),
            patch.object(scorer.design_writers, "load", return_value=rows),
            patch.object(scorer.private_io, "read_unique") as read,
            patch.object(scorer, "score", wraps=scorer.score) as score,
            contextlib.redirect_stdout(output),
        ):
            scorer.main()
        score.assert_called_once_with(rows, OLD, NEW, relations=True)
        read.assert_not_called()
        self.assertEqual(
            json.loads(output.getvalue()),
            dict(status="awaiting four completed forms", writers=3, requests=3),
        )


class ScopeWriterTests(unittest.TestCase):
    def test_scope_keeps_the_four_writer_minimum_and_private_output(self):
        rows = [(str(i), "withheld prose", None) for i in range(3)]
        output = io.StringIO()
        with (
            patch("sys.argv", ["score", "--scope", "hidden", str(OLD), str(NEW)]),
            patch.object(scorer.private_io, "disable_crash_dumps"),
            patch.object(scorer.os, "umask"),
            patch.object(scorer.torch, "set_num_threads"),
            patch.object(scorer.design_writers, "load", return_value=rows),
            patch.object(scorer.private_io, "read_unique") as read,
            patch.object(scorer, "score", wraps=scorer.score) as score,
            contextlib.redirect_stdout(output),
        ):
            scorer.main()
        score.assert_called_once_with(rows, OLD, NEW, scope=True)
        read.assert_not_called()
        self.assertEqual(
            json.loads(output.getvalue()),
            dict(status="awaiting four completed forms", writers=3, requests=3),
        )
