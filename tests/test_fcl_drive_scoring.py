"""Public transmission examples and intentionally defective offline sessions."""

import json
import unittest
from unittest.mock import Mock, patch

from formacad.eval import fcl_drive_review as benchmark
from tests.test_fcl_conversation_eval import PLATE, SWAP, view
from tests.test_fcl_direction import pair

CONTROL = dict(text=SWAP["text"], family="transmission", target="driver")


def fit(gap="0.08"):
    row = pair()["a"]
    row["text"] = row["text"].replace("Total clearance 0.08 mm", f"Fit gap {gap} mm")
    row["line"] = row["line"].replace("gap=0.08", f"gap={gap}")
    return dict(fit=row)


def prompt(row, **changes):
    return view(row, {"gap", "backlash"}) | dict(
        revision="initial",
        question=dict(
            token="one",
            field="gap",
            kind="convention",
            unit="mm",
            sentence=5,
            options=[dict(convention="per_side", gap="0.16"), dict(convention="total", gap="0.08")],
        )
        | changes,
    )


class DriveReplayTests(unittest.TestCase):
    def test_public_panel(self):
        rows = [pair(), CONTROL, fit(), fit("0.12"), fit("0.04"), fit("0.21")]
        scores = benchmark.score(map(json.dumps, rows))
        for arm in benchmark.ARMS:
            counts = scores[arm]["explicit"]
            for key in ("cases", "roles", "clear"):
                self.assertEqual(counts[key], 2)
            for key in ("pairs", "roles_both", "clear_both"):
                self.assertEqual(counts[key], 1)
            self.assertEqual(scores[arm]["controls"]["held"], 1)
            for group, n in zip(benchmark.GROUPS, (2, 1, 1, 0), strict=True):
                s = scores[arm]["fit"][group]
                self.assertEqual(s["cases"], 1)
                self.assertEqual(s["withheld"], 1)
                self.assertEqual(s["feasible"], n)
                self.assertEqual(s["infeasible"], 2 - n)
                for key in ("accepted_infeasible", "wrong_fields", "failed"):
                    self.assertEqual(s[key], 0)
                expected = int(arm == "0.33" or group == "both")
                self.assertEqual(s["precise"], expected)
                self.assertEqual(s["exact"], n * expected)
                self.assertEqual(s["solved"], expected)
        for fragment in ("Transmission", "Gear J", "gap+0.14", "revision", "driver"):
            self.assertNotIn(fragment, json.dumps(scores))

    def test_dependency_can_rule_out_an_in_range_gap(self):
        row = fit()["fit"]
        row["line"] = row["line"].replace("gap+0.14", "gap+0.19")
        row["text"] = row["text"].replace("0.14 mm", "0.19 mm")
        scores = benchmark.score([json.dumps(dict(fit=row))])
        for arm in benchmark.ARMS:
            self.assertEqual(scores[arm]["fit"]["total"]["feasible"], 1)

    def test_wrong_count_source_invalidates_reversal(self):
        rows = pair()
        rows["b"]["refs"]["driver"] = 10
        scores = benchmark.score([json.dumps(rows)])
        for arm in benchmark.ARMS:
            s = scores[arm]["explicit"]
            for key in ("roles", "clear", "wrong_fields", "wrong_role_fields"):
                self.assertEqual(s[key], 1)
            self.assertEqual(s["roles_both"], 0)
            self.assertEqual(s["clear_both"], 0)

    def test_invalid_input_aborts(self):
        row = fit()["fit"]
        for invalid in (
            {},
            PLATE,
            row,
            dict(fit=PLATE),
            dict(fit=None),
            dict(fit=row, extra=1),
            CONTROL | dict(text=" "),
            CONTROL | dict(target="driven"),
            CONTROL | dict(family="gears"),
            dict(a=row, b=row),
            dict(fit=row | dict(refs={})),
            dict(fit=row | dict(refs=row["refs"] | dict(gap=True))),
            dict(fit=row | dict(refs=row["refs"] | dict(gap=11))),
            dict(fit=row | dict(line=row["line"].replace("gap=0.08", "gap=module"))),
            dict(fit=row | dict(line=row["line"].replace("gap=0.08", "gap=0.080"))),
            dict(fit=row | dict(line=row["line"].replace("shaft=14", "shaft=18"))),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                benchmark.score([json.dumps(invalid)])
        for panel in (
            [],
            [None],
            ['{"fit":{},"fit":{}}'],
            [json.dumps(fit())] * 2,
            [json.dumps(pair()), json.dumps(CONTROL | dict(text=pair()["a"]["text"]))],
        ):
            with self.subTest(panel=panel), self.assertRaises(ValueError):
                benchmark.score(panel)


class DriveFaultTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(benchmark, "ARMS", ("test",)))
        self.start = self.enterContext(patch.object(benchmark, "_start"))

    def replay(self, before, total, per_side, gap="0.08", group="both"):
        sessions = [Mock(), Mock()]
        for session, result in zip(sessions, (total, per_side), strict=True):
            if isinstance(result, type):
                session.reply.side_effect = result
            else:
                session.reply.return_value = result
        self.start.side_effect = [(s, before) for s in sessions]
        self.sessions = sessions
        return benchmark.score([json.dumps(fit(gap))])["test"]["fit"][group]

    def test_sessions_and_cited_endpoints(self):
        row = fit()["fit"]
        s = self.replay(prompt(row), view(row), view(row, gap="0.16", backlash="0.3"))
        self.assertEqual(s["precise"], 1)
        self.assertEqual(s["exact"], 1)
        self.assertEqual(s["solved"], 0)
        self.assertEqual(s["wrong_fields"], 1)
        self.assertEqual(s["wrong_before"], 0)
        for session, choice in zip(self.sessions, benchmark.CHOICES, strict=True):
            session.reply.assert_called_once_with(
                dict(revision="initial", token="one", field="gap", value=choice)
            )
        for change in (
            dict(waiting=["gap"]),
            dict(open_fields=["gap"]),
            dict(question={"field": "gap"}),
            dict(unresolved_sentences=[5]),
            dict(approved=True),
            dict(revision="initial"),
        ):
            with self.subTest(change=change):
                s = self.replay(prompt(row), view(row) | change, view(row, gap="0.16"))
                self.assertEqual(s["exact"], 1)
                self.assertEqual(s["solved"], 0)

    def test_bad_prompt_or_automatic_suggestions_cannot_solve(self):
        row = fit()["fit"]
        for change in (
            dict(sentence=6),
            dict(field="backlash"),
            dict(kind="measurement"),
            dict(options=[dict(convention="total", gap="0.08")]),
            dict(
                options=[
                    dict(convention="per_side", gap="0.08"),
                    dict(convention="total", gap="0.08"),
                ]
            ),
        ):
            with self.subTest(change=change):
                s = self.replay(prompt(row, **change), view(row), view(row, gap="0.16"))
                self.assertEqual(s["precise"], 0)
                self.assertEqual(s["exact"], 0)
        for early, leaks in (
            (view(row), 2),
            (prompt(row) | dict(fields=view(row, {"gap"})["fields"]), 1),
        ):
            s = self.replay(early, view(row), view(row, gap="0.16"))
            self.assertEqual(s["withheld"], 0)
            self.assertEqual(s["wrong_before"], leaks)
            self.assertEqual(s["wrong_fields"], leaks)
            self.assertEqual(s["exact"], 0)
            self.assertEqual(s["solved"], 0)

    def test_infeasible_reply_must_raise_value_error(self):
        row = fit("0.12")["fit"]
        before = prompt(row, options=[dict(convention="total", gap="0.12")])
        for result, accepted, failed in ((ValueError, 0, 0), (RuntimeError, 0, 1), (None, 1, 0)):
            with self.subTest(result=result):
                s = self.replay(before, view(row), result, "0.12", "total")
                self.assertEqual(s["exact"], 1)
                self.assertEqual(s["accepted_infeasible"], accepted)
                self.assertEqual(s["failed"], failed)
                self.assertEqual(s["solved"], int(result is ValueError))

    def test_neither_requires_explicit_empty_check(self):
        held = view(fit("0.21")["fit"], {"gap", "backlash"})
        for check in (None, {}, {"feasible": ["total"]}, {"feasible": []}):
            s = self.replay(held | dict(fit_check=check), ValueError, ValueError, "0.21", "neither")
            self.assertEqual(s["solved"], int(check == {"feasible": []}))
            self.assertEqual(s["exact"], 0)

    def test_exposing_either_role_counts_and_failures_preserve_denominators(self):
        self.start.side_effect = [
            (None, view(SWAP, {"driver"})),
            RuntimeError,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ]
        totals = benchmark.score(map(json.dumps, [CONTROL, pair(), fit()]))["test"]
        self.assertEqual(totals["controls"]["suggested"], 1)
        self.assertEqual(totals["controls"]["held"], 0)
        self.assertEqual(totals["explicit"]["pairs"], 1)
        self.assertEqual(totals["explicit"]["failed"], 2)
        s = totals["fit"]["both"]
        self.assertEqual(s["failed"], 1)
        self.assertEqual(s["feasible"], 2)
        self.assertEqual(s["withheld"], 0)
        self.assertEqual(s["solved"], 0)
