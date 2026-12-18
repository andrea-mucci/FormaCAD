"""Toy transmission replay. No saved outputs or model calls."""

import json
import unittest
from unittest.mock import call, patch

from formacad.eval import fcl_component_proposals as benchmark
from formacad.fcl import partial
from tests.test_fcl_conversation_eval import PLATE, SWAP, view
from tests.test_fcl_direction import pair

PROPOSALS = {"14": "", "12": "bad generation", "27": "[]"}
CONTROL = dict(text=SWAP["text"], family="transmission", target="driver")


def item(row):
    return dict(row=row, proposals=PROPOSALS)


def reversal():
    return {k: item(row) for k, row in pair().items()}


def verified(row):
    return view(row) | dict(component_proof={"support": "private evidence"})


class ComponentReplayTests(unittest.TestCase):
    def test_complementary_channels_on_named_reversal(self):
        data = reversal()
        members = [["Juniper", "27", 8], ["Violet", "31", 9]]
        for side in data.values():
            row = side["row"]
            row["text"] = row["text"].replace("J", "Juniper").replace("V", "Violet")
            side["proposals"] = {
                "14": json.dumps(members + [[10]]),
                "12": json.dumps(members[::-1] + [[10]]),
                "27": "",
            }
        scores = benchmark.score([json.dumps(data)])
        for arm, proofs in (
            ("0.31", 0),
            ("14", 1),
            ("12", 1),
            ("27", 0),
            ("rules", 2),
            ("0.32", 2),
        ):
            s = scores[arm]
            self.assertEqual(s["proofs"], proofs)
            self.assertEqual(s["clear"], proofs)
            self.assertEqual(s["roles_both"], int(proofs == 2))
            self.assertEqual(s["other_fields"], 12)
            self.assertEqual(s["wrong_role_fields"], 0)
        self.assertEqual(scores["paired"]["0.32"]["clear_both"], {"gain": 1})


class ComponentScoringTests(unittest.TestCase):
    def setUp(self):
        self.reader = self.enterContext(patch.object(benchmark, "component_proposals"))
        self.rows = {row["text"]: row for row in pair().values()}
        self.reader.review.side_effect = lambda text, proposals: verified(self.rows[text])
        self.reader.enumerate_review.side_effect = partial.review

    def test_isolated_replays_and_no_private_output(self):
        calls = []

        def replay(text, proposals):
            calls.append((text, proposals.copy()))
            proposals.clear()
            return verified(self.rows[text])

        self.reader.review.side_effect = replay
        scores = benchmark.score([json.dumps(reversal())])
        expected = []
        for text in self.rows:
            expected.extend((text, {k: v}) for k, v in PROPOSALS.items())
            expected.append((text, PROPOSALS))
        self.assertEqual(calls, expected)
        self.assertEqual(self.reader.enumerate_review.call_args_list, [call(t) for t in self.rows])
        for arm in benchmark.ARMS:
            s = scores[arm]
            self.assertEqual(s["cases"], 2)
            self.assertEqual(s["proofs"], 0 if arm in ("0.31", "rules") else 2)
            self.assertEqual(s["other_fields"], 12)
            self.assertEqual(s["other_total"], 12)
            self.assertEqual(s["wrong_fields"], 0)
            for key in ("pairs", "roles_both", "clear_both"):
                self.assertEqual(s[key], 1)
        self.assertEqual(scores["paired"]["0.32"]["clear_both"], {"both": 1})
        for fragment in ("private evidence", "Transmission", "drives", "bad generation", "shaft"):
            self.assertNotIn(fragment, json.dumps(scores))

    def test_bad_count_citation_fails_both_directions_metric(self):
        data = reversal()
        data["b"]["row"]["refs"]["driver"] = 10
        scores = benchmark.score([json.dumps(data)])
        for arm in benchmark.ARMS:
            s = scores[arm]
            for key in ("roles", "clear", "wrong_role_fields", "wrong_fields"):
                self.assertEqual(s[key], 1)
            self.assertEqual(s["roles_both"], 0)
            self.assertEqual(s["clear_both"], 0)
            self.assertEqual(s["other_complete"], 2)
        self.assertEqual(scores["0.32"]["proofs"], 2)
        self.assertEqual(scores["paired"]["14"]["roles_both"], {"neither": 1})

    def test_combined_arm_is_one_review_and_can_lose(self):
        def replay(text, proposals):
            row = self.rows[text]
            if len(proposals) == 1:
                return verified(row)
            if row == pair()["a"]:
                return view(row, face="14")  # Same length, wrong expression.
            return view(row, driver="27", driven="31")

        self.reader.review.side_effect = replay
        scores = benchmark.score([json.dumps(reversal())])
        s = scores["0.32"]
        self.assertEqual(s["proofs"], 0)
        self.assertEqual(s["wrong_fields"], 3)
        self.assertEqual(s["wrong_role_fields"], 2)
        self.assertEqual(s["other_fields"], 11)
        self.assertEqual(s["roles"], 1)
        self.assertEqual(s["clear"], 0)
        changes = scores["paired"]["0.32"]
        self.assertEqual(changes["roles"], {"both": 1, "loss": 1})
        self.assertEqual(changes["clear"], {"loss": 2})
        self.assertEqual(changes["other_complete"], {"both": 1, "loss": 1})
        self.assertEqual(changes["roles_both"], {"loss": 1})
        self.assertEqual(scores["paired"]["27"]["clear_both"], {"both": 1})

    def test_valid_holds_and_mixed_panels(self):
        row = pair()["a"]
        single = row | dict(text=row["text"].replace("Gear J has", "Gear J carries"))
        self.rows[single["text"]] = single
        self.rows[CONTROL["text"]] = SWAP
        hidden = view(row, {"driver", "driven"})
        with patch.object(partial, "review", return_value=hidden):
            scores = benchmark.score(map(json.dumps, (reversal(), item(single), item(CONTROL))))
        self.assertEqual(scores["0.31"]["held"], 3)
        self.assertEqual(scores["0.31"]["control_held"], 1)
        s = scores["0.32"]
        self.assertEqual(s["cases"], 3)
        self.assertEqual(s["pairs"], 1)
        self.assertEqual(s["controls"], 1)
        self.assertEqual(s["proofs"], 3)
        self.assertEqual(s["control_proofs"], 1)
        self.assertEqual(s["control_suggested"], 1)
        changes = scores["paired"]["0.32"]
        self.assertEqual(changes["roles"], {"gain": 3})
        self.assertEqual(changes["clear_both"], {"gain": 1})
        self.assertEqual(changes["control_held"], {"loss": 1})

    def test_control_penalizes_either_role_even_without_target(self):
        for target in ("driver", "driven"):
            with self.subTest(target=target):
                self.reader.review.side_effect = lambda *args: view(SWAP, {target})
                scores = benchmark.score([json.dumps(item(CONTROL | dict(target=target)))])
                self.assertEqual(scores["0.31"]["control_held"], 1)
                self.assertEqual(scores["0.32"]["control_suggested"], 1)
                self.assertEqual(scores["0.32"]["control_held"], 0)
                self.assertEqual(scores["0.32"]["cases"], 0)

    def test_pending_requirements_lose_clear_credit_only(self):
        row = pair()["a"]
        for changes in (
            dict(question={"field": "driver"}),
            dict(unresolved_sentences=[9]),
            dict(open_fields=["face"]),
            dict(waiting=["key"]),
        ):
            with self.subTest(changes=changes):
                self.reader.review.side_effect = None
                self.reader.review.return_value = verified(row) | changes
                s = benchmark.score([json.dumps(item(row))])["0.32"]
                self.assertEqual(s["clear"], 0)
                self.assertEqual(s["roles"], 1)
                self.assertEqual(s["wrong_fields"], 0)

    def test_failures_preserve_denominators_without_hold_credit(self):
        self.reader.review.side_effect = RuntimeError
        self.reader.enumerate_review.side_effect = None
        self.reader.enumerate_review.return_value = verified(pair()["a"]) | dict(approved=True)
        with patch.object(partial, "review", side_effect=ValueError):
            scores = benchmark.score(map(json.dumps, (reversal(), item(CONTROL))))
        for arm in benchmark.ARMS:
            s = scores[arm]
            for key in ("cases", "failed"):
                self.assertEqual(s[key], 2)
            for key in ("pairs", "controls", "control_failed"):
                self.assertEqual(s[key], 1)
            for key in ("roles", "clear", "proofs", "held", "control_held", "control_suggested"):
                self.assertEqual(s[key], 0)
            self.assertEqual(s["other_total"], 12)
        self.assertEqual(scores["paired"]["rules"]["control_held"], {"neither": 1})
        self.assertEqual(scores["paired"]["0.32"]["roles_both"], {"neither": 1})

    def test_invalid_panels_abort(self):
        a, b = pair().values()
        bad = (
            None,
            {},
            item(None),
            item(PLATE),
            item(SWAP),
            item(a | dict(extra=True)),
            item(a | dict(text=" ")),
            item(a | dict(line=a["line"].replace("module=2", "module=2.0"))),
            item(a | dict(refs={})),
            item(a | dict(refs=a["refs"] | dict(driver=True))),
            item(a | dict(refs=a["refs"] | dict(driven=11))),
            item(CONTROL | dict(family="gears")),
            item(CONTROL | dict(target="shaft")),
            dict(row=a),
            item(a) | dict(outputs=PROPOSALS),
            item(a) | dict(proposals={"27": "[]"}),
            item(a) | dict(proposals=PROPOSALS | {"13": "[]"}),
            item(a) | dict(proposals=PROPOSALS | {"12": False}),
            item(a) | dict(proposals=PROPOSALS | {"14": "a" * 16385}),
            dict(a=item(a)),
            dict(a=item(a), b=item(a)),
            dict(a=item(a), b=item(CONTROL)),
            dict(a=item(a), b=item(b | dict(line=a["line"]))),
            dict(a=item(a), b=item(b | dict(line=b["line"].replace("shaft=14", "shaft=15")))),
        )
        for entry in bad:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                benchmark.score([json.dumps(entry)])
        self.reader.review.assert_not_called()
        for panel in (
            [],
            [None],
            ['{"row": {}, "row": {}}'],
            [json.dumps(item(a)).replace('"14": ""', '"14": "", "14": ""')],
            [json.dumps(reversal()), json.dumps(item(a))],
            [json.dumps(item(CONTROL))] * 2,
        ):
            with self.subTest(panel=panel), self.assertRaises(ValueError):
                benchmark.score(panel)
