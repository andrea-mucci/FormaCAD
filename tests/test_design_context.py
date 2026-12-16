"""Contracts for the Gen-74 scope diagnostic. No saved data or fitting."""

from collections import Counter
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from formacad.kernel import design
from formacad.models import design_text
from scripts import check_design_context as check


class ContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = check.panel()

    def test_numeric_stream_and_active_note_are_isolated(self):
        self.assertEqual(len({r["text"] for r in self.rows}), 448)
        self.assertEqual(len({r["request"].tokens for r in self.rows}), 448)
        self.assertEqual(
            Counter(r["axis"] for r in self.rows), dict.fromkeys(check.design_context.FOCUS, 112)
        )
        first = Counter()
        for pair in range(64):
            arms = {r["arm"]: r for r in self.rows if r["pair"] == pair}
            self.assertEqual(len(arms), 7)
            self.assertEqual(len({r["request"].numbers for r in arms.values()}), 1)
            p, q = arms["plain"]["target"], arms["changed"]["target"]
            a, b = arms["notes"], arms["notes_changed"]
            self.assertEqual(arms["intro"]["target"], p)
            self.assertEqual(arms["intro_changed"]["target"], q)
            self.assertEqual(a["target"], p)
            self.assertEqual(b["target"], q)
            self.assertIsNone(arms["unresolved"]["target"])
            self.assertEqual(
                arms["intro"]["text"].removesuffix(arms["plain"]["text"]),
                arms["intro_changed"]["text"].removesuffix(arms["changed"]["text"]),
            )
            tokens, changed = a["request"].tokens, b["request"].tokens
            self.assertEqual(Counter(tokens), Counter(changed))
            self.assertEqual(
                sorted(x for x, y in zip(tokens, changed, strict=True) if x != y),
                ["approved", "rejected"],
            )
            self.assertEqual(
                tuple("proposed" if x in {"approved", "rejected"} else x for x in tokens),
                arms["unresolved"]["request"].tokens,
            )
            if tokens.index("approved") < tokens.index("rejected"):
                first[a["axis"]] += 1
            self.assertNotEqual(p, q)
            for arm in ("plain", "changed"):
                direct = arms[arm]
                numbers = dict(direct["target"].values)
                if direct["axis"] == "basis" and "radial" in direct["text"]:
                    numbers["clearance"] /= 2
                if direct["axis"] == "direction":
                    numbers["twist"] = abs(numbers["twist"])
                self.assertCountEqual(map(float, direct["request"].numbers), numbers.values())
            v = p.values
            if a["axis"] == "negation":
                self.assertEqual(set(p.ops) ^ set(q.ops), {"spacer"})
                self.assertEqual(v, q.values)
                self.assertEqual(
                    arms["plain"]["text"].startswith("No spacer."), "spacer" not in p.ops
                )
            elif a["axis"] == "direction":
                self.assertEqual(q, design.edit(p, twist=-v["twist"]))
                self.assertEqual("counterclockwise" in arms["plain"]["text"], v["twist"] > 0)
            elif a["axis"] == "component":
                self.assertEqual(q, design.edit(p, wall=v["shell"], shell=v["wall"]))
                self.assertEqual(
                    "housing then bushing" in arms["plain"]["text"], v["shell"] < v["wall"]
                )
            else:
                factor = 2 if "diametral" in arms["plain"]["text"] else 0.5
                self.assertEqual(q, design.edit(p, clearance=v["clearance"] * factor))
        self.assertEqual(first, dict.fromkeys(check.design_context.FOCUS, 8))

    def test_reject_overlap_and_panel_drift(self):
        other = SimpleNamespace(text="unrelated", target=None)
        request = design_text.parse("unrelated")
        check.check_overlap(self.rows, [other], [request])
        r = self.rows[0]
        for item, query in (
            (SimpleNamespace(text=r["text"], target=None), request),
            (SimpleNamespace(text="other", target=r["target"]), request),
            (other, design_text.parse(str(r["target"].values["diameter"]) + "0")),
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                check.check_overlap(self.rows, [item], [query])
        with patch.object(check.design_context, "records", return_value=[]):
            with self.assertRaisesRegex(ValueError, "changed"):
                check.panel()

    def test_focused_fields_and_all_attempts(self):
        row = next(r for r in self.rows if r["axis"] == "component")
        p = row["target"]
        swapped = design.edit(p, shell=p.values["wall"], wall=p.values["shell"])
        unrelated = design.edit(p, span=p.values["span"] + 1)
        result = check._counts([(row, p), (row, None), (row, swapped), (row, unrelated)])
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["focus_exact"], 2)
        self.assertEqual(result["abstained"], 1)
        self.assertEqual(result["wrong"], 2)
        self.assertEqual(result["fields"], 36)
        self.assertEqual(result["assigned"], 27)
        self.assertEqual(result["correct_fields"], 24)
        neg, _, change, *_, unresolved = self.rows[:7]
        fail = check._counts(
            [(change, neg["target"]), (unresolved, neg["target"]), (unresolved, None)]
        )
        self.assertEqual((fail["correct_refusals"], fail["assigned"], fail["wrong"]), (1, 0, 2))
        left = [(neg, neg["target"])]
        self.assertEqual(check._paired(left, [(change, neg["target"])])["copied_wrong"], 1)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            check._paired(left, [(row, p)])

    def test_locked_policy_piece_coverage_and_no_text_in_report(self):
        seen = []

        def abstain(model, vocab, batch):
            seen.extend(batch)
            return [design_text.Proposal(None, "clarify") for _ in batch]

        vocab = design_text.vocabulary([r["request"] for r in self.rows if r["arm"] == "plain"])
        pieces = design_text.Pieces(vocab, design_text.LENGTH_UNITS | design_text.ANGLE)
        models = [SimpleNamespace(pieces=pieces)] * 3
        policy = dict(votes=3, threshold=0.99)
        with (
            patch.object(check.check_readability, "cool"),
            patch.object(design_text, "predict", abstain),
            patch.object(
                check.design_measurements, "decide", wraps=check.design_measurements.decide
            ) as vote,
        ):
            result = check.measure(self.rows, models, vocab, policy)
        self.assertCountEqual(seen, [r["request"] for r in self.rows] * 3)
        self.assertEqual(len(vote.call_args_list), len(self.rows))
        self.assertTrue(
            all(call.kwargs == policy and call.args[2] == vocab for call in vote.call_args_list)
        )
        self.assertNotIn(self.rows[0]["text"], json.dumps(result))
        self.assertGreater(result["arms"]["intro"]["unknown"], 0)
        for arm, totals in result["arms"].items():
            tokens = [t for r in self.rows if r["arm"] == arm for t in r["request"].tokens]
            self.assertEqual(totals["unknown"], sum(t not in vocab for t in tokens))
            self.assertEqual(totals["subwords"]["unseen"], totals["unknown"])
            self.assertEqual(totals["subwords"]["words"], len(tokens))
            for method, n in (("raw", 192), ("vote", 64)):
                self.assertEqual(totals[method]["attempts"], n)
                self.assertEqual(totals[method]["exact"], n if arm == "unresolved" else 0)
        self.assertEqual(result["paired"]["raw"]["notes_to_unresolved"]["gained"], 192)
        self.assertEqual(
            result["by_axis"]["basis"]["paired"]["vote"]["notes_switch"]["neither"], 16
        )
