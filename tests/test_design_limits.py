"""Contract checks for the frozen secondary panel. No model or release needed."""

from collections import Counter
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from formacad.kernel import design
from formacad.models import design_text
from scripts import check_design_limits as check


class DesignLimitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = check.panel()

    def test_matched_changes(self):
        self.assertEqual(len({r["text"] for r in self.rows}), 384)
        self.assertEqual(
            Counter(r["family"] for r in self.rows), dict(shaft=96, plate=96, planter=96, ring=96)
        )
        for pair in range(48):
            arms = {r["arm"]: r for r in self.rows if r["pair"] == pair}
            self.assertEqual(len(arms), 8)
            a, b = arms["short"], arms["change"]
            p, q = a["target"], b["target"]
            self.assertNotEqual(p, q)
            self.assertIsNone(arms["unsupported"]["target"])
            self.assertEqual(arms["intro"]["target"], p)
            self.assertEqual(arms["intro_change"]["target"], q)
            self.assertEqual(
                arms["intro"]["text"].removesuffix(a["text"]),
                arms["intro_change"]["text"].removesuffix(b["text"]),
            )
            for arm in ("intro", "change", "intro_change", "unsupported"):
                self.assertEqual(arms[arm]["request"].numbers, a["request"].numbers)
            v = p.values
            if a["family"] == "plate":
                self.assertEqual(q, design.edit(p, bore=v["depth"], depth=v["bore"]))
            elif a["family"] == "planter":
                self.assertEqual(q, design.edit(p, twist=-v["twist"]))
            elif a["family"] == "ring":
                factor = 2 if a["text"].startswith("Diametral") else 0.5
                self.assertEqual(q, design.edit(p, clearance=v["clearance"] * factor))
            else:
                self.assertEqual(set(p.ops) ^ set(q.ops), {"spacer"})
                self.assertEqual(v, q.values)
                self.assertEqual(a["text"].startswith("No spacer."), "spacer" not in p.ops)

    def test_references_agree_with_compiler_and_limits_are_isolated(self):
        names = {
            "plate": ("pocket.floor", "drill.offset_x", "drill.offset_y"),
            "ring": ("seat.inner_diameter", "seat.outer_diameter", "fit.min_diametral"),
            "planter": ("planter.inner_radius", "planter.envelope_radius", "saucer.inner_radius"),
            "shaft": ("bushing.outer_diameter", "housing.inner_diameter", "shaft.projection"),
        }
        for pair in range(48):
            arms = {r["arm"]: r for r in self.rows if r["pair"] == pair}
            short, long = arms["short"], arms["long"]
            links = {n["name"]: n["value"] for n in design.graph(short["target"])["links"]}
            numbers = long["request"].numbers
            self.assertEqual(numbers[:-3], short["request"].numbers)
            for value, name in zip(numbers[-3:], names[long["family"]], strict=True):
                self.assertAlmostEqual(float(value), links[name], places=9)
            self.assertTrue(len(short["tokens"]) < 128 < len(long["tokens"]) <= 192)
            self.assertEqual(arms["over_chars"]["tokens"], long["tokens"])
            self.assertGreater(len(arms["over_chars"]["text"]), 2048)
            self.assertGreater(len(arms["over_tokens"]["tokens"]), 192)
            self.assertLessEqual(len(arms["over_tokens"]["text"]), 2048)
            for arm in ("long", "over_chars", "over_tokens"):
                self.assertEqual(arms[arm]["target"], short["target"])
                self.assertEqual(arms[arm]["request"] is None, arm != "long")

    def test_no_truncated_predictions_and_unfamiliar_words_counted(self):
        seen = []

        def dummy(model, vocab, batch):
            seen.extend(batch)
            return [design_text.Proposal(None, "clarify") for _ in batch]

        policy = dict(votes=3, threshold=0.95)
        with (
            patch.object(design_text, "predict", dummy),
            patch.object(check.check_readability, "cool"),
        ):
            result = check.measure(self.rows, range(3), ["mm"], policy, check.design_scope)
        expected = [r["request"] for r in self.rows if r["request"] is not None]
        self.assertCountEqual(seen, expected * 3)
        self.assertNotIn(self.rows[0]["text"], json.dumps(result))
        for arm, totals in result["arms"].items():
            tokens = [t for r in self.rows if r["arm"] == arm for t in r["tokens"]]
            self.assertEqual(totals["unknown"], len(tokens) - tokens.count("mm"))
            rejected = arm in {"over_tokens", "over_chars"}
            self.assertEqual(totals["rejected"], 48 if rejected else 0)
            for method, n in (("raw", 144), ("vote", 48)):
                self.assertEqual(totals[method]["denominator"], n)
                self.assertEqual(totals[method]["input_failures"], n if rejected else 0)
                self.assertEqual(totals[method]["attempts"], 0 if rejected else n)
                self.assertEqual(totals[method]["exact"], n if arm == "unsupported" else 0)
        self.assertEqual(result["paired"]["vote"]["intro_to_unsupported"]["gained"], 48)

    def test_pairing_and_overlap(self):
        a, b = self.rows[0]["target"], self.rows[2]["target"]
        self.assertEqual(
            check._paired([(a, a), (a, a), (None, a), (a, b)], [(a, b), (b, b), (b, b), (b, a)]),
            dict(both=1, gained=1, lost=1, neither=1, unchanged_wrong_draft=1),
        )
        other = SimpleNamespace(text="Different request", target=None)
        request = design_text.parse("Different request")
        check.check_overlap(self.rows, [other], [request])
        for item, q in (
            (SimpleNamespace(text=self.rows[0]["text"], target=None), request),
            (SimpleNamespace(text="Other", target=b), request),
            (other, self.rows[0]["request"]),
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                check.check_overlap(self.rows, [item], [q])
