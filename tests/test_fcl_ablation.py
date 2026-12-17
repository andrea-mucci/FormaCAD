"""A diagnostic must not use a hidden fit convention as an input."""

import json
import unittest

from formacad.eval.fcl_ablation import conditions, score
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design

TEXT = (
    "Keyed spindle with one hub and two bearings. Shaft diameter 30 mm. "
    "Choose a shared clearance of 0.075 mm for the hub bore and keyway. "
    "Journal diameter 25 mm. Hub outside diameter 60 mm. "
    "Hub axial width 30 mm. Square key size 8 mm."
)


def sample(reply="total"):
    return dict(
        text=TEXT,
        reply=reply,
        explicit=TEXT.replace("0.075 mm", "0.075 mm " + reply),
        adversary=TEXT.replace("two bearings", "three bearings"),
        field="gap",
        refs=dict(shaft=2, seat=4, hub=5, face=6, key=7, gap=3),
        line="spindle shaft=30 seat=25 hub=60 face=30 key=8 gap="
        + ("0.075" if reply == "total" else "0.15"),
    )


class WordingDiagnosisTest(unittest.TestCase):
    def test_blind_to_reply(self):
        left, right = list(conditions(sample())), list(conditions(sample("per side")))
        self.assertEqual(left, right)
        self.assertEqual(len(left), 4)
        for key, text, refs, graphs in left:
            self.assertNotIn("total", text)
            self.assertNotIn("per side", text)
            self.assertEqual(graphs["total"], Design.parse(sample()["line"]))
            self.assertEqual(graphs["per side"], Design.parse(sample("per side")["line"]))
            self.assertEqual("0.075 mm" in segment(text)[refs["gap"] - 1].quote, True)
            if key == "fit_only":
                self.assertEqual(
                    text, TEXT.replace(segment(TEXT)[2].quote, "Bore and keyway clearance 0.075 mm")
                )
            if key == "context_only":
                self.assertEqual(segment(text)[refs["gap"] - 1].quote, segment(TEXT)[2].quote)

    def test_counts_only(self):
        row = json.dumps(sample())
        results = score([row])
        self.assertEqual(results["candidate"]["both"]["both_exact"], 1)
        self.assertNotIn("spindle", json.dumps(results))
        with self.assertRaises(ValueError):
            score([row, row])


class LocalFieldAuditTest(unittest.TestCase):
    def test_fragment_only(self):
        from formacad.eval.fcl_field_audit import review

        text = (
            "Build a rectangular plate. I would like a thickness of 9 mm, with a 1 cm pocket depth."
        )
        finding = review(text)
        rows = {r["field"]: r for r in finding["fields"]}
        self.assertEqual(rows["thickness"]["suggestion"], "9")
        self.assertEqual(rows["depth"]["suggestion"], "10")
        self.assertFalse(finding["approved"])
        self.assertNotIn("line", finding)
        self.assertNotIn("key", finding)

    def test_conflicting_fragments_do_not_vote(self):
        from formacad.eval.fcl_field_audit import review

        text = "Plate. I need stock thickness 8 mm. Plate thickness 12 mm."
        result = review(text)
        row = next(r for r in result["fields"] if r["field"] == "thickness")
        self.assertNotIn("suggestion", row)
        self.assertEqual(row["state"], "conflicting sources")

    def test_unconfirmed_fit(self):
        from formacad.eval.fcl_field_audit import review

        result = review(TEXT)
        gap = next(r for r in result["fields"] if r["field"] == "gap")
        self.assertNotIn("suggestion", gap)
        self.assertEqual(gap["state"], "basis required")
