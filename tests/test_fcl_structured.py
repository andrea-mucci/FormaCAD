"""Small public examples for structured assembly requirements and component scoring."""

import json
import unittest
from unittest.mock import patch

from formacad.eval.fcl_components import score
from formacad.fcl.assembly import analyse
from formacad.fcl.components import inventory
from formacad.fcl.fusion import MODELS
from formacad.fcl.structured import Structured, Workbench

SPINDLE = (
    "Build a spindle with a 32 mm diameter shaft and two 27 mm diameter journals. "
    "Mount a bearing on each journal. A hub with outside diameter 62 mm and face width 35 mm. "
    "Use one 8 mm square key. Allow 0.08 mm clearance at the bore and keyway."
)

GEARBOX = (
    "Make an external spur transmission. Two parallel shafts of 14 mm diameter. "
    "Use four journals, four bearings and four split clips. Square key width 3.5 mm. "
    "Driver 25 teeth and driven gear 32 teeth. Gear module 2 mm. "
    "Face width 13 mm and mesh backlash 0.25 mm. Bore and keyway clearance 0.07 mm."
)


def roles(index):
    return {p["role"]: p for o in index["operations"] for p in o["components"]}


class ComponentTests(unittest.TestCase):
    def test_features_not_bodies(self):
        text = "Spindle; two bearing-seats; one bearing envelope at each end; a keyway."
        parts = roles(inventory(text))
        for k, name in (("seat", "bearing-seats"), ("bearing", "bearing envelope")):
            (m,) = parts[k]["mentions"]
            self.assertEqual(text[m["start"] : m["end"]], name)
        self.assertEqual(parts["key"]["mentions"], [])
        self.assertEqual(parts["key"]["capacity"], 1)
        self.assertEqual(len(parts["keyway"]["mentions"]), 1)

    def test_multiple_parents(self):
        for text, part, owner, count in (
            (SPINDLE, "bearing", "seat", 2),
            (
                GEARBOX.replace(
                    "four bearings and four split clips",
                    "two bearings and two split clips per shaft",
                ),
                "clip",
                "shaft",
                4,
            ),
        ):
            s = analyse(text)
            self.assertFalse(s.issues)
            (row,) = [x for x in s.allocations if x["part"] == part]
            self.assertEqual(row["owner"], owner)
            self.assertEqual(row["total"], count)
            self.assertEqual(row["each"] * row["owners"], count)

    def test_ownership_before_assignment(self):
        for text in (
            "Two journals with axial width 25 mm",
            "A square key with axial width 20 mm",
            "Two bearing envelopes on each journal",
            "Bearing envelopes per journal",
            "A hub and a hub",
            "A square key and a square key",
            "Bore and keyway share equally a total clearance of 0.1 mm",
        ):
            with self.subTest(text=text):
                s = analyse("Spindle. " + text)
                self.assertTrue(s.issues)
                self.assertFalse(s.assignments)
        self.assertTrue(analyse("Transmission. Use a common shaft of diameter 14 mm.").issues)

    def test_crossed_and_repeated_features(self):
        for request in (
            SPINDLE + " Add a hub.",
            SPINDLE + " Add a keyway.",
            SPINDLE + " Add a bearing.",
            SPINDLE + " Install a shaft.",
            SPINDLE + " Cut a slot.",
            SPINDLE.replace("on each journal", "on the square key"),
            SPINDLE.replace("a bearing", "two bearings"),
            GEARBOX.replace("four split clips", "four split clips on each gear"),
            GEARBOX.replace("four bearings", "two bearings"),
            GEARBOX.replace("3.5 mm", "3.5 mm on each journal"),
            GEARBOX.replace("Bore", "Bearing bore"),
            GEARBOX + " No keyways.",
            GEARBOX + " Install a square key.",
            GEARBOX.replace("0.07 mm", "0.07 mm per side in total"),
            GEARBOX.replace("25 teeth", "25 mm teeth"),
            GEARBOX.replace("14 mm", "14 MM"),
            GEARBOX.replace("14 mm", "-14 mm"),
        ):
            with self.subTest(request=request):
                self.assertEqual(Structured().start(request, {}, {})["status"], "hold")

    def test_choice_reordered_units_and_offsets(self):
        for text in (SPINDLE, GEARBOX):
            reordered = "; ".join(reversed(text.rstrip(".").split(". ")))
            for variant in (text, reordered, text.replace("0.08 mm", "0.008 cm")):
                for option, scale in (("total", 1), ("per side", 2)):
                    r = Structured()
                    q = r.start(variant, {}, {}, "r")
                    self.assertEqual(q["status"], "ask")
                    self.assertNotIn("line", q)
                    self.assertEqual(q["field"], "gap")
                    q["options"].clear()
                    result = r.answer(q["key"], option, {}, {}, "r")
                    self.assertEqual(result["status"], "advisory")
                    self.assertFalse(result["approved"])
                    self.assertEqual(result["coverage"]["fit_basis"]["source"], "reply")
                    gap = 0.08 if text == SPINDLE else 0.07
                    self.assertEqual(float(result["evidence"]["gap"]["binding"]), scale * gap)
                    for e in result["evidence"].values():
                        self.assertTrue(variant[e["absolute"] :].startswith(e["literal"]))
                    self.assertEqual(r.answer(q["key"], option, {}, {}, "r")["status"], "hold")

    def test_equation_stays_live(self):
        text = SPINDLE.replace(
            " and face width 35 mm", "; hub axial width is half hub outside diameter"
        )
        text = text.replace("0.08 mm clearance", "0.08 mm total clearance")
        result = Structured().start(text, {}, {})
        self.assertEqual(result["status"], "advisory")
        self.assertIn("face=hub/2", result["line"])
        self.assertEqual(result["dependencies"]["face"]["driver"], "hub")
        self.assertEqual(len(next(r for r in result["proof"] if r["field"] == "face")["chain"]), 2)

    def test_no_candidate_can_supply_the_component(self):
        fake = "spindle shaft=33@1 seat=27@1 hub=62@3 face=35@3 key=8@4 gap=0.08@5 end"
        proposals = dict.fromkeys(MODELS, fake)
        reviews = dict.fromkeys(MODELS, "complete")
        r = Structured()
        q = r.start(SPINDLE, proposals, reviews)
        out = r.answer(q["key"], "total", {}, {})
        self.assertIn("shaft=32", out["line"])
        self.assertEqual(out["coverage"]["reconciliation"][0]["support"], 0)
        self.assertEqual(
            out["inventory"]["proposals"][0]["cited"]["shaft"]["named"], ["shaft", "spindle"]
        )
        self.assertEqual(r.start(SPINDLE + " Install a hub.", proposals, reviews)["status"], "hold")
        self.assertEqual(
            r.start(SPINDLE, proposals, dict.fromkeys(MODELS, "unsupported"))["status"], "hold"
        )

    @patch("formacad.fcl.session.validate", return_value={"status": "hold"})
    def test_no_kernel_on_open_question(self, kernel):
        session = Workbench()
        q = session.request(json.dumps(dict(request=GEARBOX, revision="x")))
        kernel.assert_not_called()
        z = session.request(json.dumps(dict(key=q["key"], reply="total", revision="x")))
        kernel.assert_called_once()
        self.assertEqual(z["status"], "hold")

    def test_unknowns_stale_and_conflicting_replies(self):
        for version, reply in (("old", "total"), ("r", "total and shorten"), ("r", "choose")):
            r = Structured()
            q = r.start(SPINDLE, {}, {}, "r")
            self.assertEqual(r.answer(q["key"], reply, {}, {}, version)["status"], "hold")
            self.assertEqual(r.answer(q["key"], "total", {}, {}, "r")["status"], "hold")

    def test_component_counts_are_aggregate_only(self):
        row = json.dumps(
            dict(
                text="Spindle. Bearing journals.",
                family="spindle",
                roles={"spindle": [1], "seat": [2]},
            )
        )
        scores = score([row], "components")
        self.assertEqual(scores["inventory"]["complete"], 1)
        self.assertEqual(scores["lexicon"]["extra"], 1)
        self.assertNotIn("Spindle", json.dumps(scores))
        with self.assertRaises(ValueError):
            score([row, row], "components")
