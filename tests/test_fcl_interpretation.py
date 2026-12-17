"""Public examples for allocation, ambiguity, evidence integrity and replay safety."""

import json
import unittest
from unittest.mock import patch

from formacad.eval.fcl_choices import score
from formacad.fcl.ground import segment
from formacad.fcl.interpretation import Interpreter
from formacad.fcl.preview import Preview
from formacad.fcl.spec import Design
from formacad.fcl.verifier import Semantic


PLATE = (
    "Make a rectangular plate with one centered circular blind pocket on the top face. "
    "Plate length 100 mm. Plate width 58 mm. Plate thickness 15 mm. "
    "Pocket size 1.2 cm. Pocket depth 5 mm."
)
MECHANISM = (
    "A transmission with two keyed spur gears on parallel shafts, "
    "two bearings and two split clips per shaft. "
    "Gear module 2 mm. Driver 23 teeth. Driven 33 teeth. Face width 13 mm. "
    "Shaft diameter 14 mm. Square key width 3.5 mm. "
    "Total bore and keyway clearance 0.1 mm. Total backlash 0.23 mm."
)


class OwnershipTest(unittest.TestCase):
    def test_multiply_by_owner(self):
        for clause in (
            "two bearings and two split clips per shaft",
            "two bearings per shaft and two split clips per shaft",
        ):
            text = MECHANISM.replace("two bearings and two split clips per shaft", clause)
            z = Interpreter().start(text, {}, {})
            self.assertEqual(z["status"], "advisory")
            allocations = z["coverage"]["allocations"]
            self.assertEqual(
                [(a["part"], a["owners"], a["each"], a["total"]) for a in allocations],
                [("bearing", 2, 2, 4), ("clip", 2, 2, 4)],
            )
            self.assertFalse(z["approved"])
            self.assertEqual(z["coverage"]["sentences"][0]["quote"], segment(text)[0].quote)
            for e in z["evidence"].values():
                if "literal" in e:
                    self.assertTrue(text[e["absolute"] :].startswith(e["literal"]))

    def test_unsupported_allocation_or_modifier(self):
        for bad in [
            MECHANISM.replace("two bearings", "one bearing"),
            MECHANISM.replace("two split clips", "four split clips"),
            MECHANISM.replace("per shaft", "on the same shaft"),
            MECHANISM.replace("two bearings", "three bearings"),
            MECHANISM.replace("Square key width", "key axial width"),
            MECHANISM.replace("Square key width", "round key width"),
            MECHANISM.replace("parallel shafts", "crossed shafts"),
            MECHANISM.replace("two split clips", "two closed clips"),
            MECHANISM.replace("two bearings", "two bearings with flanges"),
            MECHANISM + " Add a housing.",
        ]:
            with self.subTest(bad=bad):
                self.assertNotEqual(bad, MECHANISM)
                self.assertEqual(Interpreter().start(bad, {}, {})["status"], "hold")

    def test_new_equation(self):
        text = PLATE.replace(
            "Pocket size 1.2 cm", "Drive the pocket diameter from twice the plate thickness"
        )
        z = Interpreter().start(text, {}, {})
        self.assertIn("diameter=thickness*2", z["line"])
        self.assertEqual(z["coverage"]["edit_effects"][0]["driver"], "thickness")
        self.assertEqual(z["proof"][3]["chain"][0], vars(segment(text)[4]))
        for wrong in ("width in X", "width in Z"):
            self.assertEqual(
                Interpreter().start(text.replace("width", wrong), {}, {})["status"], "hold"
            )


class BasisTest(unittest.TestCase):
    def test_choices(self):
        for reply, expected in [("radius", "24"), ("diameter", "12")]:
            r = Interpreter()
            q = r.start(PLATE, {}, {}, "rev")
            self.assertEqual(q["field"], "diameter")
            self.assertNotIn("line", q)
            self.assertEqual(q["effects_mm"][reply]["diameter"], expected)
            z = r.answer(q["key"], reply, {}, {}, "rev")
            self.assertEqual(dict(Design.parse(z["line"]).items)["diameter"], expected)
            self.assertEqual(z["proof"][3]["chain"][0], vars(segment(PLATE)[4]))
            self.assertEqual(z["evidence"]["diameter"]["confirmed_by"]["quote"], reply)
            self.assertFalse(z["approved"])

    def test_fit(self):
        text = MECHANISM.replace(
            "Total bore and keyway clearance 0.1", "Bore and keyway clearance 0.07"
        )
        for reply, expected in [("total", "0.07"), ("per side", "0.14")]:
            r = Interpreter()
            q = r.start(text, {}, {})
            self.assertEqual(q["field"], "gap")
            z = r.answer(q["key"], reply, {}, {})
            self.assertEqual(z["evidence"]["gap"]["binding"], expected)

    def test_one_uncertainty(self):
        r = Interpreter()
        for bad in (
            PLATE.replace("1.2 cm", "4 cm"),
            PLATE.replace("1.2 cm", "12 MM"),
            PLATE.replace("centered", "off center"),
            PLATE + " Pocket size 7 mm.",
            PLATE + " Add a fillet.",
            PLATE + " Check remaining stock is 10 mm.",
        ):
            self.assertEqual(r.start(bad, {}, {})["status"], "hold")
        for good in ("radius", "diameter"):
            self.assertEqual(r.start(PLATE.replace("size", good), {}, {})["status"], "advisory")

    def test_expiry(self):
        r = Interpreter()
        for reply, rev in [("radius and add a drain", "rev"), ("radius", "old"), ("24 mm", "rev")]:
            key = r.start(PLATE, {}, {}, "rev")["key"]
            self.assertEqual(r.answer(key, reply, {}, {}, rev)["status"], "hold")
            self.assertEqual(r.answer(key, "radius", {}, {}, "rev")["status"], "hold")
        key = r.start(PLATE, {}, {})["key"]
        r.start(PLATE, {}, {})
        self.assertEqual(r.answer(key, "radius", {}, {})["status"], "hold")

    @patch("formacad.fcl.session.validate", return_value={"status": "hold"})
    def test_kernel_veto(self, validate):
        s = Preview()
        q = s.request(json.dumps(dict(request=PLATE, revision="x")))
        self.assertEqual(q["status"], "ask")
        validate.assert_not_called()
        z = s.request(json.dumps(dict(key=q["key"], revision="x", reply="diameter")))
        self.assertEqual(z["status"], "hold")
        self.assertNotIn("line", z)
        validate.assert_called_once()

    def test_score_proposal_cannot_answer_question(self):
        design = "plate length=100 width=58 thickness=15 pocket diameter=24 depth=5"
        refs = dict(length=2, width=3, thickness=4, diameter=5, depth=6)
        row = dict(
            text=PLATE,
            adversary=PLATE.replace("centered", "off center"),
            field="diameter",
            reply="radius",
            line=design,
            refs=refs,
        )
        tally = score([json.dumps(row)])["candidate"]
        self.assertEqual((tally["solved"], tally["blocked"], tally["adversary"]["hold"]), (1, 9, 1))
        self.assertNotEqual(Semantic().start(PLATE, {}, {})["status"], "ask")


class FitPolicyTest(unittest.TestCase):
    def test_owner_count_conflict(self):
        for phrase in ("one clip on each of the two bearings", "one clip on each of two bearings"):
            text = MECHANISM.replace("two bearings and two split clips per shaft", phrase)
            self.assertEqual(Interpreter().start(text, {}, {})["status"], "hold")

    def test_axis_conflict_in_relationship(self):
        from formacad.fcl.projection import equation

        with self.assertRaises(ValueError):
            equation("plate", "plate length in y is twice plate width")
        self.assertIn("twice", equation("plate", "plate length in x is twice plate width"))

    def test_no_inheritance_from_another_number(self):
        from formacad.fcl.fit_policy import proof

        def check(text):
            return proof(
                dict(
                    coverage={},
                    evidence=dict(
                        gap=dict(
                            clause=text,
                            offset=text.index("0.09"),
                            literal="0.09",
                            unit="mm",
                            binding="0.09",
                            basis="nominal",
                            sentence=2,
                        )
                    ),
                )
            )

        self.assertEqual(check("Total clearance 0.09 mm and backlash 0.23 mm")["basis"], "total")
        for raw in (
            "Total backlash 0.21 mm and clearance 0.09 mm",
            "Common clearance 0.09 mm, with 0.22 mm total backlash",
            "Bore and keyway clearance 0.09 mm",
            "Total clearance 0.09 mm per side",
        ):
            with self.assertRaises(ValueError):
                check(raw)

    def test_no_review_changes_on_reply(self):
        r = Interpreter()
        q = r.start(PLATE, {}, {})
        self.assertEqual(r.answer(q["key"], "radius", {}, {27: "unsupported"})["status"], "hold")
        self.assertEqual(r.answer(q["key"], "radius", {}, {})["status"], "hold")
