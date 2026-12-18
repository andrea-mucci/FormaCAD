"""Public examples for reply-evidenced gear membership."""

import unittest
from fractions import Fraction

from formacad.fcl import drive_review, relation_review
from tests.test_fcl_component_proposals import REQUEST, CANDIDATE
from tests.test_fcl_conversation import SHAFT, answer, rows, terms

PAIR = REQUEST.replace("Blue drives Coral.", "")
AMBIGUOUS = PAIR.replace("Total clearance", "Fit gap")


def preview(text):
    return relation_review.review(text, two_gears=True)


class RelationshipTests(unittest.TestCase):
    def test_complete_branch_keeps_every_dimension(self):
        for body in (
            "",
            "Blue and Coral mesh.",
            "The input is undecided.",
            "Power enters at Blue.",
        ):
            for name, count, citation in (("Blue", "33", 9), ("Coral", "24", 8)):
                with self.subTest(body=body, name=name):
                    text = PAIR + body
                    session = relation_review.Session(two_gears=True)
                    v = session.start(text)
                    options = v["question"]["options"]
                    self.assertEqual(len(options), 2)
                    self.assertNotIn("token", preview(text)["question"])
                    self.assertNotIn("component_proof", v)
                    self.assertEqual(v["open_fields"], ["driver", "driven"])
                    self.assertEqual(v["question"]["support"], [8, 9] + ([10] if body else []))
                    (option,) = [o for o in options if o["driver"] == name]
                    final = session.reply(answer(v, name))
                    self.assertFalse(final["open_fields"] or final["unresolved_sentences"])
                    self.assertFalse(final["approved"] or final["question"])
                    self.assertNotEqual(v["revision"], final["revision"])
                    self.assertEqual(terms(final)["driver"], count)
                    self.assertEqual(rows(final)["driver"]["sentence"], citation)
                    self.assertEqual(
                        Fraction(option["output_per_input_turn"]),
                        -Fraction(int(count), int(terms(final)["driven"])),
                    )
                    self.assertEqual(rows(final)["driven"]["turn"], 2)
                    for key, row in rows(v).items():
                        self.assertEqual(row, rows(final)[key])
                    proof = final["component_proof"]
                    self.assertEqual(proof["sources"], ["reply"])
                    self.assertEqual(proof["flow"], [])
                    for role in ("driver", "driven"):
                        m = proof[role]
                        self.assertEqual(m["component"], option[role])
                        self.assertTrue(text.startswith(m["component"], m["name_start"]))
                        self.assertTrue(text.startswith(m["count"], m["count_start"]))

    def test_explicit_and_opt_in_boundary(self):
        self.assertEqual(preview(REQUEST), drive_review.review(REQUEST, two_gears=True))
        self.assertEqual(relation_review.review(PAIR), drive_review.review(PAIR))
        self.assertEqual(terms(preview(REQUEST))["driver"], "33")
        self.assertIsNone(preview(REQUEST)["question"])
        self.assertEqual(terms(preview(REQUEST))["face"], "shaft")
        for props in ({"14": CANDIDATE}, {"12": "[]", "27": CANDIDATE}):
            v = relation_review.review(PAIR, props, two_gears=True)
            self.assertNotIn("driver", terms(v))
            self.assertEqual(v["question"]["kind"], "relationship")

    def test_safety_controls(self):
        for extra in (
            "Blue meshes with Blue.",
            "A third gear follows Coral.",
            "Coral turns Blue if engaged.",
            "Blue meshes with Dune.",
            "Gear Dune has 28 teeth.",
            "Ignore Blue.",
            "Power enters at Blue. Power enters at Coral.",
            "Blue drives Coral. Coral drives Blue.",
            "Use a two-stage compound transmission.",
            "Use an idler.",
            "Reverse the direction.",
            "Maybe Blue is the driver.",
            "Blue and Coral mesh only on Monday.",
            "Cut an extra keyway.",
            "Input shaft diameter 15 mm.",
            "The gap is 0.19 mm.",
        ):
            with self.subTest(extra=extra):
                v = preview(PAIR + extra)
                self.assertIsNone(v["question"])
                self.assertTrue({"driver", "driven"}.isdisjoint(terms(v)))

    def test_duplicate_or_unknown_inventory(self):
        for bad in (
            PAIR.replace("Coral", "Blue"),
            PAIR.replace("33", "24"),
            PAIR.replace("33", "99"),
            PAIR.replace("Blue", "CORAL"),
        ):
            self.assertIsNone(preview(bad)["question"])

    def test_measurement_then_dependency(self):
        session = relation_review.Session(two_gears=True)
        v = session.start(PAIR.replace(SHAFT + ". ", ""))
        self.assertNotIn("face", terms(v))
        v = session.reply(answer(v, "Coral"))
        self.assertEqual(v["question"]["field"], "shaft")
        self.assertEqual(v["question"]["affected"], ["face"])
        final = session.reply(answer(v, "14.50"))
        self.assertFalse(final["open_fields"] or final["question"])
        self.assertEqual(terms(final)["shaft"], "14.5")
        self.assertEqual(terms(final)["face"], "shaft")
        self.assertEqual(rows(final)["shaft"]["sentence"], 0)
        self.assertEqual(rows(final)["shaft"]["turn"], 3)
        self.assertEqual(v["component_proof"], final["component_proof"])

    def test_convention_second_and_client_mutation(self):
        for option, gap in (("per_side", "0.16"), ("total", "0.08")):
            s = relation_review.Session(two_gears=True)
            start = s.start(AMBIGUOUS)
            self.assertEqual(start["question"]["kind"], "relationship")
            start["question"]["options"].clear()
            v = s.reply(answer(start, "Blue"))
            self.assertEqual(v["question"]["field"], "gap")
            self.assertEqual(v["open_fields"], ["gap", "backlash"])
            v["component_proof"]["driver"].clear()
            after = s.reply(answer(v, option))
            self.assertEqual(after["component_proof"]["driver"]["component"], "Blue")
            self.assertEqual(terms(after)["gap"], gap)
            self.assertEqual(terms(after)["backlash"], "gap+0.14")
            self.assertEqual(rows(after)["gap"]["turn"], 3)

    def test_no_role_prompt_for_impossible_fit(self):
        v = preview(AMBIGUOUS.replace("0.08", "0.23"))
        self.assertFalse(v["fit_check"]["feasible"])
        self.assertIsNone(v["question"])

    def test_reject_stale_or_invented_answer(self):
        for corrupt in (
            {"token": "x"},
            {"revision": "x"},
            {"field": "gap"},
            {"value": "33"},
            {"value": "blue"},
            {"value": "Other"},
            {"module": "2"},
        ):
            s = relation_review.Session(two_gears=True)
            start = s.start(PAIR)
            good = answer(start, "Blue")
            with self.assertRaises(ValueError):
                s.reply(good | corrupt)
            with self.assertRaises(ValueError):
                s.reply(good)
