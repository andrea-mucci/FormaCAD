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

    def test_only_a_whole_single_stage_heading_disarms_scope_guard(self):
        from formacad.fcl.spec import digest

        for heading in (
            "Design a single-stage spur transmission",
            "A keyed transmission with one gear stage",
            "One-stage transmission with keyed shafts",
        ):
            text = AMBIGUOUS.replace("Transmission.", heading + ".")
            session = relation_review.Session(two_gears=True)
            v = session.start(text)
            self.assertEqual(v["revision"], digest(text))
            self.assertEqual(v["sentences"][0]["quote"], heading)
            after = session.reply(answer(v, "Blue"))
            self.assertEqual(after["fit_check"]["feasible"], ["total", "per_side"])
            p = after["component_proof"]["driver"]
            self.assertEqual(p["name_start"], text.index("Blue"))
            final = session.reply(answer(after, "total"))
            self.assertFalse(final["open_fields"])
        for extra in (
            "with another stage",
            "for a second stage",
            "with two gear stages",
            "and mount an idler",
        ):
            text = PAIR.replace("Transmission.", "Single-stage transmission " + extra + ".")
            self.assertIsNone(preview(text)["question"])

    def test_direction_is_a_reply_and_a_difference_stays_editable(self):
        s = relation_review.Session(two_gears=True)
        text = (
            PAIR.replace(
                "Face width equals shaft diameter",
                "Face width shall be 0.75 mm below the shaft diameter",
            )
            + "Supply power to Coral."
        )
        v = s.start(text)
        self.assertNotIn("driver", terms(v))
        self.assertEqual(terms(v)["face"], "shaft-0.75")
        self.assertIn("sentence 10", v["question"]["prompt"])
        result = s.reply(answer(v, "Blue"))
        self.assertEqual(terms(result)["driver"], "33")
        self.assertEqual(result["component_proof"]["clarified_sentence"], 10)
        self.assertEqual(result["component_proof"]["sources"], ["reply"])
        self.assertEqual(rows(v)["face"], rows(result)["face"])

    def test_dimension_qualifiers_never_use_a_shared_literal(self):
        for phrase in ("Only Coral", "The first gear", "The driven gear"):
            text = PAIR.replace("Key width twice the module", phrase + " has a key width of 4 mm")
            self.assertIsNone(preview(text)["question"])

    def test_compose_complete_pairs_from_immutable_session_evidence(self):
        from formacad.fcl import compound

        s = relation_review.Session(two_gears=True)
        for text in (PAIR, AMBIGUOUS):
            v = s.start(text)
            with self.assertRaises(ValueError):
                s.stage(1)
            v = s.reply(answer(v, "Blue"))
            if text == AMBIGUOUS:
                with self.assertRaises(ValueError):
                    s.stage(1)
                v = s.reply(answer(v, "total"))
            v["component_proof"]["driver"].clear()
            rows(v)["face"]["suggestion"] = "18"
            first = s.stage(1)
            first["gears"].clear()
            first = s.stage(1)
            self.assertEqual(first["dimensions"]["face"], "shaft")
            self.assertEqual(first["intermediate"], "Coral")
            self.assertEqual(first["gears"], dict(Blue=33, Coral=24))
        s.start(REQUEST.replace("Blue", "Pine").replace("Coral", "Lime"))
        second = s.stage(2)
        self.assertEqual(second["intermediate"], "Pine")
        linked = compound.review([first, second], closed=True)
        self.assertEqual(Fraction(linked["output_per_input_turn"]), Fraction(33, 24) ** 2)
        self.assertEqual(linked["common_shaft"]["gears"], ["Coral", "Pine"])
        s.start(PAIR + "Add an idler.")
        with self.assertRaises(ValueError):
            s.stage(1)
        default = relation_review.Session()
        default.start(REQUEST)
        with self.assertRaises(ValueError):
            default.stage(1)

    def test_existing_named_assignments_survive_fit_review(self):
        text = (
            AMBIGUOUS.replace("Transmission.", "We would like a spur transmission. H drives J.")
            .replace("Blue", "H")
            .replace("Coral", "J")
        )
        prior = drive_review.review(text, two_gears=True)
        self.assertNotIn("component_proof", prior)
        self.assertEqual(terms(prior)["driver"], "33")
        self.assertEqual(prior["question"]["field"], "gap")
        self.assertEqual(preview(text), prior)
        for extra in ("Fit an idler.", "J also drives H.", "Install another wheel."):
            v = preview(text + extra)
            self.assertTrue({"driver", "driven"}.isdisjoint(terms(v)))
            self.assertIsNone(v["question"])
