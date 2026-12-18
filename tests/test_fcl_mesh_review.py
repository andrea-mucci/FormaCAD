"""Public constructed requests, with no external interpreter calls."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_mesh_review as bench
from formacad.fcl import mesh_review, relation_review
from formacad.fcl.spec import digest
from tests.test_fcl_conversation import SHAFT, answer, rows, terms
from tests.test_fcl_relation_review import AMBIGUOUS, PAIR, REQUEST
from tests.test_fcl_relation_scoring import ROW

CLAUSE = "Coral and Blue must engage directly."
TEXT = PAIR + CLAUSE
LINK = dict(sentence=10, participants=["Blue", "Coral"], meaning="mesh_only")


def start(text=TEXT):
    session = mesh_review.Session(two_gears=True)
    return session, session.start(text)


class MeshReview(unittest.TestCase):
    def test_evidence_first_then_two_distinct_role_orders_and_fit(self):
        for name in LINK["participants"]:
            for basis, gap in (("total", "0.08"), ("per_side", "0.16")):
                session, view = start(AMBIGUOUS + CLAUSE)
                q = view["question"]
                self.assertEqual(q["kind"], "evidence")
                self.assertEqual(q["clause"]["quote"], CLAUSE[:-1])
                self.assertEqual(q["support"], [8, 9, 10])
                self.assertEqual(view["revision"], digest(AMBIGUOUS + CLAUSE))
                self.assertNotIn("driver", terms(view))
                self.assertNotIn("gap", terms(view))
                self.assertFalse(view["approved"])
                q["participants"].clear()
                view["sentences"][7]["quote"] = "stale"
                confirmed = session.reply(answer(view, LINK))
                self.assertEqual(rows(view), rows(confirmed))
                self.assertNotEqual(view["revision"], confirmed["revision"])
                self.assertEqual(confirmed["question"]["kind"], "relationship")
                self.assertNotIn("component_proof", confirmed)
                self.assertEqual(len(confirmed["mesh_confirmation"]["participants"]), 2)
                confirmed["mesh_confirmation"]["participants"].clear()
                roles = session.reply(answer(confirmed, name))
                self.assertEqual(roles["component_proof"]["turn"], 3)
                self.assertEqual(rows(roles)["driver"]["turn"], 3)
                self.assertEqual(roles["question"]["field"], "gap")
                self.assertEqual(roles["open_fields"], ["gap", "backlash"])
                final = session.reply(answer(roles, basis))
                self.assertFalse(final["question"] or final["open_fields"] or final["approved"])
                self.assertEqual(terms(final)["gap"], gap)
                self.assertEqual(terms(final)["backlash"], "gap+0.14")
                self.assertEqual(final["confirmation"]["turn"], 4)
                self.assertEqual(rows(final)["gap"]["turn"], 4)
                self.assertEqual(final["component_proof"]["driver"]["component"], name)
                self.assertEqual(session.stage(2)["intermediate"], name)
                self.assertEqual(len(final["mesh_confirmation"]["participants"]), 2)

    def test_missing_source_and_delayed_dependent(self):
        s, v = start(TEXT.replace(SHAFT + ". ", ""))
        self.assertNotIn("face", terms(v))
        v = s.reply(answer(v, LINK | dict(sentence=9)))
        v = s.reply(answer(v, "Blue"))
        self.assertEqual(v["question"]["affected"], ["face"])
        v = s.reply(answer(v, "14.125"))
        self.assertEqual(rows(v)["shaft"]["sentence"], 0)
        self.assertEqual(terms(v)["face"], "shaft")
        self.assertEqual(rows(v)["shaft"]["turn"], 4)

    def test_evidence_ahead_of_declarations_and_shared_units(self):
        req = (CLAUSE + " " + PAIR).replace(
            "Shaft diameter 14 mm", "Both shafts are 1.4 cm in diameter"
        )
        s, v = start(req)
        self.assertEqual(v["question"]["support"], [1, 9, 10])
        self.assertEqual(terms(v)["shaft"], "14")
        v = s.reply(answer(v, LINK | dict(sentence=1)))
        v = s.reply(answer(v, "Coral"))
        for role in ("driver", "driven"):
            m = v["component_proof"][role]
            self.assertTrue(req.startswith(m["component"], m["name_start"]))
            self.assertTrue(req.startswith(m["count"], m["count_start"]))

    def test_decline_and_reuse(self):
        s, v = start()
        after = s.reply(answer(v, "revise"))
        self.assertIsNone(after["question"])
        self.assertTrue(after["warnings"])
        self.assertNotIn("driver", terms(after))
        with self.assertRaises(ValueError):
            s.reply(answer(v, LINK))
        with self.assertRaises(ValueError):
            s.stage(1)

    def test_reject_stale_wrong_or_extended_evidence_once(self):
        for update in (
            dict(sentence=1),
            dict(sentence=True),
            dict(participants=["Blue", "Blue"]),
            dict(participants=["Blue", "Dune"]),
            dict(meaning="drive"),
            dict(driver="Blue"),
        ):
            s, v = start()
            with self.assertRaises(ValueError):
                s.reply(answer(v, LINK | update))
            with self.assertRaises(ValueError):
                s.reply(answer(v, LINK))
        s, v = start()
        second = s.reply(answer(v, LINK))
        with self.assertRaises(ValueError):
            s.reply(answer(second, "Blue") | dict(revision=v["revision"]))
        with self.assertRaises(ValueError):
            s.reply(answer(second, "Blue"))
        s, v = start()
        s.start(REQUEST)
        with self.assertRaises(ValueError):
            s.reply(answer(v, LINK))

    def test_never_offer_confirmation_for_another_requirement(self):
        for extra in (
            "Blue must mesh directly with Dune.",
            "Blue and Coral each mesh with two other gears.",
            "Driver unknown, power flow from Blue to Coral.",
            "Blue should drive Coral and the output is unknown.",
            "Blue and Coral must stay in contact.",
            "Both must mesh with Blue.",
            "Blue and Coral must mesh with 0.1 mm clearance.",
            "Blue and Coral must engage only under load.",
            "Blue and Coral need helical teeth.",
            "Blue and Coral must not engage directly.",
            "Blue must engage itself.",
            "Blue may be the input.",
            "Blue drives Coral. Coral drives Blue.",
            CLAUSE + " Add a spare.",
            CLAUSE + " Blue drives Coral.",
            CLAUSE + " Require a second stage.",
            CLAUSE + " Left shaft diameter 14 mm.",
        ):
            with self.subTest(extra):
                _, v = start(PAIR + extra)
                self.assertIsNone(v["question"])
                self.assertNotIn("driver", terms(v))

    def test_existing_clear_direction_and_ordinary_prompt_keep_priority(self):
        for text in (REQUEST, PAIR, PAIR + "Blue and Coral mesh.", AMBIGUOUS):
            self.assertEqual(
                mesh_review.review(text, two_gears=True),
                relation_review.review(text, two_gears=True),
            )
        self.assertEqual(mesh_review.review(TEXT), relation_review.review(TEXT))
        self.assertNotIn("token", mesh_review.review(TEXT, two_gears=True)["question"])

    def test_aggregate_scoring_requires_exact_evidence(self):
        record = ROW | dict(text=TEXT, relation=10)
        records = [
            record,
            record | dict(text=AMBIGUOUS + CLAUSE, ambiguous=True),
            dict(text=PAIR + "Fit an idler.", group="inventory"),
        ]
        result = bench.score(map(json.dumps, records))
        new = result["0.35"]
        self.assertEqual(
            (new["requests"], new["paths"], new["complete"], new["held"]), (2, 6, 2, 1)
        )
        self.assertEqual((new["confirmations"], new["successful_questions"]), (6, 16))
        self.assertEqual(new["changed"] + new["premature"] + new["wrong_fields"], 0)
        self.assertEqual(result["0.34"]["complete"], 0)
        wrong = bench.score([json.dumps(record | dict(relation=1))])["0.35"]
        self.assertEqual(wrong["complete"], 0)
        with self.assertRaises(ValueError):
            bench.score([json.dumps(record | dict(relation=9))])
        with self.assertRaises(ValueError):
            bench.score([json.dumps(record)] * 2)
        with patch.object(mesh_review.Session, "start", side_effect=ValueError):
            failed = bench.score(map(json.dumps, records))["0.35"]
            self.assertEqual((failed["failures"], failed["control_failures"]), (6, 1))

    def test_injected_premature_proof_and_bad_provenance(self):
        record = ROW | dict(text=TEXT, relation=10)
        start_session = mesh_review.Session.start
        reply_session = mesh_review.Session.reply

        def early(session, text):
            return start_session(session, text) | dict(component_proof={"turn": 1})

        def stale(session, data):
            view = reply_session(session, data)
            if "component_proof" in view:
                view["component_proof"]["mesh_turn"] = 7
            return view

        with patch.object(mesh_review.Session, "start", early):
            self.assertEqual(bench.score([json.dumps(record)])["0.35"]["premature"], 2)
        with patch.object(mesh_review.Session, "reply", stale):
            self.assertEqual(bench.score([json.dumps(record)])["0.35"]["exact"], 0)

    def test_reciprocal_and_unassigned_phrasing(self):
        for phrase in (
            "Blue runs in mesh with Coral.",
            "The teeth of Blue and Coral mesh.",
            "I have not yet decided which of Blue and Coral drives the other.",
            "The driver has yet to be selected.",
        ):
            with self.subTest(phrase):
                self.assertEqual(start(PAIR + phrase)[1]["question"]["kind"], "evidence")

    def test_scoped_counts_are_distinct_from_tooth_measurements(self):
        text = (
            TEXT.replace("Gear Coral has 24 teeth", "Call the 24-tooth wheel Coral")
            .replace("Gear Blue has 33 teeth", "Blue has a tooth count of 33")
            .replace("Module 2 mm", "Use 0.2 cm module for the teeth")
            .replace("Key width twice the module", "Fit 4 mm wide keys")
            .replace(
                "Backlash equals total clearance plus 0.14 mm", "Give the teeth 0.22 mm backlash"
            )
        )
        s, v = start(text)
        self.assertEqual(v["question"]["kind"], "evidence")
        self.assertEqual(terms(v)["module"], "2")
        self.assertEqual(terms(v)["key"], "4")
        self.assertEqual(terms(v)["backlash"], "0.22")
        v = s.reply(answer(v, LINK))
        v = s.reply(answer(v, "Blue"))
        self.assertFalse(v["open_fields"])
        self.assertEqual(terms(v)["driver"], "33")

    def test_scope_confirmation_is_explicit_and_never_licenses_extra_hardware(self):
        text = PAIR.replace("Transmission.", "Design my small keyed gear transmission.")
        s, v = start(text)
        self.assertEqual(v["question"]["sentence"], 1)
        self.assertEqual(v["question"]["clause"]["start"], 0)
        v = s.reply(answer(v, LINK | dict(sentence=1)))
        self.assertNotIn("driver", terms(v))
        v = s.reply(answer(v, "Blue"))
        self.assertEqual(v["mesh_confirmation"]["clause"]["index"], 1)
        for addition in (
            " and a flywheel",
            " and another gear pair",
            " with two stages",
            " with a rack",
        ):
            bad = text.replace("transmission.", "transmission" + addition + ".")
            self.assertIsNone(start(bad)[1]["question"])

    def test_measurement_partitions_preserve_units_bindings_and_limits(self):
        from formacad.fcl.pair_clauses import shared

        self.assertEqual(
            shared("Both gears have a 0.2 cm module and a 14 mm face width"),
            "module 0.2 cm and face width 14 mm",
        )
        self.assertEqual(
            shared("Use a 3 mm wide key and set backlash to 0.17 mm"),
            "key width 3 mm and backlash 0.17 mm",
        )
        self.assertEqual(shared("Leave 0.08 mm clearance in total"), "total clearance 0.08 mm")
        self.assertEqual(shared("Allow 0.08 mm fit gap"), "clearance 0.08 mm")
        for bad in (
            "Shaft width 4 mm",
            "Both gears have a 2 mm module and a rim",
            "Give the mesh 3 mm key width",
            "Each gear has shaft diameter 14 mm",
            "Set a 2 mm module and add another stage",
            "Keys are 2 mm in diameter",
            "Allow 0.08 mm total clearance per side",
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                shared(bad)
