"""Public synthetic adversarial checks for a quotation-bound worksheet."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_targeted as scoring
from formacad.fcl import clause_recovery, targeted_review
from formacad.fcl.ground import segment
from tests.test_fcl_clause_map import EDGE, RECORD, SCOPE, TEXT, confirmation
from tests.test_fcl_conversation import SHAFT, answer, rows, terms

GAP = "Total clearance 0.08 mm"
PARTIAL = TEXT.replace(GAP, "Shaft-to-bore clearance 0.08 mm")
FIT = RECORD["row"] | dict(text=PARTIAL, ambiguous=True)


class Targeted(unittest.TestCase):
    def test_application_does_not_choose_basis_or_role(self):
        for basis, gap, backlash in (("total", "0.08", "11/50"), ("per_side", "0.16", "3/10")):
            s = targeted_review.Session(two_gears=True)
            v = s.start(PARTIAL)
            q = v["question"]
            self.assertEqual(q["kind"], "application")
            self.assertEqual(q["clause"], vars(segment(PARTIAL)[4]))
            self.assertEqual(q["options"], ["both_fits", "revise"])
            self.assertEqual(q["basis"], "unspecified")
            self.assertNotIn("gap", terms(v))
            before = rows(v)
            q["amount"] = "33"
            q["clause"].clear()
            v = s.reply(answer(v, "both_fits"))
            self.assertEqual(v["applications"][0]["amount"], "0.08")
            self.assertEqual(v["applications"][0]["clause"]["index"], 5)
            self.assertEqual(v["applications"][0]["turn"], 2)
            v["applications"].clear()
            self.assertEqual(v["question"]["kind"], "evidence")
            w = s.reply(answer(v, confirmation(v)))
            self.assertEqual(w["mesh_confirmation"]["turn"], 3)
            self.assertEqual(w["question"]["kind"], "relationship")
            w = s.reply(answer(w, "Coral"))
            self.assertEqual(w["component_proof"]["turn"], 4)
            self.assertEqual(w["component_proof"]["mesh_turn"], 3)
            self.assertEqual(w["question"]["kind"], "convention")
            self.assertNotIn("gap", terms(w))
            self.assertNotIn("backlash", terms(w))
            with self.assertRaises(ValueError):
                s.stage(1)
            final = s.reply(answer(w, basis))
            self.assertFalse(final["approved"] or final["open_fields"])
            self.assertEqual(len(final["applications"]), 1)
            self.assertEqual(terms(final)["gap"], gap)
            self.assertEqual(rows(final)["gap"]["turn"], 5)
            self.assertEqual(rows(final)["backlash"]["resolved_mm"], backlash)
            for k, r in before.items():
                self.assertEqual(rows(final)[k], r)
            final["fields"].clear()
            self.assertEqual(s.stage(1)["dimensions"]["gap"], gap)
            self.assertEqual(s.stage(2)["intermediate"], "Coral")

    def test_decline_stale_and_fabricated_values(self):
        session = targeted_review.Session(two_gears=True)
        a = session.start(PARTIAL)
        held = session.reply(answer(a, "revise"))
        self.assertFalse(held["question"] or held["approved"])
        self.assertTrue(held["warnings"])
        self.assertEqual(terms(a), terms(held))
        with self.assertRaises(ValueError):
            session.stage(1)

        class Forged:
            def __eq__(self, value):
                return True

        for change in (
            dict(value="0.08"),
            dict(value="total"),
            dict(value="apply"),
            dict(token=Forged()),
            dict(revision="wrong"),
            dict(field="module"),
        ):
            a = session.start(PARTIAL)
            good = answer(a, "both_fits")
            with self.assertRaises(ValueError):
                session.reply(good | change)
            with self.assertRaises(ValueError):
                session.reply(good)
        a = session.start(PARTIAL)
        b = session.reply(answer(a, "both_fits"))
        with self.assertRaises(ValueError):
            session.reply(answer(b, confirmation(b) | dict(confirm_map=Forged())))

    def test_no_confirmation_for_wrong_axis_or_quantity(self):
        for bad in (
            "Gap between the gears 0.08 mm",
            "Gear clearance 0.08 mm",
            "Give both gears a total clearance 0.08 mm",
            "Bore gap 0.08 mm to 0.10 mm",
            "Bore clearance - 0.08 mm",
            "Bore clearance on diameter per side 0.08 mm",
            "Keyway clearance 0.08 mm except the input",
            "Shaft to bore clearance 0.08 mm with a shim",
            "Bore clearance 0.08 in",
            "Bore clearance 0.08 mm plus the key width",
        ):
            with self.subTest(bad):
                v = targeted_review.review(TEXT.replace(GAP, bad), two_gears=True)
                self.assertIsNone(v["question"])
                self.assertNotIn("component_proof", v)

    def test_prior_scope_and_quoted_owner_cannot_be_bypassed(self):
        for clause in ("Both bores need total clearance 0.08 mm", "Gap between the gears 0.08 mm"):
            text = TEXT.replace(GAP, clause)
            s = targeted_review.Session(two_gears=True)
            v = s.start(text)
            self.assertIsNone(v["question"])
            self.assertTrue(v["warnings"])
            with self.assertRaises(ValueError):
                s.stage(1)
        named = PARTIAL.replace("Blue", "Square").replace("Shaft-to-bore", "Square bore")
        self.assertIsNone(targeted_review.review(named, two_gears=True)["question"])

    def test_explicit_basis_retained(self):
        for phrase, basis in (
            ("Clearance across the diameter 0.08 mm", "total"),
            ("Radial bore clearance 0.04 mm", "per_side"),
        ):
            s = targeted_review.Session(two_gears=True)
            v = s.start(TEXT.replace(GAP, phrase))
            self.assertEqual(v["question"]["basis"], basis)
            v = s.reply(answer(v, "both_fits"))
            self.assertEqual(terms(v)["gap"], "0.08")
            self.assertEqual(rows(v)["gap"]["assignment"]["basis"], basis)

    def test_still_requires_closed_scope(self):
        self.assertIsNone(targeted_review.review(PARTIAL)["question"])
        self.assertIsNone(
            targeted_review.review(PARTIAL, two_gears=True, clarify=False)["question"]
        )
        self.assertNotIn("token", targeted_review.review(PARTIAL, two_gears=True)["question"])
        for bad in (
            TEXT.replace(SCOPE, "Model this transmission with a pair and a gear for the workshop."),
            TEXT.replace(SCOPE, "Use a two-stage transmission."),
            TEXT.replace("Gear Blue", "Pinion Blue"),
            TEXT.replace("Gear Blue has", "Never cut").replace(EDGE, "Both gears mesh."),
            TEXT.replace(EDGE, "Coral and Blue mesh with a third gear."),
            PARTIAL.replace(SHAFT, "Blue shaft diameter 14 mm"),
            PARTIAL.replace(SHAFT, "Shaft diameter 40 mm"),
            PARTIAL + " Use a spacer.",
        ):
            with self.subTest(bad):
                v = targeted_review.review(bad, two_gears=True)
                self.assertIsNone(v["question"])

    def test_scope_keeps_provenance(self):
        text = TEXT.replace(SCOPE, "Draft a compact transmission for the classroom.")
        v = targeted_review.review(text, two_gears=True)
        self.assertEqual(v["question"]["map"]["scope"], vars(segment(text)[0]))
        self.assertEqual(v["sentences"], [vars(s) for s in segment(text)])
        self.assertEqual(terms(v)["key"], "module*2")
        self.assertEqual(terms(v)["face"], "shaft")

    def test_no_literal_conversion_of_an_equation(self):
        for bad in (
            "Shaft width 13 mm",
            "Key diameter 3 mm",
            "Shaft diameter 2 mm above module",
            "Fit gap 0.1 mm or 0.08 mm",
            "Shaft diameter 14 MM",
            "Key width twice module",
        ):
            with self.assertRaises(ValueError):
                clause_recovery._application(segment(bad)[0])

    def test_aggregate_paths_and_fail_closed(self):
        control = dict(text=TEXT + " Add a shaft.", group="inventory")
        result = scoring.score(map(json.dumps, [FIT, RECORD["row"], control]))
        self.assertEqual(result["bounded"]["complete"], 1)
        self.assertEqual(result["structure"]["complete"], 1)
        m = result["targeted"]
        self.assertEqual((m["complete"], m["paths"], m["exact"], m["held"]), (2, 6, 6, 1))
        self.assertEqual(m["applications"], 4)
        self.assertEqual(m["questions"], 20)
        self.assertEqual(m["changed"] + m["premature"] + m["wrong_fields"], 0)
        self.assertEqual(m["original_dimensions"], m["preserved"])
        self.assertNotIn("Coral", json.dumps(result))
        with patch.object(targeted_review.Session, "start", side_effect=ValueError):
            failed = scoring.score(map(json.dumps, [FIT, control]))["targeted"]
            self.assertEqual(
                (failed["paths"], failed["failures"], failed["control_failures"]), (4, 4, 1)
            )
            self.assertFalse(failed["complete"] or failed["held"])
        with self.assertRaises(ValueError):
            scoring.score([json.dumps(FIT)] * 2)
