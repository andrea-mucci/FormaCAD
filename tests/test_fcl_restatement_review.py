"""Public fixtures. A local restatement is neither an edit nor a CAD approval."""

import copy
import unittest
from unittest.mock import patch

from formacad.fcl import restatement_review, scope_review
from formacad.fcl.ground import segment
from tests.test_fcl_clause_map import EDGE, SCOPE, confirmation
from tests.test_fcl_metric_review import BARE
from tests.test_fcl_scope_review import KNOWN
from tests.test_fcl_targeted import answer, rows, terms

TITLE = "Draft a transmission for a fixture with external gears on keyed shafts."
MESH = "Position Blue and Coral so that they mesh."
FIT = "The bore diameter minus the shaft diameter is 0.08 mm"
HEADING = KNOWN.replace(SCOPE, TITLE)
GEAR = KNOWN.replace("Gear Coral", "The gear marked Coral")
BORE = KNOWN.replace("Both bores need total clearance 0.08 mm", FIT)
COMBINED = (
    BORE.replace(SCOPE, TITLE).replace(EDGE, MESH).replace("Gear Coral", "The gear marked Coral")
)


def select(view, index=0):
    q = view["restatement_questions"][index]
    return answer(view | {"question": q}, q["statement"])


class Review(unittest.TestCase):
    def start(self, text):
        self.session = restatement_review.Session(two_gears=True)
        return self.session.start(text)

    def test_isolate_one_clause_on_stall(self):
        for text, kind, i in (
            (HEADING, "scope", 1),
            (GEAR, "declaration", 8),
            (KNOWN.replace(EDGE, MESH), "mesh", 10),
            (BORE, "bore_fit", 5),
        ):
            with self.subTest(kind=kind):
                before = scope_review.review(text, two_gears=True)
                self.assertIsNone(before["question"])
                v = self.start(text)
                self.assertEqual(before["fields"], v["fields"])
                self.assertFalse(
                    {"fit_check", "range_mm", "measurements", "component_proof"} & v.keys()
                )
                (q,) = v["restatement_questions"]
                self.assertEqual(q["target"], kind)
                self.assertEqual(q["clause"], vars(segment(text)[i - 1]))
                w = self.session.reply(select(v))
                self.assertEqual(w["restatements"][0]["turn"], 2)
                self.assertEqual(w["question"]["check"], "ownership")
                self.assertNotIn("gap", terms(w))
                self.assertNotIn("backlash", terms(w))
                self.assertTrue(all(rows(w)[k] == rows(v)[k] for k in terms(v)))

    def test_independent_restatement_order_and_absolute_turns(self):
        for position in (0, -1):
            v = self.start(COMBINED)
            self.assertEqual(len(v["restatement_questions"]), 4)
            expected = []
            while v.get("restatement_questions"):
                self.assertFalse(v.get("component_proof"))
                with self.assertRaises(ValueError):
                    self.session.stage(1)
                expected.append(v["restatement_questions"][position]["sentence"])
                v = self.session.reply(select(v, position))
                self.assertEqual([r["sentence"] for r in v["restatements"]], expected)
            self.assertEqual(v["question"]["clause"]["quote"], FIT)
            w = self.session.reply(answer(v, "both_fits"))
            self.assertEqual(w["applications"][0]["turn"], 6)
            self.assertEqual(w["question"]["clause"]["quote"], MESH[:-1])
            self.assertEqual(w["question"]["map"]["scope"]["quote"], TITLE[:-1])
            self.assertNotIn("driver", terms(w))
            w = self.session.reply(answer(w, confirmation(w)))
            w = self.session.reply(answer(w, "Blue"))
            self.assertEqual(w["mesh_confirmation"]["turn"], 7)
            proof = w["component_proof"]
            self.assertEqual((proof["mesh_turn"], proof["turn"]), (7, 8))
            self.assertEqual(proof["driven"]["name_start"], COMBINED.index("Coral"))
            self.assertEqual(proof["driven"]["count_start"], COMBINED.index("24"))
            self.assertEqual(self.session.stage(1)["dimensions"]["backlash"], "gap+0.14")
            self.assertFalse(w["approved"])

    def test_basis_and_units_remain_open(self):
        v = self.start(BARE.replace(SCOPE, TITLE))
        v = self.session.reply(select(v))
        self.assertEqual({q["field"] for q in v["independent"]}, {"module", "gap"})
        v = self.session.reply(answer(v, "apply"))
        v = self.session.reply(answer(v, "both_fits"))
        v = self.session.reply(answer(v, confirmation(v)))
        v = self.session.reply(answer(v, "Coral"))
        self.assertNotIn("gap", terms(v))
        v = self.session.reply(answer(v, "per_side"))
        self.assertEqual(rows(v)["gap"]["turn"], 7)
        self.assertEqual(terms(v)["gap"], "0.16")
        self.assertFalse(v["approved"])

    def test_rejection_ends_only_this_trial(self):
        v = self.start(COMBINED)
        w = self.session.reply(select(v))
        held = self.session.reply(answer(w, "revise"))
        self.assertEqual(held["fields"], v["fields"])
        self.assertEqual(len(held["restatements"]), 1)
        self.assertTrue(held["warnings"])
        self.assertIsNone(held["question"])
        self.assertNotEqual(w["revision"], held["revision"])
        self.assertEqual(w["unresolved_sentences"], held["unresolved_sentences"])
        self.assertNotIn("restatement_questions", held)
        with self.assertRaises(ValueError):
            self.session.stage(1)
        with self.assertRaises(ValueError):
            self.session.reply(select(w))
        self.assertNotIn("restatements", self.session.start(KNOWN))

    def test_edited_values_fields_and_replay_fail_closed(self):
        for change in (dict(component="Blue"), dict(teeth="27"), dict(teeth=24), dict(other="")):
            v = self.start(GEAR)
            valid = select(v)
            bad = valid | dict(value=valid["value"] | change)
            with self.assertRaises(ValueError):
                self.session.reply(bad)
            with self.assertRaises(ValueError):
                self.session.reply(valid)
            with self.assertRaises(ValueError):
                self.session.stage(2)
        v = self.start(COMBINED)
        stale = select(v, -1)
        w = self.session.reply(select(v))
        with self.assertRaises(ValueError):
            self.session.reply(stale | dict(revision=w["revision"]))

    def test_mutable_client_copy_is_not_the_ledger(self):
        v = self.start(GEAR)
        valid = copy.deepcopy(select(v))
        v["question"]["statement"]["teeth"] = "99"
        v["fields"].clear()
        w = self.session.reply(valid)
        self.assertEqual(w["restatements"][0]["statement"]["teeth"], "24")
        w["restatements"].clear()
        z = self.session.reply(answer(w, "both_fits"))
        self.assertEqual(z["restatements"][0]["statement"]["teeth"], "24")

    def test_publication_failure_disables_completed_stage(self):
        v = self.start(GEAR)
        v = self.session.reply(select(v))
        v = self.session.reply(answer(v, "both_fits"))
        v = self.session.reply(answer(v, confirmation(v)))
        with patch.object(restatement_review, "_attach", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.session.reply(answer(v, "Coral"))
        with self.assertRaises(ValueError):
            self.session.stage(1)

    def test_missing_gap_does_not_inherit_the_restatement(self):
        text = HEADING.replace("Both bores need total clearance 0.08 mm.", "").replace(
            "Backlash equals total clearance plus 0.14 mm", "Backlash 0.22 mm"
        )
        v = self.start(text)
        v = self.session.reply(select(v))
        self.assertEqual(v["question"]["kind"], "evidence")
        self.assertIn("gap", v["open_fields"])
        self.assertNotIn("gap", {r["field"] for r in v["measurements"]})
        with self.assertRaises(ValueError):
            self.session.stage(2)

    def test_complete_source_required_even_on_inherited_measurement(self):
        for base in (KNOWN, HEADING):
            for tail in (
                " and polish each flank",
                " and groove the shoulder",
                " with a bronze liner",
                " and machine a slot",
                " with tapered ends",
                " and relieve the corners",
            ):
                text = base.replace("Key width twice the module", "Key width 4 mm" + tail)
                with self.subTest(tail=tail):
                    v = self.start(text)
                    self.assertIsNone(v["question"])
                    self.assertNotIn("independent", v)
                    self.assertNotIn("measurements", v)
                    self.assertNotIn("key", terms(v))
                    with self.assertRaises(ValueError):
                        self.session.stage(1)

    def test_qualified_length_has_to_match_the_whole_frame(self):
        for raw in ("Turn both shafts to a diameter of 14 mm", "Turn each shaft to 14 mm diameter"):
            v = self.start(HEADING.replace("Shaft diameter 14 mm", raw))
            v = self.session.reply(select(v))
            self.assertEqual(terms(v)["shaft"], "14")
            self.assertEqual(terms(v)["face"], "shaft")

    def test_preview_and_opt_in(self):
        q = restatement_review.review(COMBINED, two_gears=True)
        for item in [q["question"], *q["restatement_questions"]]:
            self.assertNotIn("token", item)
        self.assertNotIn("restatement_questions", restatement_review.review(COMBINED))
        self.assertNotIn(
            "restatement_questions",
            restatement_review.review(COMBINED, two_gears=True, clarify=False),
        )
        self.assertEqual(
            restatement_review.review(KNOWN, two_gears=True),
            scope_review.review(KNOWN, two_gears=True),
        )

    def test_unrelated_constraints_cannot_disappear(self):
        for original, altered in (
            (SCOPE, "Two pair transmission."),
            (SCOPE, "Single wheel transmission."),
            (SCOPE, "Transmission with a second stage."),
            (SCOPE, "Transmission with two spur gear pairs."),
            (SCOPE, "A transmission for three gears."),
            (EDGE, "Blue runs Coral by direct mesh."),
            (EDGE, "Use Blue to run Coral through the mesh."),
            (EDGE, "Position Blue and Coral so they mesh with Amber."),
            ("Shaft diameter 14 mm", "Use a single 14 mm diameter shaft for both"),
            ("Key width twice the module", "Use a common key of width 4 mm between both shafts"),
            ("Gear Coral has", "Gear Coral from the input stage has"),
            ("Gear Coral has", "Gear Coral or Amber has"),
            (FIT, "Hold 0.08 mm total diametral clearance for both gear bores on the same shaft"),
            (FIT, "Hold 0.08 mm total diametral clearance for both gears, bore the shaft"),
            (FIT, FIT.replace("mm", "Mm")),
            (FIT, FIT + " plus a shim"),
            (FIT, "The shaft diameter minus the bore diameter is 0.08 mm"),
        ):
            with self.subTest(altered=altered):
                v = self.start(BORE.replace(original, altered))
                self.assertNotIn("restatement_questions", v)
                self.assertIsNone(v["question"])
                with self.assertRaises(ValueError):
                    self.session.stage(1)
