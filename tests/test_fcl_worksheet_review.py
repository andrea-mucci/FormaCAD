"""Public synthetic edits, unanswered obligations and refusal paths."""

import copy
import unittest

from formacad.fcl import requirement_sheet, restatement_review, worksheet_review
from formacad.fcl.ground import segment
from tests.test_fcl_clause_map import EDGE, SCOPE, confirmation
from tests.test_fcl_restatement_review import COMBINED, select
from tests.test_fcl_scope_review import KNOWN
from tests.test_fcl_targeted import answer, terms

KEY = "Key width twice the module"
STALLED = KNOWN.replace(KEY, "Key width like last time").replace(EDGE, "Bridge these gears.")
REPAIRS = {4: KEY, 10: EDGE[:-1]}
BORE = "Both bores need total clearance 0.08 mm"
DIAMETER = "Each gear bore needs 0.08 mm of diametral clearance over its shaft"
PAIR = KNOWN.replace("Gear Coral has 24 teeth", "There are 24 teeth on the Coral gear").replace(
    "Gear Blue has 33 teeth", "There are 33 teeth on the Blue gear"
)


def problems(view):
    return [r["clause"]["index"] for r in view["worksheet"] if r["issue"]]


def patch(view, index):
    return dict(
        revision=view["revision"],
        sentence=index,
        quote=view["sentences"][index - 1]["quote"],
        replacement=REPAIRS[index],
    )


class Worksheet(unittest.TestCase):
    def start(self, text=STALLED):
        self.session = worksheet_review.Session(two_gears=True)
        return self.session.start(text)

    def closed(self):
        for i in (1, 2):
            with self.assertRaises(ValueError):
                self.session.stage(i)

    def test_partial_sources_are_not_joint_assignments(self):
        v = self.start()
        self.assertEqual(problems(v), [4, 10])
        self.assertIsNone(v["question"])
        self.assertFalse({"fit_check", "range_mm", "component_proof", "independent"} & v.keys())
        for s, r in zip(segment(STALLED), v["worksheet"], strict=True):
            self.assertEqual(vars(s), r["clause"])
        gap = v["worksheet"][4]["measurement"]
        self.assertEqual(
            (gap["term"], gap["source_surface"], gap["state"]),
            ("0.08", "shaft_to_bore", "pending"),
        )
        self.assertEqual(v["worksheet"][5]["measurement"]["depends_on"], "gap")
        self.assertNotIn("gap", terms(v))
        self.assertNotIn("backlash", terms(v))
        self.closed()

    def test_two_explicit_edits_in_either_order_restart_verification(self):
        for first, last in ((4, 10), (10, 4)):
            v = self.start()
            w = self.session.revise_clause(**patch(v, first))
            self.assertEqual(problems(w), [last])
            self.assertIsNone(w["question"])
            self.assertNotEqual(w["revision"], v["revision"])
            self.closed()
            u = self.session.revise_clause(**patch(w, last))
            self.assertEqual(u["sentences"], [vars(s) for s in segment(KNOWN)])
            self.assertEqual(u["question"]["check"], "ownership")
            self.assertEqual(terms(u)["key"], "module*2")
            self.closed()
            for value in ("both_fits", None, "Coral"):
                u = self.session.reply(answer(u, confirmation(u) if value is None else value))
            self.assertFalse(u["approved"])
            self.assertEqual(self.session.stage(1)["dimensions"]["backlash"], "gap+0.14")
            self.assertEqual(u["component_proof"]["driver"]["name_start"], KNOWN.index("Coral"))

    def test_rejects_bad_edits_and_replayed_revision(self):
        for change in (
            dict(sentence=True),
            dict(sentence=0),
            dict(quote="shortened"),
            dict(replacement="Key width 4 mm. Add a shaft"),
            dict(replacement=""),
            dict(sentence=3, quote="Shaft diameter 14 mm"),
            dict(revision="old"),
        ):
            v = self.start()
            with self.assertRaises(ValueError):
                self.session.revise_clause(**(patch(v, 4) | change))
            self.closed()
            with self.assertRaises(ValueError):
                self.session.revise_clause(**patch(v, 4))
        v = self.start()
        self.session.revise_clause(**patch(v, 4))
        with self.assertRaises(ValueError):
            self.session.revise_clause(**patch(v, 10))
        self.closed()

    def test_revision_changes_even_when_original_clause_returns(self):
        v = self.start()
        request = patch(v, 4) | dict(replacement="Key width as before")
        w = self.session.revise_clause(**request)
        restored = self.session.revise_clause(**(patch(w, 4) | dict(replacement=request["quote"])))
        self.assertEqual(restored["worksheet"], v["worksheet"])
        self.assertNotEqual(restored["revision"], v["revision"])
        with self.assertRaises(ValueError):
            self.session.revise_clause(**request)
        self.closed()

    def test_no_reply_after_final_decline(self):
        v = self.start(COMBINED)
        while v["question"]:
            request = answer(v, "revise")
            v = self.session.reply(request)
        with self.assertRaises(ValueError):
            self.session.reply(request | dict(revision=v["revision"]))
        self.closed()

    def test_unrelated_obligation_survives_edit(self):
        v = self.start()
        w = self.session.revise_clause(
            **(patch(v, 4) | dict(replacement="Key width 4 mm with a bronze liner"))
        )
        self.assertIn(4, problems(w))
        self.assertNotIn("key", terms(w))
        w = self.session.revise_clause(**patch(w, 10))
        self.assertIsNone(w["question"])
        self.assertNotIn("key", terms(w))
        self.closed()

    def test_mutation_cannot_authorize_edit(self):
        v = self.start()
        v["worksheet"][2]["issue"] = "unread"
        with self.assertRaises(ValueError):
            self.session.revise_clause(
                **(patch(v, 4) | dict(sentence=3, quote="Shaft diameter 14 mm"))
            )
        self.closed()

    def test_decline_keeps_other_statements_open(self):
        for index in (0, -1):
            v = self.start(COMBINED)
            q = v["restatement_questions"][index]
            request = answer(v | {"question": q}, "revise")
            old = {x["token"] for x in v["restatement_questions"]}
            u = self.session.reply(request)
            for remaining in (3, 2, 1):
                self.assertEqual(len(u["restatement_questions"]), remaining)
                self.assertEqual(u["declined"], [q["sentence"]])
                self.assertTrue(old.isdisjoint(x["token"] for x in u["restatement_questions"]))
                self.assertEqual(v["fields"], u["fields"])
                self.closed()
                u = self.session.reply(select(u, index))
            self.assertIsNone(u["question"])
            self.assertEqual([x["turn"] for x in u["restatements"]], [3, 4, 5])
            self.assertNotIn("measurements", u)
            self.closed()

    def test_multiple_declines_and_bad_reply_close(self):
        v = self.start(COMBINED)
        v = self.session.reply(answer(v, "revise"))
        v = self.session.reply(select(v))
        stale = copy.deepcopy(select(v, -1))
        v = self.session.reply(answer(v, "revise"))
        self.assertEqual(len(v["declined"]), 2)
        with self.assertRaises(ValueError):
            self.session.reply(stale | dict(revision=v["revision"]))
        self.closed()
        with self.assertRaises(ValueError):
            self.session.reply(select(v))
        self.assertNotIn("declined", self.session.start(KNOWN))

    def test_conflicting_dimensions_have_no_winner(self):
        v = self.start(STALLED + " Shaft diameter 12 mm.")
        self.assertEqual(
            [i["clause"]["index"] for i in v["worksheet"] if i["issue"] == "conflict"],
            [3, 11],
        )
        self.assertNotIn("shaft", terms(v))
        self.assertNotIn("face", terms(v))
        self.assertIsNone(v["question"])
        self.closed()

    def test_diameter_and_component_readings(self):
        v = self.start(PAIR.replace(BORE, DIAMETER))
        self.assertEqual(
            {q["target"] for q in v["restatement_questions"]},
            {"scope", "bore_fit", "declaration"},
        )
        self.assertEqual(len(v["restatement_questions"]), 4)
        while v.get("restatement_questions"):
            self.closed()
            v = self.session.reply(select(v, -1))
        self.assertEqual(v["question"]["source_surface"], "shaft_to_bore")
        self.assertNotIn("gap", terms(v))
        self.assertNotIn("driver", terms(v))
        v = self.session.reply(answer(v, "different_fits"))
        self.assertIsNone(v["question"])
        self.closed()

    def test_unsafe_variants_cannot_be_normalized(self):
        for old, new in (
            (SCOPE, "Transmission with a pair of gears on a shared shaft."),
            (SCOPE, "Transmission with two stages."),
            (SCOPE, "Transmission with a gear pair and another wheel."),
            (EDGE, "Blue runs Coral and Coral runs Blue."),
            ("the Coral gear", "either Coral or Blue"),
            (DIAMETER, DIAMETER + " and polish the surface"),
            (DIAMETER, DIAMETER.replace("diametral", "radial and total")),
            (DIAMETER, DIAMETER.replace("shaft", "shaft or the key")),
            (DIAMETER, DIAMETER.replace("0.08", "-0.08")),
            (DIAMETER, DIAMETER.replace("mm", "in")),
            (DIAMETER, DIAMETER.replace("Each gear", "Blue gear")),
        ):
            with self.subTest(altered=new):
                v = self.start(PAIR.replace(BORE, DIAMETER).replace(old, new))
                self.assertIsNone(v["question"])
                self.closed()

    def test_independent_context_and_preview(self):
        for options in ({}, dict(two_gears=True, clarify=False)):
            self.assertEqual(
                worksheet_review.review(STALLED, **options),
                restatement_review.review(STALLED, **options),
            )
        preview = worksheet_review.review(PAIR.replace(BORE, DIAMETER), two_gears=True)
        for q in [preview["question"], *preview["restatement_questions"]]:
            self.assertNotIn("token", q)
        self.assertEqual(
            worksheet_review.review(KNOWN, two_gears=True),
            restatement_review.review(KNOWN, two_gears=True),
        )

    def test_shaft_keyway_is_not_evidence_for_both_fits(self):
        for text in (PAIR, KNOWN):
            v = self.start(text.replace(BORE, "Total clearance 0.08 mm for the shaft keyways"))
            self.assertIn(5, problems(v))
            self.assertIsNone(v["question"])
            self.assertNotIn("gap", terms(v))
            self.assertNotIn("backlash", terms(v))
            self.closed()

    def test_inventory_and_direction_checks_precede_inherited_review(self):
        for case in (KNOWN, PAIR):
            for old, altered in (
                (SCOPE, "Two pair transmission."),
                (SCOPE, "Transmission with a gear pair keyed to its own shaft."),
                (SCOPE, "Transmission with the gears mounted on one shaft."),
                (EDGE, "Blue runs Coral by direct mesh."),
                (EDGE, "Use Blue to run Coral through the mesh."),
            ):
                with self.subTest(altered=altered):
                    v = self.start(case.replace(old, altered))
                    self.assertIsNone(v["question"])
                    self.assertFalse(
                        {"restatement_questions", "component_proof", "independent"} & v.keys()
                    )
                    self.assertIn(1 if old == SCOPE else 10, problems(v))
                    self.closed()

    def test_direction_guard_applies_after_source_edit(self):
        v = self.start(STALLED)
        v = self.session.revise_clause(**patch(v, 4))
        v = self.session.revise_clause(
            **(patch(v, 10) | dict(replacement="Blue runs Coral by direct mesh"))
        )
        self.assertIn(10, problems(v))
        self.assertIsNone(v["question"])
        self.closed()

    def test_single_physical_key_cannot_supply_a_pair(self):
        for phrase in (
            "Use a shared key of width 4 mm",
            "Use a common key of width 4 mm between both shafts",
        ):
            v = self.start(KNOWN.replace(KEY, phrase))
            self.assertIn(4, problems(v))
            self.assertIsNone(v["question"])
            self.assertNotIn("key", terms(v))
            self.closed()

    def test_title_is_one_claim(self):
        for title in (
            "Bench transmission with a pair of gears keyed to separate shafts",
            "Make a one-stage transmission comprising two keyed gears",
        ):
            (row,) = requirement_sheet.collect(segment(title))
            self.assertEqual(row.change.kind, "scope")
            self.assertIsNone(row.issue)
