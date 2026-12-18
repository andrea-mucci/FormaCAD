"""Public examples for offline transmission review. All model replies are stubs."""

import json
import unittest
from fractions import Fraction
from itertools import product

from formacad.fcl import assembly_review, conversation
from formacad.fcl.geometry import inspect_design
from formacad.fcl.spec import Design
from formacad.fcl.transmission import Assignment

COUNTS = "The gears have 28 and 34 teeth"
ROLES = "The driver has 28 teeth and the driven gear has 34 teeth"
FIT = "Fit gap 0.008 cm"
LINK = "Backlash equals total clearance plus 0.14 mm"
SHAFT = "Shaft diameter 14 mm"
TEXT = (
    f"Transmission. Module 2 mm. {SHAFT}. Key width twice the module. "
    f"{FIT}. {LINK}. Face width equals shaft diameter. {COUNTS}."
)
FIXED = TEXT.replace(COUNTS, ROLES).replace(FIT, "Total clearance 0.08 mm")


def rows(view):
    return {f["field"]: f for f in view["fields"] if "suggestion" in f}


def terms(view):
    return {k: f["suggestion"] for k, f in rows(view).items()}


def answer(view, value):
    q = view["question"]
    return dict(token=q["token"], field=q["field"], revision=view["revision"], value=value)


class TransmissionTests(unittest.TestCase):
    def test_both_orders_and_conventions(self):
        ratios = set()
        for count, basis in product(("34", "28"), ("total", "per_side")):
            with self.subTest(count=count, basis=basis):
                session = conversation.Session()
                first = session.start(TEXT)
                self.assertEqual(first["unresolved_sentences"], [5, 8])
                self.assertEqual(first["open_fields"], ["driver", "driven", "gap", "backlash"])
                self.assertEqual(first["question"]["kind"], "ownership")
                second = session.reply(answer(first, count))
                self.assertEqual(second["unresolved_sentences"], [5])
                self.assertEqual(second["question"]["kind"], "convention")
                self.assertEqual(second["question"]["affected"], ["backlash"])
                self.assertEqual(second["open_fields"], ["gap", "backlash"])
                self.assertNotEqual(second["question"]["token"], first["question"]["token"])
                final = session.reply(answer(second, basis))
                for view in first, second, final:
                    self.assertFalse(view["approved"])
                    self.assertNotIn("line", view)
                    for key, row in rows(view).items():
                        self.assertEqual(row, rows(final)[key])
                self.assertEqual(len({v["revision"] for v in (first, second, final)}), 3)
                self.assertEqual([a["turn"] for a in final["confirmations"]], [2, 2, 3])
                self.assertEqual([a["sentence"] for a in final["confirmations"]], [8, 8, 5])
                self.assertEqual(terms(final)["driver"], count)
                self.assertEqual(terms(final)["driven"], "34" if count == "28" else "28")
                self.assertEqual(terms(final)["backlash"], "gap+0.14")
                gap = rows(final)["gap"]
                self.assertEqual(gap["assignment"]["basis"], basis)
                self.assertEqual(gap["assignment"]["term"], "0.08")
                self.assertEqual(gap["suggestion"], "0.08" if basis == "total" else "0.16")
                self.assertEqual(
                    Fraction(rows(final)["backlash"]["resolved_mm"]),
                    Fraction(gap["suggestion"]) + Fraction("0.14"),
                )
                self.assertFalse(
                    final["question"] or final["unresolved_sentences"] or final["open_fields"]
                )
                design = Design("transmission", tuple(terms(final).items()))
                ratios.add(inspect_design(design)["derived"]["output_per_input_turn"]["value"])
        self.assertEqual(len(ratios), 2)

    def test_single_question_and_no_inference_from_geometry(self):
        only_fit = TEXT.replace(COUNTS, ROLES)
        view = conversation.review(only_fit)
        self.assertEqual(view["question"]["field"], "gap")
        self.assertNotIn("token", view["question"])
        impossible = conversation.Session().start(only_fit.replace("0.008 cm", "0.12 mm"))
        self.assertFalse(impossible["question"])
        self.assertEqual(impossible["open_fields"], ["gap", "backlash"])
        self.assertTrue(impossible["warnings"])

    def test_invalid_or_stale_replies_invalidate_pending_question(self):
        for change in (
            dict(value="0.08"),
            dict(field="driver"),
            dict(revision="x"),
            dict(token="bad"),
            dict(value=12),
            dict(unit="mm"),
        ):
            session = conversation.Session()
            second = session.reply(answer(session.start(TEXT), "34"))
            payload = answer(second, "total")
            for bad in (payload | change, payload):
                with self.assertRaises(ValueError):
                    session.reply(bad)
        session = conversation.Session()
        expired = answer(session.start(TEXT), "28")
        session.start(TEXT)
        with self.assertRaises(ValueError):
            session.reply(expired)

    def test_reply_not_bound_to_mutable_output(self):
        session = conversation.Session()
        first = session.start(TEXT)
        payload = answer(first, "34")
        first["question"]["options"].clear()
        first["fields"].clear()
        middle = session.reply(payload)
        second = answer(middle, "per_side")
        middle["confirmations"].clear()
        middle["question"]["options"][1]["gap"] = "0.12"
        final = session.reply(second)
        self.assertEqual(len(final["confirmations"]), 3)
        self.assertEqual(terms(final)["gap"], "0.16")
        with self.assertRaises(ValueError):
            session.reply(second)

    def test_explicit_basis_with_directed_links(self):
        for fit in (
            "Fit clearance 0.04 mm per side",
            "0.004 cm per side clearance",
            "Radial clearance 0.04 mm",
            "Use 0.04 mm clearance each side on both bores and keyways",
            "Total fit clearance 0.08 mm",
            "Diametral clearance 0.08 mm",
        ):
            with self.subTest(fit=fit):
                result = conversation.review(TEXT.replace(COUNTS, ROLES).replace(FIT, fit))
                self.assertEqual(terms(result)["gap"], "0.08")
                self.assertEqual(terms(result)["backlash"], "gap+0.14")
                self.assertEqual(result["open_fields"], [])
                self.assertFalse(result["unresolved_sentences"])

    def test_qualifier_does_not_transfer_from_target_to_source(self):
        text = TEXT.replace(COUNTS, ROLES).replace(FIT, "Fit gap 0.08 mm per side")
        for clause in ("Total backlash is twice the clearance", "Backlash twice the gap"):
            view = conversation.review(text.replace(LINK, clause))
            self.assertNotIn("backlash", terms(view))
            self.assertTrue(view["unresolved_sentences"])

    def test_matching_members_require_both_explicit_literals(self):
        both = "Input shaft diameter 14 mm. Output shaft diameter 1.4 cm"
        out = conversation.review(FIXED.replace(SHAFT, both))
        self.assertEqual(terms(out)["shaft"], "14")
        self.assertEqual(terms(out)["face"], "shaft")
        self.assertEqual(rows(out)["shaft"]["evidence"]["members"], dict(driver=3, driven=4))
        for text in (
            both.replace("Output", "Input"),
            both.replace("1.4", "1.5"),
            "Input shaft diameter 14 mm",
            "The driver has a shaft diameter of 14 mm",
            "For the driver, shaft diameter 14 mm",
        ):
            out = conversation.review(FIXED.replace(SHAFT, text))
            self.assertTrue({"shaft", "face"} <= set(out["open_fields"]))
            self.assertTrue(out["unresolved_sentences"])

    def test_foreign_or_inconsistent_ownership(self):
        for replacement in (
            "Input and output clutches have 28 and 34 teeth respectively",
            "The ratchets have 28 and 34 teeth",
            "The gears had 28 and 34 teeth",
            "The output gear with 34 teeth drives the input gear with 28 teeth",
            "The gears have 28 and 34 teeth for reference",
            "The gears have 28 teeth and 34 bolts",
            "One gear has 28 or 34 teeth",
        ):
            with self.subTest(replacement=replacement):
                v = conversation.Session().start(TEXT.replace(COUNTS, replacement))
                self.assertFalse(v["question"])
                self.assertTrue({"driver", "driven"} <= set(v["open_fields"]))

    def test_counterevidence_disables_reply(self):
        for extra in (
            "The second count is the input",
            "The clearance is diametral",
            "Swap the counts",
            "Total clearance 0.11 mm",
            "Input gear 23 teeth",
            "Fit gap 0.07 mm",
        ):
            v = conversation.Session().start(TEXT + " " + extra + ".")
            self.assertFalse(v["question"])
            self.assertTrue(v["unresolved_sentences"])

    def test_bad_units_and_foreign_components(self):
        for key, clause, replacement in (
            ("gap", "Total clearance 0.08 mm", "For the bearing, total clearance 0.08 mm"),
            ("gap", "Total clearance 0.08 mm", "Total clearance 0.08 mm per side"),
            ("gap", "Total clearance 0.08 mm", "Fit gap 0.08MM per side"),
            ("shaft", SHAFT, "Shaft diameter 14Mm"),
            ("face", "Face width equals shaft diameter", "The bearing has face width 14 mm"),
            (
                "face",
                "Face width equals shaft diameter",
                "Face width 14 mm for the bores and keyways",
            ),
        ):
            with self.subTest(replacement=replacement):
                self.assertNotIn(
                    key, terms(conversation.review(FIXED.replace(clause, replacement)))
                )

    def test_clipped_votes_do_not_override_scope(self):
        citation = json.dumps([["shaft", 3, SHAFT, "Shaft diameter", "", ""]])
        view = conversation.review(
            FIXED.replace(SHAFT, "For the driver, " + SHAFT),
            dict.fromkeys(("12", "14", "27"), citation),
        )
        self.assertNotIn("shaft", terms(view))
        self.assertNotIn("face", terms(view))

    def test_no_target_or_source_from_another_schema(self):
        for params in (
            ("face", "bore", 1),
            ("bore", "14", 1),
            ("gap", "shaft", 1, "per_side"),
            ("driver", "22", 2, "total"),
            ("gap", "0.1", 1),
        ):
            with self.assertRaises(ValueError):
                Assignment(*params)

    def test_other_families_and_stream_hold(self):
        text = "Plate. Width 34 mm."
        self.assertEqual(conversation.review(text), assembly_review.review(text))
        views = list(
            conversation.run([json.dumps(dict(text=TEXT)), '{"text":"x","text":"y"}', "{}"])
        )
        self.assertIn("token", views[0]["question"])
        self.assertEqual(views[1:], [dict(status="hold", approved=False)] * 2)


class InferredAssembly(unittest.TestCase):
    REQUEST = (
        "Module 2 mm. Key width twice module. Shaft diameter 14 mm. Face width 13 mm. "
        "Bore and keyway clearance 0.004 cm per side. Backlash equals total clearance plus 0.15 mm."
    )

    def test_inventory_and_flow_determine_roles(self):
        for phrase in (
            "The 23 tooth wheel is driven by the 31 tooth wheel",
            "The 31 tooth wheel drives the 23 tooth wheel",
            "Drive a 23 tooth gear with a 31 tooth gear",
            "The 23 tooth output is driven by the 31 tooth input",
            "31 teeth driving 23 teeth",
        ):
            with self.subTest(phrase=phrase):
                view = conversation.review(phrase + ". " + self.REQUEST)
                self.assertEqual(view["family"], "transmission")
                self.assertEqual(
                    terms(view),
                    dict(
                        module="2",
                        key="module*2",
                        face="13",
                        shaft="14",
                        gap="0.08",
                        backlash="gap+0.15",
                        driver="31",
                        driven="23",
                    ),
                )
                self.assertFalse(view["question"] or view["unresolved_sentences"])
                self.assertFalse(view["approved"])

    def test_plain_gears_stay_in_their_own_inventory(self):
        view = conversation.review(
            "Gear pair. Module 2 mm. Shaft diameter 14 mm. Bore 14.1 mm. Backlash 0.25 mm. Input 22 teeth. Output 30 teeth. Face width 12 mm."
        )
        self.assertEqual(view["family"], "gears")
        self.assertNotIn("key", terms(view))

    def test_ownership_conflicts_do_not_release(self):
        for phrase in (
            "The 23 tooth input is driven by the 31 tooth output",
            "The 23 tooth driver takes its drive from the 31 tooth output",
        ):
            view = conversation.review(phrase + ". " + self.REQUEST)
            self.assertTrue({"driver", "driven"} <= set(view["open_fields"]))
            self.assertFalse(view["question"])
        view = conversation.review("Driver 23 teeth with a face width of 13 mm. " + self.REQUEST)
        self.assertNotIn("face", terms(view))

    def test_dual_without_explicit_family(self):
        text = (
            self.REQUEST.replace("0.004 cm per side", "0.008 cm")
            + " Tooth counts 23 and 31 in no particular order."
        )
        session = conversation.Session()
        first = session.start(text)
        second = session.reply(answer(first, "31"))
        end = session.reply(answer(second, "per_side"))
        self.assertEqual(terms(end)["gap"], "0.16")
        self.assertEqual(terms(end)["backlash"], "gap+0.15")
        self.assertEqual(rows(end)["backlash"]["resolved_mm"], "31/100")
        self.assertFalse(end["open_fields"] or end["unresolved_sentences"] or end["approved"])
