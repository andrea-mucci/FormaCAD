"""Public synthetic gear pairs and provenance checks."""

import unittest

from formacad.fcl import metric_review, scope_review
from formacad.fcl.ground import segment
from tests.test_fcl_metric_review import BARE, FIT
from tests.test_fcl_targeted import GAP, TEXT, answer, confirmation, rows, terms

KNOWN = TEXT.replace(GAP, "Both bores need total clearance 0.08 mm")
MULTI = BARE.replace("Shaft diameter 14 mm", "Shaft diameter of 14 mm for each")


def choose(view, field, value):
    (q,) = [p for p in view["independent"] if p["field"] == field]
    return answer(view | {"question": q}, value)


def entries(view):
    return {e["field"]: e for e in view["measurements"]}


class ScopeReview(unittest.TestCase):
    def start(self, text):
        self.session = scope_review.Session(two_gears=True)
        return self.session.start(text)

    def test_partial_fit_is_not_a_shared_dimension(self):
        old = metric_review.Session(two_gears=True).start(KNOWN)
        self.assertIsNone(old["question"])
        self.assertEqual(terms(old)["gap"], "0.08")
        v = self.start(KNOWN)
        m = entries(v)
        self.assertEqual(m["gap"]["term"], "0.08")
        self.assertEqual(m["gap"]["source_surface"], "shaft_to_bore")
        self.assertEqual(m["gap"]["clause"], vars(segment(KNOWN)[4]))
        self.assertEqual(m["backlash"]["term"], "gap+0.14")
        self.assertEqual(m["backlash"]["depends_on"], "gap")
        self.assertEqual(terms(v), dict(module="2", key="module*2", shaft="14", face="shaft"))
        self.assertEqual(v["question"]["check"], "ownership")
        w = self.session.reply(choose(v, "gap", "both_fits"))
        self.assertEqual(terms(w), terms(old))
        self.assertEqual(rows(w)["backlash"]["resolved_mm"], "11/50")
        self.assertNotIn("component_proof", w)
        with self.assertRaises(ValueError):
            self.session.stage(1)

    def test_arbitrary_order_including_three_independent_decisions(self):
        for order in [("gap", "shaft", "module"), ("module", "shaft", "gap")]:
            v = self.start(MULTI)
            self.assertEqual(len(v["independent"]), 3)
            self.assertIsNone(entries(v)["module"]["unit"])
            for i, field in enumerate(order):
                prior = rows(v)
                v = self.session.reply(choose(v, field, "both_fits" if field == "gap" else "apply"))
                self.assertEqual(entries(v)[field]["state"], "confirmed")
                self.assertEqual(v["applications"][-1]["turn"], i + 2)
                self.assertTrue(all(rows(v)[k] == r for k, r in prior.items()))
                self.assertEqual("key" in terms(v), "module" in order[: i + 1])
                self.assertEqual("face" in terms(v), "shaft" in order[: i + 1])
                self.assertNotIn("gap", terms(v))
            self.assertEqual(v["question"]["kind"], "evidence")
            v = self.session.reply(answer(v, confirmation(v)))
            v = self.session.reply(answer(v, "Blue"))
            self.assertEqual(v["question"]["kind"], "convention")
            v = self.session.reply(answer(v, "per_side"))
            self.assertEqual(v["mesh_confirmation"]["turn"], 5)
            self.assertEqual(v["component_proof"]["turn"], 6)
            self.assertEqual(rows(v)["gap"]["turn"], 7)
            self.assertEqual(entries(v)["gap"]["term"], "0.08")
            self.assertEqual(terms(v)["gap"], "0.16")
            self.assertEqual(self.session.stage(2)["dimensions"]["backlash"], "gap+0.14")
            self.assertFalse(v["approved"])

    def test_different_clearances_and_decline_leave_independent_task(self):
        for refusal in ("different_fits", "revise"):
            v = self.start(BARE)
            v = self.session.reply(choose(v, "gap", refusal))
            self.assertEqual(entries(v)["gap"]["state"], "rejected")
            self.assertEqual(v["question"]["field"], "module")
            self.assertFalse(v["approved"])
            v = self.session.reply(answer(v, "apply"))
            self.assertEqual(terms(v)["key"], "module*2")
            self.assertEqual(entries(v)["gap"]["term"], "0.08")
            self.assertFalse({"gap", "backlash", "driver", "driven"} & terms(v).keys())
            self.assertIsNone(v["question"])
            self.assertTrue(v["warnings"])
            self.assertNotIn("component_proof", v)
            with self.assertRaises(ValueError):
                self.session.stage(2)

    def test_key_to_bore_and_per_side(self):
        for raw, source, value in (
            ("0.08 mm total keyway clearance", "key_to_keyway", "0.08"),
            ("Radial clearance between shaft and gear bore 0.04 mm", "shaft_to_bore", "0.04"),
        ):
            v = self.start(TEXT.replace(GAP, raw))
            self.assertEqual(v["question"]["source_surface"], source)
            self.assertEqual(v["question"]["amount"], value)
            v = self.session.reply(answer(v, "both_fits"))
            self.assertEqual(terms(v)["gap"], "0.08")
            self.assertEqual(entries(v)["gap"]["term"], value)

    def test_forgery_and_single_use_including_sibling_tokens(self):
        for forged in (
            dict(field="gap"),
            dict(value=1),
            dict(value="2"),
            dict(extra=""),
            dict(token=""),
        ):
            v = self.start(BARE)
            ok = choose(v, "module", "apply")
            with self.assertRaises(ValueError):
                self.session.reply(ok | forged)
            with self.assertRaises(ValueError):
                self.session.reply(ok)
        v = self.start(BARE)
        stale = choose(v, "gap", "both_fits")
        w = self.session.reply(answer(v, "apply"))
        with self.assertRaises(ValueError):
            self.session.reply(stale | dict(revision=w["revision"]))

    def test_private_state_and_stateless_preview(self):
        view = scope_review.review(BARE, two_gears=True)
        self.assertNotIn("token", view["question"])
        self.assertTrue(all("token" not in q for q in view["independent"]))
        v = self.start(BARE)
        entries(v)["module"]["term"] = "33"
        v["independent"][1]["clause"].clear()
        v["fields"].clear()
        w = self.session.reply(answer(v, "apply"))
        self.assertEqual(terms(w)["module"], "2")
        self.assertEqual(w["question"]["clause"]["quote"], FIT)

    def test_independent_missing_units_do_not_license_other_dimensions(self):
        text = BARE.replace("Shaft diameter 14 mm", "Shaft diameter 14")
        v = self.start(text)
        self.assertEqual(len(v["independent"]), 3)
        w = self.session.reply(choose(v, "shaft", "apply"))
        self.assertEqual(terms(w), dict(shaft="14", face="shaft"))
        self.assertIsNone(entries(w)["module"]["unit"])
        self.assertEqual(entries(w)["shaft"]["clause"]["quote"], "Shaft diameter 14")
        for bad in (
            "Shaft diameter -14",
            "Shaft diameter 14 in",
            "Shaft diameter 12 to 14",
            "Shaft diameter 14 for Blue",
            "Shaft diameter 14 plus module",
        ):
            self.assertFalse(self.start(text.replace("Shaft diameter 14", bad))["question"])

    def test_veto_and_fallback(self):
        self.assertNotIn("independent", scope_review.review(BARE))
        for bad in (
            FIT + " with a shim",
            FIT + " plus a 0.2 mm allowance",
            FIT + " on Blue",
            FIT + " diametral per side",
            "A 0.08 mm gap between the gears",
            "Shaft to bore gap -0.02 mm",
            "Bore clearance 0.08 mm plus the key width",
        ):
            with self.subTest(bad):
                v = self.start(BARE.replace(FIT, bad))
                self.assertFalse(v["question"] or v.get("component_proof"))
                self.assertNotIn("gap", terms(v))
        v = self.start(KNOWN + " Add a second stage.")
        self.assertIsNone(v["question"])
        self.assertEqual(v["unbound"][0]["term"], "0.08")
        self.assertNotIn("gap", terms(v))
        self.assertNotIn("backlash", terms(v))

    def test_no_geometry_metadata_until_every_application_is_settled(self):
        for value in ("revise", "different_fits", "both_fits"):
            v = self.start(MULTI)
            for view in (v, self.session.reply(choose(v, "gap", value))):
                self.assertNotIn("fit_check", view)
                self.assertNotIn("range_mm", view)
        no_opt_in = scope_review.review(KNOWN)
        self.assertNotIn("gap", terms(no_opt_in))
        self.assertFalse(no_opt_in["question"])

    def test_aliases_and_spacing_are_screened_on_original_evidence(self):
        for q in (
            "Both bores need total fit 0.08 mm",
            "Both bores need total fit  allowance 0.08 mm",
            "Both bores need total allowance 0.08 mm",
            "Clearance on  the diameter 0.08 mm",
        ):
            with self.subTest(q):
                v = self.start(TEXT.replace(GAP, q))
                self.assertNotIn("gap", terms(v))
                self.assertNotIn("backlash", terms(v))
                if v["question"]:
                    self.assertEqual(v["question"]["check"], "ownership")
                    self.assertEqual(v["question"]["clause"]["quote"], q)

    def test_no_component_count_or_pitch_distance_as_a_fit(self):
        for raw in ("Module for 2 gears", "Module for 2 spur gears", "Module on 2 wheels"):
            for fit in (FIT, GAP):
                v = self.start(BARE.replace("Module 2", raw).replace(FIT, fit))
                self.assertFalse(v["question"])
                self.assertNotIn("module", terms(v))
        for owner in ("shafts", "keys", "gear bores"):
            v = self.start(TEXT.replace(GAP, f"Gap between the {owner} 0.08 mm"))
            self.assertFalse(v["question"])
            self.assertNotIn("gap", terms(v))

    def test_positive_directed_difference_is_a_bore_observation_only(self):
        for raw in (
            "Each bore diameter must exceed its shaft diameter by 0.08 mm",
            "Both shafts are 0.08 mm smaller than their gear bores",
            "Make each bore diameter larger than its shaft diameter by 0.08 mm",
            "The bore is 0.08 mm greater than the shaft",
        ):
            with self.subTest(raw):
                v = self.start(TEXT.replace(GAP, raw))
                self.assertEqual(entries(v)["gap"]["source_surface"], "shaft_to_bore")
                self.assertEqual(v["question"]["basis"], "total")
                self.assertNotIn("gap", terms(v))
                w = self.session.reply(answer(v, "both_fits"))
                self.assertEqual(terms(w)["gap"], "0.08")
        for raw in (
            "The shaft is 0.08 mm larger than the bore",
            "The shaft is 0.08 mm smaller than the bore radially",
            "Each bore is 0.08 mm smaller than its shaft",
            "Make the bore larger than its shaft by 0.08 mm plus a shim",
        ):
            v = self.start(TEXT.replace(GAP, raw))
            self.assertFalse(v["question"])
            self.assertNotIn("gap", terms(v))
