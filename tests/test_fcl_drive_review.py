"""Public component and fit examples, using only local stubs."""

import json
import unittest

from formacad.fcl import component_proposals, drive_review
from tests.test_fcl_component_proposals import A, B, REQUEST
from tests.test_fcl_conversation import COUNTS, FIT, LINK, ROLES, SHAFT, TEXT, answer, rows, terms


def connect(flow):
    return REQUEST.replace("Blue drives Coral", flow)


def fit(gap):
    return TEXT.replace(COUNTS, ROLES).replace(FIT, f"Fit gap {gap} mm")


class DirectedPathTests(unittest.TestCase):
    def test_connections_reverse_roles_and_citations_only(self):
        for frame in (
            "Mount {} on the input shaft. Key {} to the output shaft",
            "The input shaft carries {} while the output shaft carries {}",
            "Gear {} is keyed to the driving shaft. Gear {} rides on the driven shaft",
            "The motor turns {}. {} drives the load",
            "{} receives rotation from the motor and {} transfers torque to the output shaft",
            "Make {} the driving gear and {} the follower",
            "Arrange the transmission with {} driving {}",
            "Power is sent to {1} from {0}",
            "Turn {1} using {0}",
        ):
            for a, b in ((A, B), (B, A)):
                with self.subTest(frame=frame, source=a[0]):
                    text = connect(frame.format(a[0], b[0]))
                    result = drive_review.review(text)
                    self.assertFalse(result["approved"])
                    self.assertFalse(result["open_fields"] or result["unresolved_sentences"])
                    self.assertEqual(terms(result)["key"], "module*2")
                    for role, member in (("driver", a), ("driven", b)):
                        row = rows(result)[role]
                        self.assertEqual((row["suggestion"], row["sentence"]), tuple(member[1:]))
                        proof = result["component_proof"][role]
                        self.assertTrue(text.startswith(member[0], proof["name_start"]))
                        self.assertTrue(text.startswith(member[1], proof["count_start"]))

    def test_complete_port_evidence_and_no_assumption_from_placement(self):
        for relation in (
            "The output shaft carries Blue",
            "Blue is on the motor side. Coral is near the load",
            "The motor drives both Blue and Coral",
            "Blue does not drive Coral",
            "Mount Blue on the input shaft or Coral on the output shaft",
            "Blue may be on the input shaft. Coral drives the load",
            "Blue and Coral mesh",
            "Key Blue to the input shaft. Key Coral to the input shaft",
            "The input shaft carries Blue. The output shaft carries Blue",
            "Blue is on the input shaft. Coral drives the load. Coral turns Blue",
            "Blue is on the input shaft. Coral drives the load. Add an idler",
            "Blue is on the input shaft. Coral drives the load. Reverse the direction",
            "Blue is on the input shaft. Coral drives the load. Gear Red has 31 teeth",
        ):
            with self.subTest(relation):
                v = drive_review.review(connect(relation))
                self.assertNotIn("component_proof", v)
                self.assertTrue({"driver", "driven"}.isdisjoint(terms(v)))

    def test_sources_and_evidence_are_preserved(self):
        text = connect("The input shaft carries Blue. Coral drives the load")
        good = json.dumps([A, B, [10, 11]])
        bad = json.dumps([B, A, [10, 11]])
        self.assertNotIn("component_proof", drive_review.review(text, {"12": bad, "14": bad}))
        self.assertNotIn(
            "component_proof", drive_review.review(text, {"27": json.dumps([A, B, [10]])})
        )
        proof = drive_review.review(text, {"14": good, "27": bad})["component_proof"]
        self.assertEqual(proof["sources"], ["14"])
        self.assertEqual(proof["flow"], [10, 11])
        self.assertEqual([edge["via"] for edge in proof["connections"]], ["shaft", "load"])

    def test_original_text_after_normalization(self):
        text = (
            connect("Blue drives Coral")
            .replace("Transmission.", "Lay out a keyed transmission.")
            .replace("Gear Coral has 24 teeth", "Put 24 teeth on Coral")
            .replace(
                "Face width equals shaft diameter",
                "Face width is 1 mm greater than the shaft diameter",
            )
        )
        v = drive_review.review(text)
        self.assertEqual(terms(v)["face"], "shaft+1")
        self.assertEqual(v["component_proof"]["driven"]["name_start"], text.index("Coral"))
        for s in v["sentences"]:
            self.assertEqual(text[s["start"] : s["end"]], s["quote"])

    def test_member_specific_dimensions_stay_scoped(self):
        text = connect("Blue is fixed to the input shaft. Coral drives the load")
        v = drive_review.review(text.replace(SHAFT, "Only the input shaft has diameter 14 mm"))
        self.assertNotIn("shaft", terms(v))
        self.assertNotIn("face", terms(v))

    def test_original_direct_reader_kept(self):
        self.assertEqual(
            drive_review.review(REQUEST), component_proposals.enumerate_review(REQUEST)
        )


class GeometryQuestions(unittest.TestCase):
    def test_explicit_choices_require_confirmation(self):
        for gap, expected in (
            ("0.04", ["per_side"]),
            ("0.08", ["total", "per_side"]),
            ("0.12", ["total"]),
        ):
            for choice in expected:
                session = drive_review.Session()
                v = session.start(fit(gap))
                self.assertEqual(v["open_fields"], ["gap", "backlash"])
                self.assertEqual(v["fit_check"]["feasible"], expected)
                self.assertEqual([a["convention"] for a in v["question"]["options"]], expected)
                final = session.reply(answer(v, choice))
                self.assertEqual(
                    terms(final)["gap"], v["fit_check"]["alternatives"][choice]["total_mm"]
                )
                self.assertEqual(final["confirmation"]["basis"], choice)
                self.assertEqual(terms(final)["backlash"], "gap+0.14")
                self.assertFalse(final["open_fields"] or final["approved"] or final["question"])
                self.assertNotIn("line", final)

    def test_infeasible_reply_consumes_token_even_after_client_mutation(self):
        s = drive_review.Session()
        v = s.start(fit("0.12"))
        v["fit_check"]["feasible"].append("per_side")
        v["question"]["options"].append(dict(convention="per_side", gap="0.24"))
        for value in ("per_side", "total"):
            with self.assertRaises(ValueError):
                s.reply(answer(v, value))

    def test_derived_limit_vetoes_a_nominally_valid_gap(self):
        v = drive_review.review(fit("0.08").replace("0.14 mm", "0.19 mm"))
        self.assertEqual(v["fit_check"]["feasible"], ["total"])
        rejected = v["fit_check"]["alternatives"]["per_side"]
        self.assertEqual(rejected["violations"], ["backlash upper bound"])
        self.assertIn("backlash", v["question"]["prompt"])
        self.assertIn("0.34", v["question"]["prompt"])
        self.assertNotIn("token", v["question"])
        self.assertEqual(v["fit_check"]["alternatives"]["total"]["dimensions_mm"]["bore"], "14.08")

    def test_no_feasible_basis(self):
        v = drive_review.Session().start(fit("0.21"))
        self.assertIsNone(v["question"])
        self.assertEqual(v["fit_check"]["feasible"], [])
        self.assertIn("Revise", v["warnings"][0]["reason"])
        self.assertEqual(v["open_fields"], ["gap", "backlash"])

    def test_sequential_ownership_then_fit(self):
        for count in ("28", "34"):
            s = drive_review.Session()
            v = s.start(TEXT.replace(FIT, "Fit gap 0.12 mm"))
            self.assertEqual(v["question"]["kind"], "ownership")
            fit_view = s.reply(answer(v, count))
            self.assertEqual(fit_view["question"]["kind"], "convention")
            self.assertEqual(fit_view["question"]["affected"], ["backlash"])
            self.assertNotIn("gap", terms(fit_view))
            done = s.reply(answer(fit_view, "total"))
            self.assertEqual(terms(done)["driver"], count)
            self.assertEqual(done["open_fields"], [])
            self.assertEqual(len({x["revision"] for x in (v, fit_view, done)}), 3)

    def test_no_false_verdict_on_incomplete_or_uncertain_design(self):
        for text in (
            fit("0.12").replace(SHAFT + ". ", ""),
            fit("0.12").replace(LINK, "Backlash equals twice the gap"),
            fit("0.12") + " Add a chamfer.",
            fit("0.12") + " Total clearance 0.11 mm.",
        ):
            with self.subTest(text):
                v = drive_review.review(text)
                self.assertNotIn("fit_check", v)
                self.assertNotIn("gap", terms(v))

    def test_proof_survives_reply(self):
        text = connect("Blue is keyed to the input shaft. Coral drives the load").replace(
            "Total clearance 0.08 mm", "Fit gap 0.12 mm"
        )
        s = drive_review.Session()
        v = s.start(text)
        v["component_proof"]["connections"].clear()
        result = s.reply(answer(v, "total"))
        self.assertEqual(len(result["component_proof"]["connections"]), 2)
        self.assertEqual(result["open_fields"], [])
