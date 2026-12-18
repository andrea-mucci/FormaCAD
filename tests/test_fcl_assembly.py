"""Public mechanical examples. All interpreter replies here are synthetic stubs."""

import json
import unittest

from formacad.fcl import assembly_review as reader
from formacad.fcl.geometry import inspect_design
from formacad.fcl.spec import Design

BASE = (
    "Transmission. Module 2 mm. Shaft diameter 14 mm. Key width twice the module. "
    "Total clearance 0.1 mm. Backlash double the fit clearance. "
    "Face width equals shaft diameter. "
)
OPEN = BASE + "The gears have 28 and 34 teeth."
CLOSED = BASE + "The driven wheel has 34 teeth and the driver has 28 teeth."


def values(view):
    return {f["field"]: f["suggestion"] for f in view["fields"] if "suggestion" in f}


def answer(view, value):
    return dict(
        token=view["question"]["token"], revision=view["revision"], field="driver", value=value
    )


def unanimous(*rows):
    return dict.fromkeys(("27", "12", "14"), json.dumps(list(rows)))


class MechanicalReading(unittest.TestCase):
    def test_explicit_role_precedes_size(self):
        for clause in (
            "Driver 34 teeth and output 28 teeth.",
            "The output and input have 28 and 34 teeth respectively.",
            "The driver has 34 teeth and the driven wheel carries 28 teeth.",
            "Use a 34-tooth driver and a 28-tooth driven gear.",
        ):
            with self.subTest(clause=clause):
                view = reader.review(BASE + clause)
                self.assertEqual(view["open_fields"], [])
                self.assertFalse(
                    view["question"] or view["approved"] or view["unresolved_sentences"]
                )
                self.assertEqual(values(view)["driver"], "34")
                self.assertEqual(values(view)["driven"], "28")
                self.assertEqual(values(view)["backlash"], "gap*2")
                self.assertEqual(values(view)["key"], "module*2")

    def test_count_is_not_length_speed_or_range(self):
        for clause in (
            "Driver and driven have 20mm diameter and 30 teeth respectively.",
            "One gear has 20 or 30 teeth, other unknown.",
            "The driver and driven run at 20 and 30 rpm respectively, with involute teeth.",
            "The driver and driven run at 20 and 30 rpm, tooth counts unknown.",
            "The pair has between 20 and 30 teeth.",
            "There are 20 to 30 teeth.",
            "Driver 20 teeth, output 30 teeth. Swap the counts.",
        ):
            with self.subTest(clause=clause):
                v = reader.review(BASE + clause)
                self.assertIsNone(v["question"])
                self.assertFalse({"driver", "driven"} & values(v).keys())

    def test_mixed_or_prohibited_counts_cannot_be_confirmed(self):
        for clause in (
            "The driver and driven require 28 teeth and 34 bolts respectively",
            "The gears have 28 teeth and 34 bolts",
            "The gears have 28 teeth and weigh 34 kg",
            "Use 28 bolts and 34 teeth",
            "Driver and driven cannot have 28 and 34 teeth respectively",
            "The gears cannot have 28 and 34 teeth",
            "Do not use the unassigned gears with 28 and 34 teeth",
            "The old gears had 28 and 34 teeth",
        ):
            with self.subTest(clause=clause):
                votes = unanimous(["driver", 8, clause, "driver", "", ""])
                for outputs in (None, votes):
                    view = reader.review(BASE + clause + ".", outputs)
                    self.assertIsNone(view["question"])
                    self.assertFalse({"driver", "driven"} & values(view).keys())
                    self.assertIn(8, view["unresolved_sentences"])

    def test_later_owner_override(self):
        for text, key in (
            ("Fit an input shaft of 14 mm.", "shaft"),
            ("Use the idler key width 4 mm.", "key"),
            ("The housing has a face width of 14 mm.", "face"),
            ("The key width is for the spare.", "key"),
            ("Shaft is 14 mm square.", "shaft"),
            ("The output gear face width is 14 mm.", "face"),
            ("Use 0.1 mm per side for the fit gap.", "gap"),
            ("The bearing clearance is 0.1 mm.", "gap"),
            ("The keyway width is 4 mm.", "key"),
        ):
            with self.subTest(text=text):
                out = reader.review(CLOSED + " " + text)
                self.assertNotIn(key, values(out))
                self.assertTrue(out["unresolved_sentences"])
                self.assertFalse(out["question"])

    def test_owner_veto_dominates_model_and_hides_links(self):
        clause = "The auxiliary shaft diameter is 14 mm"
        out = reader.review(
            CLOSED.replace("Shaft diameter 14 mm", clause),
            unanimous(["shaft", 3, "shaft diameter is 14 mm", "shaft diameter", "", ""]),
        )
        self.assertNotIn("shaft", values(out))
        self.assertNotIn("face", values(out))
        self.assertFalse(out["question"])

    def test_missing_source_and_gap_convention(self):
        for clause in ("Backlash twice that value", "Backlash twice a measurement"):
            view = reader.review(CLOSED.replace("Backlash double the fit clearance", clause))
            self.assertNotIn("backlash", values(view))
        view = reader.review(CLOSED.replace("Total clearance", "Gap"))
        self.assertFalse({"gap", "backlash"} & values(view).keys())

    def test_nominal_envelope(self):
        bad = reader.review(OPEN.replace("34", "58"))
        self.assertFalse(bad["question"])
        self.assertTrue(bad["unresolved_sentences"])
        other = reader.review(OPEN.replace("14 mm", "12 mm"))
        self.assertFalse(other["question"])

    def test_no_unchecked_model_input(self):
        for inputs in (
            {},
            {"12": "[]"},
            unanimous() | {"14": False},
            unanimous() | {"14": " " * 16385},
        ):
            with self.assertRaises(ValueError):
                reader.review(OPEN, inputs)

    def test_correlated_counts_remain_unordered(self):
        votes = unanimous(
            ["driver", 8, "gears have 28", "gears", "", ""],
            ["driven", 8, "34 teeth", "teeth", "", ""],
        )
        for request in (
            OPEN,
            BASE + "One gear has 28 teeth and the other gear has 34 teeth.",
            BASE + "Input and output have 28 and 34 teeth.",
        ):
            out = reader.review(request, votes)
            self.assertEqual(out["open_fields"], ["driver", "driven"])
            self.assertEqual(out["question"]["kind"], "ownership")
            self.assertEqual(out["unresolved_sentences"], [8])
            self.assertNotIn("token", out["question"])

    def test_tied_unknowns_and_conflicts(self):
        for text in (
            OPEN + " Driver 28 teeth.",
            OPEN + " Tooth counts 23 and 29.",
            OPEN + " The key is disputed.",
            OPEN.replace("Module 2 mm.", ""),
        ):
            out = reader.review(text)
            self.assertFalse(out["question"])
            self.assertFalse({"driver", "driven"} & values(out).keys())

    def test_two_replies_change_ratio_not_centres(self):
        designs = []
        for a, b in (("28", "34"), ("34", "28")):
            session = reader.Session()
            before = session.start(OPEN)
            req = answer(before, a)
            before["question"]["options"].clear()
            view = session.reply(req)
            self.assertEqual(view["open_fields"], [])
            self.assertFalse(view["approved"] or view["question"] or view["unresolved_sentences"])
            self.assertNotEqual(view["revision"], before["revision"])
            self.assertEqual(values(view), values(before) | dict(driver=a, driven=b))
            self.assertTrue(
                all(f["turn"] == 2 and f["sentence"] == 8 for f in view["confirmations"])
            )
            designs.append(
                inspect_design(Design("transmission", tuple(values(view).items())))["derived"]
            )
            with self.assertRaises(ValueError):
                session.reply(req)
        self.assertEqual(designs[0]["centre_distance"], designs[1]["centre_distance"])
        self.assertNotEqual(
            designs[0]["output_per_input_turn"], designs[1]["output_per_input_turn"]
        )

    def test_consume_on_failed_or_superseded_reply(self):
        for change in (
            dict(value="30"),
            dict(value=28),
            dict(field="driven"),
            dict(extra=True),
            dict(revision="old"),
            dict(token="other"),
        ):
            session = reader.Session()
            ok = answer(session.start(OPEN), "28")
            for reply in (ok | change, ok):
                with self.assertRaises(ValueError):
                    session.reply(reply)
        session = reader.Session()
        ok = answer(session.start(OPEN), "28")
        session.start(CLOSED)
        with self.assertRaises(ValueError):
            session.reply(ok)

    def test_staged_reading(self):
        for text in (CLOSED, OPEN):
            v, reads = reader.staged(text, lambda k: self.fail(k))
            self.assertEqual(v, reader.review(text))
            self.assertEqual(reads, ())
        seen = []
        v, reads = reader.staged(
            "Transmission. Input shaft 14 mm.", lambda k: seen.append(k) or "[]"
        )
        self.assertEqual(list(reads), seen)
        self.assertEqual(reads, ("27", "12", "14"))
        self.assertFalse(v["approved"])

    def test_interactive_and_bad_json(self):
        out = list(reader.run([json.dumps(dict(text=OPEN)), '{"text":"x","text":"z"}', "{}"]))
        self.assertIn("token", out[0]["question"])
        self.assertEqual(out[1:], [dict(status="hold", approved=False)] * 2)

    def test_explicit_shared_fit(self):
        for phrase in (
            "Bores and keyways get 0.1 mm total clearance",
            "The total clearance for bores and keyways is 0.1 mm",
            "Total fit clearance 0.1 mm across bores and keyways",
            "Diametral running clearance 0.1 mm",
        ):
            with self.subTest(phrase=phrase):
                result = reader.review(CLOSED.replace("Total clearance 0.1 mm", phrase))
                self.assertEqual(values(result)["gap"], "0.1")
                self.assertEqual(values(result)["backlash"], "gap*2")
                self.assertFalse(result["unresolved_sentences"])

    def test_assignment_cannot_decide_fit(self):
        text = OPEN.replace("Total clearance 0.1 mm", "Fit gap 0.1 mm").replace(
            "Backlash double the fit clearance", "Backlash 0.24 mm"
        )
        session = reader.Session()
        before = session.start(text)
        self.assertEqual(before["question"]["kind"], "ownership")
        self.assertIn("gap", before["open_fields"])
        after = session.reply(answer(before, "34"))
        self.assertEqual(values(after)["driver"], "34")
        self.assertEqual(after["open_fields"], ["gap"])
        self.assertEqual(after["unresolved_sentences"], [5])
        self.assertFalse(after["approved"])

    def test_separate_assembly_veto(self):
        clause = "The shaft diameter 14 mm belongs to a separate unit"
        result = reader.review(
            CLOSED.replace("Shaft diameter 14 mm", clause),
            unanimous(["shaft", 3, "shaft diameter 14 mm", "shaft diameter", "", ""]),
        )
        self.assertNotIn("shaft", values(result))
        self.assertNotIn("face", values(result))

    def test_shared_clause_labels_and_arithmetic(self):
        result = reader.review(
            "Transmission. Use a 30-tooth driven wheel and a 22-tooth driver. "
            "Use a 2 mm module with shafts 13 mm in diameter. "
            "Make both gear faces 14 mm wide. Fit 3.5 mm wide keys. "
            "Total diametral running gap 0.11 mm. Backlash double the fit gap."
        )
        self.assertEqual(
            values(result),
            dict(
                module="2",
                driver="22",
                driven="30",
                face="14",
                shaft="13",
                key="3.5",
                gap="0.11",
                backlash="gap*2",
            ),
        )
        self.assertFalse(result["unresolved_sentences"])

    def test_feature_dimension_and_fit_location_are_distinct(self):
        for clause in (
            "The total clearance for each bore diameter and each keyway width is 0.1 mm",
            "Use 0.1 mm total clearance across the bore diameters and keyway widths",
            "Common diametral fit on the bores and keyways 0.1 mm",
        ):
            view = reader.review(CLOSED.replace("Total clearance 0.1 mm", clause))
            with self.subTest(clause=clause):
                self.assertEqual(values(view).get("gap"), "0.1")
                self.assertEqual(values(view).get("key"), "module*2")
                self.assertEqual(view["open_fields"], [])
        unsafe = "Transmission. Keyway width 3.2 mm. Total fit clearance 0.12 mm."
        self.assertNotIn("key", values(reader.review(unsafe)))

    def test_hub_face_belongs_to_spindle_only(self):
        for clause, value in (
            ("Hub face 34 mm", "34"),
            ("Hub face width equals shaft diameter", "shaft"),
        ):
            with self.subTest(clause=clause):
                spindle = reader.review(f"Spindle. Shaft diameter 28 mm. {clause}.")
                self.assertEqual(values(spindle)["face"], value)
                for family in ("Transmission", "Gears"):
                    self.assertNotIn("face", values(reader.review(f"{family}. {clause}.")))
        blocked = reader.review("Spindle. Hub face 34 mm. Bearing face 28 mm.")
        self.assertNotIn("face", values(blocked))

    def test_bearing_face_is_not_gear_face(self):
        for clause in (
            "Bearing face width 14 mm",
            "Face width on the hub is 14 mm",
            "The face width on the bearing is 14 mm",
            "The journal face is 14 mm wide",
            "The retaining clip face is 14 mm wide",
        ):
            with self.subTest(clause=clause):
                text = CLOSED.replace("Face width equals shaft diameter", clause)
                view = reader.review(text, unanimous(["face", 7, clause, "face", "", ""]))
                self.assertNotIn("face", values(view))
                self.assertTrue(view["unresolved_sentences"])
