"""Fresh toy assemblies for reference resolution and independent omissions."""

import json
import unittest
from itertools import product

from formacad.fcl import conversation, partial
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design
from tests.test_fcl_conversation import COUNTS, FIXED, ROLES, SHAFT, TEXT, answer, rows, terms

MISSING = TEXT.replace(SHAFT + ". ", "").replace("Module 2 mm. ", "")
LABELS = "Gear P has 24 teeth. Gear R has 33 teeth"


class ReferenceTests(unittest.TestCase):
    def test_independent_count_and_owner_citations(self):
        for direction in (
            "R drives P",
            "Gear P is driven by gear R",
            "P takes power from R",
            "R is the input",
            "The output gear is P",
        ):
            text = FIXED.replace(ROLES, LABELS + ". " + direction)
            with self.subTest(direction):
                view = partial.review(text)
                self.assertEqual(view["open_fields"], [])
                self.assertEqual([vars(s) for s in segment(text)], view["sentences"])
                for key, number, index in (("driver", "33", 9), ("driven", "24", 8)):
                    row = rows(view)[key]
                    self.assertEqual((row["sentence"], row["suggestion"]), (index, number))
                    self.assertEqual(row["evidence"]["support"], [8, 9, 10])

    def test_ordinal_and_role_inverse(self):
        for label in (
            "The latter drives the former",
            "The second count is the input",
            "Make the first gear the follower",
            "The former is driven by the latter",
        ):
            with self.subTest(label):
                v = partial.review(FIXED.replace(ROLES, "Tooth counts are 26 and 30. " + label))
                self.assertEqual(terms(v)["driver"], "30")
                self.assertEqual(terms(v)["driven"], "26")
                self.assertEqual(rows(v)["driver"]["sentence"], 8)
                self.assertEqual(rows(v)["driver"]["evidence"]["support"], [8, 9])

    def test_no_role_from_size_or_mention_order(self):
        for count, index in (("24", 8), ("33", 9)):
            s = partial.Session()
            v = s.start(FIXED.replace(ROLES, LABELS))
            self.assertEqual(v["question"]["support"], [8, 9])
            self.assertNotIn("driver", terms(v))
            done = s.reply(answer(v, count))
            self.assertEqual(rows(done)["driver"]["sentence"], index)
            self.assertEqual(terms(done)["driver"], count)

    def test_alternate_component_is_not_a_free_pronoun(self):
        text = FIXED.replace(ROLES, "The output gear has 24 teeth. Its mate has 32 teeth")
        v = partial.review(text)
        self.assertEqual(terms(v)["driver"], "32")
        self.assertEqual(rows(v)["driver"]["evidence"]["support"], [8, 9])
        v = partial.review(text.replace(". Its mate", ". Key width 4 mm. Its mate"))
        self.assertNotIn("driver", terms(v))

    def test_ambiguity_is_local(self):
        for suffix in (
            "P drives R. R also drives P",
            "Gear L has 32 teeth. R drives P",
            "Gear P has 30 teeth",
            "R drives R",
            "L drives R",
            "P drives R. P is the output",
            "P drives R. Ignore gear P",
        ):
            with self.subTest(suffix):
                v = partial.review(FIXED.replace(ROLES, LABELS + ". " + suffix))
                self.assertTrue({"driver", "driven"} <= set(v["open_fields"]))
                self.assertTrue(v["unresolved_sentences"])
                self.assertEqual(terms(v)["face"], "shaft")
                self.assertFalse(v["approved"])

    def test_axis_and_member_agreement(self):
        for second in (
            "The output has the same shaft diameter",
            "Output shaft diameter matches",
            "The driven gear has the same shaft diameter as the driver",
        ):
            v = partial.review(TEXT.replace(SHAFT, "Input shaft diameter 14 mm. " + second))
            self.assertEqual(terms(v)["shaft"], "14")
            self.assertEqual(rows(v)["shaft"]["evidence"]["members"], dict(driver=3, driven=4))
            self.assertEqual(v["question"]["field"], "driver")
        for second in (
            "Input shaft diameter matches",
            "Output key width matches",
            "The output uses the same shaft diameter as the follower",
            "Output shaft diameter 15 mm",
        ):
            v = partial.review(FIXED.replace(SHAFT, "Input shaft diameter 14 mm. " + second))
            self.assertTrue({"shaft", "face"} <= set(v["open_fields"]))

    def test_differing_roles_and_model_votes_cannot_rebind(self):
        text = FIXED.replace(ROLES, LABELS + ". P drives R. The driver is R")
        v = partial.review(text, dict.fromkeys(("12", "14", "27"), "[]"))
        self.assertEqual(set(v["open_fields"]), {"driver", "driven"})
        with self.assertRaises(ValueError):
            partial.review(text, {"14": "[]"})

    def test_shared_axes(self):
        v = partial.review(FIXED.replace(SHAFT, "Fit the gears to 1.4 cm diameter shafts"))
        self.assertEqual(terms(v)["shaft"], "14")
        for qualifier in ("proposed", "input", "bearing"):
            out = partial.review(
                FIXED.replace(SHAFT, f"Fit the gears to {qualifier} 14 mm diameter shafts")
            )
            self.assertNotIn("shaft", terms(out))


class IndependentQuestions(unittest.TestCase):
    def test_follow_each_branch_and_preserve_every_previous_row(self):
        for count, basis in product(("34", "28"), ("total", "per_side")):
            session = partial.Session()
            view = session.start(MISSING)
            events = set()
            for field, affected, value in (
                ("driver", ["driven"], count),
                ("gap", ["backlash"], basis),
                ("module", ["key"], "2.00"),
                ("shaft", ["face"], "14"),
            ):
                q = view["question"]
                self.assertEqual((q["field"], q["affected"]), (field, affected))
                self.assertNotIn(field, terms(view))
                self.assertTrue(set(affected).isdisjoint(terms(view)))
                self.assertFalse(view["approved"])
                self.assertNotIn(q["token"], events)
                self.assertNotIn(view["revision"], events)
                events.update([q["token"], view["revision"]])
                before = rows(view)
                view = session.reply(answer(view, value))
                for k, r in before.items():
                    self.assertEqual(rows(view)[k], r)
            self.assertEqual(view["open_fields"], [])
            self.assertIsNone(view["question"])
            self.assertEqual(view["unresolved_sentences"], [])
            self.assertFalse(view["approved"])
            self.assertNotIn("line", view)
            for k, turn in (("module", 4), ("shaft", 5)):
                item = rows(view)[k]
                self.assertEqual((item["sentence"], item["turn"]), (0, turn))
                self.assertEqual(item["assignment"]["source"], "reply")
            self.assertEqual(terms(view)["face"], "shaft")
            self.assertEqual(terms(view)["key"], "module*2")
            self.assertEqual(Design("transmission", tuple(terms(view).items())).resolve()["key"], 4)

    def test_do_not_solicit_dependents(self):
        text = FIXED.replace(SHAFT + ". ", "")
        s = partial.Session()
        v = s.start(text)
        self.assertEqual(v["open_fields"], ["face", "shaft"])
        self.assertEqual(v["waiting"], [dict(field="face", source="shaft", sentence=6)])
        self.assertEqual(v["question"]["kind"], "measurement")
        self.assertEqual(v["question"]["field"], "shaft")
        v = s.reply(answer(v, "15"))
        self.assertEqual(rows(v)["face"]["resolved_mm"], "15")
        self.assertFalse(v["waiting"])

    def test_still_ask_when_ownership_is_separately_blocked(self):
        text = FIXED.replace(ROLES, LABELS + ". P drives P").replace(SHAFT + ". ", "")
        s = partial.Session()
        v = s.start(text)
        self.assertEqual(v["question"]["field"], "shaft")
        v = s.reply(answer(v, "15"))
        self.assertEqual(v["open_fields"], ["driver", "driven"])
        self.assertTrue(v["warnings"])
        self.assertFalse(v["approved"] or v["question"])

    def test_impossible_combinations_or_unsupported_edits(self):
        for text in (MISSING.replace("0.008 cm", "0.12 mm"), MISSING + " Add a fillet."):
            self.assertFalse(partial.Session().start(text)["question"])
        self.assertFalse(partial.review("Transmission.")["question"])

    def test_unqualified_relationship_not_invented(self):
        v = partial.review(TEXT.replace(COUNTS, ROLES).replace("total clearance", "clearance"))
        self.assertIn("backlash", v["open_fields"])
        self.assertTrue(v["warnings"])

    def test_tampering_invalidates_the_token(self):
        text = FIXED.replace(SHAFT + ". ", "")
        for change in (
            dict(value="12"),
            dict(value="14 mm"),
            dict(value="-14"),
            dict(value="16.01"),
            dict(value="00000000001"),
            dict(value="14e0"),
            dict(value="module"),
            dict(unit="mm"),
            dict(field="face"),
            dict(token="bad"),
            dict(revision="bad"),
            dict(value=14),
        ):
            with self.subTest(change):
                s = partial.Session()
                valid = answer(s.start(text), "14")
                with self.assertRaises(ValueError):
                    s.reply(valid | change)
                with self.assertRaises(ValueError):
                    s.reply(valid)

    def test_untrusted_views_and_stream(self):
        text = FIXED.replace(SHAFT + ". ", "")
        v = partial.review(text)
        self.assertNotIn("token", v["question"])
        s = partial.Session()
        v = s.start(text)
        reply = answer(v, "14")
        v["fields"].clear()
        v["question"]["field"] = "face"
        v["sentences"][0]["quote"] = "Test"
        done = s.reply(reply)
        self.assertEqual(len(rows(done)), 8)
        self.assertEqual(done["sentences"][0]["quote"], "Transmission")
        stream = list(
            partial.run(
                [json.dumps(dict(text=text)), '{"field": "x", "field":"y"}', json.dumps(reply)]
            )
        )
        self.assertEqual(stream[1:], [dict(status="hold", approved=False)] * 2)

    def test_other_families_unchanged(self):
        text = "Plate. Width 44 mm."
        self.assertEqual(partial.review(text), conversation.review(text))


class Counterevidence(unittest.TestCase):
    def test_detached_member_qualifier(self):
        for clause in ("This applies to just one", "For just one of them", "Output only"):
            v = partial.review(FIXED.replace(SHAFT, SHAFT + ". " + clause))
            self.assertTrue({"shaft", "face"} <= set(v["open_fields"]))
            self.assertTrue(v["warnings"])

    def test_detached_reversal(self):
        for clause in ("That direction is backwards", "The direction is the opposite"):
            v = partial.review(FIXED.replace(ROLES, LABELS + ". P drives R. " + clause))
            self.assertTrue({"driver", "driven"} <= set(v["open_fields"]))
            self.assertTrue(v["warnings"])

    def test_infeasible_and_feasible_last_root(self):
        text = FIXED.replace("Module 2 mm. ", "").replace(SHAFT, "Shaft diameter 12 mm")
        impossible = text.replace("twice the module", "equals the module plus 2.5 mm")
        v = partial.Session().start(impossible)
        self.assertIsNone(v["question"])
        self.assertTrue(v["warnings"])
        v = partial.Session().start(text)
        self.assertEqual(v["range_mm"], ["1.75", "1.8"])
        self.assertEqual(v["question"]["field"], "module")

    def test_cutting_teeth_is_not_a_count(self):
        v = partial.review(TEXT.replace("Module 2 mm", "Cut the teeth to a 2 mm module"))
        self.assertEqual(v["question"]["field"], "driver")
