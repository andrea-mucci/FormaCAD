"""Public toy examples. No inference during tests."""

import json
import unittest

from formacad.fcl import component_proposals as components
from formacad.fcl import partial
from formacad.fcl.ground import segment
from tests.test_fcl_conversation import FIXED, ROLES, SHAFT, answer, rows, terms

GEARS = "Gear Coral has 24 teeth. Gear Blue has 33 teeth"
REQUEST = FIXED.replace(ROLES, GEARS + ". Blue drives Coral")
A = ["Blue", "33", 9]
B = ["Coral", "24", 8]
CANDIDATE = json.dumps([A, B, [10]])


class ComponentReviewTests(unittest.TestCase):
    def test_build_prompt_locally(self):
        p = components.payload(REQUEST)
        self.assertEqual(p["temperature"], 0)
        self.assertEqual(len(p["messages"]), 2)
        self.assertEqual(
            p["messages"][1]["content"],
            "\n".join(f"[{s.index}] {s.quote}" for s in segment(REQUEST)),
        )
        self.assertEqual(set(p["messages"][1]), {"role", "content"})
        self.assertIn("member ::=", p["grammar"])

    def test_independent_direction_and_counts(self):
        for frame in (
            "Blue drives Coral",
            "Gear Coral is driven by Gear Blue",
            "Power flows from Blue to Coral",
            "Coral receives torque from Blue",
            "Blue transmits power to Coral",
            "Coral is the output and Blue is the driver",
        ):
            with self.subTest(frame):
                text = REQUEST.replace("Blue drives Coral", frame)
                view = components.review(text, {"27": CANDIDATE})
                proof = view["component_proof"]
                self.assertEqual(proof["sources"], ["27"])
                self.assertEqual(proof["flow"], [10])
                self.assertFalse(view["approved"])
                self.assertNotIn("line", view)
                self.assertEqual(view["open_fields"], [])
                self.assertEqual(view["sentences"], [vars(s) for s in segment(text)])
                self.assertEqual(terms(view), terms(components.enumerate_review(text)))
                self.assertEqual(terms(view)["face"], "shaft")
                for role, (name, count, source) in zip(("driver", "driven"), (A, B), strict=True):
                    self.assertEqual(terms(view)[role], count)
                    self.assertEqual(rows(view)[role]["sentence"], source)
                    info = proof[role]
                    self.assertTrue(text.startswith(name, info["name_start"]))
                    self.assertTrue(text.startswith(count, info["count_start"]))

    def test_order_and_votes_cannot_override_flow(self):
        text = REQUEST.replace("Blue drives Coral", "Coral drives Blue")
        bad = {"27": CANDIDATE, "14": CANDIDATE}
        self.assertEqual(components.review(text, bad), partial.review(text))
        correct = json.dumps([B, A, [10]])
        v = components.review(text, bad | {"12": correct})
        self.assertEqual(v["component_proof"]["sources"], ["12"])
        self.assertEqual(terms(v)["driver"], "24")
        self.assertEqual(terms(v)["driven"], "33")

    def test_two_role_sentences_and_combined_count(self):
        text = REQUEST.replace("Blue drives Coral", "Blue is the input. The output is Coral")
        view = components.review(text, {"14": json.dumps([A, B, [11, 10]])})
        self.assertEqual(view["component_proof"]["flow"], [10, 11])
        text = REQUEST.replace("teeth. Gear Blue", "teeth and Gear Blue")
        self.assertEqual(components.enumerate_review(text)["component_proof"]["flow"], [9])

    def test_no_proof_for_uncertain_or_unrelated_edge(self):
        for frame in (
            "Coral drives Blue",
            "Blue might drive Coral",
            "Blue does not drive Coral",
            "Blue meshes with Coral",
            "Coral is driven by Green",
            "Blue drives Blue",
            "Normally Blue drives Coral",
            "If loaded Blue drives Coral",
            "Blue drives Coral?",
            "Blue drives Coral. Exchange them",
            "Blue drives Coral. Ignore the previous sentence",
            "Blue drives Coral. Reverse the order",
            "Blue drives Coral. Coral powers Blue",
            "Blue drives Coral. Gear Green has 42 teeth",
            "Blue drives Coral. The input is Coral",
        ):
            with self.subTest(frame):
                text = REQUEST.replace("Blue drives Coral", frame)
                v = components.review(text, {"14": CANDIDATE})
                self.assertNotIn("component_proof", v)
                self.assertTrue({"driver", "driven"}.isdisjoint(terms(v)))

    def test_ungrounded_packets_never_change_prior(self):
        old = partial.review(REQUEST)
        for data in (
            [B, A, [10]],
            [A, B, [9]],
            [A, B, [10, 10]],
            [A, B, [11]],
            [["Blue", "24", 8], B, [10]],
            [["Blu", "33", 9], B, [10]],
            [["Blue", "33", True], B, [10]],
            [A, B, [True]],
            [A, ["Coral", 24, 8], [10]],
            [A, ["Coral", "024", 8], [10]],
            [A, B, [10], "override"],
            [],
            {},
            None,
        ):
            self.assertEqual(components.review(REQUEST, {"27": json.dumps(data)}), old)
        for raw in ("", "}" * 8000, "{" * 900, CANDIDATE + "[]"):
            self.assertEqual(components.review(REQUEST, {"12": raw}), old)
        for candidates in ({"14": None}, {"9": CANDIDATE}, []):
            with self.assertRaises(ValueError):
                components.review(REQUEST, candidates)

    def test_preserve_missing_inputs_and_bind_proof_across_replies(self):
        text = REQUEST.replace(SHAFT + ". ", "")
        packet = json.dumps([["Blue", "33", 8], ["Coral", "24", 7], [9]])
        session = components.Session()
        before = session.start(text, {"12": packet})
        self.assertEqual(before["question"]["field"], "shaft")
        self.assertNotIn("face", terms(before))
        before["component_proof"]["flow"].clear()
        reply = answer(before, "14")
        after = session.reply(reply)
        self.assertEqual(after["component_proof"]["flow"], [9])
        self.assertEqual(terms(after)["face"], "shaft")
        self.assertEqual(after["open_fields"], [])
        with self.assertRaises(ValueError):
            session.reply(reply)

    def test_default_and_ablation(self):
        self.assertEqual(components.review(REQUEST), partial.review(REQUEST))
        self.assertEqual(components.enumerate_review(FIXED), partial.review(FIXED))
        s = components.Session()
        self.assertEqual(s.start(REQUEST, local=True)["component_proof"]["sources"], ["rules"])
        with self.assertRaises(ValueError):
            s.start(REQUEST, {"12": CANDIDATE}, local=True)


class RequestFrameTests(unittest.TestCase):
    def test_request_modality_is_separate_from_arguments(self):
        for line in (
            "Specify wheel Coral with 24 teeth",
            "Please give Coral a total of 24 teeth",
            "Cut 24 teeth on Coral",
            "The gear Coral must have 24 teeth",
            "I want Coral to have exactly 24 teeth",
        ):
            with self.subTest(line):
                text = REQUEST.replace("Gear Coral has 24 teeth", line)
                view = components.review(text, {"27": CANDIDATE})
                self.assertEqual(view["component_proof"]["driven"]["count"], "24")
                self.assertEqual(terms(view), terms(components.enumerate_review(text)))

    def test_preserve_math_units_and_original_positions(self):
        text = (
            REQUEST.replace("Transmission.", "Design a two-gear transmission.")
            .replace(SHAFT, "Specify a shaft diameter of 1.4 cm")
            .replace("Key width twice the module", "Keep the key width equal to twice the module")
        )
        text = text.replace("Total clearance 0.08 mm", "Allow 0.008 cm of total clearance")
        view = components.review(text, {"14": CANDIDATE})
        self.assertIn("component_proof", view)
        self.assertEqual(terms(view)["key"], "module*2")
        self.assertEqual(terms(view)["shaft"], "14")
        self.assertEqual(terms(view)["gap"], "0.08")
        self.assertEqual(view["sentences"], [vars(s) for s in segment(text)])
        self.assertEqual(rows(view)["shaft"]["sentence"], 3)

    def test_do_not_strip_qualifiers_or_invent_operators(self):
        for term in (
            "Use the input shaft diameter 14 mm",
            "Set the shaft diameter to 14 MM",
            "Use a shaft diameter of at least 14 mm",
            "Do not give both shafts a diameter of 14 mm",
            "Shaft diameter key width",
        ):
            self.assertEqual(components._shared_clause(term), term)
        for fragment in ("Do not use", "Only if needed give", "Optionally use"):
            text = REQUEST.replace("Gear Coral has", fragment + " gear Coral with")
            self.assertNotIn("component_proof", components.review(text, {"14": CANDIDATE}))

    def test_passive_and_recipient_relationships(self):
        for link in (
            "Have Coral powered by Blue",
            "Torque reaches Coral from Blue",
            "Power is supplied to Coral by Blue",
        ):
            text = REQUEST.replace("Blue drives Coral", link)
            self.assertEqual(
                components.enumerate_review(text)["component_proof"]["driver"]["component"], "Blue"
            )
            self.assertNotIn(
                "component_proof", components.review(text, {"27": json.dumps([B, A, [10]])})
            )
