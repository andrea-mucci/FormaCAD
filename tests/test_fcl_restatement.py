import json
import unittest

from formacad.eval import fcl_restatement
from formacad.fcl import restatement
from tests.test_fcl_relation_review import PAIR, REQUEST
from tests.test_fcl_relation_scoring import ROW

SCOPE = "For this workbench I need a keyed transmission."
OTHER = "The gears work in a mesh between Blue and Coral."
TEXT = PAIR.replace("Transmission.", SCOPE) + OTHER


class RestatementTests(unittest.TestCase):
    def test_exact_quote_only_and_no_role_assignment(self):
        for text, kind, citation in (
            (TEXT, "scope", 1),
            (PAIR + OTHER, "relationship", 10),
            (
                PAIR.replace("Gear Coral has 24 teeth", "Mark Coral down for 24 teeth"),
                "declaration",
                8,
            ),
        ):
            with self.subTest(kind):
                hint = restatement.guide(text, two_gears=True)
                self.assertEqual(hint["kind"], kind)
                self.assertEqual(hint["action"], "revise_request")
                self.assertFalse(hint["approved"])
                self.assertTrue({"token", "options", "fields", "line"}.isdisjoint(hint))
                span = hint["clause"]
                self.assertEqual(span["index"], citation)
                self.assertEqual(text[span["start"] : span["end"]], span["quote"])

    def test_existing_question_takes_priority(self):
        self.assertIsNone(restatement.guide(TEXT))
        for request in (REQUEST, PAIR, PAIR + "Blue and Coral must engage directly."):
            self.assertIsNone(restatement.guide(request, two_gears=True))

    def test_writer_assistance_is_separate_and_stops_before_dimensions(self):
        row = ROW | dict(text=TEXT, relation=10)
        control = dict(text=TEXT + " Include another stage.", group="stage")
        result = fcl_restatement.score(map(json.dumps, [row, control]))
        self.assertEqual(result["requests"], 1)
        self.assertEqual(result["controls"], 1)
        self.assertEqual(result["baseline"], 0)
        self.assertEqual(result["complete"], 1)
        self.assertEqual(result["rewrites"], 2)
        self.assertEqual(result["reply_paths"], 2)
        bad = row | dict(refs=row["refs"] | dict(face=1))
        self.assertEqual(fcl_restatement._attempt(bad)["failed"], 1)

    def test_compare_recomputes_and_restricts_the_textual_change(self):
        revised = TEXT.replace(SCOPE, "Transmission.")
        result = restatement.compare(TEXT, revised, two_gears=True)
        self.assertFalse(result["approved"])
        self.assertTrue(result["requires_manual_review"])
        self.assertFalse(result["blocked_fields"])
        self.assertEqual(result["original_clause"]["index"], 1)
        self.assertEqual(result["revised_clause"]["quote"], "Transmission")
        self.assertEqual(result["preview"]["revision"], result["revised_revision"])
        for bad in (
            TEXT,
            revised.replace("14 mm", "16 mm"),
            revised + " Extra gear.",
            revised.replace("Blue", "Red"),
        ):
            with self.assertRaises(ValueError):
                restatement.compare(TEXT, bad, two_gears=True)
        with self.assertRaises(ValueError):
            restatement.compare(TEXT, revised)

    def test_no_preview_after_a_lost_term_or_reassigned_citation(self):
        from unittest.mock import patch
        from formacad.fcl import mesh_review

        revised = TEXT.replace(SCOPE, "Transmission.")
        original = mesh_review.review(TEXT, two_gears=True)
        after = mesh_review.review(revised, two_gears=True)
        edited = [f for f in after["fields"] if "suggestion" in f]
        del edited[0]["suggestion"]
        edited[1]["sentence"] = 0
        with patch.object(mesh_review, "review", side_effect=[original, after]):
            diff = restatement.compare(TEXT, revised, two_gears=True)
        self.assertIsNone(diff["preview"])
        self.assertFalse(diff["approved"])
        self.assertTrue({r["field"] for r in edited[:2]} <= set(diff["blocked_fields"]))
