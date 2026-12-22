"""Aggregate-only scoring on illustrative fixtures."""

import json
import unittest

from formacad.eval import fcl_scope_review
from tests.test_fcl_metric_review import BARE
from tests.test_fcl_scope_review import KNOWN, MULTI
from tests.test_fcl_targeted import FIT, RECORD, TEXT


class Score(unittest.TestCase):
    def test_exact_and_reordered_and_refused(self):
        rows = [FIT | {"text": x} for x in (BARE, MULTI)]
        rows += [
            RECORD["row"] | {"text": KNOWN},
            dict(text=TEXT + " Add a shaft.", group="inventory"),
        ]
        result = fcl_scope_review.score(map(json.dumps, rows))
        current = result["0.38"]
        self.assertEqual(current["held"], 1)
        self.assertEqual((current["requests"], current["paths"]), (3, 10))
        self.assertEqual((current["complete"], current["exact"]), (3, 10), current)
        self.assertEqual(current["multiple"], 2)
        self.assertEqual(current["reverse_exact"], 8)
        self.assertEqual(current["revise_held"], 6)
        self.assertEqual(current["different_fits_held"], 3)
        self.assertEqual(current["independent_replies"], 22)
        self.assertEqual(current["new_dimension"], 10)
        self.assertEqual(current["preserved"], current["original_dimensions"])
        self.assertEqual(current["terms_preserved"], 60)
        self.assertFalse(current["wrong_fields"] or current["premature"] or current["changed"])
        self.assertGreaterEqual(current["gains"], 1)
        self.assertEqual(result["0.37"]["held"], 1)

    def test_missing_source_and_duplicate_input(self):
        bad = FIT | {"text": BARE, "refs": FIT["refs"] | dict(face=3, shaft=7)}
        counts, receipts = fcl_scope_review.evaluate(bad)
        self.assertFalse(counts["0.38"]["complete"])
        self.assertEqual(receipts["0.38"], [None] * 4)
        control = json.dumps(dict(text=TEXT + " Add a shaft.", group="inventory"))
        with self.assertRaises(ValueError):
            fcl_scope_review.score([control, control])

    def test_ownership_reference_independent_of_reader(self):
        row = RECORD["row"] | {"text": KNOWN, "fit_surface": "shaft_to_bore"}
        stats, _ = fcl_scope_review.evaluate(row)
        self.assertEqual(stats["0.37"]["premature"], 4)
        self.assertEqual(stats["0.38"]["premature"], 0)
        self.assertEqual(stats["0.38"]["complete"], 1)
        altered, _ = fcl_scope_review.evaluate(row | {"fit_surface": "key_to_keyway"})
        self.assertEqual(altered["0.38"]["complete"], 0)
