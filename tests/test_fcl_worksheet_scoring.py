"""Aggregate comparisons and controlled restoration use only public fixtures."""

import json
import unittest

from formacad.eval import fcl_worksheet_review as scoring
from tests.test_fcl_targeted import RECORD
from tests.test_fcl_worksheet_review import PAIR, BORE, DIAMETER

CASE = RECORD["row"] | dict(text=PAIR.replace(BORE, DIAMETER), fit_surface="shaft_to_bore")


class Scoring(unittest.TestCase):
    def test_paired_coverage_and_partial_controls(self):
        control = dict(text=CASE["text"] + " Also fit a pinion.", group="inventory")
        a, b = scoring.score(map(json.dumps, [CASE, control])).values()
        self.assertEqual((a["complete"], b["complete"], b["gains"]), (0, 1, 1))
        self.assertEqual((a["held"], b["held"]), (1, 1))
        self.assertEqual(b["exact"], 2)
        self.assertEqual(b["cited"], 6)
        self.assertEqual(b["reverse_exact"], 2)
        self.assertEqual(b["refusals_held"], 4)
        self.assertEqual(b["changes_rejected"], 4)
        self.assertEqual(b["continued_after_refusal"], 6)
        self.assertFalse(b["failures"] or b["premature"] or b["premature_geometry"])
        self.assertNotIn("restored", b)

    def test_source_disagreement_cannot_get_credit(self):
        counts, receipts = scoring.evaluate(CASE | dict(fit_surface="key_to_keyway"))
        self.assertEqual(counts["0.40"]["failures"], 1)
        self.assertEqual(receipts["0.40"], [None, None])

    def test_edit_restoration_is_not_a_completion(self):
        report = scoring.probe_edits(CASE)
        self.assertEqual(report["located_both"], 1)
        self.assertEqual(report["held_after_one_edit"], 2)
        self.assertEqual(report["restored"], 2)
        self.assertNotIn("complete", report)

    def test_duplicate_rows_or_keys_fail(self):
        line = json.dumps(dict(text=CASE["text"] + " Keep it dry.", group="control"))
        for records in ([], [line, line], ['{"text":"X","text":"Y","group":"x"}']):
            with self.assertRaises(ValueError):
                scoring.score(records)
