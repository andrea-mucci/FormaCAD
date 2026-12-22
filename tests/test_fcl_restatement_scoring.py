"""Exercise the public aggregate benchmark on public requests only."""

import json
import unittest

from formacad.eval import fcl_restatement_review as score
from tests.test_fcl_metric_review import BARE
from tests.test_fcl_restatement_review import COMBINED, HEADING, SCOPE, TITLE
from tests.test_fcl_scope_review import KNOWN
from tests.test_fcl_targeted import FIT, RECORD


class Scoring(unittest.TestCase):
    def test_branches_and_declines(self):
        rows = [RECORD["row"] | dict(text=t) for t in (KNOWN, HEADING, COMBINED)]
        rows += [
            FIT | dict(text=BARE.replace(SCOPE, TITLE)),
            dict(text=COMBINED + " Add an idler.", group="inventory"),
        ]
        old, new = score.score(map(json.dumps, rows)).values()
        self.assertEqual((old["complete"], old["held"]), (1, 1))
        self.assertEqual((new["requests"], new["complete"], new["held"]), (4, 4, 1))
        self.assertEqual((new["one_complete"], new["multi_complete"]), (2, 1))
        self.assertEqual(new["exact"], 10)
        self.assertEqual(new["reverse_exact"], 6)
        self.assertEqual(new["changes_rejected"], 6)
        self.assertEqual(new["refusals_held"], 6)
        self.assertEqual(new["questions"], 52)
        self.assertEqual(new["successful_questions"], 52)
        self.assertFalse(
            new["failures"] or new["wrong_fields"] or new["premature"] or new["changed"]
        )

    def test_evidence_disagreement_gets_zero_credit(self):
        counts, receipts = score.evaluate(
            RECORD["row"] | dict(text=COMBINED, fit_surface="key_to_keyway")
        )
        self.assertEqual(receipts["0.39"], [None, None])
        self.assertEqual(counts["0.39"]["paths"], 2)
        self.assertEqual(counts["0.39"]["failures"], 1)

    def test_overlapping_names_in_the_opposite_order(self):
        text = COMBINED.replace("Coral", "Red").replace("Blue", "Redwood")
        counts, _ = score.evaluate(RECORD["row"] | dict(text=text, names=["Red", "Redwood"]))
        self.assertEqual(counts["0.39"]["exact"], 2)
        self.assertEqual(counts["0.39"]["checked_mesh"], 1)

    def test_invalid_or_duplicate_records(self):
        control = json.dumps(dict(text=COMBINED + " Add an idler.", group="inventory"))
        for records in ([], [control, control], ['{"text":"X","text":"Y","group":"x"}']):
            with self.assertRaises(ValueError):
                score.score(records)
