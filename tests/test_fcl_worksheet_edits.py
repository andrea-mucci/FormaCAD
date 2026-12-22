"""Tests of the explicitly answer-assisted diagnostic."""

import json
import unittest
from formacad.eval import fcl_worksheet_edits as study
from tests.test_fcl_targeted import RECORD
from tests.test_fcl_worksheet_review import STALLED, KNOWN


class Author(unittest.TestCase):
    def test_not_credited_as_unassisted(self):
        rows = [RECORD["row"] | dict(text=t, fit_surface="shaft_to_bore") for t in (KNOWN, STALLED)]
        rows.append(dict(text=STALLED + " Cut a spline.", group="constraint"))
        out = study.score(map(json.dumps, rows))
        self.assertEqual(out["controls_excluded"], 1)
        self.assertEqual(out["already_actionable"], 1)
        self.assertEqual(out["stalled"], 1)
        self.assertEqual(out["supplied_mesh"], 1)
        self.assertEqual(out["supplied_key"], 1)
        self.assertEqual(out["complete_after_2"], 1)
        self.assertEqual(out["after_0.40"], 1)
        self.assertNotIn("complete", out)

    def test_declared_bore_scope_required(self):
        text = KNOWN.replace("Both bores need total clearance 0.08 mm", "The fit remains undecided")
        out = study.probe(RECORD["row"] | dict(text=text))
        self.assertEqual(out["blocked_edits"], 1)
        self.assertEqual(out["edits"], 0)
