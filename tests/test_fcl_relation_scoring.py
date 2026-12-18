import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_relation_review as bench
from tests.test_fcl_relation_review import PAIR, AMBIGUOUS
from tests.test_fcl_conversation import SHAFT

ROW = dict(
    text=PAIR,
    line="transmission module=2 driver=24 driven=33 face=shaft shaft=14 key=module*2 gap=0.08 backlash=gap+0.14",
    refs=dict(module=2, driver=8, driven=9, face=7, shaft=3, key=4, gap=5, backlash=6),
    names=["Coral", "Blue"],
)


class Score(unittest.TestCase):
    def test_denominators(self):
        missing = ROW | dict(
            text=PAIR.replace(SHAFT + ". ", ""),
            refs={k: (0 if i == 3 else i - (i > 3)) for k, i in ROW["refs"].items()},
        )
        controls = dict(text=PAIR + "Add an idler.", group="unsupported")
        scores = bench.score(
            map(json.dumps, [ROW, ROW | dict(text=AMBIGUOUS, ambiguous=True), missing, controls])
        )
        for arm in scores.values():
            self.assertEqual((arm["requests"], arm["paths"], arm["controls"]), (3, 8, 1))
        new = scores["0.34"]
        self.assertEqual(
            (new["named_requests"], new["complete"], new["exact"], new["held"]), (3, 3, 8, 1)
        )
        self.assertFalse(new["premature"] or new["changed"] or new["failures"])

    def test_invalid_key_or_repeat(self):
        for bad in (
            ROW | dict(names=["Blue", "Coral"]),
            ROW | dict(refs=ROW["refs"] | dict(driver=0)),
            ROW | dict(ambiguous=1),
        ):
            with self.assertRaises(ValueError):
                bench.score([json.dumps(bad)])
        with self.assertRaises(ValueError):
            bench.score([json.dumps(ROW)] * 2)

    def test_reader_errors_never_earn_credit(self):
        with patch.object(bench.relation_review.Session, "start", side_effect=ValueError):
            s = bench.score(map(json.dumps, [ROW, dict(text=PAIR + "Check.", group="extra")]))[
                "0.34"
            ]
        self.assertEqual((s["failures"], s["control_failures"], s["paths"]), (2, 1, 2))
        self.assertFalse(s["complete"] or s["held"])
