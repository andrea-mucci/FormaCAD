from collections import Counter
import itertools
import unittest

from cadbench.position import FIELDS, parse
from cadbench.position_plus import dataset
from cadbench.position_plus_eval import sources, stats


class PlacementWordingTests(unittest.TestCase):
    def test_unique_clauses_and_held_out_order(self):
        cases = list(dataset())
        self.assertEqual(Counter(r["split"] for r in cases), dict(train=8800, validation=880))
        seen = set()
        for r in cases:
            words = tuple(r["words"])
            self.assertNotIn(words, seen)
            seen.add(words)
            fields = FIELDS[r["kind"]]
            self.assertEqual(set(r["fields"]), set(fields))
            self.assertEqual(words.count("@"), len(fields))
            self.assertNotIn(tuple(r["fields"]), list(itertools.permutations(fields))[::4])
        for r in sources():
            if r["split"] != "fresh":
                for words, _ in parse(r["prompt"]):
                    self.assertNotIn(tuple(words), seen)

    def test_frozen_test_sizes_and_binding_orders(self):
        cases = sources()
        self.assertEqual(Counter(r["split"] for r in cases), dict(order=60, wording=60, fresh=24))
        for r in cases:
            self.assertTrue(set(r["request"]["edits"][0]) <= set(r["bindings"]))

    def test_rejections_and_silent_errors_count(self):
        rows = [
            dict(original={"both": old}, both=hit, nominal=hit, exact=hit, prediction=pred)
            for old, hit, pred in [
                (True, False, None),
                (False, True, {"warnings": ["unknown"]}),
                (False, False, {"warnings": []}),
            ]
        ]
        report = stats(rows)
        self.assertEqual(
            report,
            dict(
                total=3,
                original=1,
                compiled=2,
                exact=1,
                nominal=1,
                both=1,
                no_warning=1,
                wrong_without_warning=1,
                gains=1,
                losses=1,
            ),
        )
