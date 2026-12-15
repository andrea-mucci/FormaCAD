"""Small, training-only checks for the indexed Gen67 synthetic release."""

from collections import Counter
from random import Random
import unittest

from formacad.data import design_clauses as clauses
from formacad.data import design_diverse, design_requests
from formacad.models import design_text


class DesignClausesTest(unittest.TestCase):
    def test_bounds_prefix_and_order_independence(self):
        self.assertEqual(clauses.TRAIN_SIZE, 180_000)
        for i in (-1, True, 12.5, 180_000):
            with self.assertRaises(ValueError):
                clauses.example(i)
        for i in (0, 59_999, 60_000, 89_999, 90_000, 119_999):
            self.assertEqual(clauses.example(i), design_diverse.example(i))
        indices = [120_000, 120_005, 143_782, 150_003, 179_999]
        rows = {i: clauses.example(i) for i in indices}
        self.assertEqual(rows, {i: clauses.example(i) for i in reversed(indices)})

    def test_copy_and_split_across_strata(self):
        complete = Counter()
        pairs, texts, exclusions = set(), set(), set()
        # Sweep whole 25-row cycles per family at each end of the expansion.
        for start in (120_000, 179_000):
            for i in range(start, start + 1_000):
                item = clauses.example(i)
                request = design_text.parse(item.text, clauses=True)
                self.assertEqual(len(request.numbers), len(item.roles))
                self.assertLessEqual(len(item.roles), 12)
                self.assertNotIn(item.text, texts)
                texts.add(item.text)
                graph = item.target
                if graph is None:
                    self.assertEqual(set(item.roles), {"ignore"})
                    continue
                copied = design_text.assemble(request, graph.ops, item.roles)
                self.assertEqual(copied.program, graph)
                family = graph.ops[0]
                complete[family] += 1
                values = graph.values
                if family == "shaft":
                    anchor, other = "diameter", "length"
                    anchors = design_diverse.SHAFT_ANCHORS
                else:
                    self.assertIn(graph.ops, design_requests.VARIANTS[family])
                    anchor = design_requests.ANCHOR[family][0]
                    anchors = design_requests.TRAIN_ANCHORS[family]
                    other = "width" if family == "plate" else "diameter"
                self.assertIn(round(values[anchor] * 10), anchors)
                if family == "planter":
                    self.assertEqual(round(values["diameter"] * 100) % 10, 5)
                pair = family, values[anchor], values[other]
                self.assertNotIn(pair, pairs)
                pairs.add(pair)
                for op, exclusion in clauses._EXCLUSIONS.items():
                    if exclusion in item.text.lower():
                        self.assertNotIn(op, graph.ops)
                        exclusions.add(op)
        self.assertEqual(complete, dict(plate=360, planter=360, ring=360, shaft=360))
        self.assertEqual(exclusions, set(clauses._EXCLUSIONS))

    def test_request_changes_are_clarifications(self):
        # A ring has no fixed numeric cardinalities or optional operations.
        ring = clauses._program("ring", 4, Random(77))
        deltas = {"missing": -1, "conflict": 1, "choice": 1, "unit": 0, "extra": 0, "negation": 0}
        for issue, delta in deltas.items():
            item = clauses._describe(ring, issue, Random(45))
            request = design_text.parse(item.text, clauses=True)
            self.assertIsNone(item.target)
            self.assertEqual(len(request.numbers), len(ring.values) + delta)
            self.assertEqual(item.roles, ("ignore",) * len(request.numbers))
            if issue == "unit":
                self.assertTrue(
                    set(request.tokens) & {"inch", "ft", "rad", "degrees", "inches", "m"}
                )
            if issue == "negation":
                self.assertTrue(any(s in item.text.lower() for s in clauses._NEGATIONS["ring"]))

    def test_cross_family_requests_reuse_normal_feature_phrases(self):
        for family in ("plate", "ring", "planter", "shaft"):
            program = clauses._program(family, 3, Random(8))
            item = clauses._describe(program, "foreign", Random(18))
            self.assertIsNone(item.target)
            foreign = [
                op
                for op, phrases in clauses._FEATURES.items()
                if op not in clauses._OPTIONS[family]
                and any(phrase in item.text.lower() for phrase in phrases)
            ]
            self.assertEqual(len(foreign), 1)
