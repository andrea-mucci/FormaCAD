"""Small indexed probes of the synthetic component-reference release."""

from collections import Counter
import unittest

from formacad.data import design_relations, design_requests, design_scope
from formacad.models import design_text


def _parse(item):
    return design_text.parse(item.text, bindings=True, limit=design_text.INFERENCE_LIMIT)


class TestDesignScope(unittest.TestCase):
    def test_bounds_and_prefix(self):
        self.assertEqual(design_scope.TRAIN_SIZE, 420_000)
        for i in (-1, True, 2.5, 420_000):
            with self.assertRaises(ValueError):
                design_scope.annotated(i)
        for i in (0, 60_000, 179_999, 180_000, 259_999, 260_000, 339_999):
            self.assertEqual(design_scope.annotated(i), design_relations.annotated(i))
        self.assertEqual(design_scope.example(419_999), design_scope.annotated(419_999)[0])

    def test_supported_and_matched_negative(self):
        distribution = Counter()
        seen = set()
        targets = set()
        start = design_relations.TRAIN_SIZE
        for offset in (*range(100), *range(39_900, 40_000)):
            i = start + 2 * offset
            item, missing, direction, basis, issue = design_scope.annotated(i)
            self.assertEqual(issue, "complete")
            self.assertIsNone(missing)
            graph = item.target
            family = graph.ops[0]
            key = {"shaft": "length", "plate": "width"}.get(family, "diameter")
            self.assertEqual(round(graph.values[key] * 100) % 10, 6)
            anchor = "diameter" if family == "shaft" else design_requests.ANCHOR[family][0]
            self.assertNotEqual(round(graph.values[anchor] * 10) % 7, 3)
            self.assertFalse({"spiral", "saucer", "drain"} <= set(graph.ops))
            targets.add((graph.ops, tuple(graph.values.values())))
            self.assertCountEqual(item.roles, graph.values.keys())
            request = _parse(item)
            self.assertEqual(len(item.roles), len(request.positions))
            self.assertEqual(
                design_text.assemble(
                    request, graph.ops, item.roles, direction=direction, basis=basis
                ).program,
                graph,
            )
            negative, missing, turn, gap, issue = design_scope.annotated(i + 1)
            distribution[family, issue] += 1
            self.assertIsNone(negative.target)
            self.assertIsNone(turn)
            self.assertIsNone(gap)
            self.assertNotEqual(negative.text, item.text)
            seen.update((item.text, negative.text))
            numbers = _parse(negative).numbers
            self.assertEqual(negative.roles, ("ignore",) * len(numbers))
            if issue == "omission":
                self.assertIn(missing, item.roles)
                pos = item.roles.index(missing)
                self.assertEqual(numbers, request.numbers[:pos] + request.numbers[pos + 1 :])
            else:
                self.assertIsNone(missing)
                if issue == "unsupported":
                    self.assertEqual(numbers, request.numbers)
                else:
                    self.assertEqual(issue, "conflict")
                    self.assertEqual(len(numbers), len(request.numbers) + 1)
        self.assertEqual(len(seen), 400)
        self.assertEqual(len(targets), 200)
        for family, count in (("shaft", 100), ("planter", 60), ("plate", 20), ("ring", 20)):
            self.assertEqual(distribution[family, "omission"], count // 5)
            self.assertEqual(distribution[family, "conflict"], count // 5)
            self.assertEqual(distribution[family, "unsupported"], 3 * count // 5)
