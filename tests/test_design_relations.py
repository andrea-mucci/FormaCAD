"""Small indexed samples of the Gen-69 release. No fitting or checkpoint access."""

from collections import Counter
import unittest

from formacad.data import design_bindings, design_clauses, design_relations
from formacad.data import design_diverse, design_requests, design_schema
from formacad.kernel import design
from formacad.models import design_text


START = design_bindings.TRAIN_SIZE


def _request(item):
    return design_text.parse(item.text, bindings=True, limit=design_text.INFERENCE_LIMIT)


class RelationDataTest(unittest.TestCase):
    def test_prefix_and_indexing(self):
        self.assertEqual(design_relations.TRAIN_SIZE, 340_000)
        for index in (0, 60_000, 120_000, 179_999, 180_000, 259_998, 259_999):
            row = design_relations.annotated(index)
            self.assertEqual(row[:4], design_bindings.annotated(index))
            if row[0].target is not None:
                self.assertEqual(row[4], "complete")
            elif index < design_clauses.TRAIN_SIZE:
                self.assertIsNone(row[4])
            else:
                self.assertEqual(row[4], "omission" if row[1] else "conflict")
        for bad in (-1, True, 340_000, 1.0, "0"):
            with self.assertRaises(ValueError):
                design_relations.annotated(bad)

    def test_same_numeric_stream_different_program(self):
        families, texts, graphs = Counter(), set(), set()
        for block in [*range(80), *range(9920, 10000)]:
            start = START + 8 * block
            rows = [design_relations.annotated(start + i) for i in range(5)]
            for item, missing, direction, basis, issue in rows:
                self.assertEqual((missing, issue), (None, "complete"))
                graph = item.target
                family = graph.ops[0]
                families[family] += 1
                design.validate(graph)
                key = (graph.ops, tuple(graph.values.values()))
                self.assertNotIn(key, graphs)
                graphs.add(key)
                self.assertNotIn(item.text, texts)
                texts.add(item.text)
                if family == "shaft":
                    anchor, eligible = "diameter", design_diverse.SHAFT_ANCHORS
                else:
                    self.assertIn(graph.ops, design_requests.VARIANTS[family])
                    anchor = design_requests.ANCHOR[family][0]
                    eligible = design_requests.TRAIN_ANCHORS[family]
                self.assertIn(round(graph.values[anchor] * 10), eligible)
                request = _request(item)
                self.assertEqual(len(item.roles), len(request.positions))
                proposal = design_text.assemble(
                    request, graph.ops, item.roles, direction=direction, basis=basis
                )
                self.assertEqual(proposal.program, graph)
            for i in (0, 2):
                first, second = rows[i][0], rows[i + 1][0]
                self.assertEqual(first.target.ops, second.target.ops)
                other = "shell" if first.target.ops[0] == "shaft" else "floor"
                self.assertEqual(
                    second.roles,
                    tuple({"wall": other, other: "wall"}.get(k, k) for k in first.roles),
                )
                left, right = _request(first), _request(second)
                self.assertEqual(left.numbers, right.numbers)
                self.assertCountEqual(left.tokens, right.tokens)
                self.assertNotEqual(left.tokens, right.tokens)
                values = first.target.values
                self.assertNotEqual(values["wall"], values[other])
                self.assertEqual(
                    second.target.values,
                    {**values, "wall": values[other], other: values["wall"]},
                )
        self.assertEqual(families, dict(shaft=480, planter=160, plate=80, ring=80))

    def test_negatives_keep_context_and_hide_graph_roles(self):
        cases, omitted = set(), set()
        for block in range(300):
            start = START + 8 * block
            for offset, issue in enumerate(("omission", "conflict", "unsupported")):
                group = (block + offset) % 3
                swap = group < 2 and bool((block // 3) % 2)
                complete = design_relations.example(start + 2 * group + swap)
                example, missing, turn, gap, kind = design_relations.annotated(start + 5 + offset)
                self.assertEqual((example.target, turn, gap, kind), (None, None, None, issue))
                cases.add((complete.target.ops[0], issue))
                expected = _request(complete)
                actual = _request(example)
                self.assertEqual(example.roles, ("ignore",) * len(actual.positions))
                if issue == "omission":
                    omitted.add(missing)
                    i = complete.roles.index(missing)
                    self.assertEqual(actual.numbers, expected.numbers[:i] + expected.numbers[i + 1:])
                else:
                    self.assertIsNone(missing)
                    self.assertFalse(Counter(expected.tokens) - Counter(actual.tokens))
                    self.assertGreater(len(actual.tokens), len(expected.tokens))
                    if issue == "unsupported":
                        self.assertEqual(actual.numbers, expected.numbers)
        self.assertEqual(len(cases), 12)
        self.assertEqual(omitted, set(design_schema.ASSEMBLY_FIELDS))
