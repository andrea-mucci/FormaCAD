"""Synthetic release invariants. No checkpoints, data files or training."""

from collections import Counter
import unittest

from formacad.data import design_bindings as bindings
from formacad.data import design_clauses, design_diverse, design_requests, design_schema
from formacad.models import design_text


START = design_clauses.TRAIN_SIZE


class BindingExamplesTest(unittest.TestCase):
    def test_prefix_order_independence_and_bounds(self):
        self.assertEqual(bindings.TRAIN_SIZE, 260_000)
        for i in (0, 60_000, 120_000, START - 1):
            self.assertEqual(bindings.annotated(i), (design_clauses.example(i), None, None, None))
        indices = [START, START + 123, 245_183, bindings.TRAIN_SIZE - 1]
        rows = [bindings.example(i) for i in indices]
        self.assertEqual(rows[::-1], [bindings.annotated(i)[0] for i in reversed(indices)])
        for bad in (True, 1.1, -1, bindings.TRAIN_SIZE):
            with self.assertRaises(ValueError):
                bindings.example(bad)

    def test_conflict_literals_and_length_limit(self):
        # The alternate diameter must survive adding 1 mm to 31.12. A raw
        # binary float can produce a literal exceeding the parser limit.
        row = design_text.parse(bindings.example(184_263).text, bindings=True)
        self.assertEqual(row.numbers[0], "0.003")
        self.assertEqual(row.numbers[-1], "32.12")
        longest = design_text.parse(bindings.example(191_575).text, bindings=True)
        self.assertLessEqual(len(longest.tokens), design_text.MAX_LEN)

    def test_matched_questions(self):
        omitted = set()
        for block in range(120):
            start = START + block * 8
            item, missing, direction, basis = bindings.annotated(start + 6)
            source = bindings.example(start)
            self.assertIsNone(item.target)
            self.assertIsNone(direction)
            self.assertIsNone(basis)
            omitted.add(missing)
            # Every source clause, except the named missing field, remains intact.
            parsed = design_text.parse(source.text, bindings=True)
            index = source.roles.index(missing)
            expected = parsed.numbers[:index] + parsed.numbers[index + 1:]
            self.assertEqual(design_text.parse(item.text, bindings=True).numbers, expected)
            self.assertEqual(item.roles, ("ignore",) * len(expected))

            conflict, missing, direction, basis = bindings.annotated(start + 7)
            self.assertEqual((conflict.target, missing, direction, basis), (None,) * 4)
            self.assertTrue(conflict.text.startswith(bindings.example(start + 3).text))
            count = len(design_text.parse(conflict.text, bindings=True).numbers)
            self.assertEqual(conflict.roles, ("ignore",) * count)
        self.assertEqual(omitted, set(design_schema.ASSEMBLY_FIELDS))

    def test_pair_copy_conventions_and_split(self):
        texts, drawings = set(), set()
        families, signs, gaps = Counter(), set(), set()
        for block in [*range(100), *range(9_900, 10_000)]:
            for pair in range(3):
                start = START + block * 8 + 2 * pair
                rows = [bindings.annotated(start + j) for j in (0, 1)]
                graph = rows[0][0].target
                family = graph.ops[0]
                families[family] += 1
                if family == "shaft":
                    anchor, other = "diameter", "length"
                    anchors = design_diverse.SHAFT_ANCHORS
                else:
                    self.assertIn(graph.ops, design_requests.VARIANTS[family])
                    anchor = design_requests.ANCHOR[family][0]
                    anchors = design_requests.TRAIN_ANCHORS[family]
                    other = "width" if family == "plate" else "diameter"
                values = graph.values
                self.assertIn(round(values[anchor] * 10), anchors)
                self.assertEqual(round(values[other] * 100) % 10, 2)
                self.assertNotIn((family, values[anchor], values[other]), drawings)
                drawings.add((family, values[anchor], values[other]))
                if "clearance" in values:
                    self.assertEqual({row[3] for row in rows}, {"radial", "diametral"})
                for item, missing, direction, basis in rows:
                    self.assertIsNone(missing)
                    self.assertEqual(item.target, graph)
                    self.assertNotIn(item.text, texts)
                    texts.add(item.text)
                    request = design_text.parse(item.text, bindings=True)
                    self.assertEqual(len(item.roles), len(request.numbers))
                    proposal = design_text.assemble(
                        request, graph.ops, item.roles, direction=direction, basis=basis
                    )
                    self.assertEqual(proposal.program, graph)
                    if "twist" in values:
                        literal = request.numbers[item.roles.index("twist")]
                        if direction:
                            self.assertIn(direction, item.text.replace("-", "").split())
                            self.assertGreater(float(literal), 0)
                            self.assertEqual(direction == "clockwise", values["twist"] < 0)
                        else:
                            self.assertIn(literal[0], "+-")
                        signs.add(direction)
                    if basis:
                        gaps.add((family, basis))
                        equivalent = design_text.copy_number(
                            request, item.roles.index("clearance"), "clearance"
                        )
                        if basis == "radial" and family != "planter":
                            equivalent *= 2
                        if basis == "diametral" and family == "planter":
                            equivalent /= 2
                        self.assertEqual(equivalent, values["clearance"])
        self.assertEqual(signs, {None, "clockwise", "counterclockwise"})
        self.assertEqual(gaps, {
            (family, basis) for family in ("shaft", "ring", "planter")
            for basis in ("diametral", "radial")
        })
        self.assertEqual(families, dict(plate=60, ring=120, planter=180, shaft=240))
