"""Integrity checks for the matched source-phrase training extension."""

import re
import unittest
from collections import Counter

from formacad.data import design_grounding as source
from formacad.data import design_requests, design_scope
from formacad.kernel.design import validate
from formacad.models import design_text


AMOUNT = re.compile(design_text.NUMBER.pattern + r"(?: *(?:mm|cm|deg(?:rees)?|°))?")


class GroundingDataTest(unittest.TestCase):
    def test_prefix_and_index_bounds(self):
        self.assertEqual(source.TRAIN_SIZE, 516_000)
        for i in (0, 100_001, 270_308, 419_999):
            self.assertEqual(source.annotated(i), (*design_scope.annotated(i), None))
        for i in (-1, True, 1.0, source.TRAIN_SIZE):
            with self.assertRaises(ValueError):
                source.annotated(i)

    def test_matched_quartets(self):
        # Exercise two full cycles of planter programs at each end of the release.
        families, issues, variants = Counter(), Counter(), set()
        targets = set()
        for group in (*range(56), *range(source.GROUPS - 56, source.GROUPS)):
            start = design_scope.TRAIN_SIZE + 4 * group
            rows = [source.annotated(start + i) for i in range(4)]
            self.assertEqual(len({r[0].text for r in rows}), 4)
            self.assertEqual({r[4] for r in rows[2:]}, {"omission", "conflict"})
            numbers = set()
            for item, missing, turn, basis, issue, spans in rows:
                parsed = design_text.parse(item.text, bindings=True, limit=132)
                numbers.add(tuple(AMOUNT.findall(item.text)))
                issues[issue] += 1
                self.assertEqual(len(item.roles), len(parsed.numbers))
                if not item.target:
                    self.assertIsNone(spans)
                    self.assertIsNone(turn)
                    self.assertIsNone(basis)
                    self.assertEqual(set(item.roles), {"ignore"})
                    if issue == "omission":
                        self.assertIn(missing, rows[0][0].target.values)
                    else:
                        self.assertIsNone(missing)
                    continue
                graph = item.target
                self.assertEqual(issue, "complete")
                self.assertIsNone(missing)
                self.assertEqual(set(spans), set(graph.values))
                previous_end = 0
                for key, quantity in zip(item.roles, parsed.numbers, strict=True):
                    phrase = spans[key]
                    self.assertEqual(item.text.count(phrase), 1)
                    self.assertEqual(design_text.parse(phrase, bindings=True).numbers, (quantity,))
                    self.assertGreaterEqual(item.text.index(phrase), previous_end)
                    previous_end = item.text.index(phrase) + len(phrase)
                reconstructed = design_text.assemble(
                    parsed, graph.ops, item.roles, direction=turn, basis=basis
                )
                self.assertEqual(graph, reconstructed.program)
                validate(graph)
                families[graph.ops[0]] += 1
                variants.add(graph.ops)
                targets.add((graph.ops, tuple(graph.values.values())))

            self.assertEqual(len(numbers), 1)
            first, second = (row[0].target for row in rows[:2])
            self.assertEqual(first.ops, second.ops)
            other = "shell" if first.ops[0] == "shaft" else "floor"
            changed = {k for k, v in first.values.items() if v != second.values[k]}
            self.assertEqual(changed, {"wall", other})
            self.assertEqual(first.values[other], second.values["wall"])
            self.assertEqual(first.values["wall"], second.values[other])
            for key, phrase in rows[0][-1].items():
                self.assertEqual(
                    AMOUNT.sub("N", phrase),
                    AMOUNT.sub("N", rows[1][-1][key]),
                )

        self.assertEqual(families, {"shaft": 168, "planter": 56})
        self.assertEqual(issues, {"complete": 224, "omission": 112, "conflict": 112})
        self.assertEqual(len(targets), 224)
        self.assertEqual(
            {ops for ops in variants if ops[0] == "planter"},
            set(design_requests.VARIANTS["planter"]),
        )

    def test_mutating_one_mapping_cannot_poison_a_later_read(self):
        i = design_scope.TRAIN_SIZE
        item, *_, spans = source.annotated(i)
        spans.clear()
        self.assertEqual(source.example(i), item)
        self.assertEqual(set(source.annotated(i)[-1]), set(item.target.values))
