"""Integrity checks for the matched drawing amendments."""

import unittest
from collections import Counter

from formacad.data import design_amendments as source
from formacad.data import design_grounding as previous
from formacad.data import design_diverse, design_requests
from formacad.kernel.design import validate
from formacad.models import design_text


def quantities(parsed):
    units = design_text.LENGTH_UNITS | design_text.ANGLE
    result = []
    for number, pos in zip(parsed.numbers, parsed.positions, strict=True):
        unit = parsed.tokens[pos + 1]
        result.append((number, unit if unit in units else None))
    return tuple(result)


class AmendmentsTest(unittest.TestCase):
    def test_prefix_and_index_bounds(self):
        self.assertEqual(source.TRAIN_SIZE, 612_000)
        for i in (0, 100_001, 270_308, 419_999, 420_001, previous.TRAIN_SIZE - 1):
            self.assertEqual(source.annotated(i), previous.annotated(i))
        for i in (-1, True, 1.0, source.TRAIN_SIZE):
            with self.assertRaises(ValueError):
                source.annotated(i)

    def test_matched_quartets(self):
        families, variants, changes, orders = Counter(), set(), set(), set()
        targets, prompts = set(), set()
        for group in (*range(168), *range(source.GROUPS - 168, source.GROUPS)):
            start = previous.TRAIN_SIZE + 4 * group
            rows = [source.annotated(start + i) for i in range(4)]
            self.assertEqual([r[4] for r in rows], ["complete", "complete", "omission", "conflict"])
            kept, revised, withdrawn, conflict = rows
            graph = kept[0].target
            validate(graph)
            family = graph.ops[0]
            if family == "shaft":
                anchor, secondary = "diameter", "length"
                allowed = design_diverse.SHAFT_ANCHORS
            else:
                anchor = design_requests.ANCHOR[family][0]
                secondary = "width" if family == "plate" else "diameter"
                allowed = design_requests.TRAIN_ANCHORS[family]
            self.assertIn(round(graph.values[anchor] * 10), allowed)
            self.assertEqual(round(graph.values[secondary] * 100) % 10, 3)
            families[family] += 1
            targets.add((graph.ops, tuple(graph.values.values())))
            variants.add(graph.ops)
            key = withdrawn[1]
            changes.add(key)
            self.assertIn(key, graph.values)
            self.assertEqual(graph, revised[0].target)
            self.assertEqual(kept[1:], revised[1:])
            self.assertIsNone(conflict[1])
            roles = revised[0].roles
            self.assertEqual(roles.count("ignore"), 1)
            old, active = roles.index("ignore"), roles.index(key)
            orders.add(old < active)
            self.assertEqual(kept[0].roles, roles[:old] + roles[old + 1 :])
            self.assertCountEqual(kept[0].roles, list(graph.values))
            streams = []
            for item, missing, turn, basis, issue, spans in rows:
                prompts.add(item.text)
                parsed = design_text.parse(
                    item.text, bindings=True, limit=design_text.INFERENCE_LIMIT
                )
                streams.append(quantities(parsed))
                self.assertEqual(len(item.roles), len(parsed.numbers))
                if issue != "complete":
                    self.assertIsNone(item.target)
                    self.assertEqual(set(item.roles), {"ignore"})
                    self.assertEqual((turn, basis, spans), (None, None, None))
                    self.assertIn(kept[-1][key], item.text)
                    continue
                self.assertIsNone(missing)
                self.assertEqual(set(spans), set(graph.values))
                self.assertEqual(basis is not None, "clearance" in spans)
                self.assertEqual(turn is not None, "twist" in spans)
                if basis:
                    markers = "radial|each side|per side" if basis == "radial" else "diamet"
                    self.assertRegex(spans["clearance"], markers)
                if turn:
                    self.assertIn(turn, spans["twist"])
                offsets = design_text.align_phrases(item.text, parsed, spans)
                for field, (a, b) in offsets.items():
                    phrase = spans[field]
                    self.assertTrue(phrase[0].isalnum() and phrase[-1].isalnum())
                    pos = parsed.positions[item.roles.index(field)]
                    self.assertTrue(a <= pos <= b)
                copied = design_text.assemble(
                    parsed, graph.ops, item.roles, direction=turn, basis=basis
                )
                self.assertEqual(copied.program, graph)
                if "ignore" in item.roles:
                    # Switching the two sources must yield a different yet plausible drawing.
                    swapped = list(roles)
                    swapped[old], swapped[active] = key, "ignore"
                    alternate = design_text.assemble(
                        parsed, graph.ops, swapped, direction=turn, basis=basis
                    ).program
                    validate(alternate)
                    changed = {k for k, v in graph.values.items() if alternate.values[k] != v}
                    self.assertEqual(changed, {key})
            self.assertEqual(streams[0], streams[2])
            self.assertEqual(streams[1], streams[3])
            self.assertEqual(streams[0], streams[1][:old] + streams[1][old + 1 :])

        self.assertEqual(len(targets), 336)
        self.assertEqual(len(prompts), 4 * 336)
        self.assertEqual(families, {"shaft": 168, "plate": 56, "ring": 56, "planter": 56})
        self.assertEqual(orders, {True, False})
        self.assertEqual(changes, set(design_text.ASSEMBLY_FIELDS))
        for family, expected in design_requests.VARIANTS.items():
            self.assertEqual({ops for ops in variants if ops[0] == family}, set(expected))

    def test_source_mappings_are_independent(self):
        i = previous.TRAIN_SIZE
        item, *_, spans = source.annotated(i)
        spans.clear()
        self.assertEqual(source.example(i), item)
        for offset in (0, 1):
            self.assertEqual(set(source.annotated(i + offset)[-1]), set(item.target.values))
