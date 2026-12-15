"""Contract checks for the indexed Gen66 training source, without training."""

from collections import Counter
from random import Random
import unittest

from formacad.data import design_diverse as data
from formacad.data import design_requests as source
from formacad.data import design_variation
from formacad.models.design_text import MAX_LEN, assemble, parse


class DiverseDesignTests(unittest.TestCase):
    def test_indices_and_prefix(self):
        self.assertEqual(data.TRAIN_SIZE, 120_000)
        for i in (-1, 120_000, True, 1.0, "0"):
            with self.assertRaises(ValueError):
                data.example(i)
        for i in (0, 1, 2, 20, 59_999):
            self.assertEqual(data.example(i), design_variation.example(i))
        for i in (60_000, 89_999, 90_000, 119_999):
            self.assertEqual(data.example(i), data.example(i))

    def test_new_request_round_trips(self):
        # Multiples of 100 cover the family, spacer and clarification cycles.
        counts = Counter()
        for start in (60_000, 89_500, 90_000, 119_500):
            for i in range(start, start + 500):
                item = data.example(i)
                request = parse(item.text)
                self.assertLess(len(request.tokens), MAX_LEN)
                self.assertEqual(len(item.roles), len(request.numbers))
                if item.target is None:
                    counts["ask"] += 1
                    self.assertEqual(set(item.roles), {"ignore"})
                    continue
                program = item.target
                self.assertEqual(assemble(request, program.ops, item.roles).program, program, i)
                self.assertCountEqual([r for r in item.roles if r != "ignore"], program.values.keys())
                self.assertFalse({"spiral", "drain", "saucer"} <= set(program.ops))
                family = program.ops[0]
                anchor = "diameter" if family == "shaft" else source.ANCHOR[family][0]
                self.assertNotEqual(round(10 * program.values[anchor]) % 7, 3)
                counts["spacer" if "spacer" in program.ops else family] += 1
                for pos, role, number in zip(request.positions, item.roles, request.numbers, strict=True):
                    if role in {"ribs", "drains"}:
                        self.assertTrue(number.isdigit())
                    elif role == "twist":
                        self.assertIn(number[0], "+-")
                        self.assertIn(request.tokens[pos + 1], {"deg", "degrees"})
                    elif role != "ignore":
                        self.assertIn(request.tokens[pos + 1], {"mm", "cm"})
        self.assertEqual(counts, dict(ask=400, plate=400, ring=200, planter=200, shaft=400, spacer=400))

    def test_plate_axes_and_order(self):
        orders = set()
        for i in range(60_000, 61_000, 2):
            item = data.example(i)
            if item.target:
                tokens = parse(item.text).tokens
                axes = "x" in tokens and "y" in tokens
                width_first = item.roles.index("width") < item.roles.index("length")
                orders.add((axes, width_first))
        self.assertEqual(orders, {(True, True), (True, False), (False, True), (False, False)})

    def test_planter_grid_transition(self):
        end = len(source.TRAIN_ANCHORS["planter"]) * 701
        first = data.SHAFT_START - 30_000 + (end - 20_000) * 4 + 3
        for i in (first - 4, first, 89_999):
            program, _ = data._scenario(i, Random(i))
            self.assertEqual(program.ops[0], "planter")
            self.assertIn(round(10 * program.values["floor"]), source.TRAIN_ANCHORS["planter"])
            diameter = program.values["diameter"]
            self.assertTrue(70 <= diameter <= 140)
            self.assertEqual(round(100 * diameter) % 10, 5 if i >= first else 0)

    def test_shaft_dimensions(self):
        ops = ("shaft", "bushings", "housing")
        limits = dict(
            diameter=(12, 36), length=(110, 170), wall=(3, 6), height=(10, 18),
            flange=(2, 5), clearance=(0.3, 1), tolerance=(0.02, 0.1),
            span=(48, 84), shell=(5, 10),
        )
        for rank in (0, 1, 17, 148, 29_999):
            plain = data.shaft_dimensions(ops, rank, data.SHAFT_ANCHORS, Random(rank))
            spacer = data.shaft_dimensions((*ops, "spacer"), rank, data.SHAFT_ANCHORS, Random(rank))
            self.assertEqual(plain.values, spacer.values)
            self.assertEqual(plain.values.keys(), limits.keys())
            for key, (low, high) in limits.items():
                self.assertTrue(low <= plain.values[key] <= high)
        for rank in (-1, 601 * len(data.SHAFT_ANCHORS)):
            with self.assertRaises(ValueError):
                data.shaft_dimensions(ops, rank, data.SHAFT_ANCHORS, Random(rank))
