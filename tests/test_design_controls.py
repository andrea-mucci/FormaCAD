"""Non-neural design controls tested only on training examples and new fixtures."""

import unittest

from formacad.data.design_requests import Example, example
from formacad.data.design_schema import Program
from formacad.eval.design_controls import parse, retrieve
from formacad.models.design_text import parse as tokenize


def plate(length=110, width=55, thickness=8):
    return Program(("plate",), dict(length=length, width=width, thickness=thickness))


class DesignControlTests(unittest.TestCase):
    def test_parser_handles_training_clauses_and_clarification_labels(self):
        for i in range(90):
            with self.subTest(index=i):
                record = example(i)
                self.assertEqual(parse(tokenize(record.text)).program, record.target)

    def test_plate_patterns_and_ignored_cardinality(self):
        text = (
            "Make a mounting plate, 12 cm long and 54 mm wide. Thickness 6 mm. "
            "Use 4 corner holes, hole diameter 4 mm, inset 11 mm. "
            "Cut a pocket, diameter pocket 1.8 cm, 2 mm deep."
        )
        expected = Program(
            ("plate", "drill", "pocket"),
            dict(length=120, width=54, thickness=6, bore=4, inset=11, diameter=18, depth=2),
        )
        self.assertEqual(parse(tokenize(text)).program, expected)
        for invalid in (
            text.replace("4 corner", "5 corner"),
            text.replace("6 mm", "6 deg"),
            text.replace("inset 11 mm", "inset 11 mm; inset 12 mm"),
            text.replace("2 mm deep", ""),
            text + " Include a bevel.",
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse(tokenize(invalid)).program)

    def test_parse_two_assemblies(self):
        ring = tokenize(
            "Ring with seat. OD 5 cm, ID 12 mm, 1 cm high. Diametral clearance 0.6 mm, "
            "wall thickness 7 mm, tolerance ±0.05 mm."
        )
        self.assertEqual(
            parse(ring).program,
            Program(
                ("ring", "seat"),
                dict(diameter=50, bore=12, height=10, clearance=0.6, wall=7, tolerance=0.05),
            ),
        )
        pot = tokenize(
            "Cylindrical planter, add a saucer. Height 12 cm, OD 95 mm, 3 mm walls, "
            "6 mm floor, 2 mm radial clearance, 10 ribs, -60° twist, "
            "5 drains, 5 mm diameter drain holes."
        )
        self.assertEqual(
            parse(pot).program,
            Program(
                ("planter", "spiral", "drain", "saucer"),
                dict(
                    height=120,
                    diameter=95,
                    wall=3,
                    floor=6,
                    clearance=2,
                    ribs=10,
                    twist=-60,
                    drains=5,
                    bore=5,
                ),
            ),
        )

    def test_nearest_copies_and_aligned_roles_reuse_distinct_numbers(self):
        train = [
            Example("create a planter", None, ()),
            Example(
                "plate length 110 mm, width 55 mm, thickness 8 mm",
                plate(),
                ("length", "width", "thickness"),
            ),
        ]
        queries = [
            tokenize("plate thickness 10 mm, width 6 cm, length 150 mm"),
            tokenize("plate width 7 cm, length 120 mm"),
            tokenize("create a planter"),
        ]
        result = retrieve(train, [tokenize(t.text) for t in train], queries)
        self.assertEqual(result[0][0].program, plate())
        self.assertEqual(result[0][1].program, plate(150, 60, 10))
        self.assertEqual(result[1][0].program, plate())
        self.assertIsNone(result[1][1].program)
        self.assertIsNone(result[2][0].program)
        self.assertIsNone(result[2][1].program)

    def test_retrieval_ties_are_stable_across_chunks(self):
        train = [
            Example(
                f"plate width 55 mm, thickness 8 mm, length {x} mm",
                plate(x),
                ("width", "thickness", "length"),
            )
            for x in (100, 120)
        ]
        requests = [tokenize(e.text) for e in train]
        pairs = retrieve(train, requests, [requests[1]] * 129)
        self.assertEqual(len(pairs), 129)
        for copied, aligned in pairs:
            self.assertEqual(copied.program, plate(100))
            self.assertEqual(aligned.program, plate(120))
        with self.assertRaises(ValueError):
            retrieve(train, requests[:1], [])
