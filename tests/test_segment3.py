"""Check learned boundaries, copied measurements and constrained decoding."""

import unittest

from cadbench import segment3 as s


class SegmentTests(unittest.TestCase):
    def test_join_and_split(self):
        text = (
            "Plate width 120 mm. Depth 80 mm. Thickness 10 mm and then "
            "drill a through hole, X -21.5 mm, Y +3 mm, diameter 6 mm."
        )
        self.assertEqual(
            s.load().split(text),
            [
                "Plate width 120 mm, Depth 80 mm, Thickness 10 mm",
                "drill a through hole, X -21.5 mm, Y +3 mm, diameter 6 mm",
            ],
        )

    def test_unpunctuated_link(self):
        text = (
            "Plate width 100 mm depth 70 mm thickness 8 mm, through hole X +2 mm Y -7 mm "
            "diameter 5 mm and through hole X -30 mm Y 4 mm same diameter"
        )
        clauses = s.load().split(text)
        self.assertEqual(len(clauses), 3)
        self.assertEqual(clauses[-1], "through hole X -30 mm Y 4 mm same diameter")
        self.assertEqual(s.NUMBER.findall(text), s.NUMBER.findall(" ".join(clauses)))

    def test_scores_choose_operation_count(self):
        tokens = [("<length>", i) for i in range(12)]
        for cuts in ([6], [4, 8], [3, 6, 9]):
            scores = [5 if i in cuts else -5 for i in range(12)]
            scores[1] = 100  # impossible one-argument operation
            self.assertEqual(s.boundaries(tokens, scores), cuts)

    def test_atomic_angle_and_copy(self):
        text = "90 degrees included angle, repeat in all four positions, same diameter, -7.5 degrees, +3.2 cm"
        self.assertEqual(
            [(t, text[i:].split(",")[0]) for t, i in s.tokens(text) if t in s.MEASURES],
            [("<link>", "same diameter"), ("<angle>", "-7.5 degrees"), ("<length>", "+3.2 cm")],
        )

    def test_reject_missing_or_changed_dimensions(self):
        parser = s.load()
        for text in ("", None, "a plate and hole", "x" * 6001, "plate 2 mm 3 mm 4 mm"):
            with self.assertRaises(ValueError):
                parser.split(text)
        with self.assertRaisesRegex(ValueError, "changed a number"):
            s.partition(".5 mm X 4 mm Y 6 mm. Plate 70 mm 40 mm 3 mm", [21])
