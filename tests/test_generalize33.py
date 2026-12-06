import unittest

from cadbench.generalize33 import compare


class Generalization(unittest.TestCase):
    def test_equal_creator_weight_and_paired_abstentions(self):
        score = dict(iou=0.9, f1=1.0, p95=0.0, mean=0.0, same_genus=True)
        rows = [
            dict(project=str(i), baseline=None, original=None, extended=score if i < 3 else None)
            for i in range(4)
        ]
        credits = dict(zip("0123", "aaab", strict=True))
        result = compare(rows, credits)
        self.assertAlmostEqual(result["extended"]["mean_all"], 0.45)
        self.assertEqual(result["extended"]["improved"], 1)
        self.assertEqual(result["original"]["paired_creator_interval"], [0, 0])
        self.assertEqual(result, compare(rows[::-1], credits))
        single = compare(rows, {k: "a" for k in credits})
        self.assertIsNone(single["extended"]["paired_creator_interval"])
        with self.assertRaises(ValueError):
            compare(rows, {"0": "a"})
