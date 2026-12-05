import unittest
from cadbench.compare21 import compare, paired


class Comparison(unittest.TestCase):
    def test_paired(self):
        rows = [
            dict(a=dict(iou=0.5), b=dict(iou=0.75)),
            dict(a=dict(failure="invalid"), b=dict(iou=0.25)),
        ]
        r = paired(rows, "a", "b")
        self.assertEqual(r["failed"], [1, 0])
        self.assertEqual(r["wins"], [0, 2])
        self.assertEqual(r["paired_bootstrap_95"], [0.25, 0.25])
        self.assertEqual(r["mean"], [0.25, 0.5])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            paired([dict(a=dict(iou=2), b=dict(iou=0))], "a", "b")
        with self.assertRaises(ValueError):
            compare(dict(rows=[dict(project="same")] * 2))

    def test_external_without_baseline(self):
        rows = [
            dict(
                project="a",
                candidates=[dict(name="small", iou=0.4), dict(name="large", failure="rejected")],
            )
        ]
        result = compare(dict(rows=rows))
        self.assertNotIn("baseline", result)
        self.assertEqual(result["refined"]["mean"], [0.4, 0])
        rows[0]["candidates"].pop()
        with self.assertRaises(ValueError):
            compare(dict(rows=rows))
