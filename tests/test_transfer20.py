import unittest
from cadbench import transfer20 as t


class Transfer(unittest.TestCase):
    def test_groups(self):
        rows = {str(i): dict(family_id=i // 2, project_id=i // 2) for i in range(10)}
        selected = t.select(rows, 5)
        self.assertEqual(selected, t.select(dict(reversed(rows.items())), 5))
        self.assertEqual(len({rows[k]["family_id"] for k in selected}), 5)
        with self.assertRaises(ValueError):
            t.select(rows, 6)

    def test_failures_stay_in_denominator(self):
        rows = [
            {"+".join(mode): result for mode in t.MODES}
            for result in (dict(iou=0.8), dict(failure="invalid"))
        ]
        for item in t.summarize(rows).values():
            self.assertEqual(
                item, dict(attempted=2, scored=1, median_iou=0.4, mean_iou=0.4, at_least_half=1)
            )
