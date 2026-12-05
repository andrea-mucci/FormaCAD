import unittest

import numpy as np

from cadbench import quality21 as q, quality21_eval as ev
from cadbench.loft19_eval import fixture
from cadbench.organic16_mesh import targets


def record(i):
    return dict(
        project=str(i),
        group=str(i),
        candidates=[dict(name="small", features=[i / 10] * len(q.FIELDS), iou=1 - i / 4)],
    )


class Quality(unittest.TestCase):
    def test_surface(self):
        t = fixture("cup")
        _, a = targets(t)
        same = q.features(a, t)
        shifted = q.features(a, t + [3, 0, 0])
        self.assertLess(same[5], shifted[5])
        with self.assertRaises(ValueError):
            q.features(dict(a, normals=np.zeros_like(a["normals"])), t)

    def test_selection(self):
        rows = ev.training_rows([record(i) for i in range(4)])
        model = q.fit(rows)
        self.assertTrue(all(x >= 0 for x in model["penalty"]))
        a, b = dict(rows[0], iou=0), dict(rows[-1], name="bad", iou=1)
        self.assertEqual(q.choose(model, [b, a])["candidate"], "small")
        self.assertEqual(q.choose(model, [b])["action"], "ask")
        self.assertEqual(q.choose(model, [])["action"], "ask")
        with self.assertRaises(ValueError):
            q.choose(model, [], float("nan"))
        with self.assertRaises(ValueError):
            q.estimate(model, [-1] * len(q.FIELDS))

    def test_held_group(self):
        rows = [record(i) for i in range(4)]
        rows[1]["group"] = "0"
        before = ev.cross_validate(rows)
        rows[1]["candidates"][0]["iou"] = 0
        after = ev.cross_validate(rows)
        for i in (0, 1):
            self.assertEqual(before[i]["decision"], after[i]["decision"])
        after[0].update(
            candidates=[dict(name="small", failure="invalid")],
            decision={"candidate": None, "action": "ask", "estimated_iou": {}},
        )
        report = ev.summary(after)
        self.assertEqual(report["selected"]["count"], 4)
        self.assertAlmostEqual(report["selected"]["mean"], 0.75 / 4)
        self.assertLess(report["proposed"]["count"], 4)
