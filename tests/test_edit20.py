from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np
from cadbench import edit20 as e, loft19_eval as ev


class Edit(unittest.TestCase):
    def test_correctly_scoped(self):
        e.confirm("Cut through!", "through")
        for text in ("", "make solid", "cut through or make solid"):
            with self.assertRaises(ValueError):
                e.confirm(text, "through")

    def test_circle_floor_and_volume(self):
        r = dict(
            schema=e.loft.CIRCLES,
            levels=[0.0, 1.0],
            height_mm=10,
            outer=[[0, 0, 5], [0, 0, 5]],
            floor_index=0,
            openings=[],
        )
        for op, factor in [("solid", 1), ("through", 0.75), ("cavity", 1 - 0.88 * 0.25)]:
            edited = e.revise(r, op, 0.5)
            self.assertAlmostEqual(e.loft.body(edited).Volume(), 250 * np.pi * factor, places=4)
        self.assertEqual(len(r["outer"]), 2)

    def test_learned_scale_and_guard(self):
        base = e.loft.fit(ev.fixture("solid"), sections=4, sides=12)
        original = deepcopy(base)
        frame = dict(scale=5.0, height=10.0, origin=[0, 0, 0])
        proposal = e.net.recipe(frame, "through", np.ones((5, e.net.N)), 0.59)
        with patch.object(e.net, "generate", return_value=(proposal, dict(operation="through"))):
            r, report = e.apply(None, {}, base, "cut through")
            self.assertAlmostEqual(report["opening_scale"], 0.59)
            self.assertEqual(r["outer"], base["outer"])
            self.assertEqual(r["floor_index"], 0)
            self.assertEqual(base, original)
            self.assertTrue(e.loft.body(r).isValid())
            with self.assertRaises(ValueError):
                e.apply(None, {}, base, "make solid")

    def test_interior_floor_and_bounds(self):
        r = dict(
            schema=e.loft.CIRCLES,
            levels=[0.0, 0.01, 0.12, 0.8, 1.0],
            height_mm=10,
            outer=[[0, 0, 5]] * 5,
            floor_index=0,
            openings=[],
        )
        result = e.revise(r, "cavity", 0.5)
        self.assertEqual(result["floor_index"], 2)
        self.assertAlmostEqual(e.loft.body(result).Volume(), 250 * np.pi * 0.78, places=4)
        for bad in (-1, 4, 5, True):
            with self.assertRaises(ValueError):
                e.loft.validate(dict(result, floor_index=bad))

    def test_open_existing_floor_preserves_walls(self):
        r = dict(
            schema=e.loft.CIRCLES,
            levels=[0.0, 0.05, 0.8, 1.0],
            height_mm=10,
            outer=[[0, 0, 5]] * 4,
            floor_index=1,
            openings=[[[0, 0, 4.8]] * 3],
        )
        result = e.revise(r, "through")
        self.assertEqual(result["openings"][0][1:], r["openings"][0])
        self.assertAlmostEqual(e.loft.body(result).Volume(), 10 * np.pi * (25 - 4.8**2), places=4)
        closed = e.revise(result, "cavity")
        self.assertEqual(closed["openings"], r["openings"])
