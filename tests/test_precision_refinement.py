import copy
import math
import unittest

import numpy as np

from formacad.data import camera, readable
from formacad.kernel import deadline, program
from formacad.solvers import precision, type_search
from scripts.diagnose_precision import matched


MOVE = ["move", 0, 0, 0]


class Precision(unittest.TestCase):
    def test_numeric_only(self):
        raw = [
            ["box", 80, 60, 20],
            ["point", "top", 999, 0, 100, 60],
            ["linear", 2, 40, 0],
            ["countersink", "right", 0, 99, 4, 0, 6, 99],
            ["counterbore", "back", 0, 0, 4, 70, 6, 69],
            MOVE,
        ]
        old = copy.deepcopy(raw)
        result = precision.decode(raw)
        self.assertEqual(raw, old)
        self.assertEqual([x[0] for x in result], [x[0] for x in raw])
        self.assertTrue(all(abs(r[2]) < 40 for r in readable.copies(result[1:3])))
        self.assertLess(result[1][4] / (2 * math.tan(math.radians(59))), result[1][5])
        self.assertLess(result[1][5], 20)
        self.assertEqual(result[3][5], 0)
        self.assertLess(result[3][7], 80)
        self.assertLess(abs(result[3][3]), 10)
        self.assertLess(result[4][7], result[4][5])
        self.assertLess(result[4][5], 60)
        program.validate(result)
        self.assertIsNone(precision.decode(None))

    def test_taper_depends_on_entry_face(self):
        for stock in (["box", 80, 70, 30], ["cylinder", 80, 30], ["polygon", 6, 80, 30]):
            with self.subTest(stock=stock[0]):
                top = [stock, ["draft", 10], ["blind", "top", 38, 0, 4, 8], MOVE]
                bottom = copy.deepcopy(top)
                bottom[2][1] = "bottom"
                self.assertEqual(precision.decode_legacy(top), top)
                self.assertLess(precision.decode(top)[2][2], 35)
                self.assertEqual(precision.decode(bottom), bottom)

    def test_tier_entry_requires_tool_to_reach_ledge(self):
        stock = ["revolve", 80, 40, 30, 15]
        for kind, args, ledge in (
            ("through", [], True),
            ("blind", [30], True),
            ("blind", [10], False),
            ("counterbore", [0, 10, 8], False),
            ("counterbore", [0, 10, 30], True),
        ):
            with self.subTest(kind=kind, args=args):
                raw = [stock, [kind, "top", 25, 0, 5, *args], MOVE]
                result = precision.decode(raw)
                self.assertEqual(result[1][2] == 25, ledge)
                if not ledge:
                    self.assertLess(result[1][2], 15)
                self.assertTrue(program.build(result).isValid())
        bottom = [stock, ["blind", "bottom", 25, 0, 4, 20], MOVE]
        self.assertLess(precision.decode(bottom)[1][2], 15)

    def test_keep_duplicate_for_repair(self):
        hole = ["through", "top", 0, 0, 8]
        raw = [["cylinder", 60, 20], hole, hole, MOVE]
        self.assertEqual(precision.decode(raw), raw)

    def test_pattern_assignment(self):
        a = ["countersink", "top", -20, 0, 4, 0, 8, 7]
        b = ["countersink", "top", 20, 0, 5, 0, 9, 10]
        stock = ["revolve", 80, 30, 50, 12]
        self.assertEqual(matched([stock, a, b, MOVE], [stock, b, a, MOVE]), {0: 0, 1: 2, 2: 1})

    def test_recover_turn_and_exclude_held_rays(self):
        def run():
            truth = [["revolve", 80, 44, 40, 14], MOVE]
            code = [["revolve", 80, 15, 40, 14], MOVE]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            first = precision._turned_start(scene, code)
            best, info = precision.continuous(scene, code)
            scene.depth[:, ~scene.fit] = 999
            return best.code, info["chosen"], first == precision._turned_start(scene, code)

        code, choice, invariant = deadline.bounded(120, run)
        self.assertTrue(invariant)
        self.assertTrue(choice.startswith("span+"))
        self.assertAlmostEqual(code[0][2], 44, delta=0.5)

    def test_cone_profile(self):
        # Dense front rays through a cone of mouth 18, pilot 8, shoulder 10.
        xy = np.linspace(0.05, 10, 160)
        depth = np.where(xy < 4, np.nan, np.maximum(0, 18 - 2 * xy))
        zero = np.zeros_like(xy)
        span = 30 * np.ones_like(xy)
        rays = np.column_stack([xy, zero, zero, zero, zero, span, span, depth])
        cut = ["countersink", "top", 0, 0, 8, 0, 18, 14]
        result = precision._cone(rays, [cut], 30)
        self.assertAlmostEqual(result[7], 10, delta=0.5)
