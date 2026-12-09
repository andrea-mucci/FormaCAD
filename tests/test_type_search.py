import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.solvers import program_fit, surface_fit, type_search
from scripts import check_type_search as oracle


class Search(unittest.TestCase):
    def test_siblings_patterns_removal_and_merge(self):
        code = [
            ["box", 80, 70, 30],
            ["fillet", "top", 2],
            ["point", "top", -20, 0, 10, 12],
            ["linear", 2, 30, 0],
            ["countersink", "top", 20, 15, 7, 0, 12, 4],
            ["move", 0, 0, 0],
        ]
        original = copy.deepcopy(code)
        rows = list(type_search.variants(code))
        self.assertEqual(len(rows), 10)
        for _, candidate in rows:
            program.validate(candidate)
        self.assertIn(("remove", [code[0], code[1], code[4], code[5]]), rows)
        self.assertIn(("count", code[:3] + code[4:]), rows)
        self.assertIn(("count", code[:3] + [["linear", 3, 30, 0]] + code[4:]), rows)
        self.assertEqual({r[2][0] for action, r in rows if action == "sibling"}, {"blind", "point"})
        self.assertEqual(sum(action == "rim" for action, _ in rows), 4)
        merged = type_search.merged_start(code)
        self.assertEqual((merged[2][0], merged[4][0]), ("blind", "counterbore"))
        self.assertEqual(merged[4][5], 0)
        self.assertEqual(code, original)

    def test_global_tie_only_for_numeric_improvement(self):
        old = np.array([4.0, 3.0, 1.0])
        better = np.array([4.0, 2.0, 1.0])
        self.assertFalse(type_search.better(better, old))
        self.assertTrue(type_search.better(better, old, continuous=True))
        for bad in (old, [4, 3.1, 0], [4.1, 0, 0], [3.9, 3, 2]):
            self.assertFalse(type_search.better(np.asarray(bad), old, continuous=True))

    def test_fit_rays_do_not_leak_into_held_windows(self):
        seen = np.ones((6, 16, 16), bool)
        actual = np.zeros_like(seen, dtype=float)
        prediction = (actual.copy(), seen.copy())
        fit = program_fit._partition(16)
        actual[:, fit] = 999
        seen[:, fit] = False
        self.assertEqual(program_fit._held_error(actual, seen, prediction, ~fit), (0.0, 0.0))

    def test_scan_yaw_limits_preserve_historical_bounds(self):
        code = [["box", 80, 70, 30], ["draft", 14], ["yaw", 14], ["move", 0, 0, 0]]
        fields = list(surface_fit.variables(code))
        self.assertEqual(surface_fit._limits(code, fields)[1][3:5].tolist(), [15, 15])
        self.assertEqual(
            surface_fit._limits(code, fields, scan_frame=True)[1][3:5].tolist(), [15, 17]
        )

    def test_swap_and_strict_held_guard(self):
        # Fork before initializing native CAD threads.
        def run():
            truth = [["box", 80, 70, 30], ["point", "top", 0, 0, 15, 12], ["move", 0, 0, 0]]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            swapped = oracle.swap(truth, 888)[0]
            start = type_search.merged_start(truth)
            fitted, info = type_search.refine(start, obs)
            return truth, swapped, fitted, info

        truth, swapped, fitted, info = bounded(120, run)
        for i, j, _ in surface_fit.variables(truth):
            self.assertLessEqual(abs(swapped[i][j] - truth[i][j]), 1)
        self.assertEqual(swapped[1][0], "blind")
        self.assertEqual(info["tried"], 6)
        self.assertTrue(info["changed_type"])
        self.assertEqual(fitted[1][0], "point")
        for key in ("initial", "search_pose_only", "continuous_score"):
            self.assertLess(info["final"]["worst"], info[key]["worst"])
            self.assertLessEqual(info["final"]["mean"], info[key]["mean"])

    def test_cut_only_proposal_keeps_stock_and_placement(self):
        code = [["box", 80, 70, 30], ["blind", "top", 0, 0, 10, 8], ["move", 0, 0, 0]]
        full = [["box", 81, 70, 30], ["blind", "top", 0, 0, 10, 10], ["move", 0, 0, 1]]
        scene = type_search.Scene.__new__(type_search.Scene)
        scene.obs = dict(center_mm=np.zeros(3))
        scene.depth = scene.seen = scene.fit = None

        def render(rows, angles):
            return SimpleNamespace(code=rows, cost=abs(rows[0][1] - 80))

        with (
            patch.object(surface_fit, "exterior", return_value=(full, [0, 0, 0])),
            patch.object(surface_fit, "cuts", return_value=full),
            patch.object(scene, "render", side_effect=render) as renderer,
        ):
            best = scene.fit_numbers(code, code, [0, 0])
        self.assertEqual(renderer.call_count, 2)
        self.assertEqual(best.code, [code[0], full[1], code[2]])

    def test_timeout_and_oracle_denominator(self):
        obs = dict(center_mm=np.zeros(3), pitch_mm=np.array(1.0))
        for prefix in camera.VIEWS:
            obs[prefix + "depth_mm"] = np.zeros((3, 64, 64))
            obs[prefix + "mask"] = np.ones((3, 64, 64), bool)
        start = [["box", 80, 70, 30], ["move", 0, 0, 0]]
        with patch.object(type_search, "bounded", side_effect=TimeoutError):
            result, info = type_search.refine(start, obs)
        self.assertEqual(result, start)
        self.assertFalse(info["accepted"] or info["continuous_accepted"])
        rows = [
            dict(kind="sibling", failure="timeout"),
            dict(kind="sibling", ineligible=True),
            dict(kind="sibling", cuts=4, fit=info, close=True, restored=True),
        ]
        total = oracle.summary(rows)["total"]
        self.assertEqual((total["attempted"], total["failures"], total["restored"]), (2, 2, 0))
