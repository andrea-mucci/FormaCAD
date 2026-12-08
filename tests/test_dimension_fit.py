import os
import signal
import time
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.solvers import program_fit, surface_fit
from scripts import check_dimension_fit as oracle


class NativeDeadline(unittest.TestCase):
    def test_isolation_large_transfer_failure_and_recovery(self):
        self.assertNotEqual(bounded(5, os.getpid), os.getpid())
        blob = bytes(2**20)
        self.assertEqual(bounded(5, lambda: blob), blob)
        with self.assertRaises(RuntimeError):
            bounded(5, lambda: os.kill(os.getpid(), signal.SIGKILL))
        with self.assertRaises(TimeoutError):
            bounded(0.1, time.sleep, 10)
        self.assertEqual(bounded(5, bounded, 2, sum, [1, 2]), 3)

    def test_timeout_never_releases_a_draft(self):
        obs = dict(center_mm=np.zeros(3), pitch_mm=np.array(1.0))
        for prefix in camera.VIEWS:
            obs[prefix + "depth_mm"] = np.zeros((3, 64, 64))
            obs[prefix + "mask"] = np.ones((3, 64, 64), bool)
        code = [["box", 70, 60, 30], ["move", 0, 0, 0]]
        with patch.object(program_fit, "bounded", side_effect=TimeoutError) as call:
            result, info = program_fit.refine(code, obs)
        self.assertEqual(call.call_args.args[0], 60)
        self.assertEqual(result, code)
        self.assertFalse(info["accepted"] or info["fit_accepted"])


class DimensionFit(unittest.TestCase):
    def test_variables_preserve_structure(self):
        code = [
            ["polygon", 6, 80, 40],
            ["draft", 2],
            ["fillet", "top", 1],
            ["chamfer", "bottom", 2],
            ["counterbore", "top", 2, 3, 7, 0, 12, 4],
            ["linear", 2, 18, -1],
            ["yaw", 4],
            ["move", 0, 1, 2],
        ]
        fields = list(surface_fit.variables(code))
        self.assertEqual(
            [k for _, _, k in fields],
            [
                "width",
                "height",
                "angle",
                "size",
                "size",
                "x",
                "y",
                "diameter",
                "mouth",
                "shoulder",
                "dx",
                "dy",
                "angle",
                "x",
                "y",
                "z",
            ],
        )
        lo, hi = surface_fit._limits(code, fields)
        values = np.array([code[i][j] for i, j, _ in fields])
        self.assertTrue(np.all((values - lo <= 4) & (hi - values <= 4)))
        self.assertTrue(np.all((lo <= values) & (hi >= values)))

    def test_held_rays_cannot_change_cut_evidence(self):
        rng = np.random.default_rng(42)
        depth = rng.normal(size=(6, 64, 64))
        seen = rng.random(depth.shape) > 0.25
        fit = program_fit._partition(64)
        stock = (np.ones_like(depth), np.ones_like(seen))
        before = surface_fit._evidence(depth, seen, fit, stock, 1.0)
        depth[:, ~fit] += 900
        seen[:, ~fit] = ~seen[:, ~fit]
        for a, b in zip(before, surface_fit._evidence(depth, seen, fit, stock, 1.0), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_cut_and_step_recovery_requires_held_improvement(self):
        def run():
            truth = [
                ["box", 84, 62, 30],
                ["blind", "top", -20, 5, 12, 8],
                ["linear", 2, 35, 0],
                ["move", 0, 0, 0],
            ]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            start = [truth[0], ["blind", "top", -18, 4, 10, 6], ["linear", 2, 33, 1], truth[-1]]
            result, info = program_fit.refine(start, obs)
            return truth, start, result, info

        truth, start, result, info = bounded(90, run)
        self.assertTrue(info["fit_accepted"], info)
        self.assertLess(info["final"], min(info["initial"], info["pose_only"]))
        self.assertLessEqual(info["final_mean"], min(info["initial_mean"], info["pose_only_mean"]))
        for i, j, _ in surface_fit.variables(start):
            self.assertLessEqual(abs(result[i][j] - start[i][j]), 4)
            self.assertLessEqual(abs(result[i][j] - truth[i][j]), 1)

    def test_oracle_denominator(self):
        indices = list(oracle.indices(10000000, 500))
        self.assertEqual(len(set(indices)), 500)
        self.assertEqual({n for _, n in indices}, {1, 2})
        failed = dict(
            cuts=1,
            failure="timeout",
            before=oracle.readability.empty(),
            after=oracle.readability.empty(),
        )
        counts = oracle.summary([failed])["all"]
        self.assertEqual(
            (counts["attempted"], counts["failed"], counts["after"]["complete"]), (1, 1, 0)
        )
