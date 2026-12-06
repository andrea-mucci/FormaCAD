import unittest
from unittest.mock import patch

import numpy as np
import torch

from formacad.data import axial_examples, metrology_panel, opposing
from formacad.eval import metrology, scope_check
from formacad.inspect import uncertainty
from formacad.kernel import axial_program
from formacad.models import axial
from formacad.solvers import measured_stock


class MetrologyTests(unittest.TestCase):
    def test_frozen_and_disjoint(self):
        panel = metrology_panel.frozen()
        self.assertEqual({k: len(v) for k, v in panel.items()}, metrology_panel.COUNTS)
        with patch.object(
            metrology_panel, "recipe", return_value=axial_examples.recipe("train", 0)
        ):
            with self.assertRaises(ValueError):
                metrology_panel.frozen()

    def test_solver_uses_only_camera_and_translates(self):
        for i in range(4):
            truth = axial_examples.recipe("train", i)
            obs = opposing.capture(truth, 950 + i)[1]
            original = measured_stock.predict_solver(obs)
            self.assertEqual(
                (original["solid"], original["through"]), (truth["solid"], truth["through"])
            )
            offset = np.array([15, -17, 22])
            moved = measured_stock.predict_solver(
                dict(obs, points_mm=None, normals=None, center_mm=obs["center_mm"] + offset)
            )
            np.testing.assert_allclose(moved["center"], np.array(original["center"]) + offset)
            for field in axial_program.DIMENSIONS:
                self.assertAlmostEqual(original[field], moved[field])

    def test_pairing_and_failures(self):
        torch.manual_seed(45)
        nets = [axial.AxialEncoder().eval() for _ in range(2)]
        case = metrology.evaluate(
            metrology.Controls(), nets, 996, axial_examples.recipe("train", 0)
        )
        for arm in case.values():
            pairs = arm["scores"]
            pairs[0]["network"] = None
            rows = metrology.ladder([pairs])
            self.assertEqual(rows["solver"]["attempts"], 1)
            self.assertEqual(rows["network"]["attempts"], 2)
            self.assertLessEqual(rows["network"]["measured"], 1)
            self.assertLessEqual(rows["network"]["curve"][-1]["coverage"], 0.5)
            pairs[1]["box"] = None
            with self.assertRaises(ValueError):
                metrology.ladder([pairs])

    def test_perfect_replies_cannot_fix_wrong_topology(self):
        truth = axial_examples.recipe("train", 0)
        wrong = axial_program.edit(
            truth,
            through=not truth["through"],
            depth=truth["height"] / 2 if truth["through"] else truth["height"],
        )
        calibration = uncertainty.calibrate([(truth, None)] * 96)
        cases = [
            dict(solver=wrong, scores=[dict(solver=dict(passed=False))]),
            dict(solver=None, scores=[dict(solver=None)]),
        ]
        result = metrology.policy(calibration, cases, [truth, truth])
        self.assertEqual(
            (result["asked"], result["answered"], result["with_supplied_pass"]), (2, 0, 0)
        )
        records = {v: dict(views=v, calibration=calibration) for v in (3, 6)}
        for row in scope_check.challenge(records, count=1).values():
            self.assertEqual(
                row["attempts"], row["no_fit"] + row["asks_with_fit"] + row["wrong_review"]
            )
