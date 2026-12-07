import unittest
from unittest.mock import patch

from formacad.cli import measured_draft
from formacad.eval import paired_stock
from formacad.eval.baselines import RUNGS


class PairedStock(unittest.TestCase):
    def test_supported_draft_has_no_learned_fallback(self):
        obs = object()
        with patch.object(measured_draft.measured_stock, "predict_solver") as fit:
            measured_draft.predict_solver(obs)
            fit.assert_called_once_with(obs, draft=None)
            with self.assertRaises(TypeError):
                measured_draft.predict_solver(obs, draft={})

    def test_frozen_distinct_panel(self):
        cases = paired_stock.panel()
        self.assertEqual(len(cases), 256)
        self.assertEqual((cases[0][0], cases[-1][0]), (5411000, 5411255))

    def test_no_disagreement_still_has_uncertainty(self):
        result = paired_stock.contrast([(False, False)] * 256)
        self.assertEqual(result["mean"], 0)
        self.assertAlmostEqual(result["high"], 1 - (0.05 / 8) ** (1 / 256))
        self.assertEqual(result["low"], -result["high"])
        self.assertLess(result["high"], paired_stock.MIN_GAIN)
        result = paired_stock.contrast([(True, False), (False, True), (True, False)])
        self.assertEqual((result["wins"], result["losses"]), (2, 1))
        self.assertAlmostEqual(result["mean"], 1 / 3)

    @patch.object(paired_stock, "COUNT", 2)
    def test_refusal_counts_once_per_design_and_fit(self):
        good = dict(errors=[0.1] * 8, score=0.9, passed=True, operations=True, topology=True)
        first = dict.fromkeys(RUNGS, good)
        second = dict(first, network_solver=None)
        cases = [dict(capture=i, scores=[first, second]) for i in range(2)]
        result = paired_stock.summarize(cases)
        self.assertFalse(result["keep_learned_start"])
        self.assertEqual(result["primary"]["4402"]["losses"], 2)
        rows = result["arms"]["6"]["rungs"]
        self.assertEqual(rows["solver"]["attempts"], 2)
        self.assertEqual(rows["network_solver"]["attempts"], 4)
        self.assertEqual(rows["network_solver"]["measured"], 2)
        with self.assertRaises(ValueError):
            paired_stock.summarize(cases[:1])
        with self.assertRaises(ValueError):
            paired_stock.summarize(cases[:1] * 2)
        del second["network"]
        with self.assertRaises(ValueError):
            paired_stock.summarize(cases)
