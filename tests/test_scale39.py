import unittest
from cadbench.scale39 import estimate


class BudgetTests(unittest.TestCase):
    def test_sparse_storage_and_active_work(self):
        a = estimate(1000, 50, 15, 250, 5.54, 1024)
        self.assertEqual(a["gpu_hours"], 5000000)
        self.assertEqual(a["rental_usd"], 27700000)
        self.assertEqual(a["bf16_weights_gb"], 2000)
        self.assertEqual(a["training_state_gb_at_16_bytes_per_parameter"], 16000)
        b = estimate(1000, 1000, 15, 250, 5.54, 2048)
        self.assertAlmostEqual(b["days_at_sustained_rate"] / a["days_at_sustained_rate"], 10)

    def test_reservation(self):
        a = estimate(14, 14, 0.28, 400, 5.85, 64, 14)
        self.assertLess(a["rental_usd"], a["billed_usd"])
        self.assertAlmostEqual(a["billed_usd"], 125798.4)
        b = estimate(32, 32, 0.64, 250, 5.85, 64, 14)
        self.assertEqual(b["billed_usd"], b["rental_usd"])
        with self.assertRaises(ValueError):
            estimate(14, 14, 0.28, 400, 5.85, 64, -1)

    def test_invalid(self):
        for args in [(1, 2, 1, 1, 1, 1), (1, 1, 1, float("nan"), 1, 1), (1, 1, 1, 1, 1, 0)]:
            with self.assertRaises(ValueError):
                estimate(*args)
