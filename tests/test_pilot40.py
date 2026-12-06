import unittest
from cadbench import pilot40 as p


class PilotTests(unittest.TestCase):
    def test_energy(self):
        b = p.budget(0.36, 10000, 150, 0.30)
        self.assertAlmostEqual(b["electricity_cost"], 0.045)
        self.assertAlmostEqual(b["hours"], 1)
        with self.assertRaises(ValueError):
            p.budget(1, 100, float("nan"), 0)

    def test_cpu_training_step(self):
        r = p.measure(64, 1, "cpu", 2, 1)
        self.assertTrue(r["synthetic_editor_only"])
        self.assertGreater(r["seconds_per_step"], 0)
        self.assertIsNone(r["peak_allocated_bytes"])
