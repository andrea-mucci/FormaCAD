import unittest

from formacad.eval import axial_confirmation as confirmation


class Confirmation(unittest.TestCase):
    def test_frozen_disjoint_and_balanced(self):
        specs = confirmation.registry()
        self.assertEqual(confirmation.digest(specs), confirmation.FINGERPRINT)
        for solid in ("box", "cylinder"):
            for through in (False, True):
                group = [p for p in specs if p["solid"] == solid and p["through"] == through]
                self.assertEqual(len(group), 16)
                self.assertTrue(confirmation.reference(group[0]).isValid())

    def test_paired_failure_accounting(self):
        with self.assertRaises(ValueError):
            confirmation.compare([])
        failed = dict.fromkeys(confirmation.RUNGS)
        result = confirmation.compare([[failed] * 4] * 64)
        self.assertEqual(result["arms"]["visible"]["network"]["attempts"], 128)
        self.assertEqual(result["visible_minus_original"]["network"]["passed"], [0.0, 0.0, 0.0])
        self.assertEqual(confirmation.render(result).count("| f ·"), 2)
