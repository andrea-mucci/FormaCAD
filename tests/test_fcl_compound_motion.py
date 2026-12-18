"""Public geometry and rejection tests for the coupled motion screen."""

import unittest
from fractions import Fraction
from unittest.mock import patch

from formacad.eval import fcl_compound_motion as benchmark
from formacad.fcl import compound
from formacad.fcl.kernel import compound as fixture
from formacad.fcl.kernel import compound_motion as motion
from tests.test_fcl_compound_kernel import fixture as request


class MotionTests(unittest.TestCase):
    def test_signed_coupling_and_distinct_mesh_phases(self):
        axes = fixture._layout(compound.review(request(), closed=True), 2.5)
        sizes = axes[0][0].size, axes[2][0].size
        samples = [motion._turns(sizes, i) for i in range(motion.SAMPLES)]
        for i, turns in enumerate(samples):
            motion._balance(sizes, turns, i)
            a, shared, b = turns
            self.assertEqual(a, -shared * Fraction(20, 18))
            self.assertEqual(b, a * Fraction(57, 70))
        for count in (20, 19):
            phases = {(shared * count) % 1 for _, shared, _ in samples}
            self.assertEqual(len(phases), motion.SAMPLES)
        a, shared, b = samples[1]
        for invalid in ((a, -shared, b), (a, shared, -b), (a + 1, shared, b)):
            with self.assertRaises(ValueError):
                motion._balance(sizes, invalid, 1)

    def test_only_complete_compatible_pairs_reach_cad(self):
        with patch.object(fixture, "_build") as build:
            for distance in (True, 1, "0.5", "20.1", "module"):
                with self.assertRaises(ValueError):
                    motion.check(request(), closed=True, separation_mm=distance)
            with self.assertRaises(ValueError):
                motion.check(request(), separation_mm="2")
            rows = request()
            rows[1]["intermediate"] = None
            with self.assertRaises(ValueError):
                motion.check(rows, closed=True, separation_mm="2")
            rows = request()
            rows[0]["dimensions"]["key"] = "4.01"
            with self.assertRaises(ValueError):
                motion.check(rows, closed=True, separation_mm="2")
            build.assert_not_called()

    def test_step_disagreement_or_missing_measurement_fails_closed(self):
        reading = dict(witness_turns=["1", "-0.9", "57/70"], min_sampled_tooth_gaps_mm=[0.1, 0.1])
        for bad in (
            reading | dict(min_sampled_tooth_gaps_mm=[0.1, 0.10001]),
            reading | dict(witness_turns=["1", "-0.9", "-57/70"]),
            {},
        ):
            with (
                patch.object(fixture, "_build"),
                patch.object(motion, "assembly", return_value=(reading, bad)),
                self.assertRaises(ValueError),
            ):
                motion.check(request(), closed=True, separation_mm="1")

    def test_actual_solids_direct_and_reopened_with_faults(self):
        inspect = motion._Motion.inspect
        seen = []

        def probe(train):
            for kind, reason, fault in benchmark._faults(train):
                with self.assertRaisesRegex(ValueError, reason):
                    fault()
                seen.append(kind)
            return inspect(train)

        with patch.object(motion._Motion, "inspect", probe):
            receipt = motion.check(request(), closed=True, separation_mm="2.5")
        self.assertEqual(seen, ["ratio", "key", "phase", "phase"] * 2)
        self.assertFalse(receipt["approved"])
        self.assertEqual(receipt["output_per_input_turn"], "57/70")
        for stage in ("direct", "step"):
            result = receipt[stage]
            self.assertEqual(result["static"]["solids"], 11)
            self.assertEqual(result["mesh_tests"], 254)
            self.assertGreater(min(result["min_sampled_tooth_gaps_mm"]), 0.03)
            self.assertEqual(result["witness_keys"], 4)
            self.assertEqual(result["witness"]["pairs"], 55)
            self.assertLess(result["witness"]["max_overlap_mm3"], 1e-7)
            a, shared, b = map(Fraction, result["witness_turns"])
            self.assertEqual(shared, -Fraction(37, 127))
            self.assertEqual((shared / a, b / shared), (-Fraction(9, 10), -Fraction(19, 21)))
