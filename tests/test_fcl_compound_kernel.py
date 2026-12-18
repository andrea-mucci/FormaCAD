"""Public static fixture checks using a small two-stage spur train."""

import unittest
from unittest.mock import patch

from formacad.fcl import compound
from formacad.fcl.kernel import compound as kernel
from tests.test_fcl_compound import stages


def fixture():
    rows = stages("Coral", "Dune")
    rows[0]["gears"] = dict(Blue=18, Coral=20)
    rows[1]["gears"] = dict(Dune=19, Flint=21)
    return rows


class CompoundKernelTests(unittest.TestCase):
    def test_direct_and_reopened_fixture(self):
        rows = fixture()
        view = compound.review(rows, closed=True)
        receipt = kernel.check(rows, closed=True, separation_mm="2.5")
        self.assertFalse(receipt["approved"])
        self.assertEqual(receipt["revision"], view["revision"])
        self.assertEqual(receipt["output_per_input_turn"], "57/70")
        self.assertEqual(receipt["separation_mm"], "2.5")
        for phase in ("direct", "step"):
            result = receipt[phase]
            self.assertEqual((result["solids"], result["pairs"]), (11, 55))
            self.assertEqual(result["boolean_pairs"], 14)
            self.assertAlmostEqual(result["face_separation_mm"], 2.5, places=6)
            for actual, expected in zip(result["centre_distances_mm"], (38, 45), strict=True):
                self.assertAlmostEqual(actual, expected, places=6)
            for actual, expected in zip(result["shaft_lengths_mm"], (20, 37.5, 21), strict=True):
                self.assertAlmostEqual(actual, expected, places=6)
            self.assertAlmostEqual(result["min_radial_mm"], 0.04, places=6)
            self.assertLess(result["max_vertex_error_mm"], 1e-6)
            self.assertLess(result["max_overlap_mm3"], 1e-7)

    def test_invalid_inputs_never_reach_cad(self):
        with patch.object(kernel, "_build") as build:
            for gap in (None, 2, 0.5, True, "0.999999", "20.000001", "-2", "2e0", "shaft"):
                with self.subTest(gap=gap), self.assertRaises(ValueError):
                    kernel.check(fixture(), closed=True, separation_mm=gap)
            with self.assertRaises(ValueError):
                kernel.check(fixture(), separation_mm="1")
            with self.assertRaises(ValueError):
                kernel.check(stages(None, "Dune"), closed=True, separation_mm="1")
            request = fixture()
            request[1]["dimensions"]["key"] = "4.000001"
            with self.assertRaises(ValueError):
                kernel.check(request, closed=True, separation_mm="1")
            preview = compound.review(fixture(), closed=True)
            with self.assertRaises(ValueError):
                kernel.check(preview["stages"], closed=True, separation_mm="1")
            build.assert_not_called()

    def test_missing_intermediate_pocket_and_displaced_key_are_rejected(self):
        import cadquery as cq

        view = compound.review(fixture(), closed=True)
        axis = kernel._layout(view, 2.5)[1]
        lo, hi = kernel._ends(axis)
        shaft = cq.Solid.makeCylinder(7, hi - lo, (38, 0, lo))
        for seat in axis:
            cutter = kernel._block(seat, seat.size.gap)
            with self.assertRaises(ValueError):
                kernel._shaft(axis, shaft)
            (shaft,) = kernel.boolean(shaft, cutter, "cut").Solids()
        cylinder = kernel._shaft(axis, shaft)
        shifted = kernel._block(axis[1], 0).translate((0, 0, 0.01))
        with self.assertRaisesRegex(ValueError, "key ends"):
            kernel._fit(axis[1], cylinder, None, shifted)

    def test_face_contact_is_allowed_but_volume_overlap_is_rejected(self):
        import cadquery as cq

        block = cq.Solid.makeBox(1, 1, 1)
        touching = block.translate((1, 0, 0))
        self.assertEqual(kernel._interference([block, touching])["max_overlap_mm3"], 0)
        with self.assertRaisesRegex(ValueError, "interference"):
            kernel._interference([block, block.translate((0.99, 0, 0))])
