"""Invented dimensional receipts for both inspection phases."""

import unittest
from copy import deepcopy

from formacad.fcl.spec import Design
from formacad.inspect.transmission_fit import inspect_fit


class FitInspection(unittest.TestCase):
    def setUp(self):
        self.design = Design.parse(
            "transmission module=2 driver=26 driven=32 face=shaft shaft=14 key=module*2 gap=0.1 backlash=gap*2"
        )
        stack = dict(
            shaft_diameter_mm=14,
            bore_mm=14.1,
            key_length_mm=10,
            key_side_mm=0.05,
            volume_mm3=dict(key=160),
            radial_mm=[0.05] * 3,
        )
        phase = dict(solids=14, centre_mm=58, input=stack, output=deepcopy(stack))
        self.receipt = dict(
            status="preview",
            result=dict(direct=phase, step=deepcopy(phase), motion=dict(ratio=-26 / 32)),
        )

    def test_exact_half_clearance_is_not_key_width(self):
        report = inspect_fit(self.design, self.receipt)
        for k in ("direct", "step"):
            self.assertLess(report[k]["max_error_mm"], 1e-10)
            self.assertEqual(report[k]["stacks"], 2)

    def test_mismatch_on_any_member_invalidates_receipt(self):
        for phase in ("direct", "step"):
            for role in ("input", "output"):
                for bad in (
                    dict(key_side_mm=4),
                    dict(key_side_mm=0.1),
                    dict(radial_mm=[0.05, 0.05, 0.1]),
                    dict(bore_mm=14.05),
                    dict(shaft_diameter_mm=float("nan")),
                    dict(volume_mm3=dict(key=150)),
                ):
                    receipt = deepcopy(self.receipt)
                    receipt["result"][phase][role].update(bad)
                    with self.assertRaises(ValueError):
                        inspect_fit(self.design, receipt)

    def test_order_changes_even_when_centre_distance_matches(self):
        self.receipt["result"]["motion"]["ratio"] = -32 / 26
        with self.assertRaises(ValueError):
            inspect_fit(self.design, self.receipt)
