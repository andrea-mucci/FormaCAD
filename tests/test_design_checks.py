"""Drawing-based acceptance tests for live and reopened text designs."""

from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from formacad.data.design_schema import Program
from formacad.inspect.design_checks import check, reopen
from formacad.kernel.design import build, edit


def _exchange(program, *solids):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "drawing.step"
        cq.Compound.makeCompound(solids).exportStep(str(path))
        return reopen(program, path)


class DesignCheckTests(unittest.TestCase):
    def test_rejects_repositioned_holes_with_the_same_volume(self):
        drawing = Program(
            ("plate", "drill", "pocket"),
            dict(length=92, width=64, thickness=8, bore=6, inset=12, diameter=17, depth=2),
        )
        plate = build(drawing)
        self.assertTrue(all(check(drawing, plate).values()))
        moved = edit(drawing, inset=11)
        self.assertFalse(check(moved, plate)["cuts"])
        self.assertFalse(_exchange(moved, plate["plate"])["cuts"])

    def test_linked_edit_and_stale_seat(self):
        drawing = Program(
            ("ring", "seat"),
            dict(diameter=44, bore=16, height=10, wall=4, clearance=0.4, tolerance=0.05),
        )
        earlier = build(drawing)
        larger = edit(drawing, diameter=50)
        actual = build(larger)
        self.assertTrue(all(check(larger, actual).values()))
        self.assertTrue(all(_exchange(larger, actual["seat"], actual["ring"]).values()))
        stale = dict(actual, seat=earlier["seat"])
        self.assertFalse(check(larger, stale)["clearance"])
        self.assertFalse(_exchange(larger, *stale.values())["seat"])
        extra = cq.Solid.makeBox(1, 1, 1)
        self.assertFalse(_exchange(larger, *actual.values(), extra)["components"])

    def test_nominal_fit_can_fail_at_limits_or_if_shifted(self):
        drawing = Program(
            ("ring", "seat"),
            dict(diameter=50, bore=16, height=10, wall=4, clearance=0.3, tolerance=0.05),
        )
        parts = build(drawing)
        loose = Program(drawing.ops, dict(drawing.values, tolerance=0.16))
        limits = check(loose, parts)
        self.assertTrue(limits["clearance"])
        self.assertFalse(limits["worst_case"])
        parts["seat"] = parts["seat"].translate((0.2, 0, 0))
        self.assertFalse(check(drawing, parts)["seat"])

    def test_helix_direction_drains_and_linked_saucer(self):
        drawing = Program(
            ("planter", "spiral", "drain", "saucer"),
            dict(
                diameter=90,
                height=110,
                wall=3,
                floor=6,
                ribs=4,
                twist=-90,
                drains=5,
                bore=6,
                clearance=2,
            ),
        )
        parts = build(drawing)
        self.assertTrue(all(check(drawing, parts).values()))
        self.assertTrue(all(_exchange(drawing, parts["saucer"], parts["planter"]).values()))
        # Opposite twist has identical cap geometry. Detect the mismatch in between.
        self.assertFalse(check(edit(drawing, twist=90), parts)["relief"])
        self.assertFalse(check(edit(drawing, drains=4), parts)["walls_and_drains"])
        self.assertFalse(check(edit(drawing, wall=4), parts)["saucer"])

    def test_solid_base_cannot_substitute_for_drains(self):
        drawing = Program(
            ("planter", "drain"),
            dict(diameter=80, height=110, wall=3, floor=6, drains=5, bore=6),
        )
        blank = Program(("planter",), dict(diameter=80, height=110, wall=3, floor=6))
        solid = build(blank)
        self.assertTrue(all(check(blank, solid).values()))
        self.assertFalse(all(check(drawing, solid).values()))
