"""Regression cases for editing named inputs and rebuilding the affected bodies."""

from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest

from formacad.data.design_schema import Program
from formacad.kernel import design
from formacad.kernel.program import reopen


def ring():
    return Program(
        ("ring", "seat"),
        dict(diameter=50, bore=18, height=12, wall=4, clearance=0.4, tolerance=0.05),
    )


def planted():
    return Program(
        ("planter", "spiral", "drain", "saucer"),
        dict(
            diameter=100,
            height=110,
            wall=3,
            floor=8,
            clearance=2,
            ribs=8,
            twist=60,
            drains=6,
            bore=5,
        ),
    )


def derived(source):
    return {link["name"]: link["value"] for link in design.graph(source)["links"]}


class DesignKernelTests(unittest.TestCase):
    def test_edit_moves_drills_and_preserves_depth(self):
        source = Program(
            ("plate", "drill", "pocket"),
            dict(length=95, width=70, thickness=10, inset=12, bore=6, diameter=18, depth=4),
        )
        plate = design.build(design.edit(source, length=110, thickness=12))["plate"]
        self.assertAlmostEqual(plate.Volume(), 110 * 70 * 12 - math.pi * (36 * 12 + 81 * 4))
        for x, y in product((-43, 43), (-23, 23)):
            self.assertFalse(plate.isInside((x, y, 4)))
        self.assertTrue(plate.isInside((0, 0, 7)))
        self.assertFalse(plate.isInside((0, 0, 9)))
        for invalid in (
            dict(depth=10),
            dict(diameter=69.5),
            dict(inset=3),
            dict(inset=33),
            dict(diameter=64, inset=24),
            dict(width=-1),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                design.edit(source, **invalid)
        self.assertEqual(source.values["length"], 95)

    def test_ring_and_seat_share_nominal_and_tolerance_stack(self):
        source = ring()
        record = json.loads(json.dumps(design.graph(source)))
        self.assertEqual(record["parts"], ["ring", "seat"])
        # Changing a *reported* link cannot bypass regeneration from source.
        for node in record["links"]:
            if node["name"] == "seat.inner_diameter":
                node["value"] = 1
        updated = design.edit(Program.from_dict(record["program"]), diameter=57, height=20)
        links = derived(updated)
        self.assertAlmostEqual(links["seat.inner_diameter"], 57.4)
        self.assertAlmostEqual(links["fit.min_diametral"], 0.3)
        self.assertAlmostEqual(links["fit.max_diametral"], 0.5)
        self.assertAlmostEqual(links["fit.nominal_radial"], 0.2)
        parts = design.build(updated)
        self.assertTrue(parts["ring"].isInside((28.4, 0, 19)))
        self.assertTrue(parts["seat"].isInside((28.8, 0, 19)))
        for solid in parts.values():
            self.assertFalse(solid.isInside((28.6, 0, 19)))
        self.assertAlmostEqual(derived(source)["seat.inner_diameter"], 50.4)

    def test_reject_unsafe_edits_without_changing_parent(self):
        source = ring()
        for invalid in (
            {"seat.inner_diameter": 54},
            {"diameter": True},
            {"height": float("inf")},
            {"bore": 49},
            {"tolerance": 0.2},
            {"clearance": 0.09},
            {"wall": 0.51},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                design.edit(source, **invalid)
        self.assertEqual(source, ring())
        self.assertEqual(set(design.build(source)), {"ring", "seat"})

    def test_saucer_tracks_wall_floor_and_rib_envelope(self):
        source = planted()
        updated = design.edit(source, diameter=116, wall=4, floor=7, drains=5)
        links = derived(updated)
        self.assertEqual(links["saucer.inner_radius"], 62)
        self.assertEqual(links["saucer.outer_radius"], 66)
        parts = design.build(updated)
        self.assertAlmostEqual(parts["saucer"].BoundingBox().zmin, -7)
        self.assertAlmostEqual(parts["saucer"].BoundingBox().zmax, 12)
        self.assertAlmostEqual(parts["planter"].BoundingBox().zmin, 0, places=5)
        for i in range(5):
            angle = i * math.tau / 5
            point = (29 * math.cos(angle), 29 * math.sin(angle), 3)
            self.assertFalse(parts["planter"].isInside(point))
        self.assertTrue(parts["planter"].isInside((0, 0, 3)))
        self.assertTrue(parts["saucer"].isInside((0, 0, -3)))
        with tempfile.TemporaryDirectory() as work:
            for name, part in parts.items():
                reopen(part, Path(work) / f"{name}.step")

    def test_edited_twist_preserves_relief_between_interpolation_nodes(self):
        for ribs, diameter, twist in ((4, 240, -100), (16, 70, 120)):
            p = design.edit(planted(), ribs=ribs, diameter=diameter, twist=twist)
            part = design.build(p)["planter"]
            faces = [f for f in part.Faces() if f.geomType() == "BSPLINE"]
            self.assertEqual(len(faces), ribs)
            face = faces[0]
            u0, u1, v0, v1 = face.uvBounds()
            for i, j in product(range(25), range(5)):
                xyz = face.positionAt(u0 + (u1 - u0) * i / 24, v0 + (v1 - v0) * j / 4)
                angle = math.atan2(xyz.y, xyz.x) - math.radians(twist) * xyz.z / 110
                expected = diameter / 2 + 1 - math.cos(ribs * angle)
                self.assertAlmostEqual(math.hypot(xyz.x, xyz.y), expected, delta=0.002)

    def test_reject_overlaps_and_excessive_native_work(self):
        for invalid in (
            dict(drains=20, bore=10),
            dict(wall=24, bore=3),
            dict(drains=2.1),
            dict(floor=110),
            dict(twist=0),
            dict(twist=250),
            dict(ribs=10000),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                design.edit(planted(), **invalid)
