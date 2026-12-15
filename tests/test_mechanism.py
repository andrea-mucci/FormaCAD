"""Mating dimensions, linked revisions and obstruction regressions for editable assemblies."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from formacad.data.design_schema import Program
from formacad.inspect import design_checks, design_review
from formacad.kernel import design
from tests.test_design_kernel import planted


def mechanism(spacer=True):
    ops = ("shaft", "bushings", "housing") + (("spacer",) if spacer else ())
    return Program(
        ops,
        dict(
            diameter=20,
            length=128,
            wall=4,
            height=15,
            flange=3,
            clearance=0.4,
            tolerance=0.05,
            span=64,
            shell=6,
        ),
    )


def exchange(program, bodies):
    with tempfile.TemporaryDirectory() as work:
        step = Path(work) / "parts.step"
        cq.Compound.makeCompound(list(reversed(bodies.values()))).exportStep(str(step))
        return design_checks.reopen(program, step)


class MechanismTests(unittest.TestCase):
    def test_outer_cylinder_is_not_a_drain_outlet(self):
        source = planted()
        plain = Program(
            ("planter", "drain", "saucer"),
            {k: v for k, v in source.values.items() if k not in {"ribs", "twist"}},
        )
        self.assertTrue(all(exchange(plain, design.build(plain)).values()))

    def test_graph_rebuilds_both_fits_and_the_spacer(self):
        source = mechanism()
        original = design.graph(source)
        self.assertEqual(design_review.read_graph(original), source)
        self.assertEqual(original["schema"], "formacad.design.graph.v2")
        self.assertEqual(len(original["parts"]), 5)
        changed = design.edit(source, diameter=22, span=72, height=14, flange=4, clearance=0.6)
        links = {node["name"]: node["value"] for node in design.graph(changed)["links"]}
        for key, value in {
            "bushing.inner_diameter": 22.6,
            "bushing.outer_diameter": 30.6,
            "bushing.flange_diameter": 34.6,
            "housing.inner_diameter": 31.2,
            "housing.outer_diameter": 43.2,
            "spacer.length": 44,
            "shaft.projection": 24,
            "fit.min_diametral": 0.5,
            "fit.max_diametral": 0.7,
        }.items():
            self.assertAlmostEqual(links[key], value)
        self.assertEqual(design.graph(source), original)
        original["links"][1]["value"] += 1
        with self.assertRaises(ValueError):
            design_review.read_graph(original)
        for drawing in (source, changed):
            with tempfile.TemporaryDirectory() as work:
                checks = design_review.inspect(drawing, Path(work), components=True)
                self.assertTrue(checks["reopened"]["contacts"])
                self.assertTrue(checks["reopened"]["worst_case"])
                self.assertTrue(checks["reopened"]["insertion"])

    def test_optional_spacer_and_both_axial_landings_survive_exchange(self):
        for present in (True, False):
            source = mechanism(present)
            parts = design.build(source)
            self.assertEqual(list(parts), design.graph(source)["parts"])
            self.assertEqual("spacer" in parts, present)
            self.assertTrue(all(exchange(source, parts).values()))
            self.assertFalse(design_checks.check(mechanism(not present), parts)["components"])
            self.assertAlmostEqual(parts["bushing_lower"].BoundingBox().zmin, -35)
            self.assertAlmostEqual(parts["bushing_upper"].BoundingBox().zmax, 35)
            self.assertTrue(parts["bushing_upper"].isInside((15, 0, 33)))
            self.assertTrue(parts["housing"].isInside((15, 0, 31)))
            self.assertFalse(any(body.isInside((10.1, 0, 24)) for body in parts.values()))
            self.assertFalse(any(body.isInside((14.3, 0, 24)) for body in parts.values()))

    def test_reject_stale_misaligned_or_displaced_components(self):
        source = mechanism()
        bodies = design.build(source)
        stale = design.build(design.edit(source, diameter=21))["housing"]
        self.assertFalse(design_checks.check(source, dict(bodies, housing=stale))["clearance"])
        for part, shift, key in (
            ("bushing_lower", (0, 0, -0.5), "contacts"),
            ("shaft", (0.18, 0, 0), "worst_case"),
            ("spacer", (0, 0, 1), "contacts"),
            ("shaft", (0.25, 0, 0), "insertion"),
        ):
            moved = {**bodies, part: bodies[part].translate(shift)}
            with self.subTest(part=part):
                self.assertFalse(design_checks.check(source, moved)[key])
                self.assertFalse(exchange(source, moved)[key])
        loose = Program(source.ops, dict(source.values, tolerance=0.21))
        checks = design_checks.check(loose, bodies)
        self.assertTrue(checks["clearance"])
        self.assertFalse(checks["worst_case"])

    def test_path_rejects_wrong_side_and_trapped_spacer_at_same_final_geometry(self):
        bodies = design.build(mechanism())
        measured = {name: design_checks._cylinders(body) for name, body in bodies.items()}
        lower = ("bushing_lower", -1)
        upper = ("bushing_upper", 1)
        sleeve = ("spacer", 1)
        pin = ("shaft", 1)
        self.assertTrue(design_checks._axial_insertion(measured, [lower, sleeve, upper, pin]))
        for sequence in (
            [("bushing_lower", 1), sleeve, upper, pin],
            [lower, upper, sleeve, pin],
            [lower, upper, pin],
            [lower, sleeve, upper, pin, pin],
        ):
            with self.subTest(sequence=sequence):
                self.assertFalse(design_checks._axial_insertion(measured, sequence))

    def test_reject_conflicts_before_building(self):
        initial = mechanism()
        for change in (
            {"length": 70},
            {"flange": 32},
            {"span": 30},
            {"height": 34},
            {"clearance": 0.1},
            {"tolerance": 0.2},
            {"wall": 1.4},
            {"shell": 1},
            {"spacer.length": 2},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                design.edit(initial, **change)

    def test_drainage_recess_keeps_each_outlet_clear_after_edits(self):
        for drawing in (planted(), design.edit(planted(), diameter=110, bore=7, drains=5)):
            parts = design.build(drawing)
            saucer = parts["saucer"]
            values = drawing.values
            self.assertTrue(saucer.isInside((0, 0, -1)))
            for i in range(values["drains"]):
                angle = math.tau * i / values["drains"]
                for radius in (values["diameter"] / 4 - values["bore"] / 2, values["diameter"] / 2):
                    point = (radius * math.cos(angle), radius * math.sin(angle), -1)
                    self.assertFalse(saucer.isInside(point))
            self.assertTrue(exchange(drawing, parts)["outlets_open"])
            flat = Program(
                ("planter", "spiral", "saucer"),
                {name: value for name, value in values.items() if name not in ("drains", "bore")},
            )
            blocked = dict(parts, saucer=design.build(flat)["saucer"])
            self.assertFalse(exchange(drawing, blocked)["outlets_open"])
        with self.assertRaises(ValueError):
            design.edit(planted(), floor=2)

    def test_flat_graph_import_checks_every_link_and_upgrades_on_rebuild(self):
        legacy = design._graph(planted(), legacy=True)
        # Frozen digest of this public fixture from e2192eb, including old warnings.
        self.assertEqual(
            hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest(),
            "09526dce41f3eae13a15720ad62a6dc033ca20ccda42a7bbf0af4b25482ccaea",
        )
        source = design_review.read_graph(legacy)
        updated = design.graph(design.edit(source, diameter=114))
        self.assertEqual(updated["schema"], "formacad.design.graph.v2")
        self.assertIn("saucer.pedestal", {link["name"] for link in updated["links"]})
        legacy["links"].pop()
        with self.assertRaises(ValueError):
            design_review.read_graph(legacy)
