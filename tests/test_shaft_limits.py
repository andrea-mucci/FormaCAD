"""Public shaft stress cases. All numbers are supplied drawing dimensions in mm."""

import unittest

from formacad.data.design_schema import Program
from formacad.inspect import design_checks
from formacad.kernel import design


def assembly(spacer=True):
    ops = ("shaft", "bushings", "housing") + (("spacer",) if spacer else ())
    return Program(
        ops,
        dict(
            diameter=24,
            length=132,
            wall=3.25,
            height=18,
            flange=3.125,
            clearance=0.375,
            tolerance=0.0625,
            span=72,
            shell=5.25,
        ),
    )


def dimensions(program):
    return {link["name"]: link["value"] for link in design.graph(program)["links"]}


class ShaftLimitTests(unittest.TestCase):
    def test_equal_envelope_wall_swap_is_visible_inside_the_assembly(self):
        original = assembly()
        swapped = design.edit(original, wall=5.25, shell=3.25)
        before, after = dimensions(original), dimensions(swapped)
        for key, old, new in (
            ("housing.outer_diameter", 41.75, 41.75),
            ("housing.inner_diameter", 31.25, 35.25),
            ("spacer.inner_diameter", 24.375, 24.375),
            ("spacer.outer_diameter", 30.875, 34.875),
            ("bushing.outer_diameter", 30.875, 34.875),
            ("bushing.flange_diameter", 34.125, 40.125),
        ):
            self.assertEqual((before[key], after[key]), (old, new), key)
        solids = design.build(swapped)
        self.assertTrue(all(design_checks.check(swapped, solids).values()))
        wrong = design_checks.check(original, solids)
        # Both drawings have the same external dimensions and running gaps.
        self.assertTrue(wrong["clearance"])
        self.assertTrue(wrong["shaft"])
        for name in ("bushing_lower", "bushing_upper", "housing", "spacer"):
            self.assertFalse(wrong[name], name)

    def test_running_gap_propagates_through_two_interfaces(self):
        for spacer in (True, False):
            original = assembly(spacer)
            initial = dimensions(original)
            for gap in (0.1252, 0.19, 0.51, 0.75):
                with self.subTest(spacer=spacer, gap=gap):
                    v = dimensions(design.edit(original, clearance=gap))
                    delta = gap - original.values["clearance"]
                    self.assertAlmostEqual(v["fit.min_diametral"], gap - 0.125)
                    self.assertAlmostEqual(v["fit.max_diametral"], gap + 0.125)
                    for key in ("bushing.inner_diameter", "bushing.outer_diameter"):
                        self.assertAlmostEqual(v[key] - initial[key], delta)
                    for key in ("housing.inner_diameter", "housing.outer_diameter"):
                        self.assertAlmostEqual(v[key] - initial[key], 2 * delta)
                    self.assertEqual(v["shaft.projection"], initial["shaft.projection"])
                    self.assertEqual("spacer.length" in v, spacer)
                    if spacer:
                        self.assertEqual(v["spacer.length"], 36)
                        self.assertEqual(v["spacer.outer_diameter"], v["bushing.outer_diameter"])
                        self.assertEqual(v["spacer.inner_diameter"], v["bushing.inner_diameter"])

    def test_joint_shaft_and_housing_shortening_keeps_both_limits(self):
        for spacer in (True, False):
            with self.subTest(spacer=spacer):
                original = assembly(spacer)
                with self.assertRaises(ValueError):
                    design.edit(original, length=43.75)
                short = design.edit(original, length=43.75, span=36.5)
                links = dimensions(short)
                self.assertEqual(links["shaft.projection"], 0.5)
                self.assertEqual(links["bushing.separation"], 0.5)
                if spacer:
                    self.assertEqual(links["spacer.length"], 0.5)
                for changes in (dict(length=43.749), dict(height=18.001), dict(span=36.499)):
                    with self.subTest(changes=changes), self.assertRaises(ValueError):
                        design.edit(short, **changes)
                self.assertEqual(dimensions(short), links)
                self.assertEqual(dimensions(original)["bushing.separation"], 36)

    def test_both_tolerances_consume_the_running_gap(self):
        for params in (
            dict(tolerance=0.1875),  # worst-case contact
            dict(clearance=0.12),  # interference
            dict(clearance=0.12509),  # below the inspection margin
        ):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "interference"):
                design.edit(assembly(), **params)

    def test_strict_clearance_margin_uses_the_supplied_decimal_dimensions(self):
        # Binary subtraction rounds 0.1201 - 2*0.06 above 0.0001 mm.
        with self.assertRaises(ValueError):
            design.edit(assembly(), clearance=0.1201, tolerance=0.06)
        allowed = design.edit(assembly(), clearance=0.12011, tolerance=0.06)
        self.assertAlmostEqual(dimensions(allowed)["fit.min_diametral"], 0.00011)

    def test_inclusive_flange_land_limit_survives_decimal_roundoff(self):
        # The flange overlaps the largest bore by exactly 1 mm on diameter.
        allowed = design.edit(assembly(), wall=1.31, clearance=0.28, tolerance=0.03)
        self.assertAlmostEqual(dimensions(allowed)["flange.min_land"], 0.5)
        with self.assertRaises(ValueError):
            design.edit(allowed, wall=1.30999)

    def test_inclusive_axial_projection_limit_survives_decimal_roundoff(self):
        allowed = design.edit(assembly(), length=78.6, span=72.2, flange=2.7)
        self.assertAlmostEqual(dimensions(allowed)["shaft.projection"], 0.5)
        with self.assertRaises(ValueError):
            design.edit(allowed, length=78.59999)


class ShaftSwapBenchmarkTests(unittest.TestCase):
    def test_native_twins_with_and_without_spacer(self):
        from scripts import check_shaft_swaps as swaps

        panel = swaps.shaft_twins()
        self.assertEqual(len(panel), 48)
        sample = panel[:2]
        self.assertEqual({len(left.ops) for left, _ in sample}, {3, 4})
        result = swaps.benchmark(sample)
        self.assertEqual(result["attempted"], 4)
        self.assertEqual(result["both_directions_passed"], 2, result)
        self.assertEqual(result["passed"], 4)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["stale_accepted"], 0)
        for key in (
            "stale_rejected",
            "stale_identifies_changed_parts",
            "same_housing_od",
            "stale_preserves_fit",
        ):
            self.assertEqual(result[key], 4, key)

    def test_failed_workers_keep_both_directions_in_denominator(self):
        from unittest.mock import patch
        from scripts import check_shaft_swaps as swaps

        with (
            patch.object(swaps.deadline, "bounded", side_effect=[TimeoutError(), RuntimeError()]),
            patch.object(swaps.check_readability, "cool") as cool,
        ):
            result = swaps.benchmark(swaps.shaft_twins()[:2])
        self.assertEqual(cool.call_count, 2)
        self.assertEqual(result["attempted"], 4)
        self.assertEqual(result["failed"], 4)
        self.assertEqual(result["timeouts"], 2)
        self.assertEqual(result["worker_errors"], 2)
        self.assertEqual(result["stale_rejected"], 0)
