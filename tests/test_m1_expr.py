"""Public dimensional, fit and edit fixtures for FDL 1.0."""

import math
import unittest
from copy import deepcopy
from fractions import Fraction

from formacad.fdl.expr import amount, number, resolve
from formacad.fdl.revision import compare, digest, edit, record
from formacad.verify.fits import clearance, limits


def literal(s, unit="mm"):
    return {"value": s, "unit": unit}


def linked(s, unit="mm"):
    return {"expr": s, "unit": unit}


class Arithmetic(unittest.TestCase):
    def test_links_use_exact_scaling_and_precedence(self):
        params = {
            "diagonal": linked("sqrt(w*w+h*h)"),
            "ratio": linked("h/w", "1"),
            "w": literal("0.3", "cm"),
            "h": linked("w + 1000 µm"),
            "wall": linked("max(-3 mm, 1 in, min(2 mm, h-1mm))", "cm"),
            "x": linked("w*2/3/2 + (-h + 0.1mm)"),
            "area": linked("w*h", "mm²"),
            "volume": linked("area * w", "mm3"),
        }
        vals = resolve(params)
        self.assertEqual(vals["diagonal"].value, 5)
        self.assertEqual(vals["ratio"].value, Fraction(4, 3))
        self.assertEqual(vals["wall"].value, Fraction("25.4"))
        self.assertEqual(vals["x"].value, Fraction("-2.9"))
        self.assertEqual(amount("w*(h/w)-h", vals), 0)
        self.assertEqual(number("volume", vals, "cm3"), 0.036)
        self.assertEqual(number("3 in", vals), 76.2)

    def test_free_gear_formula_with_slot_types(self):
        vals = resolve(
            {
                "m": literal("3.3"),
                "z1": literal("80", "count"),
                "z2": literal("112", "1"),
                "centre": linked("m*(z1+z2)/2"),
            }
        )
        self.assertEqual(number("centre", vals), 316.8)
        self.assertEqual(number("z1+1", vals, "1"), 81)
        self.assertEqual(number("3.5", vals), 3.5)
        self.assertEqual(number(1e-5, vals), 1e-5)
        self.assertEqual(number(-3, vals, "deg"), -3.0)
        for value in (True, math.nan, math.inf, None, "z2", "z1*m + z2", "3deg", [], {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                number(value, vals)

    def test_trigonometry_and_roots(self):
        vals = resolve({"a": literal("30", "deg"), "b": linked("a + 90°", "rad")})
        self.assertEqual(amount("3 mm * sin(a)", vals), Fraction(3, 2))
        self.assertEqual(amount("cos(b)", vals, "1"), Fraction(-1, 2))
        self.assertEqual(number("cos(270deg)", vals, "1"), 0)
        self.assertEqual(number("sin(-450 deg)", vals, "1"), -1)
        self.assertAlmostEqual(number("cos(2 rad)", vals, "1"), math.cos(2))
        self.assertAlmostEqual(number("sqrt(2 mm2)", vals), math.sqrt(2))
        self.assertAlmostEqual(number("a", vals, "rad"), math.pi / 6)

    def test_reject_malformed_or_ambiguous_types(self):
        bad = [
            {"x": linked("x*2")},
            {"x": linked("y"), "y": linked("z"), "z": linked("x")},
            {"x": linked("y")},
            {"x": literal("3", "bogus")},
            {"x": literal("1.5", "count")},
            {"x": literal(2)},
            {"x": literal("NaN")},
            {"x": literal("1e8")},
            {"x": literal("2/3")},
            {"x": literal("3") | linked("1mm")},
            {"x": linked("30deg")},
            {"x": linked("sin(1 mm)", "1")},
            {"x": linked("cos(1)", "1")},
            {"x": linked("2mm + 1")},
            {"x": linked("min(2mm,1deg)")},
            {"x": linked("sqrt(2mm)")},
            {"x": linked("sqrt(-1mm2)")},
            {"x": linked("1mm/0")},
            {"x": linked("1mm*(2mm+2mm)")},
            {"x": linked("2mm/2mm")},
            {"x": linked("min(2mm)")},
            {"x": linked("max(2mm, )")},
            {"x": linked("1mm+-")},
            {"x": linked("(1mm")},
            {"x": linked("1mm 2mm")},
            {"x": linked("1mm # comment")},
            {"x": linked("x.__class__")},
            {"x": linked("2**1000000")},
            {"x": linked("-" * 40 + "1mm")},
            {"x": linked("+".join(["1mm"] * 100))},
            {"x": literal("9" * 10000)},
        ]
        for params in bad:
            with self.subTest(params=str(params)[:100]), self.assertRaises(ValueError):
                resolve(params)
        params = {"x0": literal("2", "1")}
        for i in range(1, 16):
            params[f"x{i}"] = linked(f"x{i - 1} * x{i - 1}", "1")
        with self.assertRaisesRegex(ValueError, "precision"):
            resolve(params)


class Tolerances(unittest.TestCase):
    def test_worst_case_clearance(self):
        self.assertEqual(limits(25, "H7/h6").clearance_mm, (0.0, 0.034))
        fit = limits(25, "H7/g6")
        self.assertEqual(fit.hole_mm, (25.0, 25.021))
        self.assertEqual(fit.shaft_mm, (24.98, 24.993))
        self.assertEqual(fit.clearance_mm, (0.007, 0.041))
        self.assertTrue(fit.source.startswith("https://"))
        self.assertEqual(limits(25, "H7/k6").clearance_mm, (-0.015, 0.019))
        self.assertEqual(limits(3, "H7/k6").clearance_mm, (-0.006, 0.010))
        self.assertEqual(limits("3.00000000000000001", "H7/k6").clearance_mm, (-0.009, 0.011))
        self.assertEqual(limits(500, "H7/g6").clearance_mm, (0.020, 0.123))

    def test_basis_and_nominal_values(self):
        params = resolve({"shaft": literal("1.8", "cm"), "gap": literal("100", "um")})
        self.assertEqual(clearance({"nominal": "shaft", "iso": "H7/g6"}, params), (0.006, 0.035))
        self.assertEqual(clearance({"basis": "per_side", "clearance": "gap"}, params), (0.2, 0.2))
        self.assertEqual(clearance({"basis": "total", "clearance": "gap"}, params), (0.1, 0.1))
        for bad in (
            {"nominal": 20, "iso": "H7/G6"},
            {"nominal": 501, "iso": "H7/h6"},
            {"nominal": 0, "iso": "H7/g6"},
            {"nominal": 20, "iso": "H7/h6", "clearance": 0},
            {"clearance": 1},
            {"clearance": -1, "basis": "per_side"},
            {"clearance": 0.1, "basis": "side"},
        ):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                clearance(bad)


class Revisions(unittest.TestCase):
    def setUp(self):
        self.base = dict(history=[], params=dict(a=literal("10"), b=linked("2*a")))
        self.new = edit(self.base, {"a": "15"}, parent=digest(self.base))

    def test_linked_edit_and_stale_parent(self):
        self.assertEqual(
            self.new["history"], [{"parent": digest(self.base), "changed": ["a", "b"]}]
        )
        self.assertEqual(self.base["params"]["a"]["value"], "10")
        self.assertEqual(self.new["params"]["b"], linked("2*a"))
        self.assertEqual(digest(self.base), digest(dict(reversed(self.base.items()))))
        with self.assertRaisesRegex(ValueError, "stale"):
            edit(self.new, {"a": "12"}, parent=digest(self.base))
        with self.assertRaises(ValueError):
            record(self.new, self.base)
        for changes in ({"b": "5"}, {"a": "inf"}, {"a": "10.0"}, {"a": "12", "c": "3"}):
            with self.assertRaises(ValueError):
                edit(self.base, changes, parent=digest(self.base))

    def test_both_endpoints_and_untouched_features(self):
        expected = {"width": (20, 30), "holes": (3, 3)}
        self.assertEqual(compare(self.base, self.new, expected, expected, expected), ["width"])
        for bad in (
            expected | {"holes": (3, 2)},
            expected | {"width": (math.nan, 30)},
            expected | {"width": (20, 30.1)},
            {"width": (20, 30)},
            expected | {"width": (False, 30)},
        ):
            with self.assertRaises(ValueError):
                compare(self.base, self.new, expected, expected, bad)
        corrupted = deepcopy(self.new)
        corrupted["history"][0]["parent"] = "other"
        with self.assertRaisesRegex(ValueError, "history"):
            compare(self.base, corrupted, expected, expected, expected)
        invisible = {"x": (20, 20.000001)}
        with self.assertRaisesRegex(ValueError, "visible"):
            compare(self.base, self.new, invisible, invisible, invisible)
