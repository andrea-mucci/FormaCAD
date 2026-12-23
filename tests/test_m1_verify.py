"""Public OCCT solids exercising measurement, tolerances, edits and STEP."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import cadquery as cq

from formacad.fdl.expr import number, resolve
from formacad.fdl.revision import compare, digest, edit
from formacad.verify.interference import interference, overlap
from formacad.verify.measure import measure, validate_shapes
from formacad.verify.requirements import evaluate
from formacad.verify.step import preview, roundtrip


def seat_and_pin(bore=25, shaft=24.99):
    seat = cq.Workplane("XY").circle(20).circle(bore / 2).extrude(5).val()
    pin = cq.Workplane("XY").circle(shaft / 2).extrude(5).val()
    return {"seat": seat, "pin": pin}


def check(metric, expected, **options):
    return {"id": metric, "metric": metric, "expected": expected, **options}


class SolidChecks(unittest.TestCase):
    def test_independent_measurements_and_complete_failure_list(self):
        shapes = seat_and_pin()
        validate_shapes(shapes)
        checks = [
            check("bodies", 2),
            check("holes", 1),
            check("x", 40),
            check("ymin", -20),
            check("zmax", 5),
            check("volume", math.pi * 5 * (20**2 - 12.5**2), part="seat"),
            check("inside", 0, point=[0, 0, 2], part="seat"),
            check("inside", 1, point=[0, 0, 2], part="pin"),
            check("distance", 0.005, pair=["seat", "pin"]),
            check("clearance", 0.01, pair=["seat", "pin"]),
            check("interference", 0),
        ]
        self.assertEqual(evaluate(shapes, checks), [])
        errors = evaluate(shapes, [c | {"expected": c["expected"] + 1} for c in checks])
        self.assertEqual(len(errors), len(checks))
        for error, original in zip(errors, checks, strict=True):
            self.assertEqual(set(error), {"requirement", "feature", "expected", "measured", "hint"})
            self.assertEqual(error["requirement"], original["id"])
            self.assertAlmostEqual(error["measured"], original["expected"])
            self.assertTrue(error["hint"])

    def test_unsupported_or_malformed_checks_fail_closed(self):
        shapes = seat_and_pin()
        checks = [
            check("unavailable", 1),
            check("distance", 0, pair=["pin", "pin"]),
            check("distance", 0, pair=["pin", "seat"], part="seat"),
            check("inside", 1, point=[0, 0]),
            check("bodies", True),
            check("bodies", 2, tol=-1),
            check("holes", 1, tol=math.inf),
            check("x", math.nan),
            check("volume", 0, part="missing"),
        ]
        self.assertEqual(len(evaluate(shapes, checks)), len(checks))
        for invalid in ({}, {"open": cq.Workplane("XY").rect(5, 5).val()}):
            with self.assertRaises(ValueError):
                validate_shapes(invalid)

    def test_named_pair_and_total_versus_radial(self):
        shapes = seat_and_pin() | {"fixture": cq.Workplane("XY").box(1, 1, 1).val()}
        base = dict(id="fit", metric="clearance", pair=["seat", "pin"])
        explicit = {"clearance": "5 um", "basis": "per_side"}
        self.assertEqual(evaluate(shapes, [base | {"fit": explicit}]), [])
        for bad in ({"clearance": "5 um"}, explicit | {"basis": "total"}):
            self.assertEqual(len(evaluate(shapes, [base | {"fit": bad}])), 1)
        self.assertEqual(
            len(evaluate(shapes, [base | {"fit": explicit, "pair": ["pin", "seat"]}])), 1
        )

    def test_iso_fit_requires_both_dimensions_and_gap(self):
        params = resolve({"d": {"value": "2.5", "unit": "cm"}})
        spec = dict(
            id="fit", metric="clearance", pair=["seat", "pin"], fit={"nominal": "d", "iso": "H7/g6"}
        )
        valid = seat_and_pin()
        self.assertEqual(evaluate(valid, [spec], resolved=params), [])
        # The following gaps are within 7..41 µm. At least one diameter is wrong.
        for bore, shaft in [(30.0, 29.99), (24.999, 24.99), (25.01, 25.0)]:
            with self.subTest(bore=bore, shaft=shaft):
                bad = seat_and_pin(bore, shaft)
                self.assertEqual(len(evaluate(bad, [spec], resolved=params)), 1)

    def test_contact_and_overlap_including_a_compound(self):
        block = cq.Workplane("XY").box(4, 3, 2).val()
        for shift in (4, 4.5):
            self.assertEqual(overlap(block, block.translate((shift, 0, 0))), 0)
        shifted = block.translate((3, 0, 0))
        pair = {"A": block, "B": shifted}
        self.assertAlmostEqual(interference(pair), 6)
        self.assertAlmostEqual(
            interference({"both": cq.Compound.makeCompound([block, shifted])}), 6
        )

    def test_preview_artifacts(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            preview(seat_and_pin(), folder)
            self.assertGreater((folder / "design.stl").stat().st_size, 84)
            self.assertIn(b"ISO-10303-21", (folder / "design.step").read_bytes()[:64])
            self.assertTrue(ElementTree.parse(folder / "preview.svg").getroot().tag.endswith("svg"))


class GeometryEdits(unittest.TestCase):
    def test_linked_edit_rebuilt_and_measured_on_both_sides_of_step(self):
        base = dict(
            history=[],
            params=dict(w={"value": "12", "unit": "mm"}, L={"expr": "2*w", "unit": "mm"}),
        )
        edited = edit(base, {"w": "15"}, parent=digest(base))
        nominal = {"x": (24, 30), "y": (12, 15), "z": (3, 3), "holes": (1, 1)}

        def measurements(pair):
            return {k: tuple(measure(shapes, {"metric": k}) for shapes in pair) for k in nominal}

        direct, reopened = [], []
        with TemporaryDirectory() as work:
            for i, doc in enumerate([base, edited]):
                params = resolve(doc["params"])
                shape = (
                    cq.Workplane("XY")
                    .box(number("L", params), number("w", params), 3)
                    .faces(">Z")
                    .workplane()
                    .hole(5)
                    .val()
                )
                direct.append({"plate": shape})
                reopened.append(roundtrip(direct[-1], Path(work) / f"edit{i}.step"))
        result = compare(base, edited, nominal, measurements(direct), measurements(reopened))
        self.assertEqual(set(result), {"x", "y"})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare(base, edited, nominal, measurements(direct), measurements(reopened[:1] * 2))
