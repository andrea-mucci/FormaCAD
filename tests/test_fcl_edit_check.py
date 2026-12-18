"""Public synthetic kernel records. No CAD builds or evaluation data required."""

import json
import unittest
from copy import deepcopy
from math import inf, nan, pi

from formacad.fcl.edit_check import verify_geometry
from formacad.fcl.kernel import ornament, spindle, vase
from formacad.fcl.spec import Design


def preview(row, **extra):
    result = dict(direct=row, step=deepcopy(row), **extra)
    return dict(status="preview", result=result)


def plate(width):
    line = f"plate length=width*2 width={width} thickness=10 pocket diameter=width/2 depth=4"
    x = float(width)
    return Design.parse(line), preview(
        dict(
            solids=1,
            length_mm=2 * x,
            width_mm=x,
            thickness_mm=10.0,
            diameter_mm=x / 2,
            depth_mm=4.0,
            remaining_mm=6.0,
            volume_mm3=(20 - pi / 4) * x**2,
        )
    )


def keyed(shaft):
    line = f"spindle shaft={shaft} seat=shaft-5 hub=shaft*2 face=32 key=8 gap=0.1"
    d = Design.parse(line)
    seat = shaft - 5
    return d, preview(
        dict(
            solids=5,
            pairs=10,
            diameters_mm=dict(
                shaft=[seat, shaft, seat],
                hub=[shaft + 0.1, 2 * shaft],
                left=[seat + 0.1, seat + 16],
                right=[seat + 0.1, seat + 16],
            ),
            radial_mm=dict(left=0.05, hub=0.05, right=0.05),
            sides_mm=dict(shaft=[0.05, 0.05], hub=[0.05, 0.05]),
            end_mm=[0.05, 0.05],
            top_mm=0.1,
            shoulder_span_mm=38,
            key_length_mm=28,
            volume_mm3=spindle.analytic_volumes(spindle.dimensions(d.resolve())),
        )
    )


def gears(n):
    line = f"gears module=2 driver=20 driven={n} face=12 bore=10 shaft=bore-1 backlash=0.24"
    wheel = {30: 32323.0251195, 32: 36970.2643401}
    return Design.parse(line), preview(
        dict(
            solids=4,
            shaft_mm=[9, 9],
            bore_mm=[10, 10],
            face_mm=[12, 12],
            wheel_mm3=[13633.9085091, wheel[n]],
        ),
        centre_mm=20 + n,
    )


def transmission(n):
    line = (
        f"transmission module=2 driver=20 driven={n} face=12 shaft=14 key=3.5 gap=0.1 backlash=0.24"
    )
    wheel = {30: 31310.6607396, 32: 35957.8999601}

    def side(x, volume):
        return dict(
            axis_mm=x,
            shaft_diameter_mm=14,
            bore_mm=14.1,
            shaft_length_mm=37.3,
            radial_mm=[0.05] * 3,
            key_side_mm=0.05,
            key_length_mm=8,
            axial_mm=[0.05] * 4,
            groove_engagement_mm=0.6,
            retention_overlap_mm=1.95,
            volume_mm3=dict(key=98, gear=volume),
        )

    return Design.parse(line), preview(
        dict(
            solids=14,
            centre_mm=20 + n,
            input=side(0, 12621.5441292),
            output=side(20 + n, wheel[n]),
        )
    )


def vessel(kind, mouth, twist=40):
    base = f"{kind} foot=mouth+5 "
    if kind == "vase":
        line = (
            base
            + f"waist=55 shoulder=90 mouth={mouth} height=130 lower=3 upper=4 floor=7 flutes=7 amplitude=2 twist={twist}"
        )
        extra = dict(flute_counts=[7] * 8)
        volumes = vase.volumes
        profile = dict(waist=55, shoulder=90, lower=3, upper=4, amplitude=2)
    else:
        line = (
            base
            + f"mouth={mouth} swell=15 height=130 wall=4 floor=7 ribs=8 bands=3 relief=5 twist={twist}"
        )
        extra = dict(rib_counts=[8] * 4)
        volumes = ornament.ideal_volumes
        profile = dict(swell=15, wall=4, relief=5)
    d = Design.parse(line)
    material, capacity = volumes({k: float(x) for k, x in d.resolve().items()})
    return d, preview(
        dict(
            passed=True,
            failed=[],
            topology=dict(euler=2, faces=5, cutouts=1, passed=True),
            solids=1,
            height_mm=130,
            floor_mm=7,
            profile_mm=dict(foot=mouth + 5, mouth=mouth, **profile),
            measured_mm3=material,
            measured_cavity_ml=capacity / 1000,
            **extra,
        ),
        passed=True,
    )


class EditMeasurementTest(unittest.TestCase):
    def test_links_and_invariants(self):
        for fixture, fields, path in (
            (plate, ["length", "width", "diameter"], "diameter_mm"),
            (keyed, ["shaft", "seat", "hub"], "diameters_mm.left[0]"),
            (gears, ["driven"], "wheel_mm3[1]"),
            (transmission, ["driven"], "output.volume_mm3.gear"),
        ):
            with self.subTest(fixture=fixture):
                a, x = fixture(30)
                b, y = fixture(32)
                result = verify_geometry(a, b, x, y)
                self.assertEqual(list(result["witnesses"]), fields)
                self.assertIn(path, result["changed"])
                self.assertIn("solids", result["checked"])
                self.assertNotIn("solids", result["changed"])
                self.assertEqual(
                    result["measurements"][path]["step"]["change"],
                    result["measurements"][path]["direct"]["change"],
                )
                if fields == ["driven"]:
                    self.assertEqual(result["indirect_fields"], fields)
                else:
                    self.assertEqual(result["observed_fields"], fields)
                json.dumps(result, allow_nan=False)
                with self.assertRaises(ValueError):
                    verify_geometry(a, b, x, x)
                y["result"]["step"]["solids"] += 1
                with self.assertRaises(ValueError):
                    verify_geometry(a, b, x, y)

    def test_reject_corrupted_records(self):
        a, x = plate(30)
        b, y = plate(32)
        for key, value in (
            ("width_mm", "32"),
            ("diameter_mm", 15),
            ("solids", True),
            ("solids", 1.0),
            ("length_mm", nan),
            ("depth_mm", inf),
            ("remaining_mm", 5),
            ("volume_mm3", None),
            ("ignored", -inf),
        ):
            for view in ("direct", "step"):
                with self.subTest(key=key, value=value, view=view), self.assertRaises(ValueError):
                    bad = deepcopy(y)
                    bad["result"][view][key] = value
                    verify_geometry(a, b, x, bad)
        for bad in (None, {}, {"status": "hold"}, dict(y, status="hold"), dict(y, result=[])):
            with self.assertRaises(ValueError):
                verify_geometry(a, b, bad, y)
        del x["result"]["step"]["diameter_mm"]
        with self.assertRaises(ValueError):
            verify_geometry(a, b, x, y)

    def test_agreement_and_invisibility(self):
        a, x = plate(30)
        for width in (30, 30.000001):
            b, y = plate(width)
            with self.assertRaises(ValueError):
                verify_geometry(a, b, x, y)
        b, y = plate(31)
        y["result"]["step"]["depth_mm"] += 0.0000009
        y["result"]["direct"]["depth_mm"] -= 0.0000009
        with self.assertRaises(ValueError):
            verify_geometry(a, b, x, y)

    def test_nominal_motion_and_arrays(self):
        a, x = gears(30)
        b, y = gears(32)
        self.assertNotIn("centre_mm", verify_geometry(a, b, x, y)["checked"])
        for bad in ([9], [9, 10], [9, 9, 9], (9, 9), [9, True]):
            y["result"]["step"]["shaft_mm"] = bad
            with self.assertRaises(ValueError):
                verify_geometry(a, b, x, y)

    def test_subresolution_link_and_stale_fit(self):
        a, x = vessel("vase", 65)
        b, y = vessel("vase", 65.01)
        with self.assertRaises(ValueError):
            verify_geometry(a, b, x, y)
        a, x = keyed(30)
        b, y = keyed(32)
        y["result"]["direct"]["radial_mm"]["hub"] = 0.06
        with self.assertRaisesRegex(ValueError, "radial_mm.hub"):
            verify_geometry(a, b, x, y)

    def test_equal_geometry_with_different_expressions(self):
        a, x = plate(30)
        b = Design.parse(a.line.replace("diameter=width/2", "diameter=15"))
        with self.assertRaises(ValueError):
            verify_geometry(a, b, x, deepcopy(x))

    def test_vessels(self):
        for family in ("vase", "ornament"):
            a, x = vessel(family, 65)
            b, y = vessel(family, 62)
            step = y["result"]["step"]
            step["profile_mm"]["foot"] += 0.01
            result = verify_geometry(a, b, x, y)
            self.assertEqual(result["observed_fields"], ["foot", "mouth"])
            self.assertIn("measured_cavity_ml", result["changed"])
            for key, value in (
                ("passed", 1),
                ("failed", ["cavity_crossings"]),
                ("measured_mm3", x["result"]["step"]["measured_mm3"]),
                ("flute_counts" if family == "vase" else "rib_counts", [7, 8]),
                ("topology", dict(step["topology"], euler=1)),
            ):
                with self.subTest(key=key, family=family), self.assertRaises(ValueError):
                    bad = deepcopy(y)
                    bad["result"]["step"]["ideal_mm3"] = step["measured_mm3"]
                    bad["result"]["step"][key] = value
                    verify_geometry(a, b, x, bad)
            c, z = vessel(family, 62, twist=45)
            with self.assertRaisesRegex(ValueError, "twist"):
                verify_geometry(a, c, x, z)

    def test_decimal_resolution_boundary(self):
        for family in ("vase", "ornament"):
            for n in (60, 65):
                a, old = vessel(family, n)
                b, new = vessel(family, n + 0.04)
                with self.subTest(family=family, n=n), self.assertRaises(ValueError):
                    verify_geometry(a, b, old, new)
