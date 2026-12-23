"""Small analytic fixtures for the FDL compiler. No generated code is run."""

import unittest
from math import pi

from formacad.compile.gears import Gear
from formacad.compile.part import build
from formacad.fdl.schema import Failure


def f(name, op, **args):
    return dict(id=name, op=op, **args)


def sketch(kind, name="s", **args):
    return f(name, "sketch", kind=kind, **args)


def plate():
    return [sketch("rectangle", width=40, height=30), f("base", "extrude", sketch="s", distance=6)]


def cylinder(diameter, height):
    return [sketch("circle", diameter=diameter), f("base", "extrude", sketch="s", distance=height)]


def doc(features, **params):
    return dict(parts=[dict(id="p", features=features)], params=params, ports=[], assembly=[])


def make(features, **params):
    return build(doc(features, **params))["p"]


def pair(features, others, kind, a, b, first="base", second="base", **extra):
    d = doc(features)
    d["parts"].append(dict(id="q", features=others))
    d["ports"] = [
        dict(id="parent", part="p", feature=first, meaning=a),
        dict(id="child", part="q", feature=second, meaning=b),
    ]
    d["assembly"] = [dict(kind=kind, a="parent", b="child", **extra)]
    return d


class TestFeatures(unittest.TestCase):
    def test_distance_units_and_edit(self):
        d = doc(cylinder("width", "width/2"), width={"unit": "cm", "value": "1.0"})
        self.assertAlmostEqual(build(d)["p"].Volume(), 125 * pi)
        d["params"]["width"]["value"] = "2"
        self.assertAlmostEqual(build(d)["p"].Volume(), 1000 * pi)
        d["params"]["width"]["unit"] = "deg"
        with self.assertRaises(Failure):
            build(d)

    def test_closed_sketch_volumes(self):
        for profile, area in [
            (sketch("rectangle", width=10, height=6), 60),
            (sketch("slot", width=4, length=10), 6 * 4 + 4 * pi),
            (sketch("polygon", points=[[0, 0], [4, 0], [4, 6]]), 12),
            (sketch("arc", points=[[-2, 0], [0, 2], [2, 0]], closed=True), 2 * pi),
            (sketch("line", points=[[0, 0], [2, 0], [2, 3]], closed=True), 3),
        ]:
            with self.subTest(profile=profile):
                shape = make([profile, f("base", "extrude", sketch="s", distance=-5)])
                self.assertAlmostEqual(shape.Volume(), 5 * area)
                self.assertAlmostEqual(shape.BoundingBox().zmin, -5)

    def test_curves(self):
        shape = make(
            [
                sketch("circle", diameter=10),
                sketch("circle", "rim", diameter=20, offset=15),
                f("b", "loft", sketches=["s", "rim"]),
            ]
        )
        self.assertAlmostEqual(shape.Volume(), pi * 5 * (25 + 50 + 100), places=4)
        shape = make(
            [
                sketch("rectangle", width=2, height=4, plane="XZ", center=[6, 0]),
                f("b", "revolve", sketch="s", angle=180),
            ]
        )
        self.assertAlmostEqual(shape.Volume(), 48 * pi)
        shape = make(
            [
                sketch("circle", diameter=2),
                sketch("spline", "path", plane="XZ", points=[[0, 0], [0, 4], [0, 10]]),
                f("b", "sweep", sketch="s", path="path"),
            ]
        )
        self.assertAlmostEqual(shape.Volume(tol=1e-10), 10 * pi)
        loop = sketch("spline", points=[[2, 0], [0, 2], [-2, 0], [0, -2]], closed=True)
        self.assertGreater(make([loop, f("base", "extrude", sketch="s", distance=2)]).Volume(), 10)

    def test_sewn_loft(self):
        sections = [
            sketch("circle", "foot", diameter=20),
            sketch("circle", "mouth", diameter=20, offset=16),
            sketch("circle", "floor", diameter=16, offset=2),
            sketch("circle", "lip", diameter=16, offset=16),
            f("form", "loft", sketches=["foot", "mouth"], inner=["floor", "lip"]),
        ]
        cup = make(sections)
        self.assertAlmostEqual(cup.Volume(), pi * (100 * 16 - 64 * 14), places=4)
        self.assertFalse(cup.isInside((0, 0, 10)))
        self.assertTrue(cup.isInside((0, 0, 1)))
        sections[2]["offset"] = 0
        with self.assertRaises(Failure):
            make(sections)
        sections[2]["offset"] = 2
        sections[2]["diameter"] = 26
        with self.assertRaises(Failure):
            make(sections)

    def test_hole_and_patterns(self):
        for op, count in [
            (f("p", "linear_pattern", source="h", count=3, step=[-8, 0, 0]), 3),
            (f("p", "circular_pattern", source="h", count=4), 4),
            (f("p", "mirror", source="h", plane="YZ"), 2),
        ]:
            hole = f("h", "hole", diameter=4, center=[8, 0], face="base.top")
            shape = make(plate() + [hole, op])
            self.assertAlmostEqual(shape.Volume(), 7200 - count * 24 * pi)
        hole = f("h", "hole", diameter=4, face="base.bottom", depth=2)
        self.assertAlmostEqual(make(plate() + [hole]).Volume(), 7200 - 8 * pi)

    def test_edges_and_shell(self):
        for fillet in (f("end", "fillet", radius=1), f("end", "chamfer", distance=1)):
            self.assertLess(make(plate() + [fillet]).Volume(), 7200)
        shell = make(plate() + [f("open", "shell", thickness=1)])
        self.assertAlmostEqual(shell.Volume(), 7200 - 38 * 28 * 5)

    def test_tool_boolean(self):
        d = plate() + [
            sketch("circle", "bore", diameter=8),
            f("cut", "extrude", sketch="bore", distance=12, mode="new"),
        ]
        self.assertAlmostEqual(
            make(d + [f("m", "boolean", tool="cut", mode="cut")]).Volume(), 7200 - 96 * pi
        )
        self.assertAlmostEqual(
            make(d + [f("m", "boolean", tool="cut", mode="intersect")]).Volume(), 96 * pi
        )
        self.assertAlmostEqual(
            make(d + [f("m", "boolean", tool="cut", mode="add")]).Volume(), 7200 + 96 * pi
        )

    def test_invalid_fails_structured(self):
        for bad in (
            f("x", "code", source="x"),
            f("x", "hole", diameter=3, face="face[0]"),
            f("x", "hole", diameter=-3),
            f("x", "hole", diameter=3, center=[45, 6]),
            f("x", "chamfer", distance=1, axis="Z"),
            f("base", "extrude", sketch="s", distance=7),
            f("x", "circular_pattern", source="base", count="2.5"),
        ):
            with self.assertRaises(Failure) as err:
                make(plate() + [bad])
            self.assertEqual(
                set(err.exception.detail),
                {"requirement", "feature", "expected", "measured", "hint"},
            )


class TestAssemblies(unittest.TestCase):
    def test_coaxial_fixed_and_chain(self):
        d = pair(
            cylinder(24, 12) + [f("bore", "hole", diameter=12)],
            cylinder(11, 14),
            "coaxial",
            "axis",
            "axis",
            first="bore",
        )
        d["assembly"].append(dict(kind="fixed", part="p", at=[3, 0, 1]))
        local = build(d)
        self.assertEqual(len(local), 2)
        self.assertAlmostEqual(local["q"].Center().x, 3)
        self.assertAlmostEqual(local["q"].BoundingBox().zmin, 0)
        d["parts"][1]["at"] = [1, 0, 0]
        with self.assertRaises(Failure):
            build(d)

    def test_slide_planar_and_conflicts(self):
        d = pair(plate(), plate(), "slide", "center", "center", offset=50, min=0, max=60, axis="X")
        self.assertAlmostEqual(build(d)["q"].Center().x, 50)
        d["assembly"][0]["max"] = 30
        with self.assertRaises(Failure):
            build(d)
        d = pair(plate(), cylinder(8, 10), "planar", "top", "bottom", offset=2)
        self.assertAlmostEqual(build(d)["q"].BoundingBox().zmin, 8)
        d["assembly"].append(dict(kind="planar", a="child", b="parent"))
        with self.assertRaises(Failure):
            build(d)

    def test_standard_geometry(self):
        d = make([f("unit", "stdpart", kind="bearing", size="6002")])
        self.assertEqual(len(d.Solids()), 11)
        self.assertAlmostEqual(d.BoundingBox().xlen, 32, places=5)
        self.assertAlmostEqual(d.BoundingBox().zlen, 9, places=5)
        screw = make([f("bolt", "stdpart", kind="screw", size="M6", length=20)])
        self.assertAlmostEqual(screw.BoundingBox().zlen, 26)
        self.assertAlmostEqual(screw.BoundingBox().ylen, 10)

    def test_key_to_wheel(self):
        gear = [
            f(
                "base",
                "gear",
                module=2,
                teeth=20,
                bore=15,
                face=22,
                backlash=0.2,
                key=5.1,
                key_depth=2.6,
            )
        ]
        key = [f("base", "stdpart", kind="key", width=5, height=5, length=20)]
        pair_doc = pair(gear, key, "key", "keyway", "center")
        placed = build(pair_doc)
        self.assertAlmostEqual(placed["q"].Center().y, 7.5)
        self.assertAlmostEqual(placed["q"].Center().z, 11)
        self.assertAlmostEqual(placed["q"].BoundingBox().zlen, 20)
        gear[0]["key"] = 4.9
        with self.assertRaises(Failure):
            build(pair_doc)

    def test_mesh(self):
        g = f("base", "gear", module=2, teeth=20, bore=15, face=8, backlash=0.2)
        d = pair([g], [dict(g, teeth=30)], "gear_mesh", "axis", "axis")
        self.assertAlmostEqual(build(d)["q"].Center().x, 50)
        d["parts"][1]["features"][0]["module"] = 1
        with self.assertRaises(Failure):
            build(d)
        # High counts can leave the old family bounds. A narrow web must still fail.
        left = Gear(1, 54, 10, 5, 0.2, 0, 0)
        right = Gear(1, 36, 10, 5, 0.2, 0, 0)
        span, angle = left.mesh(right, 20)
        self.assertAlmostEqual(span, 45)
        self.assertAlmostEqual(angle, 155)
        with self.assertRaises(ValueError):
            Gear(1, 36, 10, 46, 0.2, 0, 0).shape()

    def test_compound_train_witness(self):
        from fractions import Fraction
        from formacad.compile.assembly import motion
        from formacad.compile.gears import mounted_rim
        import cadquery as cq

        def wheel(teeth, **options):
            return f(
                "base", "gear", module=2, teeth=teeth, bore=15, face=10, backlash=0.2, **options
            )

        train = pair([wheel(18, key=5.1, key_depth=2.6)], [wheel(24)], "gear_mesh", "axis", "axis")
        key = f("base", "stdpart", kind="key", width=5, height=5, length=10)
        for name, base, meaning in (
            ("r", wheel(20), "axis"),
            ("s", wheel(30), "axis"),
            ("k", key, "center"),
        ):
            train["parts"].append(dict(id=name, features=[base]))
            train["ports"].append(dict(id=name, part=name, feature="base", meaning=meaning))
        train["ports"].append(dict(id="slot", part="p", feature="base", meaning="keyway"))
        train["assembly"] += [
            dict(kind="key", a="slot", b="k"),
            dict(kind="coaxial", a="child", b="r", locked=True, offset=14),
            dict(kind="gear_mesh", a="r", b="s"),
        ]
        moved, delta = motion(train, "p", "1/9")
        self.assertEqual(
            delta,
            dict(
                p=Fraction(1, 9),
                q=Fraction(-1, 12),
                r=Fraction(-1, 12),
                s=Fraction(1, 18),
                k=Fraction(1, 9),
            ),
        )
        self.assertAlmostEqual(moved["s"].Center().x, 92)
        self.assertAlmostEqual(moved["s"].Center().z, 19)
        # A phase slip changes the measured profile despite identical teeth and diameter.
        with self.assertRaisesRegex(ValueError, "rotation"):
            mounted_rim(Gear(2, 18, 10, 15, 0.2, 5.1, 2.6), moved["p"], cq.Vector(0, 0, 0), 41)
