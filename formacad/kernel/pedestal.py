"""Two coaxial solid tiers with a fixed midpoint and an explicit lower height."""

import json
from pathlib import Path

import cadquery as cq
import numpy as np

from formacad.kernel.axial_program import bounds, require, scalar

SCHEMA = "formacad.pedestal.v1"
DIMS = ("width", "height", "upper_diameter", "lower_height")


def validate(program):
    require(
        type(program) is dict
        and set(program) == {"schema", "center", *DIMS}
        and program["schema"] == SCHEMA,
        "expected a pedestal",
    )
    center = program["center"]
    require(
        type(center) is list and len(center) == 3 and all(scalar(x, -1e6, 1e6) for x in center),
        "bad midpoint",
    )
    require(
        all(scalar(program[k], 0.01, 10000) for k in DIMS)
        and program["width"] - program["upper_diameter"] >= 0.01
        and program["height"] - program["lower_height"] >= 0.01,
        "invalid tiers",
    )
    return program


def build(program):
    validate(program)
    x, y, z = program["center"]
    bottom = z - program["height"] / 2
    part = (
        cq.Workplane("XY", origin=(x, y, bottom))
        .circle(program["width"] / 2)
        .extrude(program["lower_height"])
    )
    return (
        part.faces(">Z")
        .workplane()
        .circle(program["upper_diameter"] / 2)
        .extrude(program["height"] - program["lower_height"])
        .val()
    )


def check(program, shape):
    validate(program)
    require(shape.isValid() and len(shape.Solids()) == 1 and len(shape.Faces()) == 5, "wrong solid")
    sides = sorted(
        (bounds(f) for f in shape.Faces() if f.geomType() == "CYLINDER"), key=lambda b: b[0, 2]
    )
    require(
        len(sides) == 2 and sum(f.geomType() == "PLANE" for f in shape.Faces()) == 3,
        "wrong surfaces",
    )
    x, y, z = program["center"]
    bottom = z - program["height"] / 2
    middle = bottom + program["lower_height"]
    top = z + program["height"] / 2
    volume = 0
    for box, diameter, lo, hi in zip(
        sides,
        [program["width"], program["upper_diameter"]],
        [bottom, middle],
        [middle, top],
        strict=True,
    ):
        r = diameter / 2
        require(
            np.allclose(box, [[x - r, y - r, lo], [x + r, y + r, hi]], rtol=0, atol=1e-5),
            "wrong tier",
        )
        volume += np.pi * r * r * (hi - lo)
    require(np.isclose(shape.Volume(), volume, rtol=1e-8, atol=1e-6), "wrong volume")
    return dict(
        stage="STEP round-trip", tier_bounds_mm=np.asarray(sides).tolist(), review_required=True
    )


def export(program, folder):
    folder = Path(folder)
    folder.mkdir(mode=0o700)
    path = folder / "part.step"
    cq.exporters.export(build(program), str(path))
    shapes = cq.importers.importStep(str(path)).vals()
    require(len(shapes) == 1, "wrong root count")
    report = check(program, shapes[0])
    for name, value in (("program", program), ("verification", report)):
        (folder / (name + ".json")).write_text(json.dumps(value, allow_nan=False) + "\n")
    return report
