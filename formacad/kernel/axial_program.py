"""Editable nominal millimetre program for one centered vertical bore in one solid."""

import argparse
import json
import math
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box

DIMENSIONS = ("width", "length", "height", "diameter", "depth")
KEYS = {*DIMENSIONS, "center", "solid", "through"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scalar(value, lo, hi):
    return type(value) in (float, int) and lo <= value <= hi


def validate(program):
    """Reject inconsistent linked dimensions. No inferred constraints or silent clamping."""
    require(isinstance(program, dict) and set(program) == KEYS, "wrong axial program keys")
    require(program["solid"] in ("box", "cylinder"), "unsupported primitive")
    require(type(program["through"]) is bool, "expected a boolean cut state")
    center = program["center"]
    require(
        type(center) is list and len(center) == 3 and all(scalar(x, -1e6, 1e6) for x in center),
        "invalid center",
    )
    require(all(scalar(program[k], 0.001, 10000) for k in DIMENSIONS), "invalid dimensions")
    width, length, height, diameter, depth = (program[k] for k in DIMENSIONS)
    require(program["solid"] == "box" or width == length, "a cylinder must have equal spans")
    require(min(width, length) - diameter >= 0.002, "insufficient side wall")
    require(depth == height if program["through"] else height - depth >= 0.001, "invalid cut depth")
    return program


def edit(program, **changes):
    """Rebuild dependent spans and cut depth on an explicit parameter edit."""
    validate(program)
    updated = {**program, **changes}
    if updated["solid"] == "cylinder" and "length" not in changes:
        updated["length"] = updated["width"]
    if updated["through"] and "depth" not in changes:
        updated["depth"] = updated["height"]
    return validate(updated)


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    return np.array(box.Get()).reshape(2, 3)


def measure(shape):
    """Recover nominal dimensions from an axial B-rep, including a reopened STEP."""
    require(
        shape.isValid() and len(shape.Solids()) == len(shape.Shells()) == 1,
        "expected one closed solid",
    )
    faces = shape.Faces()
    chi = len(shape.Vertices()) - len(shape.Edges()) + sum(2 - len(f.Wires()) for f in faces)
    require(chi in (0, 2), "unexpected topology")
    genus = 1 - chi // 2
    lo, hi = bounds(shape)
    center = (lo + hi) / 2
    width, length, height = (hi - lo).tolist()
    cylinders = [bounds(f) for f in faces if f.geomType() == "CYLINDER"]
    require(
        len(cylinders) in (1, 2) and all(f.geomType() in ("PLANE", "CYLINDER") for f in faces),
        "unexpected surfaces",
    )
    solid = "box" if len(cylinders) == 1 else "cylinder"
    inner = min(cylinders, key=lambda b: b[1, 0] - b[0, 0])
    diameter, span, depth = (inner[1] - inner[0]).tolist()
    require(
        np.allclose(
            [diameter, *center[:2], hi[2]],
            [span, *inner.mean(0)[:2], inner[1, 2]],
            rtol=0,
            atol=1e-6,
        ),
        "unexpected bore placement",
    )
    return dict(
        solid=solid,
        through=bool(genus),
        width=width,
        length=length,
        height=height,
        diameter=diameter,
        depth=depth,
        center=center.tolist(),
        volume=float(shape.Volume()),
        genus=genus,
    )


def check_shape(program, shape):
    validate(program)
    actual = measure(shape)
    require(
        all(actual[k] == program[k] for k in ("solid", "through")), "changed primitive or topology"
    )
    for key in (*DIMENSIONS, "center"):
        require(
            np.allclose(actual[key], program[key], rtol=0, atol=1e-6), "changed nominal geometry"
        )
    width, length, height, diameter, depth = (program[k] for k in DIMENSIONS)
    area = width * length if program["solid"] == "box" else math.pi * (width / 2) ** 2
    expected = area * height - math.pi * (diameter / 2) ** 2 * depth
    require(math.isclose(actual["volume"], expected, rel_tol=1e-7, abs_tol=1e-8), "wrong volume")
    return actual


def build(program):
    validate(program)
    width, length, height, diameter, depth = (program[k] for k in DIMENSIONS)
    x, y, z = program["center"]
    bottom = z - height / 2
    if program["solid"] == "box":
        body = cq.Solid.makeBox(width, length, height, (x - width / 2, y - length / 2, bottom))
    else:
        body = cq.Solid.makeCylinder(width / 2, height, (x, y, bottom))
    start = bottom - 1 if program["through"] else bottom + height - depth
    cutter = cq.Solid.makeCylinder(diameter / 2, z + height / 2 + 1 - start, (x, y, start))
    shape = body.cut(cutter)
    check_shape(program, shape)
    return shape.Solids()[0]


def export(program, folder):
    """Keep editable JSON alongside neutral STEP and an independent reopen check."""
    shape = build(program)
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = folder / "part.step"
    cq.exporters.export(shape, str(path))
    reopened = cq.importers.importStep(str(path))
    require(len(reopened.vals()) == 1, "unexpected STEP root count")
    report = dict(
        stage="STEP round-trip", units="mm", measured=check_shape(program, reopened.val())
    )
    for name, data in (("program", program), ("verification", report)):
        (folder / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(json.loads(args.program.read_text()), args.output)
