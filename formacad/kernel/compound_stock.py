"""Review-only upright stock with named groups of repeated, vertical, flat-bottom cuts."""

import argparse
import copy
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cadquery as cq
import numpy as np

from formacad.kernel.axial_program import bounds, require, scalar

SCHEMA = "formacad.compound-stock.v1"
GAP = 0.01  # mm, a geometric separation guard only
TOL = 1e-6  # mm, nominal B-rep verification


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), "invalid program fields")


def coordinates(value, size):
    require(
        type(value) is list and len(value) == size and all(scalar(v, -1e6, 1e6) for v in value),
        "invalid position",
    )


def dimension(value):
    require(scalar(value, GAP, 10000), "invalid dimension")
    return value


def validate(program):
    keys(program, ["schema", "solid", "center", "width", "length", "height", "groups"])
    require(program["schema"] == SCHEMA, "unknown schema")
    require(program["solid"] in ("box", "cylinder"), "unknown stock")
    coordinates(program["center"], 3)
    width, length, height = (dimension(program[k]) for k in ("width", "length", "height"))
    round_stock = program["solid"] == "cylinder"
    require(not round_stock or width == length, "unequal cylinder spans")
    groups = program["groups"]
    require(type(groups) is dict and 1 <= len(groups) <= 32, "expected named cut groups")
    circles = []
    for name, group in groups.items():
        require(type(name) is str and name.isidentifier() and len(name) <= 64, "invalid group name")
        keys(group, ["diameter", "depth", "counterbore", "offsets"])
        diameter = dimension(group["diameter"])
        depth = group["depth"]
        if depth == "through":
            depth = height
        else:
            require(dimension(depth) + GAP <= height, "blind cut breaks floor")
        step = group["counterbore"]
        if step is not None:
            keys(step, ["diameter", "depth"])
            require(dimension(step["depth"]) + GAP <= depth, "missing pilot wall")
            require(dimension(step["diameter"]) >= diameter + 2 * GAP, "missing shoulder")
            diameter = step["diameter"]
        radius = diameter / 2
        offsets = group["offsets"]
        require(type(offsets) is list and 1 <= len(offsets) <= 32 - len(circles), "cut count")
        for offset in offsets:
            coordinates(offset, 2)
            x, y = offset
            clearance = (
                width / 2 - math.hypot(x, y)
                if round_stock
                else min(width / 2 - abs(x), length / 2 - abs(y))
            )
            require(clearance >= radius + GAP, "cut breaks side wall")
            for u, v, other in circles:
                require(math.hypot(x - u, y - v) >= radius + other + GAP, "overlapping cuts")
            circles.append((x, y, radius))
    return program


def edit(program, *, groups=None, **stock):
    """Patch named profiles transactionally. The original retains its own nested values."""
    validate(program)
    require(set(stock) <= {"center", "width", "length", "height"}, "unknown stock edit")
    changed = copy.deepcopy({**program, **stock})
    if changed["solid"] == "cylinder" and "width" in stock and "length" not in stock:
        changed["length"] = stock["width"]
    if groups is not None:
        require(type(groups) is dict, "expected named group edits")
        for name, patch in groups.items():
            require(name in changed["groups"] and type(patch) is dict, "unknown group or bad edit")
            changed["groups"][name].update(copy.deepcopy(patch))
    return validate(changed)


def cuts(program):
    x, y, z = program["center"]
    top = z + program["height"] / 2
    for group in program["groups"].values():
        through = group["depth"] == "through"
        depth = program["height"] if through else group["depth"]
        for dx, dy in group["offsets"]:
            yield x + dx, y + dy, top, group["diameter"] / 2, depth, through, group["counterbore"]


def wall(x, y, radius, bottom, top):
    return [[x - radius, y - radius, bottom], [x + radius, y + radius, top]]


def check_shape(program, shape):
    """Match each cylindrical wall, including its axial limits, independent of face order."""
    validate(program)
    require(shape.isValid() and len(shape.Solids()) == len(shape.Shells()) == 1, "invalid solid")
    faces = shape.Faces()
    require(all(f.geomType() in ("PLANE", "CYLINDER") for f in faces), "unexpected surface")
    chi = len(shape.Vertices()) - len(shape.Edges()) + sum(2 - len(f.Wires()) for f in faces)
    center = np.array(program["center"])
    half = np.array([program[k] for k in ("width", "length", "height")]) / 2
    stock = np.array([center - half, center + half])
    errors = [float(np.max(np.abs(bounds(shape) - stock)))]
    volume = float(np.prod(2 * half))
    expected = []
    if program["solid"] == "cylinder":
        volume *= math.pi / 4
        expected.append(stock)
    genus = 0
    for x, y, top, radius, depth, through, step in cuts(program):
        genus += int(through)
        volume -= math.pi * radius**2 * depth
        shoulder = top
        if step:
            outer = step["diameter"] / 2
            shoulder -= step["depth"]
            volume -= math.pi * (outer**2 - radius**2) * step["depth"]
            expected.append(wall(x, y, outer, shoulder, top))
        expected.append(wall(x, y, radius, top - depth, shoulder))
    require(chi == 2 - 2 * genus, "wrong topology")
    actual = [bounds(face) for face in faces if face.geomType() == "CYLINDER"]
    require(len(actual) == len(expected), "wrong wall count")
    for target in expected:
        distances = [float(np.max(np.abs(item - target))) for item in actual]
        best = min(distances)
        errors.append(best)
        actual.pop(distances.index(best))
    require(max(errors) <= TOL, "changed geometry")
    require(math.isclose(shape.Volume(), volume, rel_tol=1e-7, abs_tol=1e-8), "wrong volume")
    return dict(genus=genus, cylindrical_walls=len(expected), max_bound_error_mm=max(errors))


def build(program):
    validate(program)
    width, length, height = (program[k] for k in ("width", "length", "height"))
    x, y, z = program["center"]
    base = z - height / 2
    if program["solid"] == "box":
        body = cq.Solid.makeBox(width, length, height, (x - width / 2, y - length / 2, base))
    else:
        body = cq.Solid.makeCylinder(width / 2, height, (x, y, base))
    for x, y, top, radius, depth, through, step in cuts(program):
        start = top - depth - int(through)
        body = body.cut(cq.Solid.makeCylinder(radius, top + 1 - start, (x, y, start)))
        if step:
            start = top - step["depth"]
            body = body.cut(
                cq.Solid.makeCylinder(step["diameter"] / 2, top + 1 - start, (x, y, start))
            )
    check_shape(program, body)
    return body.Solids()[0]


def export(program, folder):
    shape = build(program)
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = folder / "part.step"
    cq.exporters.export(shape, str(path))
    reopened = cq.importers.importStep(str(path))
    require(len(reopened.vals()) == 1, "unexpected STEP roots")
    report = dict(
        stage="STEP round-trip", review_required=True, **check_shape(program, reopened.val())
    )
    for name, value in (("program", program), ("verification", report)):
        (folder / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return report


def example(index):
    """Deterministic synthetic stress fixtures. Independent of learned evaluation."""
    rng = random.Random(450000 + index)
    width = rng.uniform(76, 110)
    box = index % 2 == 0
    groups = dict(
        pair=dict(
            diameter=rng.uniform(4, 7),
            depth="through" if index % 3 else 10,
            counterbore=dict(diameter=13, depth=3),
            offsets=[[-20, -8], [20, -8]],
        ),
        single=dict(
            diameter=9,
            depth=7 if index % 4 else "through",
            counterbore=None,
            offsets=[[rng.uniform(-8, 8), 16]],
        ),
    )
    return dict(
        schema=SCHEMA,
        solid="box" if box else "cylinder",
        center=[rng.uniform(-50, 50) for _ in range(3)],
        width=width,
        length=rng.uniform(65, 85) if box else width,
        height=rng.uniform(16, 30),
        groups=groups,
    )


def stress():
    errors = []
    failures = 0
    with TemporaryDirectory() as temp:
        for index in range(72):
            original = example(index)
            for edited in (False, True):
                try:
                    program = (
                        edit(
                            original,
                            height=original["height"] + 5,
                            groups={"pair": {"diameter": 8}},
                        )
                        if edited
                        else original
                    )
                    result = export(program, Path(temp) / f"{index}-{edited}")
                    errors.append(result["max_bound_error_mm"])
                except Exception:
                    failures += 1
    return dict(
        stage="STEP round-trip",
        designs=72,
        attempts=144,
        passed=len(errors),
        failures=failures,
        max_successful_bound_error_mm=max(errors, default=None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("stress")
    commands.add_parser("example")
    output = commands.add_parser("export")
    output.add_argument("program", type=Path)
    output.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "stress":
        report = stress()
        print(json.dumps(report))
        return int(bool(report["failures"]))
    if args.action == "example":
        print(json.dumps(example(1), indent=2))
    else:
        export(json.loads(args.program.read_text()), args.folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
