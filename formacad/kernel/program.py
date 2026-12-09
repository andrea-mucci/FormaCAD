"""Bounded, editable CAD instruction lists. All lengths in mm and angles in degrees.

Stock is centered before machining. Face coordinates are XY on horizontal faces,
YZ on right/left (+X/-X), XZ on back/front (+Y/-Y). Depth is measured inward
from the stock envelope. A zero pilot depth in a stepped hole means through.
Linear and circular repeats include the seed. Circular repeats orbit local (0,0).
"""

import math
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

from formacad.kernel import axial_program, compound_stock, pedestal
from formacad.kernel.axial_program import bounds, require

SPEC = {
    op: tuple(fields.split())
    for op, fields in {
        "box": "width length height",
        "cylinder": "width height",
        "polygon": "count width height",
        "revolve": "width height upper_diameter lower_height",
        "draft": "angle",
        "fillet": "face size",
        "chamfer": "face size",
        "blind": "face x y diameter depth",
        "through": "face x y diameter",
        "counterbore": "face x y diameter depth mouth shoulder",
        "countersink": "face x y diameter depth mouth shoulder",
        "point": "face x y diameter depth",
        "pocket": "face x y width length depth",
        "slot": "face x y width length depth",
        "linear": "count dx dy",
        "circular": "count",
        "yaw": "angle",
        "move": "x y z",
    }.items()
}
FACES = ("top", "bottom", "right", "left", "front", "back")
STOCK = ("box", "cylinder", "polygon", "revolve")
CUTS = ("blind", "through", "counterbore", "countersink", "point", "pocket", "slot")
PATTERNS = ("linear", "circular")
EDGES = ("chamfer", "fillet")


def validate(program):
    require(type(program) is list and 2 <= len(program) <= 70, "invalid program size")
    copies = 0
    for i, row in enumerate(program):
        require(
            type(row) is list and row and type(row[0]) is str and row[0] in SPEC,
            "unknown operation",
        )
        op, *args = row
        require(len(args) == len(SPEC[op]), "wrong arity")
        for key, value in zip(SPEC[op], args):
            if key == "face":
                require(value in FACES, "invalid face")
            elif key == "count":
                require(
                    type(value) is int and (3 if op == "polygon" else 2) <= value <= 32,
                    "invalid count",
                )
            else:
                require(type(value) in (int, float) and abs(value) <= 1e6, "invalid number")
                if key == "angle":
                    limit = 17 if op == "yaw" else 15  # Scan twist adds up to two degrees.
                    require(0 < abs(value) <= limit, "invalid angle")
                elif key not in ("x", "y", "z", "dx", "dy") and not (
                    key == "depth" and op in ("counterbore", "countersink") and value == 0
                ):
                    require(0.00001 <= value <= 10000, "invalid size")
        require(
            (op in STOCK) == (i == 0) and (op == "move") == (i == len(program) - 1),
            "expected stock first and placement last",
        )
        if op == "yaw":
            require(i == len(program) - 2, "yaw precedes placement")
        if op == "draft":
            require(i == 1 and program[0][0] != "revolve", "draft follows prismatic stock")
        if op == "revolve":
            require(args[0] > args[2] and args[1] > args[3], "invalid tiers")
        if op in EDGES:
            require(args[0] in ("top", "bottom"), "edge selection requires top or bottom")
        if op in CUTS:
            copies += 1
        if op in PATTERNS:
            require(program[i - 1][0] in CUTS, "repeat requires a cut")
            copies += args[0] - 1
            require(op != "linear" or any(args[1:]), "empty translation")
            require(op != "circular" or any(program[i - 1][2:4]), "empty orbit")
        if op in ("counterbore", "countersink"):
            require(args[5] > args[3] and (not args[4] or args[6] < args[4]), "invalid opening")
        if op == "slot":
            require(args[3] > args[4], "slot major axis must exceed width")
    require(copies <= 64, "too many instances")
    return program


def from_legacy(source):
    """Expand old groups into ordered independent editable cuts, preserving solid geometry."""
    move = ["move", *source["center"]]
    if source.get("schema") == pedestal.SCHEMA:
        pedestal.validate(source)
        return [["revolve", *(source[key] for key in pedestal.DIMS)], move]
    stock = [source["solid"], source["width"]]
    if source["solid"] == "box":
        stock.append(source["length"])
    stock.append(source["height"])
    if "groups" not in source:
        axial_program.validate(source)
        cut = ["through" if source["through"] else "blind", "top", 0, 0, source["diameter"]]
        return [stock, cut if source["through"] else cut + [source["depth"]], move]
    compound_stock.validate(source)
    cuts = []
    for group in source["groups"].values():
        depth = 0 if group["depth"] == "through" else group["depth"]
        step = group["counterbore"]
        for x, y in group["offsets"]:
            pos = ["top", x, y, group["diameter"]]
            cuts.append(
                ["counterbore", *pos, depth, step["diameter"], step["depth"]]
                if step
                else ["blind", *pos, depth]
                if depth
                else ["through", *pos]
            )
    return [stock, *sorted(cuts, key=lambda row: row[2:4]), move]


def _stock(row, angle):
    op, *args = row
    if op == "revolve":
        width, height, upper, lower = args
        profile = [
            (0, 0),
            (width / 2, 0),
            (width / 2, lower),
            (upper / 2, lower),
            (upper / 2, height),
            (0, height),
        ]
        return (
            cq.Workplane("XZ", origin=(0, 0, -height / 2)).polyline(profile).close().revolve().val()
        )
    height = args[-1]
    width = args[-2] if op != "box" else args[0]
    bottom = (0, 0, -height / 2)
    if op == "cylinder":
        if not angle:
            return cq.Solid.makeCylinder(width / 2, height, bottom)
        top = width / 2 - height * math.tan(math.radians(angle))
        require(top > 0, "draft collapses stock")
        return cq.Solid.makeCone(width / 2, top, height, bottom)
    if op == "box" and not angle:
        return cq.Solid.makeBox(width, args[1], height, (-width / 2, -args[1] / 2, -height / 2))
    plane = cq.Workplane("XY", origin=bottom)
    wire = plane.rect(width, args[1]) if op == "box" else plane.polygon(args[0], width)
    return wire.extrude(height, taper=angle).val()


def _copies(row, pattern):
    if pattern[0] == "linear":
        _, count, dx, dy = pattern
        for i in range(count):
            yield row[:2] + [row[2] + dx * i, row[3] + dy * i] + row[4:]
    else:
        _, count = pattern
        for i in range(count):
            angle = math.tau * i / count
            cos, sin = math.cos(angle), math.sin(angle)
            yield row[:2] + [row[2] * cos - row[3] * sin, row[2] * sin + row[3] * cos] + row[4:]


def _tools(row, limits):
    op, face, x, y, width, *args = row
    axis, sign = {
        "top": (2, 1),
        "bottom": (2, -1),
        "right": (0, 1),
        "left": (0, -1),
        "front": (1, -1),
        "back": (1, 1),
    }[face]
    outer = limits[int(sign > 0), axis]
    span = limits[1, axis] - limits[0, axis]
    inward = [0, 0, 0]
    inward[axis] = -sign

    def start(distance):
        pos = [x, y]
        pos.insert(axis, outer - sign * distance)
        return tuple(pos)

    if op in ("pocket", "slot"):
        length, depth = args
        plane = cq.Workplane(
            cq.Plane(start(-1), xDir=(0, 1, 0) if axis == 0 else (1, 0, 0), normal=tuple(inward))
        )
        wire = plane.rect(width, length) if op == "pocket" else plane.slot2D(width, length)
        yield wire.extrude(depth + 1).val()
        return
    radius = width / 2
    depth = args[0] if args else 0
    require(not depth or depth < span, "blind pilot too deep")
    tip = radius / math.tan(math.radians(59)) if op == "point" else 0
    extent = depth - tip if depth else span + 1
    require(extent > 0, "point longer than hole")
    yield cq.Solid.makeCylinder(radius, extent + 1, start(-1), inward)
    if tip:
        yield cq.Solid.makeCone(radius, 0, tip, start(extent), inward)
    if op in ("counterbore", "countersink"):
        _, mouth, shoulder = args
        require(shoulder < span, "shoulder too deep")
        if op == "counterbore":
            yield cq.Solid.makeCylinder(mouth / 2, shoulder + 1, start(-1), inward)
        else:
            extra = (mouth / 2 - radius) / shoulder
            yield cq.Solid.makeCone(mouth / 2 + extra, radius, shoulder + 1, start(-1), inward)


def _valid(shape):
    require(
        len(shape.Solids()) == 1 and shape.isValid() and shape.Volume() > 0,
        "expected one valid solid",
    )
    return shape.Solids()[0]


def build(program):
    validate(program)
    angle = program[1][1] if program[1][0] == "draft" else 0
    shape = _stock(program[0], angle)
    limits = bounds(shape)
    for i, row in enumerate(program[1:], 1):
        op = row[0]
        if op in CUTS:
            following = program[i + 1]
            copies = _copies(row, following) if following[0] in PATTERNS else [row]
            for cut in copies:
                for tool in _tools(cut, limits):
                    volume = shape.Volume()
                    shape = shape._bool_op((shape,), (tool,), BRepAlgoAPI_Cut(), parallel=False)
                    require(shape.Volume() < volume - 1e-10 * min(1, volume), "ineffective cut")
        elif op in EDGES:
            edges = cq.Workplane(obj=shape).edges(">Z" if row[1] == "top" else "<Z")
            shape = getattr(edges, op)(row[2]).val()
        elif op == "yaw":
            shape = shape.rotate((0, 0, 0), (0, 0, 1), row[1])
        elif op == "move":
            shape = shape.translate(tuple(row[1:]))
    return _valid(shape)


def tessellate(shape):
    vertices, faces = shape.tessellate(0.008, 0.21)
    return np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]


def triangles(program):
    return tessellate(build(program))


def reopen(shape, path):
    """Verify a fresh STEP against the source solid, including topology, volume and bounds."""
    require(not Path(path).exists(), "refusing to overwrite STEP")
    cq.exporters.export(shape, str(path), exportType="STEP")
    roots = cq.importers.importStep(str(path)).vals()
    require(len(roots) == 1, "wrong STEP root count")
    other = _valid(roots[0])

    def topology(s):
        return (
            len(s.Shells()),
            len(s.Vertices()) - len(s.Edges()) + sum(2 - len(f.Wires()) for f in s.Faces()),
        )

    require(
        topology(other) == topology(shape)
        and math.isclose(other.Volume(), shape.Volume(), rel_tol=1e-5, abs_tol=1e-7)
        and np.allclose(bounds(other), bounds(shape), atol=1e-5, rtol=0),
        "STEP changed geometry",
    )
    return other


def roundtrip(program, path):
    return reopen(build(program), path)


def canonical(code):
    """Remove unobservable face and rotation choices without changing the solid.

    Opposite faces already share the same world-axis coordinates in this grammar.
    A stepped opening still identifies its entry face even with a through pilot.
    A turned slot, rectangle or lateral tool has no equivalent zero-yaw instruction.
    Refuse that case instead of silently assigning a different target solid.
    """
    rows = [r.copy() for r in validate(code)]
    for row in rows:
        if row[0] == "through":
            row[1] = {"bottom": "top", "left": "right", "back": "front"}.get(row[1], row[1])
    if rows[0][0] in ("cylinder", "revolve") and rows[-2][0] == "yaw":
        angle = math.radians(rows.pop(-2)[1])
        c, s = math.cos(angle), math.sin(angle)
        for row in rows:
            if row[0] in CUTS:
                require(
                    row[1] in ("top", "bottom") and row[0] not in ("slot", "pocket"),
                    "rotated tool not representable without yaw",
                )
            if row[0] in CUTS or row[0] == "linear":
                x, y = row[2:4]
                row[2:4] = [x * c - y * s, x * s + y * c]
    return validate(rows)
