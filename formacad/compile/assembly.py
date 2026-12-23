"""Directed component mates in the local Z-axis convention.

A port always refers back to a named feature. The initial local frame is shared
by all independent roots. Every remaining part has one parent, so placement
cannot silently overwrite a different fit. A slide chooses one point in travel.
"""

from dataclasses import dataclass
from graphlib import TopologicalSorter
from fractions import Fraction
from math import cos, radians, sin

import cadquery as cq

from formacad.fdl.schema import Failure

from .features import XYZ, ORIGIN, Part, cardinal, compile_parts
from .gears import check_motion


@dataclass(frozen=True)
class Port:
    part: Part
    feature: str
    meaning: str
    point: cq.Vector


def _port(item, parts):
    if set(item) != {"id", "part", "feature", "meaning"}:
        raise ValueError("port requires id, part, feature, meaning")
    part = parts[item["part"]]
    name = item["feature"]
    f = part.features[name]
    role = item["meaning"]
    if name not in part.states:
        raise ValueError("choose a solid feature, not a sketch or detached tool")
    body = part.states[name]
    if role in ("top", "bottom"):
        face = cardinal(part.body, role, body)
        # Datum survives off-center holes without following their centroid.
        point = face.BoundingBox().center
    elif role == "center":
        point = body.BoundingBox().center
    elif role == "keyway":
        g = part.gears[name]
        if not g.key:
            raise ValueError("gear needs a key slot")
        point = cq.Vector(0, g.bore / 2, g.face / 2)
    elif role == "axis":
        if f["op"] == "gear":
            point = cq.Vector(0, 0, part.gears[name].face / 2)
        elif f["op"] == "stdpart" and f["kind"] in {"screw", "bearing"}:
            point = cq.Vector(0, 0, body.BoundingBox().center.z)
        elif f["op"] == "revolve" and f.get("axis", "Z") == "Z":
            point = cq.Vector(0, 0, body.BoundingBox().center.z)
        elif f["op"] == "hole":
            tool = part.tools[name][0]
            box = body.BoundingBox()
            limits = tool.BoundingBox()
            z = (max(box.zmin, limits.zmin) + min(box.zmax, limits.zmax)) / 2
            point = cq.Vector(*part.vector(f.get("center", (0, 0)), 2), z)
        elif f["op"] == "extrude":
            sketch = part.sketches[f["sketch"]]
            if sketch.kind != "circle" or sketch.normal.z != 1:
                raise ValueError("Z-axis ports require XY circular sections")
            point = part.tools[name][0].BoundingBox().center
        else:
            raise ValueError("expected a Z-axis feature")
    else:
        raise ValueError("unknown port meaning")
    return Port(part, name, role, point)


def _rotate(v, angle):
    c, s = cos(radians(angle)), sin(radians(angle))
    return cq.Vector(c * v.x - s * v.y, s * v.x + c * v.y, v.z)


def _pose(mate, a, b, parent):
    shift, angle = parent
    kind = mate["kind"]
    offset = b.part.mm(mate.get("offset", 0))
    origin = shift + _rotate(a.point, angle)
    roles = a.meaning, b.meaning
    delta = cq.Vector(0, 0, offset)
    if kind == "gear_mesh" and roles == ("axis", "axis"):
        left = a.part.gears[a.feature]
        right = b.part.gears[b.feature]
        if abs(offset) >= (left.face + right.face) / 2:
            raise ValueError("gear faces have no axial overlap")
        span, angle = left.mesh(right, angle)
        delta = cq.Vector(span, 0, offset)
    elif kind == "slide" and roles == ("center", "center"):
        low, high = (b.part.mm(mate.get(k, offset)) for k in ("min", "max"))
        if not low <= offset <= high:
            raise ValueError("slide outside travel")
        delta = _rotate(cq.Vector(XYZ[mate.get("axis", "Z")]) * offset, angle)
    elif kind == "key" and roles == ("keyway", "center"):
        f = b.part.features[b.feature]
        if f["op"] != "stdpart" or f["kind"] != "key":
            raise ValueError("expected a parallel key")
        g = a.part.gears[a.feature]
        if b.part.mm(f["width"]) > g.key or b.part.mm(f["height"]) / 2 > g.key_depth:
            raise ValueError("key too large for keyway")
        if abs(offset) >= (g.face + b.part.mm(f["length"])) / 2:
            raise ValueError("key outside gear")
    elif kind == "coaxial" and roles == ("axis", "axis"):
        pass
    elif kind == "planar" and set(roles) == {"top", "bottom"}:
        if a.meaning == "bottom":
            delta = -delta
    else:
        raise ValueError("incompatible mate kind or port meanings")
    return origin + delta - _rotate(b.point, angle), angle


def _solve(parts, ports, mates):
    by_id = {}
    fixed, parents = {}, {}
    graph = TopologicalSorter()
    for name in parts:
        graph.add(name)
    label = "ports"
    try:
        for item in ports:
            label = item["id"]
            if label in by_id:
                raise ValueError("duplicate port")
            by_id[label] = _port(item, parts)
        for mate in mates:
            kind = mate["kind"]
            label = mate.get("id", kind)
            if kind == "fixed":
                if mate.keys() - {"id", "kind", "at", "part"}:
                    raise ValueError("unknown fixed mate argument")
                part = parts[mate["part"]]
                if part.anchored or part.name in fixed or part.name in parents:
                    raise ValueError("duplicate placement")
                fixed[part.name] = part.vector(mate["at"])
                continue
            keys = {"id", "kind", "a", "b", "offset"}
            if kind == "slide":
                keys |= {"axis", "min", "max"}
            if kind == "coaxial":
                if type(mate.get("locked", False)) is not bool:
                    raise ValueError("locked must be a Boolean")
                keys.add("locked")
            if mate.keys() - keys:
                raise ValueError("unknown mate argument")
            a, b = by_id[mate["a"]], by_id[mate["b"]]
            child = b.part.name
            if child in parents or b.part.anchored or child in fixed:
                raise ValueError("overconstrained child")
            graph.add(child, a.part.name)
            parents[child] = (mate, a, b)

        poses, placed = {}, {}
        label = "placement"
        for name in graph.static_order():
            part = parts[name]
            if name in parents:
                mate, a, b = parents[name]
                label = mate.get("id", mate["kind"])
                pose = _pose(mate, a, b, poses[a.part.name])
            else:
                pose = (cq.Vector(fixed.get(name, part.at)), 0.0)
            poses[name] = pose
            shift, angle = pose
            shape = part.body.rotate(ORIGIN, XYZ["Z"], angle) if angle else part.body
            placed[name] = shape.translate(shift) if shift.Length else shape
        return {name: placed[name] for name in parts}, poses, parents, fixed
    except Exception as exc:
        hint = str(exc) if isinstance(exc, ValueError) else "check named ports and mate arguments"
        raise Failure("assembly", label, "consistent mate", type(exc).__name__, hint[:180]) from exc


def place(parts, ports, mates):
    return _solve(parts, ports, mates)[0]


def motion(doc, driver, turns="1/8"):
    """Build and witness a signed rotation of an external train about Z.

    Returns the moved shapes and exact relative turns of each component.
    The driver must be an unfixed root. Every rigid coaxial link must explicitly
    set locked:true. Checks measured cap polygons and key position at this pose.
    Screen all bodies separately for unintended interference. No load or
    backlash take-up model is implied.
    """
    parts = compile_parts(doc)
    shapes, poses, parents, fixed = _solve(parts, doc["ports"], doc["assembly"])
    label = driver
    try:
        if driver in fixed or driver in parents or driver not in parts:
            raise ValueError("driver must be an unfixed assembly root")
        if (
            type(turns) not in (str, int, Fraction)
            or len(str(turns)) > 64
            or "e" in str(turns).lower()
        ):
            raise ValueError("supply a decimal or rational number of turns")
        amount = Fraction(turns)
        if not amount:
            raise ValueError("choose a nonzero rotation witness")
        moved = shapes.copy()
        deltas = {name: Fraction(0) for name in parts}
        deltas[driver] = amount
        meshes = []
        for label, (center, _) in poses.items():
            keyway = None
            if label in parents:
                mate, a, b = parents[label]
                parent = a.part.name
                angle = deltas[parent]
                if not angle:
                    continue
                if mate["kind"] == "gear_mesh":
                    deltas[label] = (
                        -angle * a.part.gears[a.feature].teeth / b.part.gears[b.feature].teeth
                    )
                    meshes.append((a, b))
                elif mate["kind"] == "key":
                    deltas[label] = angle
                    center = poses[parent][0]
                    keyway = center + _rotate(a.point, poses[parent][1] + float(angle % 1) * 360)
                elif mate["kind"] == "coaxial":
                    if any(abs(q) > 1e-8 for p in (a, b) for q in (p.point.x, p.point.y)):
                        raise ValueError("off-axis motion is unsupported")
                    if mate.get("locked"):
                        deltas[label] = angle
                else:
                    raise ValueError("moving links must be geared, keyed or coaxial")
            if deltas[label]:
                degrees = 360 * float(deltas[label] % 1)
                shape = shapes[label].rotate(center, center + cq.Vector(0, 0, 1), degrees)
                moved[label] = shape
                if keyway is not None:
                    error = shape.Center() - keyway
                    if max(abs(error.x), abs(error.y)) > 1e-6:
                        raise ValueError("key slipped")
        if not meshes:
            raise ValueError("no driven gear mesh")
        for a, b in meshes:
            label = b.part.name
            check_motion(a, b, poses, deltas, moved)
        return moved, deltas
    except Exception as exc:
        hint = str(exc) if isinstance(exc, ValueError) else "check driven components"
        raise Failure(
            "motion", label, "valid moving train", type(exc).__name__, hint[:180]
        ) from exc
