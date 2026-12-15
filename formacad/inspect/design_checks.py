"""Drawing checks for the text design grammar, independent of the CAD compiler.

Check an in-memory assembly or its STEP exchange geometry against *supplied*
requirements. Reuse the same checks after an edit with the revised requirements.
Sampling a sculpted wall cannot certify its global extrema or physical fit.
"""

from collections import Counter
import math
from pathlib import Path

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface

from formacad.data.design_schema import Program

_MM = 0.0001
_RELIEF_MM = 0.01


def _near(a, b):
    return abs(a - b) <= _MM


def _solids(shape):
    """Reject dangling faces, wires and empty compounds in an exchange file."""
    if shape.ShapeType() == "Solid":
        yield shape
    elif shape.ShapeType() == "Compound" and (children := list(shape)):
        for child in children:
            yield from _solids(child)
    else:
        raise ValueError("expected solids only")


def _topology(solid, holes, planes, cylinders, ribs=0):
    shells = solid.Shells()
    faces = solid.Faces()
    expected = Counter(PLANE=planes, CYLINDER=cylinders, BSPLINE=ribs)
    chi = len(solid.Vertices()) - len(solid.Edges())
    chi += sum(2 - len(face.Wires()) for face in faces)
    return (
        Counter(face.geomType() for face in faces) == expected
        and solid.isValid()
        and len(shells) == 1
        and shells[0].Closed()
        and solid.Volume() > 0
        and chi == 2 - 2 * holes
    )


def _cylinders(solid):
    """Measure full upright cylindrical faces as X, Y, radius, bottom and top."""
    result = []
    for face in solid.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cylinder = BRepAdaptor_Surface(face.wrapped).Cylinder()
        x, y, _ = cylinder.Location().Coord()
        radius = cylinder.Radius()
        box = face.BoundingBox()
        dx, dy, _ = cylinder.Axis().Direction().Coord()
        if math.hypot(dx, dy) > 1e-8 or not _near(face.Area() / (math.tau * radius), box.zlen):
            raise ValueError("expected a full vertical cylinder")
        result.append((x, y, radius, box.zmin, box.zmax))
    return sorted(result, key=lambda row: row[2])


def _row_matches(row, target):
    return len(row) == len(target) and all(_near(a, b) for a, b in zip(row, target, strict=True))


def _matches(measured, required):
    """One-to-one matching in the drawing frame, independent of face order."""
    remaining = list(measured)
    for target in required:
        for i, row in enumerate(remaining):
            if _row_matches(row, target):
                remaining.pop(i)
                break
        else:
            return False
    return not remaining


def _plate(values, solid):
    length, width, thickness = (values[k] for k in ("length", "width", "thickness"))
    box = solid.BoundingBox()
    sizes = [box.xlen, box.ylen, box.zlen, box.center.x, box.center.y, box.zmin]
    holes = []
    if "inset" in values:
        x = length / 2 - values["inset"]
        y = width / 2 - values["inset"]
        holes = [(u, v, values["bore"] / 2, 0, thickness) for u in (-x, x) for v in (-y, y)]
    cuts = holes.copy()
    if "depth" in values:
        cuts.append((0, 0, values["diameter"] / 2, thickness - values["depth"], thickness))
    removed = sum(math.pi * r**2 * (hi - lo) for _, _, r, lo, hi in cuts)
    return dict(
        topology=_topology(solid, len(holes), 6 + ("depth" in values), len(cuts)),
        plate=_row_matches(sizes, (length, width, thickness, 0, 0, 0)),
        cuts=_matches(_cylinders(solid), cuts),
        material=math.isclose(solid.Volume(), length * width * thickness - removed, rel_tol=1e-7),
    )


def _ring(values, ring, seat):
    height = values["height"]
    outer = values["diameter"] / 2
    socket = outer + values["clearance"] / 2
    inner, surround = _cylinders(ring), _cylinders(seat)
    checks = dict(
        topology=_topology(ring, 1, 2, 2) and _topology(seat, 1, 2, 2),
        ring=_matches(inner, [(0, 0, r, 0, height) for r in (values["bore"] / 2, outer)]),
        seat=_matches(surround, [(0, 0, r, 0, height) for r in (socket, socket + values["wall"])]),
        clearance=False,
        worst_case=False,
    )
    if checks["ring"] and checks["seat"]:
        # Bound both diametral gaps accounting for measured eccentricity.
        offset = math.dist(surround[0][:2], inner[1][:2])
        gap = 2 * (surround[0][2] - inner[1][2])
        limit = 2 * values["tolerance"]
        lower, upper = gap - 2 * offset - limit, gap + 2 * offset + limit
        checks["clearance"] = _near(gap, values["clearance"])
        checks["worst_case"] = (
            limit >= 0
            and lower > _MM
            and _near(lower, values["clearance"] - limit)
            and _near(upper, values["clearance"] + limit)
        )
    return checks


def _axial_insertion(measured, sequence):
    """Sweep nominal cylindrical bands from the specified Z side to each landing.

    Assumes full, upright cylinders and one continuous bore per hollow part.
    A band has a cylindrical exterior and either a bore or a solid centre.
    Contacts at the terminal axial plane are allowed, radial contact is not.
    """
    moving = [name for name, _ in sequence]
    if len(set(moving)) != len(moving) or set(moving) != set(measured) - {"housing"}:
        return False

    def bands(name):
        faces = measured[name]
        if name == "shaft":
            return [(faces[0], None)]
        return [(outer, faces[0]) for outer in faces[1:]]

    def fits(outer, bore):
        return bore is not None and outer[2] + math.dist(outer[:2], bore[:2]) < bore[2]

    fixed = bands("housing")
    for name, side in sequence:
        if side not in (-1, 1):
            return False
        entering = bands(name)
        for outer, bore in entering:
            for other, opening in fixed:
                # From above the sweep covers [z_min, +infinity). From below it
                # covers (-infinity, z_max]. Only a radial gap permits overlap.
                depth = other[4] - outer[3] if side == 1 else outer[4] - other[3]
                if depth > _MM and not (fits(outer, opening) or fits(other, bore)):
                    return False
        fixed.extend(entering)
    return True


def _mechanism(values, bodies):
    """Measure both opposing flanges, every axial contact and both radial fits."""
    shoulder = values["span"] / 2
    tip = shoulder - values["height"]
    end = shoulder + values["flange"]
    cap = values["length"] / 2
    shaft = values["diameter"] / 2
    gap = values["clearance"]
    bore = shaft + gap / 2
    barrel = bore + values["wall"]
    rim = barrel + values["wall"] / 2
    socket = barrel + gap / 2
    ends = ("bushing_lower", "bushing_upper")
    sleeves = list(ends)
    wanted = {
        "shaft": [(shaft, -cap, cap)],
        "housing": [(r, -shoulder, shoulder) for r in (socket, socket + values["shell"])],
        "bushing_lower": [(bore, -end, -tip), (barrel, -shoulder, -tip), (rim, -end, -shoulder)],
        "bushing_upper": [(bore, tip, end), (barrel, tip, shoulder), (rim, shoulder, end)],
    }
    if "spacer" in bodies:
        sleeves.append("spacer")
        wanted["spacer"] = [(r, -tip, tip) for r in (bore, barrel)]
    measured = {name: _cylinders(body) for name, body in bodies.items()}
    checks = {
        name: _matches(measured[name], [(0, 0, *row) for row in rows])
        for name, rows in wanted.items()
    }
    checks["topology"] = all(
        _topology(body, int(name != "shaft"), 3 if name in ends else 2, len(wanted[name]))
        for name, body in bodies.items()
    )
    checks.update(clearance=False, worst_case=False, contacts=False, insertion=False)
    if any(len(measured[name]) != len(rows) for name, rows in wanted.items()):
        return checks

    # Rows are ordered by radius. Compute the diametral gaps from actual surfaces.
    pin = measured["shaft"][0]
    host = measured["housing"][0]
    fits = []
    for sleeve in sleeves:
        fits.extend(((pin, measured[sleeve][0]), (measured[sleeve][1], host)))
    tol = values["tolerance"]
    checks["clearance"] = all(_near(2 * (b[2] - a[2]), gap) for a, b in fits)
    checks["worst_case"] = (
        tol > 0
        and checks["clearance"]
        and all(2 * (b[2] - a[2] - math.dist(a[:2], b[:2]) - tol) > _MM for a, b in fits)
    )
    # The inner ends either touch the spacer or face an open annular region.
    low, high = (measured[name] for name in ends)
    checks["contacts"] = (
        _near(low[2][4], host[3])
        and _near(high[2][3], host[4])
        and low[1][4] < high[1][3]
        and pin[3] < low[2][3]
        and pin[4] > high[2][4]
        and all(
            row[2] - host[2] - math.dist(row[:2], host[:2]) - tol / 2 >= 0.5 - _MM
            for row in (low[2], high[2])
        )
    )
    sequence = [("bushing_lower", -1)]
    if "spacer" in bodies:
        checks["contacts"] &= _row_matches(measured["spacer"][0][3:], (low[1][4], high[1][3]))
        sequence.append(("spacer", 1))
    sequence.extend([("bushing_upper", 1), ("shaft", 1)])
    checks["insertion"] = checks["topology"] and _axial_insertion(measured, sequence)
    return checks


def _relief(values, solid):
    """Check rib count, phase, handedness and envelope at 45 points per rib.

    This grammar uses a complete spline face for each rib. Intermediate,
    nonuniform levels distinguish twists with identical top and bottom outlines.
    """
    sides = [face for face in solid.Faces() if face.geomType() == "BSPLINE"]
    if len(sides) != values["ribs"] or not sides or values["height"] <= 0:
        return False, None
    peak = 0.0
    base = values["diameter"] / 2
    for face in sides:
        surface = BRepAdaptor_Surface(face.wrapped)
        u0, u1 = surface.FirstUParameter(), surface.LastUParameter()
        v0, v1 = surface.FirstVParameter(), surface.LastVParameter()
        for level in (0, 0.09, 0.24, 0.38, 0.5, 0.63, 0.77, 0.89, 1):
            radii = []
            for fraction in (0, 0.213, 0.5, 0.817, 1):
                u, v = u0 + (u1 - u0) * fraction, v0 + (v1 - v0) * level
                x, y, z = surface.Value(u, v).Coord()
                angle = math.atan2(y, x) - math.radians(values["twist"]) * z / values["height"]
                expected = base + 1 - math.cos(values["ribs"] * angle)
                radius = math.hypot(x, y)
                if abs(radius - expected) > _RELIEF_MM:
                    return False, None
                radii.append(radius)
            if abs(min(radii) - base) > _RELIEF_MM or abs(max(radii) - base - 2) > _RELIEF_MM:
                return False, None
            peak = max(peak, *radii)
    return True, peak


def _planter(values, pot, saucer):
    radius, height = values["diameter"] / 2, values["height"]
    floor, wall = values["floor"], values["wall"]
    drains = values.get("drains", 0)
    faces = _cylinders(pot)
    expected = [(0, 0, radius - wall, floor, height)]
    if not 0 <= drains <= len(faces):
        return {"drain_count": False}
    for i in range(drains):
        angle = math.tau * i / drains
        x, y = radius * math.cos(angle) / 2, radius * math.sin(angle) / 2
        expected.append((x, y, values["bore"] / 2, 0, floor))
    checks = {}
    if "ribs" in values:
        checks["relief"], peak = _relief(values, pot)
        envelope = radius + 2
    else:
        expected.append((0, 0, radius, 0, height))
        peak = faces[-1][2] if faces else None
        envelope = radius
    checks["topology"] = _topology(pot, drains, 3, len(expected), values.get("ribs", 0))
    checks["walls_and_drains"] = _matches(faces, expected)
    # Measure the actual three cap levels without bounding every spline.
    caps = []
    for face in pot.Faces():
        if face.geomType() == "PLANE":
            plane = BRepAdaptor_Surface(face.wrapped).Plane()
            dx, dy, _ = plane.Axis().Direction().Coord()
            if math.hypot(dx, dy) <= 1e-8:
                caps.append(plane.Location().Z())
    checks["height"] = _row_matches(sorted(caps), (0, floor, height))
    if saucer is not None:
        lip = envelope + values["clearance"]
        rim = _cylinders(saucer)
        surfaces = [(0, 0, lip, -2 if drains else 0, 12), (0, 0, lip + wall, -floor, 12)]
        if drains:
            surfaces.append((0, 0, radius / 2 - values["bore"] / 2 - 1, -2, 0))
        checks["saucer"] = _topology(saucer, 0, len(surfaces) + 1, len(surfaces)) and _matches(
            rim, surfaces
        )
        if drains:
            # Each measured outlet must open into the same radial channel, clear of the support.
            # The plain outer wall also starts at zero but extends past the floor.
            outlets = [row for row in faces if _near(row[3], 0) and _near(row[4], floor)]
            checks["outlets_open"] = (
                checks["saucer"]
                and len(outlets) == drains
                and all(
                    math.dist(row[:2], rim[0][:2]) - row[2] > rim[0][2]
                    and math.dist(row[:2], rim[1][:2]) + row[2] < rim[1][2]
                    and _near(row[3] - rim[1][3], 2)
                    for row in outlets
                )
            )
        checks["clearance"] = (
            checks["saucer"]
            and peak is not None
            and rim[-2][2] > peak
            and abs(rim[-2][2] - peak - values["clearance"]) <= _RELIEF_MM
        )
    return checks


def _names(program):
    if "shaft" in program.ops:
        names = ("shaft", "housing", "bushing_lower", "bushing_upper")
        return names + (("spacer",) if "spacer" in program.ops else ())
    return tuple(op for op in program.ops if op in {"plate", "ring", "seat", "planter", "saucer"})


def check(program: Program, parts: dict[str, cq.Shape]) -> dict[str, bool]:
    """Require one solid per named component. Treat any inspection error as failure."""
    if set(parts) != set(_names(program)):
        return {"components": False}
    bodies = {}
    for name, part in parts.items():
        (bodies[name],) = _solids(part)
    if "plate" in bodies:
        return _plate(program.values, bodies["plate"])
    if "ring" in bodies:
        return _ring(program.values, bodies["ring"], bodies["seat"])
    if "shaft" in bodies:
        return _mechanism(program.values, bodies)
    return _planter(program.values, bodies["planter"], bodies.get("saucer"))


def reopen(program: Program, step_path: Path) -> dict[str, bool]:
    """Recover component roles from geometry, independently of STEP ordering."""
    roots = cq.importers.importStep(str(step_path)).vals()
    solids = [body for root in roots for body in _solids(root)]
    names = _names(program)
    if len(solids) != len(names):
        return {"components": False}
    if "seat" in names:
        solids.sort(key=lambda body: body.BoundingBox().xlen)
    elif "shaft" in names:
        # The shaft has one cylindrical face. Housing and spacer have two,
        # with the housing always longer. Both flanged bushings have three.
        def rank(body):
            count = sum(f.geomType() == "CYLINDER" for f in body.Faces())
            box = body.BoundingBox()
            return count, -box.zlen if count == 2 else box.zmin

        solids.sort(key=rank)
        if "spacer" in names:
            solids.append(solids.pop(2))
    elif "saucer" in names:
        solids.sort(key=lambda body: min(v.Z for v in body.Vertices()), reverse=True)
    return check(program, dict(zip(names, solids, strict=True)))
