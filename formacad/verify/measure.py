"""Measurements on OCCT topology, independent of feature constructors."""

from math import isfinite, tau

from .interference import interference


def validate_shapes(shapes):
    if type(shapes) is not dict or not 1 <= len(shapes) <= 48:
        raise ValueError("provide 1..48 named solid shapes")
    for shape in shapes.values():
        if shape.isNull() or not shape.isValid() or not shape.Solids():
            raise ValueError("missing or invalid solid")
        for solid in shape.Solids():
            volume = solid.Volume()
            if not isfinite(volume) or volume <= 0:
                raise ValueError("invalid volume")


def cylinders(shape, internal):
    """Count complete cylindrical walls. Split arcs and noncircular cuts are out of scope."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from cadquery import Vector

    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        surface = BRepAdaptor_Surface(face.wrapped)
        if abs(surface.LastUParameter() - surface.FirstUParameter() - tau) > 1e-5:
            continue
        u = (surface.FirstUParameter() + surface.LastUParameter()) / 2
        v = (surface.FirstVParameter() + surface.LastVParameter()) / 2
        normal, point = face.normalAt(u, v)
        if (normal.dot(point - Vector(surface.Cylinder().Location())) < 0) == internal:
            yield surface.Cylinder().Radius()


def measure(shapes, check):
    field = check["metric"]
    selected = shapes
    if "part" in check:
        selected = {check["part"]: shapes[check["part"]]}
    if "pair" in check:
        a, b = check["pair"]
        if a == b or "part" in check:
            raise ValueError("specify two distinct parts")
        selected = {a: shapes[a], b: shapes[b]}
    if field == "interference":
        return interference(selected)
    if field == "distance" and len(selected) == 2:
        first, second = selected.values()
        return first.distance(second)
    if field == "clearance" and len(selected) == 2:
        hole, shaft = diameters(selected)
        return hole - shaft
    solids = [s for shape in selected.values() for s in shape.Solids()]
    if field == "volume":
        return sum(s.Volume() for s in solids)
    if field == "bodies":
        return len(solids)
    if field == "holes":
        return sum(1 for s in solids for _ in cylinders(s, True))
    if field in ("radius", "bore"):
        return max(r for s in solids for r in cylinders(s, field == "bore"))
    if field == "inside":
        point = tuple(check["point"])
        if len(point) != 3 or not all(isfinite(x) for x in point):
            raise ValueError("expected xyz")
        return int(any(s.isInside(point, 1.0e-6) for s in solids))
    for k in "xyz":
        if field in (k, k + "min", k + "max"):
            lo = min(getattr(s.BoundingBox(), k + "min") for s in solids)
            hi = max(getattr(s.BoundingBox(), k + "max") for s in solids)
            return {k: hi - lo, k + "min": lo, k + "max": hi}[field]
    raise ValueError("unknown or inapplicable metric")


def diameters(shapes):
    bore, shaft = shapes.values()

    def diameter(shape, internal):
        radii = {round(r, 8) for r in cylinders(shape, internal)}
        if len(radii) != 1:
            raise ValueError("need a unique cylindrical diameter")
        return 2 * radii.pop()

    return diameter(bore, True), diameter(shaft, False)
