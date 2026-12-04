"""Two independent construction paths and analytical checks for Phase 0 fixtures.

All inputs are millimetres in the original centered frame. Both paths ultimately
use OCCT. Their agreement is supplemented by fixture-specific analytical tests.
"""

import math

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.Bnd import Bnd_Box
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

MM = 1e-5
REL_VOLUME = 1e-6


def _parameters(row):
    kind = row["kind"]
    w, d, t, m, h = (float(row[key]) for key in ("w", "d", "t", "m", "h"))
    if kind not in {"plate", "block", "washer", "tube", "tray"}:
        raise ValueError(f"unsupported fixture {kind!r}")
    if not all(map(math.isfinite, (w, d, t, m, h))) or min(w, t) <= 0:
        raise ValueError("invalid dimensions")
    if kind in {"plate", "block", "tray"} and d <= 0:
        raise ValueError("nonpositive depth")
    if kind == "plate" and not (0 < h < 2 * m and 2 * m + h < min(w, d)):
        raise ValueError("holes must be separate and clear of all edges")
    if kind in {"washer", "tube"} and not 0 < h < w:
        raise ValueError("inner diameter must lie inside outer diameter")
    if kind == "tray" and not 0 < m < min(w / 2, d / 2, t):
        raise ValueError("tray wall or floor out of range")
    return kind, w, d, t, m, h


def _centers(w, d, m):
    return [(i * (w / 2 - m), j * (d / 2 - m)) for i in (-1, 1) for j in (-1, 1)]


def _cut(a, b):
    op = BRepAlgoAPI_Cut(a, b)
    if not op.IsDone():
        raise RuntimeError("OCCT Boolean subtraction failed")
    out = op.Shape()
    if out.IsNull() or not BRepCheck_Analyzer(out).IsValid():
        raise RuntimeError("null or invalid Boolean result")
    return out


def _occt(kind, w, d, t, m, h):
    def cylinder(x, y, z, radius, height):
        axis = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1))
        return BRepPrimAPI_MakeCylinder(axis, radius, height).Shape()

    if kind in {"washer", "tube"}:
        solid = cylinder(0, 0, -t / 2, w / 2, t)
        return _cut(solid, cylinder(0, 0, -t / 2 - 1, h / 2, t + 2))
    solid = BRepPrimAPI_MakeBox(gp_Pnt(-w / 2, -d / 2, -t / 2), w, d, t).Shape()
    if kind == "plate":
        for x, y in _centers(w, d, m):
            solid = _cut(solid, cylinder(x, y, -t / 2 - 1, h / 2, t + 2))
    elif kind == "tray":
        opening = BRepPrimAPI_MakeBox(
            gp_Pnt(-w / 2 + m, -d / 2 + m, -t / 2 + m), w - 2 * m, d - 2 * m, t - m + 1
        ).Shape()
        solid = _cut(solid, opening)
    return solid


def build(row, backend):
    """Return a centered CadQuery shape, constructing via CQ or direct OCP."""
    kind, w, d, t, m, h = _parameters(row)
    if backend == "occt":
        return cq.Shape.cast(_occt(kind, w, d, t, m, h))
    if backend != "cadquery":
        raise ValueError(f"unknown backend {backend!r}")
    base = cq.Workplane("XY")
    if kind in {"washer", "tube"}:
        return base.workplane(offset=-t / 2).circle(w / 2).circle(h / 2).extrude(t).val()
    body = base.box(w, d, t)
    if kind == "plate":
        body = body.faces(">Z").workplane().pushPoints(_centers(w, d, m)).hole(h)
    elif kind == "tray":
        body = body.faces(">Z").workplane().rect(w - 2 * m, d - 2 * m).cutBlind(m - t)
    return body.val()


def _bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    return list(box.Get())


def _near(a, b):
    return len(a) == len(b) and all(abs(x - y) <= MM for x, y in zip(a, b))


def _cylinders(shape, spatial=False):
    """Merge split cylindrical faces, as can occur during STEP exchange."""
    found = []
    for face in shape.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cyl = surface.Cylinder()
        if not spatial and abs(abs(cyl.Axis().Direction().Z()) - 1) > 1e-10:
            raise ValueError("tilted cylinder axis")
        center = cyl.Location()
        descriptor = [center.X(), center.Y(), cyl.Radius()]
        if spatial:
            # A line is identified by its closest point to the origin and an
            # unoriented direction tensor. STEP can flip or slide the axis.
            v = cyl.Axis().Direction().Coord()
            p = center.Coord()
            along = sum(x * y for x, y in zip(p, v))
            descriptor = (
                [x - along * y for x, y in zip(p, v)]
                + [x * y for x in v for y in v]
                + [cyl.Radius()]
            )
        if not any(_near(descriptor, other) for other in found):
            found.append(descriptor)
    return found


def _mass(shape):
    # Sum solids explicitly. A successful equal-shape cut is an empty compound.
    volumes = [s.Volume() for s in shape.Solids()]
    if any(not math.isfinite(v) or v <= 0 for v in volumes):
        raise ValueError("nonpositive or nonfinite solid volume")
    return sum(volumes)


def validate(row, shape):
    """Check topology, absolute placement and dimensions against the input recipe."""
    result = dict(ok=False, error=None, volume=None, bbox=None)
    try:
        kind, w, d, t, m, h = _parameters(row)
        if shape.wrapped.IsNull() or not shape.isValid() or len(shape.Solids()) != 1:
            raise ValueError("expected one valid solid")
        bounds, volume = _bounds(shape), _mass(shape)
        if not all(map(math.isfinite, bounds)):
            raise ValueError("nonfinite bounding box")
        expected, axes = w * d * t, []
        if kind == "plate":
            expected -= math.pi * h * h * t
            axes = [[x, y, h / 2] for x, y in _centers(w, d, m)]
        elif kind in {"washer", "tube"}:
            d = w
            expected = math.pi * (w * w - h * h) * t / 4
            axes = [[0.0, 0.0, w / 2], [0.0, 0.0, h / 2]]
        elif kind == "tray":
            expected -= (w - 2 * m) * (d - 2 * m) * (t - m)
        result.update(volume=volume, expected_volume=expected, bbox=bounds)
        if not _near(bounds, [-w / 2, -d / 2, -t / 2, w / 2, d / 2, t / 2]):
            raise ValueError("bounding box mismatch")
        if not math.isclose(volume, expected, rel_tol=REL_VOLUME):
            raise ValueError("volume mismatch")
        found = _cylinders(shape)
        result["cylinders"] = found
        if len(found) != len(axes) or any(not any(_near(a, b) for b in found) for a in axes):
            raise ValueError("cylinder location, count or radius mismatch")
        if kind == "tray":
            vertices = [v.toTuple() for v in shape.Vertices()]
            for x, y in _centers(w, d, m):
                for z in (-t / 2 + m, t / 2):
                    if not any(_near(v, (x, y, z)) for v in vertices):
                        raise ValueError("tray opening or floor mismatch")
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def compare(a, b):
    """Compare occupied volume in the same frame. Never score failed Booleans as zero."""
    result = dict(ok=False, status="inconclusive", error=None, relative_difference=None)
    try:
        if any(s.wrapped.IsNull() or not s.isValid() or len(s.Solids()) != 1 for s in (a, b)):
            raise ValueError("comparison requires valid single solids")
        va, vb = _mass(a), _mass(b)
        ab = _mass(cq.Shape.cast(_cut(a.wrapped, b.wrapped)))
        ba = _mass(cq.Shape.cast(_cut(b.wrapped, a.wrapped)))
        if abs((va - vb) - (ab - ba)) > REL_VOLUME * max(va, vb):
            raise ValueError("Boolean volumes violate volume conservation")
        diff = (ab + ba) / max(va, vb)
        ok = diff <= REL_VOLUME
        result.update(
            ok=ok,
            status="pass" if ok else "fail",
            relative_difference=diff,
            a_minus_b=ab,
            b_minus_a=ba,
            error=None if ok else "symmetric difference exceeds tolerance",
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result
