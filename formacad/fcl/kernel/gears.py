"""Assign the four solids by exact assembly constraints before feature inspection."""

from fractions import Fraction
from math import hypot, isfinite, pi

from ._common import assembly, need
from ._mesh import cross, profile, rotate, sweep

KEYS = "module driver driven face bore shaft backlash".split()


def dimensions(values):
    need(type(values) is dict and set(values) == set(KEYS), "schema")
    need(
        all(type(v) in (int, float, Fraction) and 0 < v <= 48 for v in values.values()),
        "domain",
    )
    m, z1, z2, face, bore, shaft, j = (float(values[k]) for k in KEYS)
    need(all(isfinite(float(v)) for v in values.values()), "finite")
    need(
        all(18 <= n <= 48 and int(n) == n for n in (values["driver"], values["driven"])),
        "counts",
    )
    need(
        1 <= m <= 3 and 4 <= face <= 18 and 5 <= bore <= 16 and 3 <= shaft <= 15,
        "bounds",
    )
    need(0.15 <= j <= 0.35 and j <= 0.22 * m + 1e-12, "backlash")
    need(bore - shaft >= 0.2 - 1e-12, "fit")
    return m, int(z1), int(z2), face, bore, shaft, j


def pose(values):
    m, z1, z2, _, _, _, j = dimensions(values)
    a = profile(m, z1, j)
    b = rotate(profile(m, z2, j), pi + pi / z2)
    return a, b + [m * (z1 + z2) / 2, 0]


def build(values):
    import cadquery as cq

    m, z1, z2, face, bore, shaft, _ = dimensions(values)
    result = []
    for p, x in zip(pose(values), [0.0, m * (z1 + z2) / 2], strict=True):
        rim = cq.Wire.makePolygon([(a, b, 0.0) for a, b in p], close=True)
        circle = cq.Wire.makeCircle(bore / 2, (x, 0, 0), (0, 0, 1))
        wheel = cq.Solid.extrudeLinear(rim, [circle], (0.0, 0.0, face))
        axle = cq.Solid.makeCylinder(shaft / 2, face + 4, (x, 0, -2))
        result.extend((wheel, axle))
    return result


def close(measured, expected, label):
    need(abs(measured - expected) < 1e-6, label)


def features(body):
    """Report unrounded centre and axial span. No persistent body identifiers."""
    c = body.Center()
    box = body.BoundingBox()
    return c.x, c.y, box.zmin, box.zmax


def assignment(values, records):
    """Return one input index for each expected role, or reject an incomplete match."""
    m, z1, z2, face, *_ = dimensions(values)
    need(len(records) == 4, "four solids")
    roles = [
        (x, lo, hi) for x in (0.0, m * (z1 + z2) / 2) for lo, hi in ((0.0, face), (-2.0, face + 2))
    ]
    found = {}
    for i, (cx, cy, lo, hi) in enumerate(records):
        matches = [
            k
            for k, (x, z0, z1) in enumerate(roles)
            if hypot(cx - x, cy) < 1e-6 and abs(lo - z0) < 1e-6 and abs(hi - z1) < 1e-6
        ]
        need(len(matches) == 1, "unmatched gear role")
        role = matches[0]
        need(role not in found, "duplicate gear role")
        found[role] = i
    return tuple(found[k] for k in range(4))


def inspect(values, bodies):
    import numpy as np
    from scipy.spatial import cKDTree

    m, z1, z2, face, bore, shaft, _ = dimensions(values)
    order = assignment(values, [features(b) for b in bodies])
    body_order = [bodies[i] for i in order]
    residuals = []
    volumes = []
    shafts, bores, faces = [], [], []
    for i, (p, x) in enumerate(zip(pose(values), [0.0, m * (z1 + z2) / 2], strict=True)):
        gear, axle = body_order[2 * i : 2 * i + 2]
        need(gear.isValid() and axle.isValid(), "invalid")
        for b, low, high, r in (
            (gear, 0, face, bore / 2),
            (axle, -2, face + 2, shaft / 2),
        ):
            box = b.BoundingBox()
            close(box.zmin, low, "bottom")
            close(box.zmax, high, "top")
            close(hypot(b.Center().x - x, b.Center().y), 0, "axis")
            cap = max(b.Faces(), key=lambda f: f.Center().z)
            circles = [e for e in cap.Edges() if e.geomType() == "CIRCLE"]
            need(len(circles) == 1, "bore")
            close(circles[0].Length(), 2 * pi * r, "circumference")
            (bores if b is gear else shafts).append(circles[0].Length() / pi)
            if b is gear:
                faces.append(box.zlen)
            center = circles[0].arcCenter()
            close(hypot(center.x - x, center.y), 0, "coaxial")
            if b is gear:
                # Match every undirected top polygon segment at both ends.
                edges = [e for e in cap.Edges() if e.geomType() == "LINE"]
                need(len(edges) == len(p), "edge count")
                coords = np.array([[v.toTuple()[:2] for v in e.Vertices()] for e in edges])
                residual, indices = cKDTree(p).query(coords)
                need(np.max(residual) < 1e-6, "unexpected vertex")
                a, c = indices.T
                need(np.all((abs(a - c) == 1) | (abs(a - c) == len(p) - 1)), "adjacency")
                need(
                    len({frozenset(pair) for pair in indices}) == len(p),
                    "duplicate segment",
                )
                residuals.append(float(np.max(residual)))
        area = np.sum(cross(p, np.roll(p, -1, axis=0))) / 2
        expected = (area - pi * (bore / 2) ** 2) * face
        close(gear.Volume() / expected, 1, "volume")
        close(axle.Volume() / (pi * (shaft / 2) ** 2 * (face + 4)), 1, "shaft volume")
        volumes.append(gear.Volume())
    return dict(
        solids=len(bodies),
        max_vertex_error_mm=max(residuals),
        wheel_mm3=volumes,
        shaft_mm=shafts,
        bore_mm=bores,
        face_mm=faces,
    )


def check(values):
    try:
        m, z1, z2, _, bore, shaft, j = dimensions(values)
        motion = sweep(m, z1, z2, j, (bore + 0.05) / 2)
        motion["worst_fit_radial_mm"] = (bore - shaft - 0.10) / 2
        direct, step = assembly(values, build(values), inspect)
        return dict(**motion, direct=direct, step=step)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("geometry unverified") from exc
