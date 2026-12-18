"""Raised crossing ribs on an open body with a smooth interior."""

import cmath
from decimal import Decimal
from math import atan2, cos, hypot, pi, radians, sin, tau
from numbers import Real

from ._common import need
from ._loft import Probe, compare, skin

LIMITS = dict(
    foot=(50, 90),
    mouth=(45, 85),
    swell=(8, 24),
    height=(110, 170),
    wall=(3, 6),
    floor=(4, 12),
    ribs=(5, 10),
    bands=(2, 4),
    relief=(2, 7),
    twist=(15, 60),
)
COUNTS = {"ribs", "bands"}


def parameters(values):
    need(isinstance(values, dict) and set(values) == set(LIMITS), "ornament fields")
    result = {}
    for k, (lo, hi) in LIMITS.items():
        v = values[k]
        need(isinstance(v, (Real, Decimal)) and not isinstance(v, bool), "numeric field")
        need(not isinstance(v, Decimal) or v.is_finite(), "finite field")
        need(lo <= v <= hi, k + " outside domain")
        need(k not in COUNTS or int(v) == v, k + " count")
        result[k] = int(v) if k in COUNTS else float(v)
    return result


def _skin(p, inside):
    """The radial derivatives of the opposite strands cancel along the seam."""
    import numpy as np

    if inside:
        t = np.linspace(p["floor"] / p["height"], 1, 4)
        u = np.linspace(0, tau, 49)[:, None]
        angle = u
    else:
        t = np.linspace(0, 1, 18 * p["bands"] + 1)
        u = np.linspace(0, tau, 18 * p["ribs"] + 1)[:, None]
        angle = u + radians(p["twist"]) * t
    r = ((1 - t) * p["foot"] + t * p["mouth"]) / 2 + 4 * p["swell"] * t * (1 - t)
    if inside:
        r = r - p["wall"]
    else:
        a = u * p["ribs"]
        b = t * tau * p["bands"]
        positive = ((1 + np.cos(a - b)) / 2) ** 2
        negative = ((1 + np.cos(a + b)) / 2) ** 2
        r = r + p["relief"] * (4 * t * (1 - t)) ** 2 * (positive + negative) / 2
    x = r * np.cos(angle)
    xyz = np.stack((x, r * np.sin(angle), np.broadcast_to(t * p["height"], x.shape)), axis=2)
    return skin(u, t, xyz)


def section(p, z):
    """Quadratic Bezier radius and independent cosine-series coefficients."""
    t = z / p["height"]
    a, b = p["foot"] / 2, p["mouth"] / 2
    m = (a + b) / 2 + 2 * p["swell"]
    r = a * (1 - t) ** 2 + 2 * t * (1 - t) * m + b * t * t
    phase = tau * p["bands"] * t
    k = p["relief"] * 16 * t * t * (1 - t) ** 2
    return r, 3 * k / 8, k * cos(phase) / 2, k * cos(2 * phase) / 8


def at(p, z, theta):
    r, dc, a, b = section(p, z)
    q = p["ribs"] * (theta - radians(p["twist"]) * z / p["height"])
    return r + dc + a * cos(q) + b * cos(2 * q), r - p["wall"]


def ideal_volumes(p):
    """Integrate the angular Fourier expansion. Axial quadrature, mm³."""
    from numpy.polynomial.legendre import leggauss

    H, F = p["height"], p["floor"]
    outer = inner = 0.0
    for u, w in zip(*leggauss(64)):
        t = (float(u) + 1) / 2
        r, dc, c1, c2 = section(p, H * t)
        outer += pi * float(w) * H / 2 * ((r + dc) ** 2 + (c1 * c1 + c2 * c2) / 2)
        r, *_ = section(p, F + (H - F) * t)
        inner += pi * float(w) * (H - F) / 2 * (r - p["wall"]) ** 2
    return outer - inner, inner


def topology(body):
    """Genus and face count are specific to this closed five-face construction."""
    faces = body.Faces()
    counts = dict(
        vertices=len(body.Vertices()),
        edges=len(body.Edges()),
        faces=len(faces),
        cutouts=sum(len(f.Wires()) - 1 for f in faces),
    )
    chi = counts["vertices"] - counts["edges"] + counts["faces"] - counts["cutouts"]
    return dict(
        **counts,
        euler=chi,
        passed=chi == 2 and counts["faces"] == 5 and counts["cutouts"] == 1,
    )


def patches(body, p):
    """Sample each bicubic cell in the STEP's own chart, then test in world space."""
    from OCP.BRep import BRep_Tool

    total = 0
    worst = 0.0
    skins = set()
    for face in body.Faces():
        if face.geomType() != "BSPLINE":
            continue
        surface = BRep_Tool.Surface_s(face.wrapped)
        u = [surface.UKnot(i + 1) for i in range(surface.NbUKnots())]
        v = [surface.VKnot(i + 1) for i in range(surface.NbVKnots())]
        bottom = min(surface.Value(u[0], h).Z() for h in (v[0], v[-1]))
        inside = bottom > p["floor"] * 0.5
        skins.add(inside)
        for ua, ub in zip(u, u[1:]):
            for va, vb in zip(v, v[1:]):
                x, y, z = surface.Value((ua + ub) / 2, (va + vb) / 2).Coord()
                goal = at(p, z, atan2(y, x))[int(inside)]
                worst = max(worst, abs(hypot(x, y) - goal))
                total += 1
    return total, worst, len(skins) == 2


def inspect(shape, values):
    from numpy.polynomial.legendre import leggauss

    p = parameters(values)
    H, F, N = p["height"], p["floor"], p["ribs"]
    solids = shape.Solids()
    need(len(solids) == 1, "one solid")
    body = solids[0]
    need(
        body.isValid() and len(body.Shells()) == 1 and body.Shells()[0].Closed(),
        "shell integrity",
    )
    failures = []

    def test(name, ok):
        if not ok:
            failures.append(name)

    topo = topology(body)
    test("genus", topo["euler"] == 2)
    test("face_partition", topo["faces"] == 5 and topo["cutouts"] == 1)
    planes = [f for f in body.Faces() if f.geomType() == "PLANE"]
    for key, z, holes in [("foot_cap", 0, 0), ("floor_cap", F, 0), ("open_lip", H, 1)]:
        here = [f for f in planes if all(abs(v.Z - z) < 0.001 for v in f.Vertices())]
        test(key, len(here) == 1 and len(here[0].innerWires()) == holes)
    patch_n, patch_err, both = patches(body, p)
    # The crossing ribs vanish at the end caps. Read the seam radii there
    # and infer mid-height bulge and relief from independent ray means.
    vertices = body.Vertices()
    bottom, top = min(v.Z for v in vertices), max(v.Z for v in vertices)
    foot = max(hypot(v.X, v.Y) for v in vertices if abs(v.Z - bottom) < 1e-5)
    lip = [hypot(v.X, v.Y) for v in vertices if abs(v.Z - top) < 1e-5]
    mouth, rim_wall = max(lip), max(lip) - min(lip)
    mid_inner, mid_outer = [], []
    test("patches", both and patch_err < 0.035)
    ray = Probe(body)
    for x, y in [(0, 0), (7, -4), (-5, 9), (-7, -8), (9, 2)]:
        h = ray.shoot((x, y, -1), (0, 0, 1))
        if x == y == 0 and len(h) == 2:
            observed_floor = h[1] - h[0]
        if not (len(h) == 2 and abs(h[0] - 1) < 0.001 and abs(h[1] - 1 - F) < 0.001):
            test("floor_and_opening", False)
            break

    profile, inner, wall, normals, harmonics, counts = [], [], [], [], [], []
    stations = (
        0.01,
        F + 0.01,
        0.16 * H,
        0.257 * H,
        0.396 * H,
        0.5 * H,
        0.61 * H,
        0.77 * H,
        0.867 * H,
        H - 0.01,
    )
    count = 45
    azimuths = [tau * (j + 0.317) / count for j in range(count)]
    for z in stations:
        samples = []
        for a in azimuths:
            hits = ray.shoot((0, 0, z), (cos(a), sin(a), 0))
            if len(hits) != (1 if z < F else 2):
                return dict(passed=False, failed=failures + ["cavity_crossings"], topology=topo)
            if z == 0.5 * H:
                mid_inner.append(hits[0])
                mid_outer.append(hits[1])
            outer_goal, inner_goal = at(p, z, a)
            profile.append(abs(hits[-1] - outer_goal))
            samples.append(hits[-1])
            if z >= F:
                inner.append(abs(hits[0] - inner_goal))
                wall.append(abs((hits[1] - hits[0]) - (outer_goal - inner_goal)))

        def spectrum(n):
            return sum(r * cmath.exp(1j * a * n) for a, r in zip(azimuths, samples)) * 2 / count

        _, _, a1, a2 = section(p, z)
        if abs(a1) > 0.05 and abs(a1) > abs(a2) + 0.02:
            counts.append(max(range(1, 21), key=lambda n: abs(spectrum(n))))
        for n, goal in ((N, a1), (2 * N, a2)):
            q = n * radians(p["twist"]) * z / H
            harmonics.append(abs(spectrum(n) - goal * cmath.exp(1j * q)))
    test("profile", max(profile) < 0.035)
    test("smooth_interior", max(inner) < 0.005)
    test("radial_law", max(wall) < 0.035)
    test("ribs", bool(counts) and set(counts) == {N})
    test("strands", max(harmonics) < 0.02)
    for i in range(7):
        z = F + (H - F) * (0.08 + 0.14 * i)
        for j in range(12):
            a = tau * (j + 0.137) / 12
            dx, dy = cos(a), sin(a)
            need(len(ray.shoot((0, 0, z), (dx, dy, 0))) == 2, "normal entry")
            normals.append(ray.wall(dx, dy))
    test("normal_screen", min(normals) >= 2)

    # Measure capacity from the actual inner intersections at additional sections.
    measured_capacity = 0.0
    for x, w in zip(*leggauss(5)):
        z = F + (H - F) * (float(x) + 1) / 2
        for j in range(13):
            a = tau * (j + 0.473) / 13
            hit = ray.shoot((0, 0, z), (cos(a), sin(a), 0))
            need(len(hit) == 2, "cavity measurement")
            measured_capacity += float(w) * pi * hit[0] ** 2 * (H - F) / 26
    ideal, capacity = ideal_volumes(p)
    mid = sum(mid_inner) / count + rim_wall
    raw = body.Volume(tol=0.0001)
    err = abs(raw / ideal - 1)
    cerr = abs(measured_capacity / capacity - 1)
    test("material_volume", err < 0.001)
    test("cavity_volume", cerr < 0.001)
    return dict(
        passed=not failures,
        failed=failures,
        topology=topo,
        solids=len(solids),
        height_mm=top - bottom,
        floor_mm=observed_floor if not failures else None,
        profile_mm=dict(
            foot=2 * foot,
            mouth=2 * mouth,
            wall=rim_wall,
            swell=mid - (foot + mouth) / 2,
            relief=(sum(mid_outer) / count - mid) * 8 / 3,
        ),
        patch_samples=patch_n,
        max_patch_error_mm=patch_err,
        profile_samples=len(profile),
        radial_samples=len(wall),
        normal_samples=len(normals),
        min_normal_mm=min(normals),
        max_profile_error_mm=max(profile),
        max_radial_error_mm=max(wall),
        max_inner_error_mm=max(inner),
        rib_counts=counts,
        harmonic_samples=len(harmonics),
        max_harmonic_error_mm=max(harmonics),
        cavity_samples=65,
        ideal_mm3=ideal,
        measured_mm3=raw,
        volume_relative_error=err,
        ideal_cavity_ml=capacity / 1000,
        measured_cavity_ml=measured_capacity / 1000,
        cavity_relative_error=cerr,
    )


def check(values):
    return compare(parameters(values), _skin, inspect, digest=True)
