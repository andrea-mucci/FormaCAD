"""Open fluted vase with a tapered radial wall and a single closed shell."""

import math
from decimal import Decimal
from numbers import Real

from ._common import need
from ._loft import Probe, compare, skin

LIMITS = dict(
    foot=(55, 90),
    waist=(45, 75),
    shoulder=(75, 110),
    mouth=(50, 85),
    height=(110, 170),
    lower=(2, 6),
    upper=(2, 6),
    floor=(4, 12),
    flutes=(5, 12),
    amplitude=(1, 3),
    twist=(30, 150),
)


def parameters(values):
    need(isinstance(values, dict) and set(values) == set(LIMITS), "vase fields")
    p = {}
    for k, (lo, hi) in LIMITS.items():
        v = values[k]
        need(isinstance(v, (Real, Decimal)) and not isinstance(v, bool), "numeric field")
        need(not isinstance(v, Decimal) or v.is_finite(), "finite field")
        need(lo <= v <= hi, k)
        need(k != "flutes" or int(v) == v, "flute count")
        p[k] = float(v)
    need(
        p["waist"] < p["foot"] < p["shoulder"] and p["waist"] < p["mouth"] < p["shoulder"],
        "waist and shoulder",
    )
    return p


def _profile(p, t):
    """Piecewise quintic spline with zero first and second derivatives at the joins."""
    if t < 0.3:
        u, a, b = t / 0.3, p["foot"], p["waist"]
    elif t < 0.7:
        u, a, b = (t - 0.3) / 0.4, p["waist"], p["shoulder"]
    else:
        u, a, b = (t - 0.7) / 0.3, p["shoulder"], p["mouth"]
    return (a + (b - a) * u**3 * (10 + u * (6 * u - 15))) / 2


def _skin(p, inside):
    """Apply a linear radial taper to the four-station spline."""
    import numpy as np

    lower = p["floor"] / p["height"] if inside else 0
    t = np.r_[
        np.linspace(lower, 0.3, 11),
        np.linspace(0.3, 0.7, 13)[1:],
        np.linspace(0.7, 1, 11)[1:],
    ]
    u = np.linspace(0, math.tau, int(12 * p["flutes"]) + 1)[:, None]
    radius = np.array([_profile(p, v) for v in t]) + p["amplitude"] * np.cos(p["flutes"] * u)
    if inside:
        radius -= p["lower"] + (p["upper"] - p["lower"]) * (t - lower) / (1 - lower)
    a = u + math.radians(p["twist"]) * t
    xyz = np.stack(
        (
            radius * np.cos(a),
            radius * np.sin(a),
            np.broadcast_to(t * p["height"], a.shape),
        ),
        axis=2,
    )
    return skin(u, t, xyz)


def section(p, z):
    """Independent Bernstein evaluation in physical coordinates."""
    H = p["height"]
    bounds = (0, 3 * H / 10, 7 * H / 10, H)
    ds = (p["foot"], p["waist"], p["shoulder"], p["mouth"])
    i = 0 if z <= bounds[1] else 1 if z <= bounds[2] else 2
    b = (z - bounds[i]) / (bounds[i + 1] - bounds[i])
    a = 1 - b
    # Degree 5, control radii [r0,r0,r0,r1,r1,r1]
    radius = (
        a**3 * (a * a + 5 * a * b + 10 * b * b) * ds[i]
        + b**3 * (b * b + 5 * b * a + 10 * a * a) * ds[i + 1]
    ) / 2
    w = (p["lower"] * (H - z) + p["upper"] * (z - p["floor"])) / (H - p["floor"])
    return radius, w


def volumes(p):
    """6-point quadrature integrates all section polynomials up to degree 11."""
    from numpy.polynomial.legendre import leggauss

    x, w = leggauss(6)
    H, F = p["height"], p["floor"]
    capacity = material = 0.0
    bounds = (0, F, 0.3 * H, 0.7 * H, H)
    for a, b in zip(bounds, bounds[1:]):
        for xi, wi in zip(x, w):
            half = (b - a) / 2
            r, t = section(p, (a + b) / 2 + float(xi) * half)
            scale = math.pi * float(wi) * half
            outer = scale * (r * r + p["amplitude"] ** 2 / 2)
            inside = scale * ((r - t) ** 2 + p["amplitude"] ** 2 / 2) if a >= F else 0
            material += outer - inside
            capacity += inside
    return material, capacity


def cavity_measure(ray, H, F):
    """Integrate observed inner areas. 29 azimuths resolve the first 12 flute pairs."""
    from numpy.polynomial.legendre import leggauss

    x, w = leggauss(6)
    capacity = 0.0
    bounds = (F, 0.3 * H, 0.7 * H, H)
    for a, b in zip(bounds, bounds[1:]):
        for xi, wi in zip(x, w):
            half = (b - a) / 2
            z = (a + b) / 2 + float(xi) * half
            area = 0.0
            for j in range(29):
                angle = math.tau * (j + 0.63) / 29
                hits = ray.shoot((0, 0, z), (math.cos(angle), math.sin(angle), 0))
                need(len(hits) == 2, "cavity area")
                area += math.pi * hits[0] ** 2 / 29
            capacity += area * half * float(wi)
    return capacity


def _measure(shape, values):
    """Check a supplied direct or STEP shape, independent of surface order and UVs."""
    p = parameters(values)
    H, F, A, N = p["height"], p["floor"], p["amplitude"], int(p["flutes"])
    solids = shape.Solids()
    need(len(solids) == 1, "one solid")
    body = solids[0]
    need(
        body.isValid() and len(body.Shells()) == 1 and body.Shells()[0].Closed(),
        "shell integrity",
    )
    ray = Probe(body)
    failures = []

    def test(name, ok):
        if not ok:
            failures.append(name)

    # Separate loop check catches narrow punctures that miss ray samples.
    planes = [f for f in body.Faces() if f.geomType() == "PLANE"]
    for key, z, holes in [("foot_cap", 0, 0), ("floor_cap", F, 0), ("open_lip", H, 1)]:
        here = [f for f in planes if all(abs(v.Z - z) < 0.001 for v in f.Vertices())]
        test(key, len(here) == 1 and len(here[0].innerWires()) == holes)
    test("height", abs(max(v.Z for v in body.Vertices()) - H) < 0.001)
    openings = [
        ray.shoot((x, y, -1), (0, 0, 1)) for x, y in ((0, 0), (7, -4), (-5, 9), (-7, -8), (9, 2))
    ]
    test(
        "floor_and_opening",
        all(len(h) == 2 and abs(h[0] - 1) < 0.001 and abs(h[1] - 1 - F) < 0.001 for h in openings),
    )
    profile, wall, normals, spectra = [], [], [], []
    diameters, amplitudes, thicknesses = [], [], []
    for z in (
        0.01,
        F + 0.01,
        0.15 * H,
        0.30 * H,
        0.50 * H,
        0.70 * H,
        0.85 * H,
        H - 0.01,
    ):
        ideal, w = section(p, z)
        samples, radial = [], []
        for i in range(29):
            a = math.tau * (i + 0.247) / 29
            dx, dy = math.cos(a), math.sin(a)
            hits = ray.shoot((0, 0, z), (dx, dy, 0))
            if len(hits) != (1 if z < F else 2):
                return dict(passed=False, failed=failures + ["cavity_crossings"])
            samples.append(hits[-1])
            profile.append(
                abs(hits[-1] - ideal - A * math.cos(N * (a - math.radians(p["twist"]) * z / H)))
            )
            if z >= F:
                wall.append(abs(hits[1] - hits[0] - w))
                radial.append(hits[1] - hits[0])
        diameters.append(2 * sum(samples) / len(samples))
        if radial:
            thicknesses.append(sum(radial) / len(radial))
        power = {
            f: abs(
                sum(
                    s * complex(math.cos(i * math.tau * f / 29), math.sin(i * math.tau * f / 29))
                    for i, s in enumerate(samples)
                )
            )
            for f in range(1, 15)
        }
        spectra.append(max(power, key=power.get))
        amplitudes.append(2 * max(power.values()) / len(samples))
    # Measured inner normal rays at 8 phases and 7 heights. Stay away from end caps.
    for t in (0.11, 0.15, 0.3, 0.5, 0.7, 0.85, 0.91):
        z = t * H
        for i in range(8):
            a = math.radians(p["twist"]) * t + math.tau * (1 + i / 8) / N
            dx, dy = math.cos(a), math.sin(a)
            hits = ray.shoot((0, 0, z), (dx, dy, 0))
            need(len(hits) == 2, "normal entry")
            normals.append(ray.wall(dx, dy))

    test("profile", max(profile) < 0.05)
    test("flutes", set(spectra) == {N})
    test("radial_law", max(wall) < 0.05)
    test("normal_screen", min(normals) >= 1.5)
    ideal, capacity = volumes(p)
    measured_capacity = cavity_measure(ray, H, F)
    cavity_error = abs(measured_capacity / capacity - 1)
    test("cavity_volume", cavity_error < 0.001)
    actual = body.Volume(tol=0.0001)
    error = abs(actual / ideal - 1)
    test("material_volume", error < 0.001)
    return dict(
        passed=not failures,
        failed=failures,
        solids=len(solids),
        height_mm=max(v.Z for v in body.Vertices()) - min(v.Z for v in body.Vertices()),
        floor_mm=openings[0][1] - openings[0][0],
        # Average over all phases at the four stations. End rays are 0.01 mm
        # inside the caps to avoid hitting edges. Walls use the two end sections.
        profile_mm=dict(
            foot=diameters[0],
            waist=diameters[3],
            shoulder=diameters[5],
            mouth=diameters[-1],
            amplitude=sum(amplitudes) / len(amplitudes),
            lower=thicknesses[0],
            upper=thicknesses[-1],
        ),
        flute_counts=spectra,
        profile_samples=len(profile),
        radial_samples=len(wall),
        normal_samples=len(normals),
        min_normal_mm=min(normals),
        max_profile_error_mm=max(profile),
        max_radial_error_mm=max(wall),
        measured_mm3=actual,
        ideal_mm3=ideal,
        volume_relative_error=error,
        analytic_cavity_ml=capacity / 1000,
        measured_cavity_ml=measured_capacity / 1000,
        cavity_relative_error=cavity_error,
        cavity_samples=522,
    )


def topology(shape):
    solids = shape.Solids()
    need(len(solids) == 1, "one solid")
    body = solids[0]
    need(
        body.isValid() and len(body.Shells()) == 1 and body.Shells()[0].Closed(),
        "shell integrity",
    )
    faces = body.Faces()
    counts = dict(
        vertices=len(body.Vertices()),
        edges=len(body.Edges()),
        faces=len(faces),
        cutouts=sum(len(face.Wires()) - 1 for face in faces),
    )
    chi = counts["vertices"] - counts["edges"] + counts["faces"] - counts["cutouts"]
    return dict(**counts, euler=chi, passed=chi == 2)


def inspect(shape, p):
    extra = topology(shape)
    if not extra["passed"]:
        return dict(passed=False, failed=["topology"], topology=extra)
    return _measure(shape, p) | dict(topology=extra)


def check(values):
    return compare(parameters(values), _skin, inspect)
