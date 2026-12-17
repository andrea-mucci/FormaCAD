"""Involute spur profiles and conservative tooth clearance for both gear families."""

from math import atan, ceil, cos, pi, radians, sin, sqrt, tan

import numpy as np

from ._common import need

ALPHA = radians(20)
# Total relative displacement budget split into axis shift and tip phase error.
ALLOCATION = 0.02 + 0.01
SCREEN = 0.40


def polar(r, theta):
    return r * np.array([cos(theta), sin(theta)])


def profile(m, teeth, j):
    """Sample each flank in roll parameter. Wind counter-clockwise."""
    pitch = m * teeth / 2
    root = pitch - 1.25 * m
    base = pitch * cos(ALPHA)
    tip = pitch + m
    t0 = sqrt(max(0, (root / base) ** 2 - 1))
    t1 = sqrt((tip / base) ** 2 - 1)
    half = (pi * m / 2 - j / 2) / (2 * pitch)
    lower = []
    for t in np.linspace(t0, t1, 10):
        w = half + tan(ALPHA) - ALPHA - (t - atan(t))
        need(0 < w < pi / teeth, "flank")
        if not lower and root < base:
            lower.append(polar(root, -w))
        lower.append(polar(base * sqrt(1 + t * t), -w))
    tooth = np.vstack((lower, [tip, 0], np.array(lower[::-1]) * [1, -1], polar(root, pi / teeth)))
    return np.vstack([rotate(tooth, i * 2 * pi / teeth) for i in range(teeth)])


def rotate(vertices, omega):
    c, s = cos(omega), sin(omega)
    return vertices @ np.array([[c, s], [-s, c]])


def radial_minimum(p):
    q = np.roll(p, -1, axis=0)
    return float(np.sqrt(np.min(point_squared(np.zeros_like(p), p, q))))


def point_squared(p, a, b):
    """Squared closest distance to a nondegenerate segment, rowwise."""
    v = b - a
    t = np.sum((p - a) * v, axis=1) / np.sum(v * v, axis=1)
    d = p - a - np.clip(t, 0, 1)[:, None] * v
    return np.sum(d * d, axis=1)


def cross(v, w):
    return v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]


def edges(p, sign, limit):
    mask = p[:, 0] * sign >= limit * sign
    keep = mask | np.roll(mask, -1)
    a, b = p[keep], np.roll(p, -1, axis=0)[keep]
    return a, b, np.minimum(a, b), np.maximum(a, b)


def clearance(p, q, ra, rb, centre):
    """Exact 2D boundary gap up to SCREEN. A crossing returns zero."""
    a, b, lo, hi = edges(p, 1, centre - rb - SCREEN)
    c, d, lc, hc = edges(q, -1, ra + SCREEN)
    i, k = np.where(
        (hi[:, None, 0] + SCREEN >= lc[:, 0])
        & (hi[:, None, 1] + SCREEN >= lc[:, 1])
        & (lo[:, None, 1] - SCREEN <= hc[:, 1])
        & (lo[:, None, 0] - SCREEN <= hc[:, 0])
    )
    if not len(i):
        return SCREEN
    a, b, c, d = a[i], b[i], c[k], d[k]
    cross1 = cross(b - a, c - a) * cross(b - a, d - a) < 0
    cross2 = cross(d - c, a - c) * cross(d - c, b - c) < 0
    if np.any(cross1 & cross2):
        return 0.0
    return sqrt(
        min(
            SCREEN**2,
            *(np.min(point_squared(*t)) for t in ((a, c, d), (b, c, d), (c, a, b), (d, a, b))),
        )
    )


def sweep(m, z1, z2, j, cutout_radius):
    """Bound the minimum clearance over one full tooth pitch."""
    pa, pb = profile(m, z1, j), profile(m, z2, j)
    centre = m * (z1 + z2) / 2
    ra, rb = m * (z1 + 2) / 2, m * (z2 + 2) / 2
    ligament = min(radial_minimum(pa), radial_minimum(pb)) - cutout_radius
    need(ligament >= 2, "root ligament")
    need(centre > max(ra, rb), "nested gears")
    # Max displacement from nearest pose ≤ half grid interval × sum of tip speeds.
    speed = 2 * pi * (ra / z1 + rb / z2)
    samples = ceil(speed / (2 * 0.024))
    reserve = ALLOCATION + speed / (2 * samples)
    smallest, fraction = SCREEN, 0.0
    for i in range(samples):
        t = i / samples
        a = rotate(pa, 2 * pi * t / z1)
        b = rotate(pb, pi + 2 * pi * (0.5 - t) / z2) + [centre, 0]
        gap = clearance(a, b, ra, rb, centre)
        if gap < smallest:
            smallest, fraction = gap, t
        if gap == 0:
            break
    need(smallest - reserve > 1e-6, "clearance unproved")
    return dict(
        poses=i + 1,
        minimum_sample_mm=smallest,
        bound_mm=smallest - reserve,
        witness_fraction=fraction,
        centre_mm=centre,
        ratio=-z1 / z2,
        pitch_mm=[m * z1, m * z2],
        root_ligament_mm=ligament,
    )
