"""Twenty-degree spur profiles, keyed bores and external mesh checks.

The sampled involute, flank-distance screen and roll bound follow the existing
gear kernel. Dimensional limits now follow the profile and material ligament.
"""

from dataclasses import dataclass
from math import atan, ceil, cos, pi, radians, sin, sqrt, tan

import cadquery as cq
import numpy as np


def need(test, reason):
    if not test:
        raise ValueError(reason)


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
    # Bound temporary matrix size on densely sampled, small-pitch gears.
    need(len(a) * len(c) <= 1_000_000, "tooth screen exceeds budget")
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
    need(ligament > 1e-6, "root ligament")
    need(centre > max(ra, rb), "nested gears")
    # Max displacement from nearest pose ≤ half grid interval × sum of tip speeds.
    speed = 2 * pi * (ra / z1 + rb / z2)
    samples = min(2048, ceil(speed / (2 * 0.024)))
    reserve = ALLOCATION + speed / (2 * samples)
    need(reserve < SCREEN, "clearance exceeds screen resolution")
    smallest, fraction = SCREEN, 0.0
    for i in range(samples):
        t = i / samples
        a = rotate(pa, 2 * pi * t / z1)
        b = rotate(pb, pi + 2 * pi * (0.5 - t) / z2) + [centre, 0]
        gap = clearance(a, b, ra, rb, centre)
        if gap < smallest:
            smallest, fraction = gap, t
        if gap <= reserve:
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


@dataclass(frozen=True)
class Gear:
    module: float
    teeth: int
    face: float
    bore: float
    backlash: float
    key: float
    key_depth: float

    @property
    def cutout(self):
        return sqrt((self.key / 2) ** 2 + (self.bore / 2 + self.key_depth) ** 2)

    def shape(self):
        """Extrude a spur wheel, optionally with a milled keyway on +Y."""
        need(3 <= self.teeth <= 512, "tooth count outside modeling budget")
        need(self.backlash >= 0, "backlash cannot be negative")
        need(self.module > 0 and self.face > 0 and self.bore >= 0, "invalid gear dimensions")
        vertices = profile(self.module, self.teeth, self.backlash)
        need(self.cutout < radial_minimum(vertices), "cutout breaches tooth roots")
        outer = cq.Wire.makePolygon([(x, y, 0) for x, y in vertices], close=True)
        r, w = self.bore / 2, self.key / 2
        if w == self.key_depth == 0:
            holes = [cq.Wire.makeCircle(r, (0, 0, 0), (0, 0, 1))] if r else []
        else:
            need(0 < w < r and self.key_depth > 0, "provide key width and depth within rim")
            y, roof = sqrt(r * r - w * w), r + self.key_depth
            pts = [(w, y, 0), (w, roof, 0), (-w, roof, 0), (-w, y, 0)]
            slot = [cq.Edge.makeLine(a, b) for a, b in zip(pts, pts[1:])]
            arc = cq.Edge.makeThreePointArc(pts[-1], (0, -r, 0), pts[0])
            holes = [cq.Wire.assembleEdges([arc, *slot])]
        return cq.Solid.extrudeLinear(outer, holes, (0, 0, self.face))

    def mesh(self, other, angle):
        """Align teeth at pitch and propagate the signed external gear ratio."""
        need(abs(self.module - other.module) < 1e-8, "module mismatch")
        need(abs(self.backlash - other.backlash) < 1e-8, "backlash mismatch")
        gap = sweep(self.module, self.teeth, other.teeth, self.backlash, 0)
        return gap["centre_mm"], 180 + 180 / other.teeth + gap["ratio"] * angle


def mounted_rim(gear, shape, center, degrees):
    """Recover an ordered perimeter from the upper cap of an actual wheel.

    Verify the full polygon after placement, allowing arbitrary start vertex
    and winding. Other modifications to that perimeter invalidate the witness.
    """
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.BRep import BRep_Tool

    caps = [f for f in shape.Faces() if f.geomType() == "PLANE" and abs(f.normalAt().z - 1) < 1e-10]
    need(len(caps) == 1, "expected one gear cap")
    (cap,) = caps
    need(abs(cap.Center().z - (center.z + gear.face)) < 1e-6, "gear face station")
    walk = BRepTools_WireExplorer(cap.outerWire().wrapped)
    vertices = []
    while walk.More():
        p = BRep_Tool.Pnt_s(walk.CurrentVertex())
        vertices.append((p.X() - center.x, p.Y() - center.y))
        walk.Next()
    measured = np.array(vertices)
    expected = rotate(profile(gear.module, gear.teeth, gear.backlash), radians(degrees))
    need(measured.shape == expected.shape, "gear profile size changed")
    start = int(np.argmin(np.sum((measured - expected[0]) ** 2, axis=1)))
    forward = np.roll(measured, -start, axis=0)
    backward = np.roll(forward[::-1], 1, axis=0)
    error = min(np.max(np.abs(p - expected)) for p in (forward, backward))
    need(error < 1e-6, "gear rotation or profile changed")
    return measured


def check_motion(first, second, poses, turns, placed):
    """Check exact signed rotation and measured tooth spacing at one moved pose."""
    names = (first.part.name, second.part.name)
    left, right = names
    a, b = first.part.gears[first.feature], second.part.gears[second.feature]
    need(a.teeth * turns[left] + b.teeth * turns[right] == 0, "external mesh ratio")
    c1, c2 = poses[left][0], poses[right][0]
    distance = c2.x - c1.x
    need(
        abs(c1.y - c2.y) < 1e-6 and abs(distance - a.module * (a.teeth + b.teeth) / 2) < 1e-6,
        "mesh axis placement",
    )
    rims = [
        mounted_rim(g, placed[k], poses[k][0], poses[k][1] + 360 * float(turns[k] % 1))
        for g, k in zip((a, b), names, strict=True)
    ]
    radii = [np.linalg.norm(r, axis=1).max() for r in rims]
    gap = clearance(rims[0], rims[1] + [distance, 0], *radii, distance)
    need(gap > ALLOCATION, "insufficient measured tooth separation")
