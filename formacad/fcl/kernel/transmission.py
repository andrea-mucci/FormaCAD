"""A fourteen-solid spur transmission with square keys, bearings and split rings."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import asin, hypot, pi, sqrt

import numpy as np

from ._common import assembly, boolean, need
from ._mesh import cross, profile, rotate, sweep

FIELDS = "module driver driven face shaft key gap backlash".split()
LIMITS = [
    (1.75, 2.5),
    (18, 36),
    (18, 36),
    (10, 18),
    (12, 16),
    (3, 4.5),
    (0.06, 0.2),
    (0.18, 0.34),
]


@dataclass(frozen=True)
class Size:
    module: float
    driver: int
    driven: int
    face: float
    shaft: float
    key: float
    gap: float
    backlash: float

    @property
    def span(self):
        return self.module * (self.driver + self.driven) / 2


def dimensions(values):
    need(type(values) is dict and values.keys() == set(FIELDS), "schema")
    result = []
    for field, (lo, hi) in zip(FIELDS, LIMITS, strict=True):
        n = values[field]
        need(type(n) in (float, int, Fraction) and 0 < n <= 36, field)
        rational = Fraction(str(n)) if type(n) is float else Fraction(n)
        need(Fraction(str(lo)) <= rational <= Fraction(str(hi)), field + " range")
        if field in ("driver", "driven"):
            need(rational.denominator == 1, "integer teeth")
            result.append(int(rational))
        else:
            result.append(float(rational))
    shaft, key = [Fraction(str(values[k])) for k in ("shaft", "key")]
    need(2 * shaft <= 10 * key <= 3 * shaft, "key proportion")
    return Size(*result)


def outlines(d):
    return [
        profile(d.module, d.driver, d.backlash),
        rotate(profile(d.module, d.driven, d.backlash), pi + pi / d.driven) + [d.span, 0],
    ]


def turn(profile, degrees=360):
    import cadquery as cq

    wire = cq.Wire.makePolygon([(r, 0, z) for r, z in profile], close=True)
    return cq.Solid.revolve(wire, [], degrees, (0, 0, 0), (0, 0, 1))


def ring(inner, outer, z, width, arc=360):
    return turn([(inner, z), (outer, z), (outer, z + width), (inner, z + width)], arc)


def wheel(d, rim):
    import cadquery as cq

    h, r, w = d.face / 2, (d.shaft + d.gap) / 2, (d.key + d.gap) / 2
    roof = (d.shaft + d.key) / 2 + d.gap
    y = sqrt(r * r - w * w)
    outer = cq.Wire.makePolygon([(a, b, -h) for a, b in rim], close=True)
    corners = [(w, y, -h), (w, roof, -h), (-w, roof, -h), (-w, y, -h)]
    inside = cq.Wire.assembleEdges(
        [
            cq.Edge.makeThreePointArc(corners[-1], (0, -r, -h), corners[0]),
            *(cq.Edge.makeLine(a, b) for a, b in zip(corners, corners[1:])),
        ]
    )
    return cq.Solid.extrudeLinear(outer, [inside], (0, 0, d.face))


def build(d):
    import cadquery as cq

    h, r, k, g = d.face / 2, d.shaft / 2, d.key / 2, d.gap
    a, b, c = h + 8.05, h + 9.65, h + 12.65
    half = [(r, a), (r - 0.7, a), (r - 0.7, b), (r, b), (r, c), (0, c)]
    lathe = turn([(x, -z) for x, z in reversed(half)] + half)
    key = cq.Solid.makeBox(d.key, d.key, d.face - 4, (-k, r - k, 2 - h))
    pocket = cq.Solid.makeBox(d.key + g, d.key, d.face - 4 + g, (-k - g / 2, r - k, 2 - h - g / 2))
    (shaft,) = boolean(lathe, pocket, "cut").Solids()
    unit = dict(
        shaft=shaft,
        key=key,
        rear=ring(r + g / 2, r + 6, -a, 8),
        front=ring(r + g / 2, r + 6, h + 0.05, 8),
        backclip=ring(r - 0.6, r + 2, -b + 0.05, 1.5, 310),
        clip=ring(r - 0.6, r + 2, a + 0.05, 1.5, 310),
    )
    parts = {}
    for side, x, outline in zip("io", [0, d.span], outlines(d), strict=True):
        parts[side + "gear"] = wheel(d, outline - [x, 0]).translate((x, 0, 0))
        parts.update({side + name: solid.translate((x, 0, 0)) for name, solid in unit.items()})
    return parts


TOL = 1e-6


def near(value, target, why):
    need(abs(value - target) < TOL, why)


def match(row, target, why):
    need(len(row) == len(target), why)
    for a, b in zip(row, target, strict=True):
        near(a, b, why)


class Record:
    """One read-only shape in a single measurement session."""

    def __init__(self, body):
        self.body = body
        self.box = body.BoundingBox()
        self.faces = body.Faces()
        if len(self.faces) > 300:
            self.kind = "gear"
        elif self.box.zlen > 30:
            self.kind = "shaft"
        elif self.box.zlen < 3:
            self.kind = "clip" if self.box.zmin > 0 else "backclip"
        elif len(self.faces) == 6:
            self.kind = "key"
        else:
            self.kind = "front" if self.box.zmin > 0 else "rear"

    @cached_property
    def volume(self):
        need(self.body.isValid() and len(self.body.Solids()) == 1, "invalid solid")
        return self.body.Volume()

    @cached_property
    def surfaces(self):
        from OCP.BRepAdaptor import BRepAdaptor_Surface

        cylinders = []
        planes = [[], [], []]
        for face in self.faces:
            kind = face.geomType()
            if kind == "CYLINDER":
                surf = BRepAdaptor_Surface(face.wrapped).Cylinder()
                axis = surf.Axis()
                cx, cy, _ = axis.Location().Coord()
                nx, ny, _ = axis.Direction().Coord()
                need(hypot(nx, ny) < 1e-9, "axis tilt")
                bb = face.BoundingBox()
                cylinders.append((bb.zmin, bb.zmax, surf.Radius(), cx, cy))
            else:
                need(kind == "PLANE", "unsupported face")
                if self.kind == "gear":
                    continue
                normal = face.normalAt().toTuple()
                axis = int(np.argmax(np.abs(normal)))
                if any(abs(x) > 1e-9 for j, x in enumerate(normal) if j != axis):
                    need(
                        self.kind in ("clip", "backclip") and abs(normal[2]) < 1e-9,
                        "plane tilt",
                    )
                    continue
                planes[axis].append(face.Center().toTuple()[axis])
        return sorted(cylinders, key=lambda c: (round(c[0], 5), c[2])), [sorted(p) for p in planes]

    @cached_property
    def caps(self):
        # The two faces with two wires are the top and bottom annuli.
        result = []
        for f in self.faces:
            if len(f.Wires()) != 2:
                continue
            rim = f.outerWire()
            need(all(e.geomType() == "LINE" for e in rim.Edges()), "nonlinear perimeter")
            outer = np.array([v.toTuple() for v in rim.Vertices()])
            (inner,) = f.innerWires()
            need(
                sorted(e.geomType() for e in inner.Edges()) == ["CIRCLE", "LINE", "LINE", "LINE"],
                "keyed bore",
            )
            slot = np.array([v.toTuple() for v in inner.Vertices()])
            result.append((outer, slot))
        need(len(result) == 2, "annular faces")
        return sorted(result, key=lambda r: r[0][0, 2])


class Session:
    """Reuse feature readings only for the same unaltered in-memory shape."""

    def __init__(self, d):
        self.d = d
        self.rims = outlines(d)
        self.records = {}

    def assign(self, bodies):
        need(len(bodies) == 14, "fourteen solids")
        result = {}
        for body in bodies:
            key = id(body)
            if key not in self.records:
                self.records[key] = Record(body)
            record = self.records[key]
            need(record.body is body, "shape identity")
            name = ("i" if record.box.xmin + record.box.xmax < self.d.span else "o") + record.kind
            need(name not in result, "duplicate role")
            result[name] = record
        return result

    def inspect(self, bodies):
        p = self.assign(bodies)
        rows = [
            measure(self.d, x, {k[1:]: v for k, v in p.items() if k.startswith(prefix)}, rim)
            for prefix, x, rim in zip("io", [0, self.d.span], self.rims, strict=True)
        ]
        return dict(
            solids=14,
            centre_mm=rows[1]["axis_mm"] - rows[0]["axis_mm"],
            max_vertex_error_mm=max(row["max_vertex_error_mm"] for row in rows),
            max_relative_volume_error=max(row["max_relative_volume_error"] for row in rows),
            input=rows[0],
            output=rows[1],
        )


def inspect(d, bodies):
    return Session(d).inspect(bodies)


def profile_error(gear, h, x, w, r, roof, profile):
    errors = []
    for z, (outer, slot) in zip([-h, h], gear.caps, strict=True):
        need(len(outer) == len(profile) and len(slot) == 4, "cap vertices")
        for q in (outer, slot):
            near(np.max(abs(q[:, 2] - z)), 0, "flat end")
        y = sqrt(r * r - w * w)
        corners = np.array([[x - w, y], [x + w, y], [x + w, roof], [x - w, roof]])
        for q, target in ((slot[:, :2], corners), (outer[:, :2], profile)):
            j = np.argmin(np.sum((target - q[0]) ** 2, axis=1))
            delta = min(
                float(
                    np.max(np.linalg.norm(q - target[(j + s * np.arange(len(q))) % len(q)], axis=1))
                )
                for s in (-1, 1)
            )
            near(delta, 0, "tooth or keyway profile")
            errors.append(delta)
    return max(errors)


def measure(d, x, p, rim):
    h, r, k, g = d.face / 2, d.shaft / 2, d.key / 2, d.gap
    w = k + g / 2
    b = r + g / 2
    roof = r + k + g
    a = h + 8.05
    e = a + 1.6
    end = e + 3
    c, pn = {}, {}
    expected = {
        "key": [],
        "gear": [(-h, h, b)],
        "shaft": [
            (-end, -e, r),
            (-e, -a, r - 0.7),
            (-a, a, r),
            (a, e, r - 0.7),
            (e, end, r),
        ],
        "rear": [(-a, -h - 0.05, b), (-a, -h - 0.05, r + 6)],
        "front": [(h + 0.05, a, b), (h + 0.05, a, r + 6)],
        "backclip": [(-e + 0.05, -a - 0.05, r - 0.6), (-e + 0.05, -a - 0.05, r + 2)],
        "clip": [(a + 0.05, e - 0.05, r - 0.6), (a + 0.05, e - 0.05, r + 2)],
    }
    need(p.keys() == expected.keys(), "shaft roles")
    for role, rows in expected.items():
        c[role], pn[role] = p[role].surfaces
        need(len(c[role]) == len(rows), role + " cylinders")
        for row, refs in zip(c[role], rows, strict=True):
            match(row, (*refs, x, 0), role + " axis or stack")
    for role, refs in {
        "key": [[x - k, x + k], [r - k, r + k], [2 - h, h - 2]],
        "shaft": [
            [x - w, x + w],
            [r - k],
            [-end, -e, -a, 2 - h - g / 2, h - 2 + g / 2, a, e, end],
        ],
    }.items():
        for actual, ref in zip(pn[role], refs, strict=True):
            match(actual, ref, role + " faces")
    for role in ("rear", "front", "backclip", "clip"):
        match(pn[role][2], c[role][0][:2], role + " length")
    err = profile_error(p["gear"], h, x, w, b, roof, rim)

    # Integrate the circular strip between the two keyway flanks.
    def strip(t):
        return w * sqrt(t * t - w * w) + t * t * asin(w / t)

    gear_area = float(cross(rim, np.roll(rim, -1, axis=0)).sum() / 2)
    gear = (gear_area - pi * b * b - 2 * w * roof + strip(b)) * 2 * h
    shaft = pi * ((2 * end - 3.2) * r * r + 3.2 * (r - 0.7) ** 2) - (strip(r) - 2 * w * (r - k)) * (
        d.face - 4 + g
    )
    bearing = 8 * pi * ((r + 6) ** 2 - b * b)
    clip = 1.5 * pi * ((r + 2) ** 2 - (r - 0.6) ** 2) * 310 / 360
    expected_volume = dict(
        gear=gear,
        shaft=shaft,
        key=d.key**2 * (d.face - 4),
        rear=bearing,
        front=bearing,
        clip=clip,
        backclip=clip,
    )
    volume = {name: item.volume for name, item in p.items()}
    error = max(abs(volume[j] / v - 1) for j, v in expected_volume.items())
    need(error < 1e-7, "analytic volume")
    seat = c["shaft"][2]
    radial = [c[k][0][2] - seat[2] for k in ("gear", "rear", "front")]
    side = min(pn["key"][0][0] - pn["shaft"][0][0], pn["shaft"][0][1] - pn["key"][0][1])
    axial = [
        c[b][0][0] - c[a][0][1]
        for a, b in [
            ("backclip", "rear"),
            ("rear", "gear"),
            ("gear", "front"),
            ("front", "clip"),
        ]
    ]
    engagement = min(seat[2] - c[t][0][2] for t in ("backclip", "clip"))
    capture = min(c[t][1][2] - c[b][0][2] for t, b in [("backclip", "rear"), ("clip", "front")])
    need(
        min(*radial, side) > 0.02 and min(axial) > 0.04 and engagement > 0.5 and capture > 1.8,
        "fit",
    )
    return dict(
        axis_mm=seat[3],
        shaft_diameter_mm=2 * seat[2],
        bore_mm=2 * c["gear"][0][2],
        shaft_length_mm=c["shaft"][-1][1] - c["shaft"][0][0],
        radial_mm=radial,
        key_side_mm=side,
        key_length_mm=pn["key"][2][1] - pn["key"][2][0],
        axial_mm=axial,
        groove_engagement_mm=engagement,
        retention_overlap_mm=capture,
        volume_mm3=volume,
        max_vertex_error_mm=err,
        max_relative_volume_error=error,
    )


def check(values):
    d = dimensions(values)
    try:
        # The farthest corner of the keyed cut governs the root ligament.
        radius = sqrt(((d.shaft + d.key) / 2 + d.gap) ** 2 + ((d.key + d.gap) / 2) ** 2)
        motion = sweep(d.module, d.driver, d.driven, d.backlash, radius)
        direct, step = assembly(d, list(build(d).values()), inspect)
        return dict(motion=motion, direct=direct, step=step)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("unverified assembly") from exc
