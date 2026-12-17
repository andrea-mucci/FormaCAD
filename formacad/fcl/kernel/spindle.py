"""Build a keyed spindle and inspect all ten pairs of solids for interference."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import asin, hypot, pi, sqrt

from ._common import assembly, boolean, need

FIELDS = ("shaft", "seat", "hub", "face", "key", "gap")
BOUNDS = (
    (20, 40),
    (14, 36),
    (36, 80),
    (24, 64),
    (5, 10),
    (Fraction(3, 50), Fraction(1, 5)),
)


@dataclass(frozen=True)
class Dimensions:
    shaft: float
    seat: float
    hub: float
    face: float
    key: float
    gap: float


def dimensions(values):
    need(
        type(values) is dict and values.keys() == set(FIELDS),
        "expected six spindle fields",
    )
    exact = []
    for field, (low, high) in zip(FIELDS, BOUNDS, strict=True):
        x = values[field]
        need(type(x) in (int, float, Fraction) and 0 < x <= 80, field + " domain")
        n = Fraction(str(x)) if type(x) is float else Fraction(x)
        need(low <= n <= high, field + " range")
        exact.append(n)
    shaft, seat, hub, _, key, _ = exact
    need(3 <= shaft - seat <= 8, "shoulder height")
    need(hub - shaft >= 16, "hub wall")
    need(2 * shaft <= 10 * key <= 3 * shaft, "key proportion")
    return Dimensions(*map(float, exact))


def single(body):
    (solid,) = body.Solids()
    return solid


def build(d):
    import cadquery as cq

    def turn(start, length, diameter):
        return cq.Solid.makeCylinder(diameter / 2, length, (start, 0, 0), (1, 0, 0))

    def ring(start, length, bore, od):
        outer = turn(start, length, od)
        core = turn(start - 1, length + 2, bore)
        return single(boolean(outer, core, "cut"))

    def box(length, width, bottom, height):
        return cq.Solid.makeBox(length, width, height, (-length / 2, -width / 2, bottom))

    shoulder = d.face / 2 + 3
    floor = (d.shaft - d.key) / 2
    slot = d.key + d.gap
    core = turn(-shoulder - 16, 2 * shoulder + 32, d.seat)
    land = turn(-shoulder, 2 * shoulder, d.shaft)
    blank = boolean(core, land, "fuse")
    pocket = box(d.face - 4 + d.gap, slot, floor, d.key)
    shaft = single(boolean(blank, pocket, "cut"))
    ring_blank = ring(-d.face / 2, d.face, d.shaft + d.gap, d.hub)
    broach = box(d.face + 2, slot, 0, (d.shaft + d.key) / 2 + d.gap)
    hub = single(boolean(ring_blank, broach, "cut"))
    key = box(d.face - 4, d.key, floor, d.key)
    left = ring(-shoulder - 12, 12, d.seat + d.gap, d.seat + 16)
    right = left.translate((2 * shoulder + 12, 0, 0))
    return dict(shaft=shaft, hub=hub, key=key, left=left, right=right)


TOL = 1e-6


def near(value, nominal, what):
    need(abs(value - nominal) < TOL, what)


def overlap(a, b):
    common = boolean(a, b, "common")
    need(common.isValid(), "invalid intersection")
    # A shared face has zero volumetric interference.
    return sum(abs(solid.Volume()) for solid in common.Solids())


def identify(bodies):
    need(len(bodies) == 5, "five solids")
    # Shaft extends beyond all other bodies. A key has no curved faces.
    keys = [b for b in bodies if all(f.geomType() == "PLANE" for f in b.Faces())]
    need(len(keys) == 1, "one key")
    shaft, hub, *ends = sorted(
        (b for b in bodies if b is not keys[0]),
        key=lambda b: -b.BoundingBox().xlen,
    )
    left, right = sorted(ends, key=lambda b: b.BoundingBox().xmin)
    return dict(shaft=shaft, hub=hub, key=keys[0], left=left, right=right)


def surfaces(body):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    cylinders, planes = [], [[], [], []]
    for f in body.Faces():
        surf = BRepAdaptor_Surface(f.wrapped)
        if f.geomType() == "CYLINDER":
            cylinder = surf.Cylinder()
            axis = cylinder.Axis()
            origin, direction = axis.Location(), axis.Direction()
            need(hypot(direction.Y(), direction.Z()) < 1e-9, "cylinder tilt")
            bb = f.BoundingBox()
            cylinders.append((bb.xmin, bb.xmax, cylinder.Radius(), hypot(origin.Y(), origin.Z())))
        else:
            need(f.geomType() == "PLANE", "unexpected surface")
            n = f.normalAt().toTuple()
            i = max(range(3), key=lambda k: abs(n[k]))
            need(all(abs(x) < 1e-9 for j, x in enumerate(n) if i != j), "plane tilt")
            planes[i].append(f.Center().toTuple()[i])
    # Periodic cylindrical surfaces may split at the seam in the exchange file.
    unique = []
    for c in sorted(cylinders):
        if not any(all(abs(a - b) < TOL for a, b in zip(c, t, strict=True)) for t in unique):
            unique.append(c)
    return sorted(unique, key=lambda x: (round(x[0], 5), x[2])), [sorted(p) for p in planes]


def analytic_volumes(d):
    r, j, b, h = d.shaft / 2, d.seat / 2, (d.shaft + d.gap) / 2, d.hub / 2
    w = (d.key + d.gap) / 2

    # Integral of the crown sqrt(R²-y²) between the two side walls.
    def strip(radius):
        return w * sqrt(radius**2 - w**2) + radius**2 * asin(w / radius)

    pocket = (strip(r) - 2 * w * (r - d.key / 2)) * (d.face - 4 + d.gap)
    broach = (2 * w * (r + d.key / 2 + d.gap) - strip(b)) * d.face
    end = 12 * pi * ((j + 8) ** 2 - (j + d.gap / 2) ** 2)
    return dict(
        shaft=pi * (r * r * (d.face + 6) + j * j * 32) - pocket,
        hub=pi * (h * h - b * b) * d.face - broach,
        key=d.key**2 * (d.face - 4),
        left=end,
        right=end,
    )


def inspect(d, bodies):
    p = identify(bodies)
    need(all(b.isValid() and len(b.Solids()) == 1 for b in bodies), "invalid solid")
    cyl, plane = {}, {}
    for name, body in p.items():
        cyl[name], plane[name] = surfaces(body)
    h, j, r, k, g = (d.face + 6) / 2, d.seat / 2, d.shaft / 2, d.key / 2, d.gap
    expected = dict(
        shaft=[(-h - 16, -h, j), (-h, h, r), (h, h + 16, j)],
        hub=[
            (-d.face / 2, d.face / 2, r + g / 2),
            (-d.face / 2, d.face / 2, d.hub / 2),
        ],
        key=[],
        left=[(-h - 12, -h, j + g / 2), (-h - 12, -h, j + 8)],
        right=[(h, h + 12, j + g / 2), (h, h + 12, j + 8)],
    )
    axis_error = max((x[3] for seq in cyl.values() for x in seq), default=0.0)
    near(axis_error, 0, "axis placement")
    for name, target in expected.items():
        need(len(cyl[name]) == len(target), name + " cylinders")
        for actual, nominal in zip(cyl[name], target, strict=True):
            for a, b in zip(actual[:3], nominal, strict=True):
                near(a, b, name + " cylinder dimensions")
    length, w = (d.face - 4) / 2, k + g / 2
    flat = dict(
        shaft=[
            [-h - 16, -h, -length - g / 2, length + g / 2, h, h + 16],
            [-w, w],
            [r - k],
        ],
        hub=[[-d.face / 2, d.face / 2], [-w, w], [r + k + g]],
        key=[[-length, length], [-k, k], [r - k, r + k]],
        left=[[-h - 12, -h], [], []],
        right=[[h, h + 12], [], []],
    )
    for name, target in flat.items():
        for actual, nominal in zip(plane[name], target, strict=True):
            need(len(actual) == len(nominal), name + " plane count")
            for a, b in zip(actual, nominal, strict=True):
                near(a, b, name + " planes")

    # Infer the clearances from the measured mating surfaces, before any rounding.
    radial = {
        name: cyl[name][0][2] - cyl["shaft"][i][2]
        for i, name in enumerate(("left", "hub", "right"))
    }

    def margins(inner, outer):
        return [inner[0] - outer[0], outer[1] - inner[1]]

    sides = {name: margins(plane["key"][1], plane[name][1]) for name in ("shaft", "hub")}
    ends = margins(plane["key"][0], plane["shaft"][0][2:4])
    top = plane["hub"][2][0] - plane["key"][2][1]
    near(plane["key"][2][0], plane["shaft"][2][0], "key support")
    near(plane["left"][0][-1], plane["shaft"][0][1], "left shoulder")
    near(plane["right"][0][0], plane["shaft"][0][-2], "right shoulder")
    min_radial, min_side = min(radial.values()), min(map(min, sides.values()))
    need(min(min_radial, min_side, *ends) > 0.02 and top > 0, "allowance")
    volume = {name: body.Volume() for name, body in p.items()}
    error = max(abs(volume[name] / v - 1) for name, v in analytic_volumes(d).items())
    need(error < 1e-7, "analytic volumes")
    pairs = {a + "/" + b: overlap(p[a], p[b]) for a, b in combinations(p, 2)}
    need(max(pairs.values()) < 1e-7, "interference")
    return dict(
        solids=len(p),
        pairs=len(pairs),
        max_overlap_mm3=max(pairs.values()),
        max_axis_error_mm=axis_error,
        min_radial_mm=min_radial,
        min_side_mm=min_side,
        diameters_mm={name: [2 * c[2] for c in rows] for name, rows in cyl.items() if rows},
        radial_mm=radial,
        sides_mm=sides,
        end_mm=ends,
        top_mm=top,
        shoulder_span_mm=cyl["shaft"][1][1] - cyl["shaft"][1][0],
        key_length_mm=plane["key"][0][1] - plane["key"][0][0],
        volume_mm3=volume,
        max_relative_volume_error=error,
        pair_overlap_mm3=pairs,
    )


def check(values):
    d = dimensions(values)
    try:
        direct, exchange = assembly(d, list(build(d).values()), inspect)
        report = dict(
            direct=direct,
            step=exchange,
            worst_radial_mm=exchange["min_radial_mm"] - 0.02,
            worst_side_mm=exchange["min_side_mm"] - 0.02,
        )
        need(min(report["worst_radial_mm"], report["worst_side_mm"]) > 0, "fit allowance")
        return report
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("unverified spindle") from exc
