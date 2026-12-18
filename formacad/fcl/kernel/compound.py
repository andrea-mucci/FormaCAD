"""Optional eleven-solid fixture for the closed two-stage worksheet.

Three parallel +Z axes lie at y=0 and x=0, c1, c1+c2, with each c the
corresponding mesh centre distance. The first pair starts at z=0. The next
pair starts at the end of the first face plus the requested separation.
Each shaft extends 3 mm beyond its outermost gear faces at either end.
The intermediate shaft is one continuous body with two separate pockets.
All keys point along +Y and are inset 2 mm at both ends of each gear.

This is a static clearance check at one phase. There are no bearings,
clips, load calculations, motion certification or retained CAD files.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from numpy import ndarray

from .. import compound
from ..spec import literal
from . import transmission as spur
from ._common import assembly, boolean, need
from .spindle import overlap


@dataclass(frozen=True)
class _Seat:
    size: spur.Size
    x: float
    z: float
    rim: ndarray

    @property
    def end(self):
        return self.z + self.size.face


def _layout(view, separation):
    x = z = 0.0
    axes = {}
    for row in view["stages"]:
        values = {k: Fraction(s) for k, s in row["resolved_mm"].items()}
        d = spur.dimensions(
            dict(values, driver=row["gears"][row["driver"]], driven=row["gears"][row["driven"]])
        )
        spur.near(d.span, float(row["centre_distance_mm"]), "nominal centre")
        for offset, rim in zip((0, d.span), spur.outlines(d), strict=True):
            seat = _Seat(d, x + offset, z, rim - [offset, 0])
            axes.setdefault(seat.x, []).append(seat)
        x += d.span
        z += d.face + separation
    return list(axes.values())


def _ends(axis):
    return axis[0].z - 3, axis[-1].end + 3


def _block(seat, extra):
    """Make either the key or its wider and longer pocket cutter."""
    import cadquery as cq

    d = seat.size
    width = d.key + extra
    corner = (seat.x - width / 2, (d.shaft - d.key) / 2, seat.z + 2 - extra / 2)
    return cq.Solid.makeBox(width, d.key, d.face - 4 + extra, corner)


def _build(axes):
    import cadquery as cq

    solids = []
    for axis in axes:
        lo, hi = _ends(axis)
        x, r = axis[0].x, axis[0].size.shaft / 2
        shaft = cq.Solid.makeCylinder(r, hi - lo, (x, 0, lo))
        for seat in axis:
            d = seat.size
            gear = spur.wheel(d, seat.rim).translate((x, 0, seat.z + d.face / 2))
            (shaft,) = boolean(shaft, _block(seat, d.gap), "cut").Solids()
            solids.extend((gear, _block(seat, 0)))
        solids.append(shaft)
    return solids


def _shaft(axis, body):
    record = spur.Record(body)
    (cylinder,), planes = record.surfaces
    lo, hi = _ends(axis)
    x, r = axis[0].x, axis[0].size.shaft / 2
    spur.match(cylinder, (lo, hi, r, x, 0), "shaft position")
    # Match each pocket to its own seat even when the two gaps differ.
    floors = sorted(
        (
            f.BoundingBox()
            for f in record.faces
            if f.geomType() == "PLANE" and abs(f.normalAt().y) > 0.99
        ),
        key=lambda b: b.zmin,
    )
    need([len(p) for p in planes] == [2 * len(axis), len(axis), 2 + 2 * len(axis)], "pockets")
    for seat, floor in zip(axis, floors, strict=True):
        d = seat.size
        w = (d.key + d.gap) / 2
        spur.match(
            (floor.xmin, floor.xmax, floor.ymin, floor.zmin, floor.zmax),
            (x - w, x + w, r - d.key / 2, seat.z + 2 - d.gap / 2, seat.end - 2 + d.gap / 2),
            "key pocket",
        )
    return cylinder


def _fit(seat, shaft, wheel, key):
    d, x = seat.size, seat.x
    _, _, radius, cx, _ = shaft
    k, h = d.key / 2, d.face / 2
    cylinders, planes = spur.Record(key).surfaces
    need(not cylinders, "square key")
    spur.match(planes[0], (cx - k, cx + k), "key width")
    spur.match(planes[1], (radius - k, radius + k), "key height")
    spur.match(planes[2], (seat.z + 2, seat.end - 2), "key ends")
    gear = spur.Record(wheel.translate((-x, 0, -seat.z - h)))
    (bore,), _ = gear.surfaces
    spur.match(bore, (-h, h, (d.shaft + d.gap) / 2, 0, 0), "gear bore")
    radial = bore[2] - radius
    spur.near(radial, d.gap / 2, "radial clearance")
    error = spur.profile_error(gear, h, 0, k + d.gap / 2, bore[2], radius + k + d.gap, seat.rim)
    return radial, error


def _interference(solids):
    boxes = [s.BoundingBox() for s in solids]
    worst = 0.0
    pairs = booleans = 0
    for i, j in combinations(range(len(solids)), 2):
        pairs += 1
        a, b = boxes[i], boxes[j]
        if (
            a.xmax < b.xmin
            or b.xmax < a.xmin
            or a.ymax < b.ymin
            or b.ymax < a.ymin
            or a.zmax < b.zmin
            or b.zmax < a.zmin
        ):
            continue
        booleans += 1
        volume = overlap(solids[i], solids[j])
        need(volume < 1e-7, "interference")
        worst = max(worst, volume)
    return dict(pairs=pairs, boolean_pairs=booleans, max_overlap_mm3=worst)


def _inspect(axes, solids):
    need(len(solids) == 11, "eleven bodies")
    shafts, gears, keys = [], [], []
    for body in solids:
        need(body.isValid() and len(body.Solids()) == 1 and body.Volume() > 0, "invalid solid")
        n = len(body.Faces())
        if n > 300:
            gears.append(body)
        elif n == 6:
            keys.append(body)
        else:
            shafts.append(body)
    need((len(shafts), len(gears), len(keys)) == (3, 4, 4), "part counts")

    # Recover roles geometrically. STEP order has no authority.
    shafts.sort(key=lambda s: s.BoundingBox().xmin)
    cylinders = [_shaft(axis, body) for axis, body in zip(axes, shafts, strict=True)]
    seats = [(seat, c) for axis, c in zip(axes, cylinders, strict=True) for seat in axis]
    seats.sort(key=lambda pair: (pair[0].z, pair[0].x))

    def ordered(parts):
        ordered_z = sorted(parts, key=lambda s: s.BoundingBox().zmin)
        for group in (ordered_z[:2], ordered_z[2:]):
            yield from sorted(group, key=lambda s: s.BoundingBox().xmin)

    wheels = list(ordered(gears))
    fits = [
        _fit(seat, c, gear, key)
        for (seat, c), gear, key in zip(seats, wheels, ordered(keys), strict=True)
    ]
    separation = wheels[2].BoundingBox().zmin - wheels[1].BoundingBox().zmax
    spur.near(separation, axes[1][1].z - axes[1][0].end, "face separation")
    return dict(
        solids=len(solids),
        face_separation_mm=separation,
        centre_distances_mm=[b[3] - a[3] for a, b in zip(cylinders, cylinders[1:])],
        shaft_lengths_mm=[c[1] - c[0] for c in cylinders],
        min_radial_mm=min(r for r, _ in fits),
        max_vertex_error_mm=max(e for _, e in fits),
        **_interference(solids),
    )


def check(stages, *, separation_mm, closed=False):
    """Revalidate original stage inputs and a 1–20 mm decimal string. Fail with ValueError."""
    view = compound.review(stages, closed=closed)
    need(view["question"] is None, "incomplete assignment")
    need(type(separation_mm) is str, "axial separation")
    separation = literal(separation_mm)
    need(1 <= Fraction(separation) <= 20, "axial separation range")
    try:
        axes = _layout(view, float(separation))
        direct, step = assembly(axes, _build(axes), _inspect)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("unverified two-stage fixture") from exc
    return dict(
        approved=False,
        limits="Static fixture only. No bearings, clips, motion or load checks.",
        revision=view["revision"],
        separation_mm=separation,
        output_per_input_turn=view["output_per_input_turn"],
        direct=direct,
        step=step,
    )
