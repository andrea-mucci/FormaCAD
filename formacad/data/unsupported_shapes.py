"""OCCT training negatives and an independent six-class scope panel."""

import cadquery as cq
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

from formacad.kernel import program
from formacad.kernel.axial_program import require

NEAR = (
    "near-ellipse",
    "tapered-slot",
    "clipped-pocket",
    "eccentric-counterbore",
    "filleted-bottom",
    "keyhole",
)

# Exposure refers to the opening outline, including through variants. The
# diamond is a rotated regular quadrilateral. A triangular stock, D-shaft,
# drafted stock and conical bores are different features from these pockets.
EXPOSED = frozenset(
    (
        "hex-pocket",
        "D-hole",
        "triangle",
        "octagonal-pocket",
        "rounded-rectangle-pocket",
        "drafted-pocket",
        "D-pocket",
        "diamond-pocket",
    )
)


def exposed(group):
    return group in EXPOSED


def _stock(rng):
    size = rng.uniform([62, 62, 26], [96, 96, 44]).tolist()
    radius = 8 * np.sqrt(rng.random())
    angle = rng.uniform(0, 2 * np.pi)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    top = cq.Workplane("XY", origin=(x, y, size[2] / 2))
    return ["box", *size], top, ["move", *rng.uniform(-25, 25, 3).tolist()]


def _mesh(stock, tool, move):
    base = program._stock(stock, 0)
    cut = base._bool_op((base,), (tool.val(),), BRepAlgoAPI_Cut(), parallel=False)
    shape = program._valid(cut)
    require(shape.Volume() < base.Volume(), "ineffective unsupported feature")
    return program.tessellate(shape.translate(tuple(move[1:])))


def _tapered_slot(top, length, width, ratio):
    """Convex hull of unequal end circles, with common tangent side walls."""
    large, small = width / 2, ratio * width / 2
    left, right = -length / 2 + large, length / 2 - small
    nx = (large - small) / (right - left)
    ny = np.sqrt(1 - nx * nx)
    a, b = left + nx * large, right + nx * small
    return (
        top.moveTo(a, ny * large)
        .lineTo(b, ny * small)
        .threePointArc((length / 2, 0), (b, -ny * small))
        .lineTo(a, -ny * large)
        .threePointArc((-length / 2, 0), (a, ny * large))
        .close()
    )


def near(i, domain):
    """Twenty examples of each withheld class per independently seeded panel."""
    require(0 <= i < 20 * len(NEAR), "unknown near design")
    rng = np.random.default_rng([domain, i])
    stock, top, move = _stock(rng)
    kind = NEAR[i // 20]
    if kind == "near-ellipse":
        radius, ratio, depth = rng.uniform([6, 1.12, 8], [9, 1.25, 14])
        tool = top.ellipse(radius * ratio, radius).extrude(-depth)
    elif kind == "tapered-slot":
        length, width, ratio, depth = rng.uniform([26, 14, 0.75, 6], [36, 18, 0.88, 12])
        tool = _tapered_slot(top, length, width, ratio).extrude(-depth)
    elif kind == "clipped-pocket":
        width, length, depth, ratio = rng.uniform([26, 18, 6, 0.25], [36, 24, 12, 0.40])
        a, b, clip = width / 2, length / 2, ratio * length
        corners = [(-a, -b), (a, -b), (a, b - clip), (a - clip, b), (-a, b)]
        tool = top.polyline(corners).close().extrude(-depth)
    elif kind == "eccentric-counterbore":
        radius, shoulder, extra, ratio = rng.uniform([7, 4, 8, 0.20], [9, 6, 12, 0.35])
        pilot = radius / 2
        cutter = top.center(ratio * pilot, 0).circle(pilot).extrude(-shoulder - extra)
        tool = top.circle(radius).extrude(-shoulder).union(cutter)
    elif kind == "filleted-bottom":
        radius, depth, ratio = rng.uniform([6, 9, 0.35], [9, 14, 0.55])
        tool = top.circle(radius).extrude(-depth).edges("<Z").fillet(radius * ratio)
    else:
        radius, depth, ratio, reach = rng.uniform([5, 8, 0.5, 1.2], [7, 14, 0.7, 1.8])
        length = radius * reach
        slot = top.center(length / 2, 0).rect(length, ratio * radius).extrude(-depth)
        tool = top.circle(radius).extrude(-depth).union(slot)
    return _mesh(stock, tool, move)


def other(index):
    """Return a training mesh and a localisation proxy for a window labelled other.

    The proxy blind cut encodes the nominal centre and minor span for cropping.
    Rendering always uses the true non-grammar mesh. No scope family or panel
    seed is accepted here.
    """
    require(0 <= index < 192_000, "unknown training index")
    rng = np.random.default_rng([62, 117_000_000 + index])
    stock, top, move = _stock(rng)
    x, y, _ = top.plane.origin.toTuple()
    depth = float(rng.uniform(4, 14))
    rotation = rng.uniform(0, 360)
    family = index % 4
    if family == 0:
        sides = int(rng.integers(3, 11))
        diameter = rng.uniform(6, 35)
        tool = top.polygon(sides, diameter).extrude(-depth)
        apothem = diameter / 2 * np.cos(np.pi / sides)
        span = apothem + (diameter / 2 if sides % 2 else apothem)
    elif family == 1:
        span = rng.uniform(4, 22)
        width = rng.uniform(span, min(36, 2.5 * span))
        corner = rng.uniform(0.10, 0.45) * span
        tool = top.rect(width, span).extrude(-depth).edges("|Z").fillet(corner)
    elif family == 2:
        draft = rng.uniform(5, 25)
        expansion = 2 * depth * np.tan(np.deg2rad(draft))
        span = rng.uniform(expansion + 3, 25)
        width = rng.uniform(span, min(34, 2.5 * span))
        tool = (
            top.rect(width, span)
            .workplane(offset=-depth)
            .rect(width - expansion, span - expansion)
            .loft(ruled=True)
        )
    else:
        radius = rng.uniform(3, 15)
        flat = rng.uniform(0, 0.70) * radius
        half_chord = np.sqrt(radius**2 - flat**2)
        span = radius + flat
        tool = (
            top.moveTo(flat, half_chord)
            .threePointArc((-radius, 0), (flat, -half_chord))
            .close()
            .extrude(-depth)
        )
        # Crop around the centre of the truncated profile's bounding box.
        angle = np.deg2rad(rotation)
        x += (flat - radius) / 2 * np.cos(angle)
        y += (flat - radius) / 2 * np.sin(angle)
    axis = top.plane.origin
    tool = tool.rotate(axis, axis + cq.Vector(0, 0, 1), rotation)
    proxy = ["blind", "top", float(x), float(y), float(span), depth]
    return _mesh(stock, tool, move), [stock, proxy, move]
