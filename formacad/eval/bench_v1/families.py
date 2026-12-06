"""Independent mechanical solids. All dimensions and offsets are millimetres."""

import hashlib
import json

import cadquery as cq
import numpy as np

FAMILIES = ("plate", "turned", "enclosure")
PER_FAMILY = 18
VERSION = "bench_v1"
SEED = 430731
FINGERPRINT = "2a593ddda5ac3e7d661d51b048bfdffe9bce9b1e6cdb0c8993a00caa8541768b"


def cases():
    """Freeze dimensions before seeing any scores. Geometry construction uses no training generator."""
    for family_index, family in enumerate(FAMILIES):
        for position in range(PER_FAMILY):
            seed = SEED + family_index * PER_FAMILY + position
            rng = np.random.Generator(np.random.PCG64(seed))

            def mm(low, high):
                return int(rng.integers(low * 100, high * 100)) / 100

            base = (-1 if position % 2 else 1) * mm(2, 9)
            if family == "plate":
                params = dict(
                    width=mm(85, 123),
                    length=mm(57, 82),
                    height=mm(12, 23),
                    holes=1 + position % 4,
                    diameter=mm(5, 11),
                    depth=mm(3, 9),
                )
            elif family == "turned":
                params = dict(
                    radius=mm(25, 42),
                    height=mm(40, 81),
                    bore=mm(5, 10),
                    through=bool(position % 2),
                    shoulder=mm(8, 15),
                )
            else:
                params = dict(
                    width=mm(68, 103),
                    length=mm(51, 72),
                    height=mm(27, 51),
                    wall=mm(2, 5),
                    floor=mm(4, 8),
                    holes=position % 3,
                    diameter=mm(6, 12),
                )
            yield dict(family=family, seed=seed, base=base, params=params)


def fingerprint():
    raw = json.dumps(list(cases()), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def plate(width, length, height, holes, diameter, depth):
    part = cq.Workplane("XY").box(width, length, height, centered=(True, True, False))
    centers = [
        (sx * 0.35 * width, sy * 0.32 * length) for sx, sy in ((1, 1), (-1, -1), (-1, 1), (1, -1))
    ]
    part = part.faces(">Z").workplane().pushPoints(centers[:holes]).hole(diameter)
    return part.faces(">Z").workplane().rect(width * 0.41, length * 0.35).cutBlind(-depth)


def turned(radius, height, bore, through, shoulder):
    # Revolve a stepped and tapered outside profile with a counterbored interior.
    floor = 0 if through else 0.28 * height
    contour = [
        (radius, 0),
        (radius, shoulder),
        (0.83 * radius, shoulder),
        (0.68 * radius, 0.72 * height),
        (0.68 * radius, height),
        (bore + 3, height),
        (bore + 3, 0.87 * height),
        (bore, 0.87 * height),
        (bore, floor),
    ]
    if not through:
        contour.extend([(0, floor), (0, 0)])
    return cq.Workplane("XZ").polyline(contour).close().revolve(360, (0, 0), (0, 1))


def enclosure(width, length, height, wall, floor, holes, diameter):
    outer = (
        cq.Workplane("XY")
        .box(width, length, height, centered=(True, True, False))
        .edges("|Z")
        .fillet(9)
    )
    core = (
        cq.Workplane("XY", origin=(0, 0, floor))
        .box(width - 2 * wall, length - 2 * wall, height, centered=(True, True, False))
        .edges("|Z")
        .fillet(9 - wall)
    )
    part = outer.cut(core)
    if holes:
        part = (
            part.faces("<Z")
            .workplane()
            .pushPoints([(-width / 4, 0), (width / 4, 0)][:holes])
            .hole(diameter)
        )
    return part


def build(case):
    constructor = {"plate": plate, "turned": turned, "enclosure": enclosure}[case["family"]]
    result = constructor(**case["params"]).val().translate((0, 0, case["base"]))
    if not result.isValid() or len(result.Solids()) != 1 or result.Volume() <= 0:
        raise ValueError("invalid reference solid")
    return result.Solids()[0]
