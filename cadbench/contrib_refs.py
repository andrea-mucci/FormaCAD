"""Independent nominal and edit constructions for hash-pinned community programs."""

from pathlib import Path


def bottle(p):
    import cadquery as cq

    length, width, bulge = p.get("L", 20), p.get("w", 6), p.get("t", 3)
    half = width / 2
    footprint = (
        cq.Workplane("XY")
        .center(-length / 2, 0)
        .vLine(half)
        .threePointArc((length / 2, half + bulge), (length, half))
        .vLine(-half)
        .mirrorX()
    )
    body = footprint.extrude(p.get("size1", 30))
    neck = body.faces(">Z").workplane(centerOption="CenterOfMass").circle(p.get("size2", 3))
    return neck.extrude(p.get("size3", 2)).faces(">Z").shell(p.get("size4", 0.3)).val()


def boss(p):
    import cadquery as cq

    length, origin = p.get("side", 10), p.get("offset", 5)
    base_height = p.get("size1", 2)
    center = origin + length / 2
    stock = cq.Solid.makeBox(length, length, base_height, (origin, origin, 0))
    return stock.fuse(
        cq.Solid.makeCylinder(length / 2, p.get("size2", 1), (center, center, base_height))
    )


def cavity(p):
    import cadquery as cq

    x, y, z = (p.get("size" + str(i), 2) for i in range(1, 4))
    wall, bevel = p.get("size4", 0.2), p.get("size5", 0.125)
    # Independent subtractive construction. Widen the opening with a ruled
    # tool above the cavity. The short extension avoids a coplanar top face.
    stock = cq.Workplane("XY").box(x, y, z).val()
    a, b = x - 2 * wall, y - 2 * wall
    pocket = cq.Solid.makeBox(a, b, z, (-a / 2, -b / 2, wall - z / 2))
    flare = (
        cq.Workplane("XY", origin=(0, 0, z / 2 - bevel))
        .rect(a, b)
        .workplane(offset=2 * bevel)
        .rect(a + 4 * bevel, b + 4 * bevel)
        .loft(ruled=True)
        .val()
    )
    return stock.cut(pocket).cut(flare)


CASES = {
    "b3c8c8819fa84e9610e97986711f3a9f17603723f5d750a0b69151d575893adc": (
        bottle,
        [{"size1": 35}, {"size2": 2.5}],
    ),
    "17964f209f74cb75d0798f8a613b7b78e0d0a8a3e00f93a6a618108d4a6de924": (
        boss,
        [{"side": 12}, {"offset": -3}],
    ),
    "c8b12f3fa3b53b0f91d7fedecf9e69fdf440f4fee97b3501c1f18e843d925443": (
        cavity,
        [{"size4": 0.25}, {"size5": 0.08}],
    ),
}


def evidence(row, root):
    digest = row["sha256"]
    if digest not in CASES:
        return {}
    make, edits = CASES[digest]
    folder = Path(root).resolve() / "community-references"
    folder.mkdir(exist_ok=True, parents=True)
    refs = []
    for i, patch in enumerate([{}, *edits]):
        path = folder / f"{digest}-{i}.brep"
        make(patch).exportBrep(str(path))
        refs.append(str(path))
    return dict(
        reference=refs[0],
        edits=[dict(set=p, reference=r) for p, r in zip(edits, refs[1:], strict=True)],
    )
