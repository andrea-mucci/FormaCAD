"""Catalogue interfaces and simplified internal geometry, unsuitable for manufacture.

6002 bore, OD and width
https://www.skf.com/ph/products/rolling-bearings/ball-bearings/deep-groove-ball-bearings/productid-6002
NSK 6002 ball count and diameter. Raceway geometry is illustrative.
https://www.oss.nsk.com/jp/products/bearings/ball-bearings/deep-groove-ball-bearings/single-row-deep-groove-ball-bearings/6002cmp5-apn.html
DIN 6885A nominal sections
https://www.inoxmare.com/media/wysiwyg/schede_tecniche/6885.pdf
ISO 4762 socket cap dimensions (commercial DIN 912 equivalents)
https://www.wasishop.de/pdf_datenblatt/din912_en.pdf
https://www.accu.co.uk/api/product-datasheet?id=2874
"""

from math import cos, sin, sqrt, tau

import cadquery as cq


def boolean(left, right, mode):
    """Serial, non-destructive OCCT operations shared across all parts."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape

    op = dict(cut=BRepAlgoAPI_Cut, add=BRepAlgoAPI_Fuse, intersect=BRepAlgoAPI_Common)[mode]()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(left.wrapped)
    tools.Append(right.wrapped)
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetRunParallel(False)
    op.SetNonDestructive(True)
    op.Build()
    if not op.IsDone():
        raise ValueError("incomplete Boolean")
    return cq.Shape.cast(op.Shape()).clean()


def _bearing():
    """6002 envelope. Illustrative separate grooved races and rolling elements, no cage."""
    pitch, mid = 11.75, 4.5
    groove = cq.Solid.makeTorus(pitch, 2.45, (0, 0, mid))
    bodies = []
    for r, R in [(7.5, 10.25), (13.25, 16)]:
        rim = boolean(cq.Solid.makeCylinder(R, 9), cq.Solid.makeCylinder(r, 9), "cut")
        bodies.append(boolean(rim, groove, "cut"))
    for i in range(9):
        a = i * tau / 9
        pos = (pitch * cos(a), pitch * sin(a), mid)
        bodies.append(cq.Solid.makeSphere(4.762 / 2, pos, angleDegrees1=-90))
    return cq.Compound.makeCompound(bodies)


# Major diameter, head OD, socket across flats, socket depth. Head height = d.
SOCKETS = {
    "M3": (3, 5.5, 2.5, 1.3),
    "M4": (4, 7, 3, 2),
    "M5": (5, 8.5, 4, 2.5),
    "M6": (6, 10, 5, 3),
    "M8": (8, 13, 6, 4),
}
KEYS = {2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 8: 7, 10: 8}


def _screw(size, length):
    """Socket cap, shank at nominal major diameter. No modeled threads."""
    d, outer, flats, depth = SOCKETS[size]
    shank = cq.Solid.makeCylinder(d / 2, length)
    head = cq.Solid.makeCylinder(outer / 2, d, (0, 0, length))
    cut = cq.Workplane("XY", origin=(0, 0, length + d - depth)).polygon(6, 2 * flats / sqrt(3))
    return boolean(
        boolean(head, shank, "add"), cq.Solid.extrudeLinear(cut.val(), [], (0, 0, depth + 1)), "cut"
    )


def standard(f, length):
    kind = f["kind"]
    if kind == "bearing" and f["size"] == "6002":
        return _bearing()
    if kind == "screw" and f["size"] in SOCKETS:
        return _screw(f["size"], length(f["length"]))
    if kind == "key":
        w, h, size = (length(f[k]) for k in ("width", "height", "length"))
        if KEYS.get(w) == h and size > w:
            # DIN form A. The long direction follows the shaft axis Z.
            base = cq.Workplane("XZ", origin=(0, h / 2, size / 2)).slot2D(size, w, 90)
            return cq.Solid.extrudeLinear(base.val(), [], (0, -h, 0))
    raise ValueError("choose an available bearing, socket screw or parallel key section")
