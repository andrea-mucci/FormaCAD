"""Measure placed solids, never infer clearance from declared mates."""

from itertools import combinations
from math import isfinite


def overlap(a, b):
    if not a.isValid() or not b.isValid():
        raise ValueError("invalid interference argument")
    x, y = a.BoundingBox(), b.BoundingBox()
    if any(
        getattr(x, k + "max") <= getattr(y, k + "min")
        or getattr(y, k + "max") <= getattr(x, k + "min")
        for k in "xyz"
    ):
        return 0.0
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopTools import TopTools_ListOfShape

    op = BRepAlgoAPI_Common()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(a.wrapped)
    tools.Append(b.wrapped)
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetRunParallel(False)
    op.SetNonDestructive(True)
    op.Build()
    if not op.IsDone():
        raise ValueError("inconclusive boolean")
    common = cq.Shape.cast(op.Shape())
    if common.isNull() or not common.isValid():
        raise ValueError("inconclusive boolean")
    volume = sum(abs(s.Volume()) for s in common.Solids())
    if not isfinite(volume):
        raise ValueError("nonfinite common volume")
    return volume


def interference(shapes):
    return sum(
        overlap(a, b)
        for a, b in combinations([s for shape in shapes.values() for s in shape.Solids()], 2)
    )
