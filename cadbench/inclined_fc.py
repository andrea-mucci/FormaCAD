"""Drive each cutter placement from the top face and a local rotation."""

import math
from .inclined import FIELDS, resolve, tools


def create(doc, node, params, scalar):
    dims = {k: scalar(node[k], params)[0] for k in FIELDS}
    w, d, h = (dims[k] for k in FIELDS[:3])
    result = doc.addObject("Part::Box", "Stock")
    for dim, prop, axis in zip((w, d, h), ("Length", "Width", "Height"), "xyz"):
        result.setExpression(prop, dim)
        result.setExpression("Placement.Base." + axis, f"-({dim}) / 2")
    angle = f"(({dims['tilt']}) / 1 mm * 1 deg)"
    c, s = f"cos({angle})", f"sin({angle})"
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = f"({i} * ({dims['pitch_x']}) / 2)", f"({j} * ({dims['pitch_y']}) / 2)"
        if node["axis"] == 0:
            delta, axis = (x, f"{y} * {c}", f"{y} * {s}"), "1;0;0"
        else:
            delta, axis = (f"{x} * {c}", y, f"-{x} * {s}"), "0;1;0"
        base = ";".join(
            f"(({a}) + ({b})) / 1 mm"
            for a, b in zip((dims["dx"], dims["dy"], f"({dims['dz']}) + ({h}) / 2"), delta)
        )
        tool = doc.addObject("Part::Cylinder", "InclinedHole")
        tool.setExpression("Radius", f"({dims['diameter']}) / 2")
        tool.setExpression(
            "Height", "sqrt(" + " + ".join(f"({v}) * ({v})" for v in (w, d, h)) + ")"
        )
        tool.setExpression(
            "Placement", f"placement(vector({base}); rotation(vector({axis}); {angle} + 180 deg))"
        )
        cut = doc.addObject("Part::Cut", "Cut")
        cut.Base = result
        cut.Tool = tool
        tool.Visibility = result.Visibility = False
        result = cut
    return result


def verify(doc, node, values, scalar):
    cutters = [o for o in doc.Objects if o.TypeId == "Part::Cylinder"]
    import FreeCAD as App

    for obj, (base, direction, r, length) in zip(
        cutters, tools(resolve(node, values)), strict=True
    ):
        actual = obj.Placement.Rotation.multVec(App.Vector(0, 0, 1))
        if any(
            not math.isclose(a, b, abs_tol=1e-7)
            for a, b in zip(
                (*obj.Placement.Base, *actual, obj.Radius.Value, obj.Height.Value),
                (*base, *direction, r, length),
            )
        ):
            raise ValueError("inclined hole placement or dimension changed unexpectedly")
