"""Native interpolation and loft features using only stock FreeCAD workbenches."""

import math
import FreeCAD as App
import Part
import PartDesign  # noqa: F401

from .sections import resolve, require


def create(doc, node, params, scalar):
    n = resolve(node, params)

    def expr(v):
        return scalar(v, params)[0]

    def vectors(points):
        return "list(" + ";".join(f"vector({expr(x)};{expr(y)};0 mm)" for x, y in points) + ")"

    def add(kind, name):
        obj = doc.addObject(kind, name)
        obj.Visibility = False
        return obj

    if n["kind"] == "spline":
        import Draft

        pts = [n["before"][-1], *n["points"]]
        curve = Draft.make_bspline([App.Vector(x, y, 0) for x, y in pts], closed=False)
        curve.Visibility = False
        curve.Parameterization = 1
        curve.setExpression("Points", vectors([node["before"][-1], *node["points"]]))
        lines = add("Part::Polygon", "Lines")
        lines.Close = False
        lines.setExpression("Nodes", vectors([node["points"][-1], *node["after"], *node["before"]]))
        doc.recompute()
        face = add("PartDesign::SubShapeBinder", "Profile")
        face.Support = [(lines, [""]), (curve, [""])]
        face.MakeFace = True
        face.Fuse = False
        doc.recompute()
        obj = add("Part::Extrusion", "Extrusion")
        obj.Base = face
        obj.DirMode = "Custom"
        obj.Dir = App.Vector(0, 0, 1)
        obj.Solid = True
        obj.setExpression("LengthFwd", expr(node["height"]))
    else:
        stock = node["stock"]
        z = "0"
        if stock:
            base = add("Part::Box", "Stock")
            for axis, prop, v in zip("xyz", ["Length", "Width", "Height"], stock):
                base.setExpression(prop, expr(v))
                base.setExpression("Placement.Base." + axis, expr(f"-({v})/2"))
            z = f"({stock[2]})/2"
        profiles = []
        for section in node["profiles"]:
            z += f"+({section['offset']})"
            if section["shape"] == "circle":
                p = add("Part::Circle", "RoundSection")
                p.setExpression("Radius", expr(section["sizes"][0]))
            else:
                x, y = section["sizes"]
                p = add("Part::Polygon", "RectSection")
                p.Close = True
                p.setExpression(
                    "Nodes",
                    vectors(
                        [
                            (f"{a}*({x})/2", f"{b}*({y})/2")
                            for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
                        ]
                    ),
                )
            p.setExpression("Placement.Base.z", expr(z))
            profiles.append(p)
        doc.recompute()
        obj = add("Part::Loft", "Loft")
        obj.Sections = profiles
        obj.Solid = True
        obj.Ruled = node["ruled"]
        obj.Linearize = False
        if stock:
            fuse = add("Part::Fuse", "Joined")
            fuse.Base = base
            fuse.Tool = obj
            fuse.Refine = True
            obj = fuse
    obj.Visibility = True
    doc.recompute()
    return obj


def verify(doc, node, values, scalar):
    n = resolve(node, values)

    def near(a, b):
        require(math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-9), "stale section dimension")

    if n["kind"] == "spline":
        near(doc.Extrusion.LengthFwd.Value, n["height"])
        require(len(doc.Profile.Shape.Faces) == 1, "expected one connected face")
        (curve,) = [obj for obj, _ in doc.Profile.Support if "Points" in obj.PropertiesList]
        pts = [n["before"][-1], *n["points"]]
        require(len(curve.Points) == len(pts), "interpolation point count changed")
        for (x, y), v in zip(pts, curve.Points):
            near(v.x, x)
            near(v.y, y)
            near(curve.Shape.distToShape(Part.Vertex(v))[0], 0)
    else:
        z = n["stock"][2] / 2 if n["stock"] else 0
        for p, section in zip(doc.Loft.Sections, n["profiles"], strict=True):
            z += section["offset"]
            near(p.Placement.Base.z, z)
            if section["shape"] == "circle":
                near(p.Radius.Value, section["sizes"][0])
            else:
                near(p.Shape.BoundBox.XLength, section["sizes"][0])
                near(p.Shape.BoundBox.YLength, section["sizes"][1])
