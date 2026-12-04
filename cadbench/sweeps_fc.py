"""FreeCAD Part sweeps with expression-driven planar sections and path sketches."""

import FreeCAD as App
import Part
import Sketcher
from cadbench.curve_writer import constrain, vector
from cadbench.sweeps import resolve, driven_path

V = App.Vector


def sketch(doc, name, plane):
    sk = doc.addObject("Sketcher::SketchObject", name)
    rotations = {
        "XY": App.Rotation(),
        "XZ": App.Rotation(V(1, 0, 0), 90),
        "YZ": App.Rotation(V(1, 1, 1), 120),
    }
    sk.Placement = App.Placement(V(), rotations[plane])
    sk.Visibility = False
    return sk


def segments(sk, pts, params, scalar):
    prev = pts[0]
    for pt in pts[1:]:
        a = vector(prev, params, scalar)
        b = vector(pt[-2:], params, scalar)
        start = 1
        if len(pt) == 4:
            m = vector(pt[:2], params, scalar)
            i = sk.addGeometry(Part.Arc(a, m, b), False)
            start = 1 if (sk.getPoint(i, 1) - a).Length < (sk.getPoint(i, 2) - a).Length else 2
            j = sk.addGeometry(Part.Point(m), True)
            constrain(sk, j, 1, pt[:2], params, scalar)
            sk.addConstraint(Sketcher.Constraint("PointOnObject", j, 1, i))
        else:
            i = sk.addGeometry(Part.LineSegment(a, b), False)
        constrain(sk, i, start, prev, params, scalar)
        constrain(sk, i, 3 - start, pt[-2:], params, scalar)
        prev = pt[-2:]


def create(doc, node, params, scalar):
    values = resolve(node, params)
    if node["spine"]["spline"] and driven_path(node["spine"]):
        import Draft

        path = Draft.make_bspline([V(x, 0, z) for x, z in values["spine"]["points"]], closed=False)
        path.Parameterization = 1
        vectors = [
            f"vector({scalar(x, params)[0]};0 mm;{scalar(z, params)[0]})"
            for x, z in node["spine"]["points"]
        ]
        path.setExpression("Points", "list(" + ";".join(vectors) + ")")
        path.Visibility = False
    elif node["spine"]["spline"]:
        spline = Part.BSplineCurve()
        spline.interpolate([V(x, 0, z) for x, z in values["spine"]["points"]])
        path = doc.addObject("Part::Feature", "FixedSpline")
        path.Shape = spline.toShape()
        path.Visibility = False
    else:
        path = sketch(doc, "Spine", "XZ")
        segments(path, node["spine"]["points"], params, scalar)
    profiles = []
    for p in node["profiles"]:
        sk = sketch(doc, "Section", node["plane"])
        axis = {"XY": "z", "XZ": "y", "YZ": "x"}[node["plane"]]
        off = p["offset"]
        if node["plane"] == "XZ":
            off = f"-({off})"
        sk.setExpression("Placement.Base." + axis, scalar(off, params)[0])
        for axis, coord in zip({"XY": "xy", "XZ": "xz", "YZ": "yz"}[node["plane"]], p["center"]):
            sk.setExpression("Placement.Base." + axis, scalar(coord, params)[0])
        if p["kind"] == "circle":
            expr, r = scalar(p["dims"][0], params)
            i = sk.addGeometry(Part.Circle(V(), V(0, 0, 1), r), False)
            sk.addConstraint(Sketcher.Constraint("Coincident", i, 3, -1, 1))
            j = sk.addConstraint(Sketcher.Constraint("Radius", i, r))
            sk.setExpression(f"Constraints[{j}]", expr)
        else:
            w, h = [f"({v})/2" for v in p["dims"]]
            pts = [["-" + w, "-" + h], [w, "-" + h], [w, h], ["-" + w, h]]
            segments(sk, pts + [pts[0]], params, scalar)
        profiles.append(sk)
    doc.recompute()
    obj = doc.addObject("Part::Sweep", "Sweep")
    obj.Spine = (path, [])
    obj.Sections = profiles
    obj.Frenet = node["frenet"]
    obj.Transition = "Right corner"
    obj.Solid = True
    obj.Linearize = False
    doc.recompute()
    return obj


def verify(doc, node, values, scalar):
    numeric = resolve(node, values)
    if node["spine"]["spline"] and driven_path(node["spine"]):
        path = doc.Sweep.Spine[0]
        for point, (x, z) in zip(path.Points, numeric["spine"]["points"], strict=True):
            if (point - V(x, 0, z)).Length > 1e-7:
                raise ValueError("stale spline path coordinate")
    if any(not o.FullyConstrained for o in doc.Objects if o.TypeId == "Sketcher::SketchObject"):
        raise ValueError("underconstrained sweep sketch")
