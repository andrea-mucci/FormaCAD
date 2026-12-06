"""Native PartDesign output for a linear chain of additive and subtractive prisms."""

import math
import FreeCAD as App
import Part
import Sketcher


def sequence(job):
    nodes = {n["id"]: n for n in job["nodes"]}
    current = nodes[job["final"]]
    stack = []
    visited = set()
    while current["op"] in ("cut", "union"):
        if current["id"] in visited:
            raise ValueError("cyclic history")
        visited.add(current["id"])
        tool = nodes[current["b"]]
        if tool["op"] not in ("box", "cylinder"):
            raise ValueError("PartDesign needs a linear chain with primitive right operands")
        stack.append((current["id"], tool, current["op"] == "cut"))
        current = nodes[current["a"]]
    if current["op"] not in ("box", "cylinder"):
        raise ValueError("unsupported PartDesign base")
    return [(current["id"], current, False), *reversed(stack)]


def draw(sk, n, params, scalar):
    V = App.Vector
    C = Sketcher.Constraint

    def drive(name, kind, index, field):
        expr, value = scalar(n[field], params)
        idx = sk.addConstraint(C(kind, index, value))
        sk.renameConstraint(idx, name)
        sk.setExpression("Constraints." + name, expr)

    if n["op"] == "box":
        w, h = (scalar(n[k], params)[1] for k in "wd")
        points = [V(0, 0, 0), V(w, 0, 0), V(w, h, 0), V(0, h, 0)]
        sk.addGeometry(
            [Part.LineSegment(p, points[(i + 1) % 4]) for i, p in enumerate(points)], False
        )
        sk.addConstraint([C("Coincident", i, 2, (i + 1) % 4, 1) for i in range(4)])
        sk.addConstraint([C("Vertical" if i % 2 else "Horizontal", i) for i in range(4)])
        sk.addConstraint(C("Coincident", 0, 1, -1, 1))
        drive("SpanX", "Distance", 0, "w")
        drive("SpanY", "Distance", 1, "d")
    else:
        sk.addGeometry(Part.Circle(V(), V(0, 0, 1), scalar(n["r"], params)[1]), False)
        sk.addConstraint(C("Coincident", 0, 3, -1, 1))
        drive("BoreRadius", "Radius", 0, "r")


def location(n, cut):
    return (n["x"], n["y"], f"({n['z']})+({n['h']})" if cut else n["z"])


def compile_body(doc, job, scalar):
    body = doc.addObject("PartDesign::Body", "Body")
    params = job["parameters"]
    names = {}
    previous = None
    for key, n, cut in sequence(job):
        sk = body.newObject("Sketcher::SketchObject", "Sketch")
        draw(sk, n, params, scalar)
        for axis, value in zip("xyz", location(n, cut)):
            sk.setExpression("Placement.Base." + axis, scalar(value, params)[0])
        doc.recompute()
        kind = "Pocket" if cut else "Pad"
        feature = body.newObject("PartDesign::" + kind, kind)
        feature.Profile = sk
        feature.setExpression("Length", scalar(n["h"], params)[0])
        doc.recompute()
        sk.Visibility = False
        if previous is not None:
            previous.Visibility = False
        previous = feature
        names[key] = feature.Name
    body.Tip = previous
    previous.Visibility = True
    return names


def verify(doc, job, names, params, scalar):
    def near(actual, target):
        if not math.isclose(actual, target, abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError(f"driven sketch mismatch {actual} vs {target}")

    for key, n, cut in sequence(job):
        feature = doc.getObject(names[key])
        sk = feature.Profile[0]
        if not sk.FullyConstrained or sk.solve() != 0:
            raise ValueError(f"unsolved or underconstrained sketch {sk.Name}")
        near(feature.Length.Value, scalar(n["h"], params)[1])
        for actual, expected in zip(sk.Placement.Base, location(n, cut)):
            near(actual, scalar(expected, params)[1])
        if n["op"] == "box":
            near(sk.Geometry[0].EndPoint.x, scalar(n["w"], params)[1])
            near(sk.Geometry[1].EndPoint.y, scalar(n["d"], params)[1])
        else:
            near(sk.Geometry[0].Radius, scalar(n["r"], params)[1])
        if not feature.isValid() or len(feature.Shape.Solids) != 1 or not feature.Shape.isValid():
            raise ValueError(f"invalid PartDesign feature {feature.Name}")
    doc.recompute()
