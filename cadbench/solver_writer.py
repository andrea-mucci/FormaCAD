"""Rebuild supported native sketch constraints, including construction geometry."""

import math

import FreeCAD as App
import Part
import Sketcher

from cadbench.solver_schema import DIMENSIONS, validate
from cadbench.turning import chains, require

V = App.Vector
TYPES = {
    1: "Coincident",
    2: "Horizontal",
    3: "Vertical",
    4: "Parallel",
    5: "Tangent",
    6: "Distance",
    7: "DistanceX",
    8: "DistanceY",
    9: "Angle",
    10: "Perpendicular",
    11: "Radius",
    12: "Equal",
    13: "PointOnObject",
    14: "Symmetric",
    18: "Diameter",
}


def geometry(item):
    v = {k: float(x) for k, x in item["values"].items()}
    require(all(math.isfinite(x) for x in v.values()), "nonfinite geometry")

    def point(prefix):
        require(abs(v[prefix + "Z"]) < 1e-7, "nonplanar sketch")
        return V(v[prefix + "X"], v[prefix + "Y"], 0)

    if item["kind"] == "GeomPoint":
        return Part.Point(point(""))
    if item["kind"] == "LineSegment":
        return Part.LineSegment(point("Start"), point("End"))
    require(item["kind"] == "ArcOfCircle", "unknown curve")
    require(
        abs(v["NormalZ"] - 1) < 1e-7 and abs(v["NormalX"]) + abs(v["NormalY"]) < 1e-7,
        "unsupported arc direction",
    )
    circle = Part.Circle(point("Center"), V(0, 0, 1), v["Radius"])
    return Part.ArcOfCircle(circle, v["StartAngle"] + v["AngleXU"], v["EndAngle"] + v["AngleXU"])


def constraint(item):
    # The constructor omits unused references and whole-geometry point slots.
    kind = int(item["Type"])
    args = []
    for k in ("First", "Second", "Third"):
        i, pos = int(item[k]), int(item[k + "Pos"])
        if i != -2000:
            args.append(i)
            if pos:
                args.append(pos)
    if kind in DIMENSIONS:
        args.append(float(item["Value"]))
    return Sketcher.Constraint(TYPES[kind], *args)


def create(doc, node, params):
    validate(node, params)
    s = node["solver"]
    sk = doc.addObject("Sketcher::SketchObject", "Profile")
    if node["op"] == "revolve":
        sk.Placement = App.Placement(V(), App.Rotation(V(1, 0, 0), 90))
    for item in s["geometry"]:
        sk.addGeometry(geometry(item), item["construction"])
    constraints = [constraint(c) for c in s["constraints"]]
    sk.addConstraint(constraints)
    for i, c in enumerate(s["constraints"]):
        if c.get("Name"):
            sk.renameConstraint(i, c["Name"])
    for k, expr in s["bindings"].items():
        sk.setExpression(f"Constraints[{k}]", expr)
    doc.recompute()
    sk.Visibility = False
    if node["op"] == "revolve":
        obj = doc.addObject("Part::Revolution", "Revolution")
        obj.Source = sk
        obj.Axis = V(0, 0, -1 if s.get("source_reversed") else 1)
        obj.Angle = float(node["angle"])
    else:
        require(node["op"] == "extrude" and node["h"] == "Pad_Length", "unsupported source feature")
        obj = doc.addObject("Part::Extrusion", "Extrusion")
        obj.Base = sk
        obj.DirMode = "Custom"
        obj.Dir = V(0, 0, 1)
        obj.setExpression("LengthFwd", "Dimensions.Param_Pad_Length * 1 mm")
    obj.Solid = True
    obj.FaceMakerClass = "Part::FaceMakerBullseye"
    doc.recompute()
    verify(doc, node)
    return obj


def verify(doc, node):
    sk = doc.Profile
    source = node["solver"]["constraints"]
    require(sk.ConstraintCount == len(source), "constraint count changed")
    for c, expected in zip(sk.Constraints, source):
        require(
            c.Type == TYPES[int(expected["Type"])] and c.Driving and c.IsActive,
            "changed or inactive sketch constraint",
        )
        for key in ("First", "FirstPos", "Second", "SecondPos", "Third", "ThirdPos"):
            require(getattr(c, key) == int(expected[key]), "changed sketch constraint reference")
    require(
        len(sk.ExpressionEngine) == len(node["solver"]["bindings"]), "missing driving expression"
    )
    require(sk.solve() == 0 and sk.FullyConstrained and sk.isValid(), "unsolved source sketch")


def solved_loops(doc):
    sk = doc.Profile
    require(sk.solve() == 0 and sk.FullyConstrained and sk.isValid(), "unsolved source sketch")

    def xy(v):
        return tuple(0.0 if abs(x) < 1e-11 else x for x in (v.x, v.y))

    edges = []
    collapsed = []
    for i, g in enumerate(sk.Geometry):
        if sk.getConstruction(i):
            continue
        if isinstance(g, Part.ArcOfCircle):
            mid = xy(g.value((g.FirstParameter + g.LastParameter) / 2))
        else:
            require(isinstance(g, Part.LineSegment), "unexpected solved geometry")
            if (g.StartPoint - g.EndPoint).Length < 1e-10:
                collapsed.append(xy(g.StartPoint))
                continue
            mid = ()
        edges.append((xy(g.StartPoint), mid, xy(g.EndPoint)))
    require(
        all(any(math.dist(p, q) < 1e-7 for a, _, b in edges for q in (a, b)) for p in collapsed),
        "isolated collapsed edge",
    )
    return chains(edges)
