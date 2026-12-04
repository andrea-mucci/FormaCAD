"""Native, expression-driven Sketcher profiles and checked PartDesign dress-ups."""

import math

import FreeCAD as App
import Part
import Sketcher

V = App.Vector
C = Sketcher.Constraint
PROFILE = {"extrude", "revolve"}
FINISH = {"fillet": "Radius", "chamfer": "Size", "inner_chamfer": "Size"}


def near(a, b):
    if not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-9):
        raise ValueError(f"native curve dimension mismatch {a} vs {b}")


def vector(point, params, scalar):
    return V(*(scalar(x, params)[1] for x in point), 0)


def constrain(sk, i, pos, point, params, scalar):
    for axis, value in zip("XY", point):
        expr, nominal = scalar(value, params)
        idx = sk.addConstraint(C("Distance" + axis, i, pos, nominal))
        sk.setExpression(f"Constraints[{idx}]", expr)


def sketch(doc, n, params, scalar):
    sk = doc.addObject("Sketcher::SketchObject", "Profile")
    if n.get("plane") == "XZ":
        sk.Placement = App.Placement(V(), App.Rotation(V(1, 0, 0), 90))
    for loop in n["loops"]:
        previous = loop[0]
        for end in loop[1:]:
            a = vector(previous, params, scalar)
            b = vector(end[-2:], params, scalar)
            if len(end) == 4:
                mid = vector(end[:2], params, scalar)
                i = sk.addGeometry(Part.Arc(a, mid, b), False)
                # Sketcher numbers arc endpoints in counterclockwise order.
                start = 1 if (sk.getPoint(i, 1) - a).Length < (sk.getPoint(i, 2) - a).Length else 2
                m = sk.addGeometry(Part.Point(mid), True)
                constrain(sk, m, 1, end[:2], params, scalar)
                sk.addConstraint(C("PointOnObject", m, 1, i))
            else:
                i = sk.addGeometry(Part.LineSegment(a, b), False)
                start = 1
            constrain(sk, i, start, previous, params, scalar)
            constrain(sk, i, 3 - start, end[-2:], params, scalar)
            previous = end[-2:]
    doc.recompute()
    sk.Visibility = False
    return sk


def top_face(shape):
    z = max(f.CenterOfMass.z for f in shape.Faces)
    (index,) = [i for i, f in enumerate(shape.Faces, 1) if abs(f.CenterOfMass.z - z) <= 1e-7]
    if not isinstance(shape.Faces[index - 1].Surface, Part.Plane):
        raise ValueError("expected planar top")
    return index


def selected(shape, selector):
    edges = shape.Edges
    if selector == "inner_rim":
        face = shape.Faces[top_face(shape) - 1]
        (rim,) = [w for w in face.Wires if not w.isSame(face.OuterWire)]
        matches = [i for i, e in enumerate(edges) if any(e.isSame(x) for x in rim.Edges)]
    elif selector in (">Z", "<Z"):
        z = (max if selector == ">Z" else min)(e.CenterOfMass.z for e in edges)
        matches = [i for i, e in enumerate(edges) if abs(e.CenterOfMass.z - z) <= 1e-7]
    elif selector == "|Z":
        matches = [
            i
            for i, e in enumerate(edges)
            if isinstance(e.Curve, Part.Line) and abs(abs(e.Curve.Direction.z) - 1) < 1e-10
        ]
    elif selector == "all":
        matches = list(range(len(edges)))
    else:
        raise ValueError("unsupported native finish selector")
    if not matches:
        raise ValueError("empty native edge selection")
    return [f"Edge{i + 1}" for i in matches]


CONE = {"Radius1": "lower", "Radius2": "upper", "Height": "h", "Placement.Base.z": "z"}


def create(doc, n, params, names, scalar):
    if n["op"] == "frustum":
        obj = doc.addObject("Part::Cone", "Frustum")
        for prop, key in CONE.items():
            obj.setExpression(prop, scalar(n[key], params)[0])
        doc.recompute()
        return obj
    op = n["op"]
    if op == "shell_top":
        doc.recompute()
        source = doc.getObject(names[n["a"]])
        obj = doc.addObject("Part::Thickness", "Hollow")
        obj.Faces = (source, [f"Face{top_face(source.Shape)}"])
        obj.setExpression("Value", scalar(n["size"], params)[0])
        source.Visibility = False
        doc.recompute()
        return obj
    if op in FINISH:
        doc.recompute()
        body = doc.addObject("PartDesign::Body", "FinishBody")
        source = doc.getObject(names[n["a"]])
        body.BaseFeature = source
        # FeatureBase consumes local geometry. Keep the source frame live across edits.
        body.setExpression("Placement", source.Name + ".Placement")
        source.Visibility = False
        doc.recompute()
        base = body.Group[0]
        obj = body.newObject(
            "PartDesign::" + ("Chamfer" if op == "inner_chamfer" else op.title()),
            "Finish" if op == "inner_chamfer" else op.title(),
        )
        obj.Base = (
            base,
            selected(base.Shape, "inner_rim" if op == "inner_chamfer" else n["selector"]),
        )
        obj.setExpression(FINISH[op], scalar(n["size"], params)[0])
        base.Visibility = False
        body.Tip = obj
        body.Visibility = False
        doc.recompute()
        return body
    sk = sketch(doc, n, params, scalar)
    if op == "extrude":
        obj = doc.addObject("Part::Extrusion", "Extrusion")
        obj.Base = sk
        obj.DirMode = "Custom"
        obj.Dir = V(0, 0, 1)
        obj.setExpression("LengthFwd", scalar(n["h"], params)[0])
    else:
        obj = doc.addObject("Part::Revolution", "Revolution")
        obj.Source = sk
        obj.Axis = V(0, 0, 1) if n["plane"] == "XZ" else V(0, 1, 0)
        obj.setExpression(
            "Angle", scalar(n["angle"], params)[0].removesuffix(" * 1 mm") + " * 1 deg"
        )
    obj.Solid = True
    obj.FaceMakerClass = "Part::FaceMakerBullseye"
    for axis in "xyz":
        if axis in n:
            obj.setExpression("Placement.Base." + axis, scalar(n[axis], params)[0])
    doc.recompute()
    return obj


def verify(obj, n, params, scalar):
    op = n["op"]
    if obj.Shape.isNull() or not obj.Shape.isValid() or len(obj.Shape.Solids) != 1:
        raise ValueError(f"invalid native {op}")
    if op == "frustum":
        for prop, key in CONE.items():
            value = obj.Placement.Base.z if key == "z" else getattr(obj, prop).Value
            near(value, scalar(n[key], params)[1])
        return
    if op == "shell_top":
        source, faces = obj.Faces
        if list(faces) != [f"Face{top_face(source.Shape)}"]:
            raise ValueError("stale shell face")
        near(obj.Value.Value, scalar(n["size"], params)[1])
        return
    if op in FINISH:
        finish = obj.Tip
        base, edges = finish.Base
        if set(edges) != set(
            selected(base.Shape, "inner_rim" if op == "inner_chamfer" else n["selector"])
        ):
            raise ValueError("finish selection changed on edit")
        near(getattr(finish, FINISH[op]).Value, scalar(n["size"], params)[1])
        return
    if op == "extrude":
        sk = obj.Base
        near(obj.LengthFwd.Value, scalar(n["h"], params)[1])
    else:
        sk = obj.Source
        near(float(obj.Angle), scalar(n["angle"], params)[1])
    for axis in "xyz":
        if axis in n:
            near(getattr(obj.Placement.Base, axis), scalar(n[axis], params)[1])
    if not sk.FullyConstrained or sk.solve() != 0:
        raise ValueError(f"unsolved profile {sk.Name}")
    i = 0
    for loop in n["loops"]:
        previous = loop[0]
        for end in loop[1:]:
            geo = sk.Geometry[i]
            near((geo.StartPoint - vector(previous, params, scalar)).Length, 0)
            near((geo.EndPoint - vector(end[-2:], params, scalar)).Length, 0)
            if len(end) == 4:
                mid = vector(end[:2], params, scalar)
                near(geo.toShape().distToShape(Part.Vertex(mid))[0], 0)
                i += 1
            i += 1
            previous = end[-2:]
