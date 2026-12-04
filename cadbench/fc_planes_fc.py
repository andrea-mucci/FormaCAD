"""Native editable extrusions on reconstructed saved sketch frames."""

import math
import FreeCAD as App
import Part
import Sketcher
from .fc_planes import normal, resolve

V = App.Vector


def curves(raw):
    for kind, *v in raw:
        if kind == "loop":
            start = V(*v[0], 0)
            for item in v[1:]:
                end = V(*item[-2:], 0)
                yield (
                    Part.LineSegment(start, end)
                    if len(item) == 2
                    else Part.Arc(start, V(*item[:2], 0), end)
                )
                start = end
        elif kind == "circle":
            yield Part.Circle(V(*v[:2], 0), V(0, 0, 1), v[2])
        else:
            c = V(*v[:2], 0)
            u = V(math.cos(v[4]), math.sin(v[4]), 0)
            yield Part.Ellipse(c + u * v[2], c + V(-u.y, u.x, 0) * v[3], c)


def create(doc, node, params, scalar):
    if node.get("live"):
        from .live_fc import create as live_create

        return live_create(doc, node, params)
    numeric = resolve(node, params)

    def expr(v):
        return scalar(v, params)[0]

    # Keep the through-all distance conservative as dimensions change.
    from .fc_planes import extent

    fixed = extent(
        [
            dict(s, shift=0, length=None) if s["kind"] != "sphere" else dict(s, radius=0)
            for s in numeric["steps"]
        ]
    )
    terms = {
        expr(s[k])
        for s in node["steps"]
        for k in ("length", "radius", "shift")
        if s.get(k) is not None
    }
    bound = "(" + repr(fixed) + " mm" + "".join(f" + 4 * abs({v})" for v in sorted(terms)) + ")"
    result = None
    for s in node["steps"]:
        if s["kind"] in ("round", "bevel"):
            from .legacy import match_edges

            def bounds(shape):
                b = shape.optimalBoundingBox(False)
                return [b.XMin, b.YMin, b.ZMin, b.XMax, b.YMax, b.ZMax]

            doc.recompute()
            indices = match_edges(s["edges"], bounds(result.Shape), map(bounds, result.Shape.Edges))
            feature = doc.addObject(
                "Part::Fillet" if s["kind"] == "round" else "Part::Chamfer", "Finish"
            )
            feature.Base = result
            feature.Edges = [(i + 1, s["size"], s["size"]) for i in indices]
            result.Visibility = False
            result = feature
            continue
        if s["kind"] == "sphere":
            result = doc.addObject("Part::Sphere", "Sphere")
            result.setExpression("Radius", expr(s["radius"]))
            continue
        sketch = doc.addObject("Sketcher::SketchObject", "Profile")
        sketch.Label = s["sketch"] + " (saved profile)"
        for g in curves(s["curves"]):
            i = sketch.addGeometry(g, False)
            sketch.addConstraint(Sketcher.Constraint("Block", i))
        sketch.Placement = App.Placement(V(*s["origin"]), App.Rotation(*s["q"]))
        axis = normal(s["q"])
        for k, a, b in zip("xyz", s["origin"], axis):
            if abs(b) > 1e-14:
                sketch.setExpression(
                    "Placement.Base." + k, f"({a!r} mm + ({b!r}) * ({expr(s['shift'])}))"
                )
        sketch.Visibility = False
        tool = doc.addObject("Part::Extrusion", "Extrusion")
        tool.Base = sketch
        tool.DirMode = "Custom"
        tool.Dir = V(*axis) * (1 if s["mid"] else s["sign"])
        length = bound if s["length"] is None else expr(s["length"])
        tool.setExpression("LengthFwd", length + "/2" if s["mid"] else length)
        if s["mid"]:
            tool.setExpression("LengthRev", length + "/2")
        tool.Solid = True
        tool.FaceMakerClass = "Part::FaceMakerBullseye"
        if result is None:
            result = tool
        else:
            combined = doc.addObject("Part::Cut" if s["kind"] == "cut" else "Part::Fuse", "Feature")
            combined.Base = result
            combined.Tool = tool
            combined.Refine = True
            result.Visibility = False
            tool.Visibility = False
            result = combined
    return result
