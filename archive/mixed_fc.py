"""Write the verified mixed recipe as native FreeCAD objects."""

import FreeCAD as App
import Sketcher
from . import fc_planes_fc, mixed

V = App.Vector


def create(doc, node, params, scalar):
    def feature(kind):
        return doc.addObject("Part::" + kind, "Mixed" + kind)

    def placement(s):
        return App.Placement(V(*s["origin"]), App.Rotation(*s["q"]))

    finishes = []
    objects = {}
    for s in node["steps"]:
        k = s["kind"]
        args = [objects[n] for n in s["inputs"]]
        if k == "body":
            obj = args[0]
        elif k in ("bevel", "round"):
            doc.recompute()
            indices = fc_planes_fc.finish_indices(args[0].Shape, s["edges"])
            obj = feature("Fillet" if k == "round" else "Chamfer")
            obj.Base = args[0]
            obj.Edges = [(i + 1, s["size"], s["size"]) for i in indices]
            finishes.append((obj, s))
        elif k == "mirror":
            obj = feature("Mirroring")
            obj.Source = args[0]
            obj.Base = V(*s["origin"])
            obj.Normal = V(*s["axis"])
        elif k == "compound":
            obj = feature("Compound")
            obj.Links = args
        elif k == "fuse":
            obj = feature("MultiFuse")
            obj.Shapes = args
            obj.Refine = True
        elif k == "cut":
            obj = feature("Cut")
            obj.Base, obj.Tool = args
            obj.Refine = True
        elif k in ("box", "cylinder"):
            obj = feature(k.title())
            obj.Placement = placement(s)
            for key, value in zip(mixed.PRIMITIVES["Part::" + k.title()], s["dims"], strict=True):
                obj.setExpression(key, scalar(value, params)[0])
        else:
            if k == "pad":
                obj = fc_planes_fc.create(doc, mixed.tool(s), params, scalar)
            else:
                sk = doc.addObject("Sketcher::SketchObject", "RadialProfile")
                for curve in fc_planes_fc.curves(s["curves"]):
                    idx = sk.addGeometry(curve, False)
                    sk.addConstraint(Sketcher.Constraint("Block", idx))
                sk.Placement = placement(s)
                sk.Visibility = False
                obj = feature("Revolution")
                obj.Source = sk
                obj.Axis = V(*s["axis"])
                obj.Base = V(*s["center"])
                obj.Angle = 360
                obj.Solid = True
                obj.FaceMakerClass = "Part::FaceMakerBullseye"
            if args:
                cutter = obj
                cutter.Visibility = False
                obj = feature("Cut" if s["subtract"] else "Fuse")
                obj.Base = args[0]
                obj.Tool = cutter
                obj.Refine = True
        for a in args:
            a.Visibility = False
        obj.Label = s["name"] + " (reconstructed)"
        objects[s["name"]] = obj
    if finishes:
        fc_planes_fc.settle_finishes(doc, finishes)
    return obj
