"""Native scene writer. Only consumes the local compiler's intermediate files."""

import json
from pathlib import Path
import sys
import FreeCAD as App
import Part
import Sketcher  # noqa: F401
from rebuild_fc import compile_doc

V = App.Vector


def pose(xyz, q):
    return App.Placement(V(*xyz), App.Rotation(*q))


def primitives(doc, scene):
    p = scene["parameters"]
    d = doc.addObject("App::VarSet", "Sizes")
    for key, value in p.items():
        if key in ("Shift", "Cut"):
            continue
        d.addProperty("App::PropertyLength", "Dim_" + key)
        setattr(d, "Dim_" + key, value)

    def expr(obj, prop, text):
        import re

        obj.setExpression(prop, re.sub(r"\b[A-Z][a-z]*\b", lambda m: "Sizes.Dim_" + m[0], text))

    def box(pad, z, height):
        o = doc.addObject("Part::Box", "Stock")
        for prop, text in [
            ("Length", f"W+2*({pad})"),
            ("Width", f"D+2*({pad})"),
            ("Height", height),
            ("Placement.Base.x", f"-W/2-({pad})"),
            ("Placement.Base.y", f"-D/2-({pad})"),
            ("Placement.Base.z", z),
        ]:
            expr(o, prop, text)
        return o

    if scene["kind"] == "offset":
        block = box("0 mm", "-H/2", "H")
        disc = doc.addObject("Part::Cylinder", "Disc")
        disc.Placement = App.Placement(V(), App.Rotation(V(0, 1, 0), -90))
        expr(disc, "Radius", "R")
        expr(disc, "Height", "T")
        expr(disc, "Placement.Base.x", "-W/2-Gap")
        return [block, disc]
    # The native Part fillet stores edge radii numerically. Keep wall and
    # corner radii fixed, while length, width and both depths drive all tools.
    for key in ("R", "T", "Inset"):
        d.setEditorMode("Dim_" + key, 1)

    def rounded(pad, z, height, radius, end):
        base = box(pad, z, height)
        doc.recompute()
        edges = []
        for i, e in enumerate(base.Shape.Edges, 1):
            b = e.BoundBox
            if (
                b.ZLength > 0
                or (end == "low" and b.ZMax < base.Shape.BoundBox.ZMax)
                or (end == "high" and b.ZMin > base.Shape.BoundBox.ZMin)
            ):
                edges.append((i, radius, radius))
        f = doc.addObject("Part::Fillet", "Round")
        f.Base = base
        f.Edges = edges
        return f

    def combine(kind, a, b):
        o = doc.addObject("Part::" + kind, kind)
        o.Base = a
        o.Tool = b
        o.Refine = True
        return o

    r, t, s = p["R"], p["T"], p["Inset"]
    outer = rounded("T", "-T", "H+T", r + t, "low")
    lip = rounded("T-Inset", "H", "Lip", r + t - s, None)
    inner = rounded("0 mm", "0 mm", "H+2*Lip", r, "low")
    bottom = combine("Cut", combine("Fuse", outer, lip), inner)
    cap = rounded("T", "0 mm", "Lid+T", r + t, "high")
    cavity = rounded("0 mm", "-Lip", "Lid+Lip", r, "high")
    groove = rounded("T-Inset", "-Lip", "2*Lip", r + t - s, None)
    return [bottom, combine("Cut", combine("Cut", cap, cavity), groove)]


def construct(doc, scene, out):
    parts = scene["parts"]
    controls = []
    if scene["kind"] == "sweeps":
        targets = []
        for part in parts:
            temp = App.newDocument("Component")
            try:
                g = part["graph"]
                names = compile_doc(temp, g)
                temp.recompute()
                prior = {o.Name for o in doc.Objects}
                targets.append(doc.copyObject(temp.getObject(names[g["final"]]), True))
                (driver,) = [
                    o for o in doc.Objects if o.Name not in prior and o.TypeId == "App::VarSet"
                ]
                controls.append(driver.Name)
            finally:
                App.closeDocument(temp.Name)
    elif scene["kind"] == "placed":
        names = compile_doc(doc, scene["graph"])
        targets = [doc.getObject(names[p["target"]]) for p in parts]
        controls.append("Dimensions")
    elif scene["kind"] == "rigid":
        targets = []
        library = {}
        for part in parts:
            key = part["target"]
            if key not in library:
                shape = Part.Shape()
                shape.read(str(out / part["brep"]))
                shape.Placement = App.Placement()
                obj = doc.addObject("Part::Feature", "Definition")
                obj.Shape = shape
                library[key] = obj
            targets.append(library[key])
    else:
        targets = primitives(doc, scene)
    doc.recompute()
    for obj in doc.Objects:
        obj.Visibility = False
    frame = pose(scene.get("root_xyz", [0] * 3), scene.get("root_q", [0, 0, 0, 1]))
    links = []
    for part, obj in zip(parts, targets, strict=True):
        link = doc.addObject("App::Link", "Instance")
        link.LinkedObject = obj
        link.LinkTransform = True
        link.LinkPlacement = frame.multiply(pose(part["xyz_mm"], part["quaternion_xyzw"]))
        link.Label = "Placed " + part["name"]
        link.Visibility = True
        links.append(link.Name)
    doc.recompute()
    return links, controls


def export(out, probe):
    scene = json.loads((out / "scene.json").read_text())
    path = out / "scene.FCStd"
    doc = App.newDocument("Scene")
    links, controls = construct(doc, scene, out)
    doc.saveAs(str(path))
    App.closeDocument(doc.Name)
    states = ["nominal"]
    if probe:
        states += ["move"]
        if scene["kind"] not in ("rigid", "placed"):
            states += ["resize"]
    for state in states:
        doc = App.openDocument(str(path))
        if state == "move":
            link = doc.getObject(links[0])
            link.LinkPlacement = pose([7, -3, 2], [0, 0, 0, 1]).multiply(link.LinkPlacement)
        if state == "resize":
            if controls:
                doc.getObject(controls[0]).Param_section_scale = 0.95
            else:
                doc.Sizes.Dim_W = scene["parameters"]["W"] + 1
        doc.recompute()
        shapes = []
        for i, name in enumerate(links):
            obj = doc.getObject(name)
            shape = obj.Shape
            if (
                not obj.isValid()
                or shape.isNull()
                or not shape.isValid()
                or len(shape.Solids) != 1
                or shape.Volume <= 0
            ):
                raise ValueError("invalid component " + name)
            shape.exportBrep(str(out / f"{state}-{i}.brep"))
            shapes.append(shape)
        Part.makeCompound(shapes).exportStep(str(out / f"{state}.step"))
        App.closeDocument(doc.Name)
    (out / "native.json").write_text(
        json.dumps(dict(links=links, controls=controls, states=states), indent=2) + "\n"
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]), "probe" in sys.argv[2:])
