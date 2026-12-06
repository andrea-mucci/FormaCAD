"""Build native CSG independently of the CadQuery sketch, then reopen for each edit."""

import json
import math
from pathlib import Path
import sys

import FreeCAD as App
import Part


def literal(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected finite numeric expression input.")
    return repr(value)


def create(doc, job):
    allowed = set("span rise wall width foot base bore radius".split())
    keys = job["states"][0].keys()
    if not keys <= allowed or (job["parameters"].keys() | job["links"].keys()) != keys:
        raise ValueError("Unknown dimension name.")
    dims = doc.addObject("App::VarSet", "Dimensions")
    for k in job["states"][0]:
        dims.addProperty("App::PropertyLength", k.title(), "Support")
    for k, v in job["parameters"].items():
        setattr(dims, k.title(), v)
    for k, link in job["links"].items():
        terms = link["terms"] if "terms" in link else [link]
        if any(t["source"] not in keys for t in terms):
            raise ValueError("Unknown link source.")
        expr = " + ".join(f"({literal(t['scale'])}) * {t['source'].title()}" for t in terms)
        dims.setExpression(k.title(), expr + f" + ({literal(link['offset'])} mm)")

    def position(obj, x, y, z):
        for a, e in zip("xyz", (x, y, z)):
            if e:
                obj.setExpression("Placement.Base." + a, e)
        obj.Visibility = False
        return obj

    def box(name, x, length, height):
        obj = doc.addObject("Part::Box", name)
        for prop, e in [("Length", length), ("Width", "Dimensions.Width"), ("Height", height)]:
            obj.setExpression(prop, e)
        return position(obj, x, "-Dimensions.Width/2", None)

    def cylinder(name, r, h):
        obj = doc.addObject("Part::Cylinder", name)
        obj.setExpression("Radius", r)
        obj.setExpression("Height", h)
        return obj

    def boolean(name, op, a, b):
        obj = doc.addObject("Part::" + op, name)
        obj.Base = a
        obj.Tool = b
        obj.Refine = True
        obj.Visibility = False
        return obj

    half = "Dimensions.Span/2"
    outer = "(" + half + " + Dimensions.Wall)"
    flat = "radius" in job["states"][0]
    r = "Dimensions.Radius" if flat else half
    z = "Dimensions.Rise - " + r

    def sector(name, radius, extra, x, left):
        obj = cylinder(name, radius, f"Dimensions.Width + {2 * extra} mm")
        obj.Angle = 90 if flat else 180
        rot = App.Rotation(App.Vector(1, 0, 0), 90)
        if left:
            rot = rot.multiply(App.Rotation(App.Vector(0, 0, 1), 90))
        obj.Placement = App.Placement(App.Vector(), rot)
        return position(obj, x, f"Dimensions.Width/2 + {extra} mm", z)

    def bend(name, x, left):
        return boolean(
            name + "Bend",
            "Cut",
            sector(name + "Outer", r + " + Dimensions.Wall", 0, x, left),
            sector(name + "Inner", r, 1, x, left),
        )

    if flat:
        dx = "(Dimensions.Span/2 - Dimensions.Radius)"
        body = box("Bridge", "-" + dx, "2 * " + dx, "Dimensions.Wall")
        body.setExpression("Placement.Base.z", "Dimensions.Rise")
        body = boolean("FirstShoulder", "Fuse", body, bend("Left", "-" + dx, True))
        body = boolean("SecondShoulder", "Fuse", body, bend("Right", dx, False))
    else:
        body = bend("Crown", None, False)
    for side, left in [("Left", True), ("Right", False)]:
        leg = box(side + "Leg", "-" + outer if left else half, "Dimensions.Wall", z)
        foot = box(
            side + "Foot",
            "-" + outer + " - Dimensions.Foot" if left else outer,
            "Dimensions.Foot",
            "Dimensions.Base",
        )
        body = boolean(side + "Join", "Fuse", body, leg)
        body = boolean(side + "Pad", "Fuse", body, foot)
        drill = cylinder(side + "Drill", "Dimensions.Bore/2", "Dimensions.Base + 2 mm")
        x = ("-" if left else "") + "(" + outer + " + Dimensions.Foot/2)"
        position(drill, x, None, "-1 mm")
        body = boolean(side + "Bore", "Cut", body, drill)
    body.Visibility = True
    return body.Name


def main(out):
    job = json.loads((out / "native-input.json").read_text())
    path = str(out / "part.FCStd")
    doc = App.newDocument("ArchSupport")
    try:
        name = create(doc, job)
        doc.recompute()
        doc.saveAs(path)
    finally:
        App.closeDocument(doc.Name)
    for i, p in enumerate(job["states"]):
        doc = App.openDocument(path)
        try:
            if i:
                for k in job["parameters"]:
                    setattr(doc.Dimensions, k.title(), p[k])
            doc.recompute()
            for obj in doc.Objects:
                if not obj.isValid():
                    raise ValueError(f"Invalid {obj.Name}: {obj.State}")
            for k, v in p.items():
                if not math.isclose(getattr(doc.Dimensions, k.title()).Value, v, abs_tol=1e-7):
                    raise ValueError(f"Unexpected native dimension {k}")
            shape = doc.getObject(name).Shape
            if shape.isNull() or not shape.isValid() or len(shape.Solids) != 1:
                raise ValueError("Expected one reopened solid.")
            shape.exportStep(str(out / ("part.step" if i == 0 else f"edit-{i - 1}.step")))
        finally:
            App.closeDocument(doc.Name)
    (out / "native.json").write_text(
        json.dumps(dict(freecad=".".join(App.Version()[:3]), occt=Part.OCC_VERSION, final=name))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
