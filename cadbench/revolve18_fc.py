"""FreeCAD subprocess. Only construct a new document from checked numeric controls."""

import json
from pathlib import Path
import sys

import FreeCAD as App
import Part
import Sketcher


def create(doc, r):
    d = doc.addObject("App::VarSet", "Dimensions")

    def length(name, value):
        d.addProperty("App::PropertyLength", name, "Profile")
        setattr(d, name, value)

    h = r["height_mm"]
    length("Height", h)
    radii = r["radii_mm"]
    n = len(radii) - 1
    for i, v in enumerate(radii):
        length(f"Radius{i}", v)
    outer = [
        (v, h * i / n, f"Dimensions.Radius{i}", f"Dimensions.Height * {i} / {n}")
        for i, v in enumerate(radii)
    ]
    vertices = [(0, 0, None, None), *outer]
    w, b = r["wall_mm"], r["floor_mm"]
    if w:
        length("Wall", w)
        for v, z, x, y in reversed(outer):
            if z > b + 1e-8:
                vertices.append((v - w, z, x + " - Dimensions.Wall", y))
        k = min(n - 1, int(b * n / h))
        t = b * n / h - k
        x = f"Dimensions.Radius{k} * {1 - t:.17f} + Dimensions.Radius{k + 1} * {t:.17f} - Dimensions.Wall"
        y = f"Dimensions.Height * {b / h:.17f}"
        vertices.extend([((1 - t) * radii[k] + t * radii[k + 1] - w, b, x, y), (0, b, None, y)])
    else:
        vertices.append((0, h, None, "Dimensions.Height"))
    sk = doc.addObject("Sketcher::SketchObject", "Meridian")
    sk.Placement = App.Placement(App.Vector(), App.Rotation(App.Vector(1, 0, 0), 90))
    pts = [App.Vector(x, y, 0) for x, y, _, _ in vertices]
    sk.addGeometry([Part.LineSegment(a, b) for a, b in zip(pts, pts[1:] + pts[:1])], False)
    constraints = [
        Sketcher.Constraint("Coincident", i, 2, (i + 1) % len(pts), 1) for i in range(len(pts))
    ]
    for i, (x, y, _, _) in enumerate(vertices):
        constraints.extend(
            [
                Sketcher.Constraint("DistanceX", i, 1, float(x)),
                Sketcher.Constraint("DistanceY", i, 1, float(y)),
            ]
        )
    sk.addConstraint(constraints)
    for i, (_, _, x, y) in enumerate(vertices):
        for j, expr in enumerate((x, y)):
            if expr:
                sk.setExpression(f"Constraints[{len(pts) + 2 * i + j}]", expr)
    rev = doc.addObject("Part::Revolution", "Revolution")
    rev.Source = sk
    rev.Axis = App.Vector(0, 0, 1)
    rev.Angle = 360
    rev.Solid = True
    sk.Visibility = False
    doc.recompute()


def main(root):
    r = json.loads((root / "recipe.json").read_text())
    path = root / "part.FCStd"
    doc = App.newDocument()
    create(doc, r)
    doc.saveAs(str(path))
    App.closeDocument(doc.Name)
    rows = []
    for key, factor in [(None, 1.0), ("Height", 1.1), ("Radius1", 1.05)]:
        doc = App.openDocument(str(path))
        if key:
            setattr(doc.Dimensions, key, getattr(doc.Dimensions, key).Value * factor)
        doc.recompute()
        shape = doc.Revolution.Shape
        if (
            doc.Meridian.solve() != 0
            or not doc.Meridian.FullyConstrained
            or not shape.isValid()
            or len(shape.Solids) != 1
            or any("Invalid" in o.State for o in doc.Objects)
        ):
            raise ValueError("FreeCAD recomputation failed")
        name = "native-" + (key or "initial") + ".step"
        shape.exportStep(str(root / name))
        rows.append(dict(key=key, factor=factor, file=name, volume=shape.Volume))
        App.closeDocument(doc.Name)
    (root / "native.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
