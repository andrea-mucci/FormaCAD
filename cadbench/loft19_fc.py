"""FreeCAD subprocess. Build new polygon sections with linked elevations."""

import json
from pathlib import Path
import sys

import FreeCAD as App


def main(root):
    r = json.loads((root / "recipe.json").read_text())
    doc = App.newDocument()
    d = doc.addObject("App::VarSet", "Dimensions")
    d.addProperty("App::PropertyLength", "Height", "Loft")
    d.Height = r["height_mm"]
    result = None
    for j, family in enumerate([r["outer"], *r["openings"]]):
        sections = []
        for ring, t in zip(family, r["levels"][r["floor_index"] if j else 0 :]):
            name = "Opening" if j else "Outer"
            if r["schema"] == "formacad.circle-loft20.v1":
                p = doc.addObject("Part::Circle", name)
                x, y, radius = map(float, ring)
                p.Radius = radius
                p.Placement = App.Placement(App.Vector(x, y, 0), App.Rotation())
            else:
                p = doc.addObject("Part::Polygon", name)
                p.Nodes = [App.Vector(float(x), float(y), 0) for x, y in ring]
                p.Close = True
            p.setExpression("Placement.Base.z", f"Dimensions.Height * {float(t):.17g}")
            p.Visibility = False
            sections.append(p)
        loft = doc.addObject("Part::Loft", "Sections")
        loft.Sections = sections
        loft.Solid = True
        loft.Ruled = True
        if result is None:
            result = loft
        else:
            cut = doc.addObject("Part::Cut", "OpeningCut")
            cut.Base = result
            cut.Tool = loft
            result.Visibility = False
            loft.Visibility = False
            result = cut
    doc.recompute()
    key = result.Name
    path = root / "part.FCStd"
    doc.saveAs(str(path))
    App.closeDocument(doc.Name)
    for name, factor in [("initial", 1), ("taller", 1.05)]:
        doc = App.openDocument(str(path))
        doc.Dimensions.Height = r["height_mm"] * factor
        doc.recompute()
        shape = doc.getObject(key).Shape
        if (
            not shape.isValid()
            or len(shape.Solids) != 1
            or any("Invalid" in o.State for o in doc.Objects)
        ):
            raise ValueError("invalid native loft")
        shape.exportStep(str(root / (name + ".step")))
        App.closeDocument(doc.Name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
