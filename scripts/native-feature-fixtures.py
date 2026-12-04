"""Build original FreeCAD features and independent edited reference shapes."""

import sys
from pathlib import Path
import FreeCAD as App
import Part
import Sketcher

V = App.Vector


def create(root, kind):
    doc = App.newDocument()
    try:
        body = doc.addObject("PartDesign::Body", "Body")
        sketch = body.newObject("Sketcher::SketchObject", "Sketch")
        sketch.addGeometry(Part.Circle(V(), V(0, 0, 1), 30))
        sketch.addConstraint(Sketcher.Constraint("Radius", 0, 30.0))
        previous = body.newObject("PartDesign::Pad", "Pad")
        previous.Profile = sketch
        previous.Length = 10
        doc.recompute()
        if "Pattern" in kind:
            seed = body.newObject("Sketcher::SketchObject", "Sketch")
            seed.Placement.Base = V(0, 0, 10)
            seed.addGeometry(Part.Circle(V(12, 0, 0), V(0, 0, 1), 2))
            seed.addConstraint(Sketcher.Constraint("Radius", 0, 2.0))
            previous = body.newObject("PartDesign::Pocket", "Pocket")
            previous.Profile = seed
            previous.Length = 10
            doc.recompute()
        feature = body.newObject("PartDesign::" + kind, kind)
        if "Pattern" in kind:
            feature.Originals = [previous]
            feature.Occurrences = 4
            if kind == "LinearPattern":
                feature.Direction = (seed, ["H_Axis"])
                feature.Length = 24
                feature.Reversed = True
            else:
                feature.Axis = (seed, ["N_Axis"])
        else:
            feature.Base = (previous, [])
            feature.UseAllEdges = True
            setattr(feature, "Radius" if kind == "Fillet" else "Size", 1)
        body.Tip = feature
        for obj in body.Group:
            obj.Visibility = obj == feature
        doc.recompute()

        def save(tag):
            doc.recompute()
            if not feature.isValid() or not body.Shape.isValid() or len(body.Shape.Solids) != 1:
                raise ValueError("invalid native fixture")
            body.Shape.exportStep(str(root / f"{kind}-{tag}.step"))

        save("original")
        doc.saveAs(str(root / f"{kind}.FCStd"))
        if kind == "LinearPattern":
            feature.Length = 21
        elif kind == "PolarPattern":
            seed.setDatum(0, App.Units.Quantity("2.5 mm"))
        else:
            setattr(feature, "Radius" if kind == "Fillet" else "Size", 1.5)
        save("edited")
    finally:
        App.closeDocument(doc.Name)


for name in ("LinearPattern", "PolarPattern", "Fillet", "Chamfer"):
    create(Path(sys.argv[1]).resolve(), name)
