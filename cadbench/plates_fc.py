"""Build and reopen native Surface::Filling objects in the FreeCAD runtime."""

import json
from pathlib import Path
import sys

import FreeCAD as App
import Part  # noqa: F401
import Surface  # noqa: F401


def build(doc, recipe):
    dim = doc.addObject("App::VarSet", "Dimensions")

    def point(name, xyz):
        refs = []
        for axis, value in zip("XYZ", xyz, strict=True):
            key = f"{name}_{axis}"
            dim.addProperty("App::PropertyDistance", key, "Coordinates")
            setattr(dim, key, value)
            refs.append("Dimensions." + key)
        return refs

    boundary = [point(f"Rim{i}", pt) for i, pt in enumerate(recipe["rim"])]
    edges = []
    for i, pt in enumerate(boundary):
        edge = doc.addObject("Part::Line", "Boundary")
        for end, xyz in enumerate([pt, boundary[(i + 1) % len(boundary)]], 1):
            for axis, ref in zip("XYZ", xyz):
                edge.setExpression(axis + str(end), ref)
        edge.Visibility = False
        edges.append((edge, "Edge1"))
    guides = []
    for i, pt in enumerate(recipe["guides"]):
        guide = doc.addObject("Part::Vertex", "Guide")
        for axis, ref in zip("XYZ", point(f"Guide{i}", pt)):
            guide.setExpression(axis, ref)
        guide.Visibility = False
        guides.append((guide, "Vertex1"))
    doc.recompute()
    face = doc.addObject("Surface::Filling", "Plate")
    face.BoundaryEdges = edges
    face.BoundaryOrder = [0] * len(edges)
    face.Points = guides
    for axis, ref in zip("xyz", point("Shift", recipe["shift"])):
        face.setExpression("Placement.Base." + axis, ref)
    doc.recompute()


def run(root):
    job = json.loads((root / "recipe.json").read_text())
    path = str(root / "plate.FCStd")
    doc = App.newDocument("PlateExample")
    try:
        build(doc, job)
        doc.saveAs(path)
    finally:
        App.closeDocument(doc.Name)
    Part.setStaticValue("write.surfacecurve.mode", 1)
    for i, patch in enumerate([{}, *job["edits"]]):
        doc = App.openDocument(path)
        try:
            for key, value in patch.items():
                setattr(doc.Dimensions, key, value)
            doc.recompute()
            shape = doc.Plate.Shape
            if (
                any(not obj.isValid() for obj in doc.Objects)
                or not shape.isValid()
                or len(shape.Faces) != 1
                or shape.Solids
            ):
                raise ValueError("invalid open plate")
            shape.exportBrep(str(root / f"plate-{i}.brep"))
            shape.exportStep(str(root / f"plate-{i}.step"))
        finally:
            App.closeDocument(doc.Name)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
