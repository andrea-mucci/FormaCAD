"""Native principal-plane sketches and audit of projections after reopening."""

import json
from pathlib import Path
import sys

import FreeCAD as App
import Part
import Sketcher  # noqa: F401

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadbench.live import validate
from cadbench.solver_schema import DIMENSIONS, driver, require
from cadbench.solver_writer import geometry, constraint, solved_loops


def create(doc, node, params):
    validate(node, params)
    body = doc.addObject("PartDesign::Body", "Body")
    # Accessing OriginFeatures materializes the principal planes in a new body.
    planes = {obj.Name: obj for obj in body.Origin.OriginFeatures}
    for step in node["steps"]:
        name = step["sketch"]
        sk = body.newObject("Sketcher::SketchObject", name)
        require(sk.Name == name, "changed sketch name")
        sk.AttachmentSupport = [(planes[step["plane"]], [""])]
        sk.MapMode = "FlatFace"
        for g in step["geometry"]:
            if g["kind"] == "Circle":
                v = g["values"]
                curve = Part.Circle(
                    App.Vector(float(v["CenterX"]), float(v["CenterY"]), 0),
                    App.Vector(0, 0, 1),
                    float(v["Radius"]),
                )
            else:
                curve = geometry(g)
            sk.addGeometry(curve, g["construction"])
        doc.recompute()
        for target, edge in step["external"]:
            sk.addExternal(target, edge)
        sk.addConstraint([constraint(c) for c in step["constraints"]])
        for i, c in enumerate(step["constraints"]):
            if c.get("Name"):
                sk.renameConstraint(i, c["Name"])
            if int(c["Type"]) in DIMENSIONS:
                sk.setExpression(f"Constraints[{i}]", driver(f"{name}_C{i}", "mm"))
        doc.recompute()
        require(sk.solve() == 0 and sk.FullyConstrained, "unresolved live sketch")
        cut = step["kind"] == "cut"
        kind = "Pocket" if cut else "Pad"
        feature = body.newObject("PartDesign::" + kind, kind)
        feature.Profile = sk
        feature.Reversed = (step["sign"] < 0) != cut
        if step["length"] is None:
            feature.Type = "ThroughAll"
        else:
            feature.setExpression("Length", driver(step["length"], "mm"))
        sk.Visibility = False
        doc.recompute()
        require(feature.isValid(), f"invalid {kind}")
    return body


def links(items):
    return [[obj.Name, edge] for obj, edges in items for edge in edges]


def probe(doc):
    relations, datums, frames = [], [], []
    for sk in sorted(
        (o for o in doc.Objects if o.TypeId == "Sketcher::SketchObject"), key=lambda o: o.Name
    ):
        require(
            sk.solve() == 0 and sk.FullyConstrained and not sk.DoF and sk.isValid(),
            "unresolved live sketch",
        )
        frames.append(
            dict(
                sketch=sk.Name,
                count=sk.ConstraintCount,
                mode=sk.MapMode,
                support=links(sk.AttachmentSupport),
                external=links(sk.ExternalGeometry),
                placement=[round(x, 10) for x in (*sk.Placement.Base, *sk.Placement.Rotation.Q)],
            )
        )
        for c in sk.Constraints:
            require(c.Driving and c.IsActive, "inactive live constraint")
            relations.append(
                [c.Type, c.First, c.FirstPos, c.Second, c.SecondPos, c.Third, c.ThirdPos, c.Name]
            )
            datums.append(c.Value)
    require(frames, "missing live sketches")
    return dict(
        fully_constrained=True,
        dof=0,
        relations=relations,
        datums=datums,
        frames=frames,
        constraint_count=len(relations),
    )


def profiles(doc, node, params):
    # Only solved local curves cross this boundary. CadQuery builds all solids.
    from types import SimpleNamespace

    result = []
    for s in node["steps"]:
        sk = doc.getObject(s["sketch"])
        circles = [
            g
            for i, g in enumerate(sk.Geometry)
            if not sk.getConstruction(i) and isinstance(g, Part.Circle)
        ]
        if circles:
            require(len(circles) == len(sk.Geometry), "mixed live circle and edge profiles")
            curves = [["circle", g.Center.x, g.Center.y, g.Radius] for g in circles]
        else:
            curves = [["loop", *loop] for loop in solved_loops(SimpleNamespace(Profile=sk))]
        result.append(
            dict(
                kind=s["kind"],
                origin=list(sk.Placement.Base),
                q=list(sk.Placement.Rotation.Q),
                curves=curves,
                shift=0,
                mid=False,
                sign=s["sign"],
                length=params.get(s["length"]),
            )
        )
    return dict(steps=result)


if __name__ == "__main__":
    import rebuild_fc

    request, result = map(Path, sys.argv[1:])
    job = json.loads(request.read_text())
    doc = App.newDocument("Solve")
    try:
        names = rebuild_fc.compile_doc(doc, job)
        rebuild_fc.checked_shape(doc, job, names, job["parameters"])
        result.write_text(
            json.dumps(profiles(doc, job["nodes"][0], job["parameters"]), allow_nan=False)
        )
    finally:
        App.closeDocument(doc.Name)
