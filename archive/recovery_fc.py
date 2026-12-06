"""Build a new geometry-only FreeCAD document. Never open an incoming FCStd."""

import json
import math
from pathlib import Path
import sys
import FreeCAD as App
import Part


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pose(values):
    return App.Placement(App.Vector(*values[:3]), App.Rotation(*values[3:]))


def solids(shape):
    require(not shape.isNull() and shape.isValid(), "invalid saved or exchanged shape")
    if shape.ShapeType == "Solid":
        require(math.isfinite(shape.Volume) and shape.Volume > 0, "nonpositive volume")
        yield shape
    else:
        require(
            shape.ShapeType in ("Compound", "CompSolid"),
            "non-solid geometry alongside or instead of solids",
        )
        children = shape.childShapes()
        require(children, "empty compound")
        for child in children:
            yield from solids(child)


def positioned(out, row):
    shape = Part.Shape()
    shape.read(str(out / row["brep"]))
    # BREP root already contains the object's placement. Apply ancestors once.
    require(
        shape.Placement.isSame(pose(row["placement"]), 1e-6), "BREP and object placement disagree"
    )
    placement = App.Placement()
    for p in row["parents"]:
        placement = placement.multiply(pose(p))
    shape.Placement = placement.multiply(shape.Placement)
    return list(solids(shape))


def check(a, b):
    require(b.ShapeType == "Solid" and b.isValid(), "invalid exported solid")
    va, vb = a.Volume, b.Volume
    scale = max(va, vb)
    require(va > 0 and vb > 0 and abs(va - vb) <= 1e-6 * scale, "volume mismatch")
    require(math.isclose(a.Area, b.Area, rel_tol=1e-6), "area mismatch")
    require((a.CenterOfGravity - b.CenterOfGravity).Length <= 1e-5, "centroid mismatch")
    left, right = a.optimalBoundingBox(False), b.optimalBoundingBox(False)
    delta = max(
        abs(getattr(left, k) - getattr(right, k))
        for k in ("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax")
    )
    require(delta <= 1e-5, "world bounds mismatch")
    cuts = [a.cut(b), b.cut(a)]
    require(
        all(
            not s.isNull() and s.isValid() and math.isfinite(s.Volume) and s.Volume >= 0
            for s in cuts
        ),
        "inconclusive Boolean",
    )
    ab, ba = (s.Volume for s in cuts)
    require(abs((va - vb) - (ab - ba)) <= 1e-6 * scale, "Boolean volume conservation failed")
    diff = (ab + ba) / scale
    require(diff <= 1e-6, "Boolean mismatch")
    return delta, diff


def run(out):
    stage = "load"
    try:
        recipe = json.loads((out / "recipe.json").read_text())
        expected = []
        ids = []
        for row in recipe["objects"]:
            group = positioned(out, row)
            expected.extend(group)
            ids.extend([row["name"]] * len(group))
            require(len(expected) <= 256, "too many solids")
        require(expected, "empty snapshot")
        stage = "native"
        doc = App.newDocument("Snapshot")
        path = out / "snapshot.FCStd"
        names = []
        for i, s in enumerate(expected):
            obj = doc.addObject("Part::Feature", "SavedSolid")
            obj.Label = f"Saved solid {i + 1}"
            obj.Shape = s
            names.append(obj.Name)
        doc.recompute()
        doc.saveAs(str(path))
        App.closeDocument(doc.Name)
        doc = App.openDocument(str(path))
        doc.recompute()
        reopened = [doc.getObject(n).Shape for n in names]
        checks = [check(a, b) for a, b in zip(expected, reopened, strict=True)]
        stage = "step"
        Part.setStaticValue("write.surfacecurve.mode", 1)
        step = out / "snapshot.step"
        Part.makeCompound(reopened).exportStep(str(step))
        exchanged = list(solids(Part.read(str(step))))
        require(len(exchanged) == len(expected), "STEP component count mismatch")
        checks.extend(check(a, b) for a, b in zip(expected, exchanged, strict=True))
        App.closeDocument(doc.Name)
        stats = dict(
            solids=len(expected),
            checks=len(checks),
            max_bound_error_mm=max(c[0] for c in checks),
            max_relative_difference=max(c[1] for c in checks),
        )
        (out / "mapping.json").write_text(
            json.dumps(dict(zip(names, ids, strict=True)), indent=2) + "\n"
        )
        (out / "verified.json").write_text(json.dumps(stats, allow_nan=False) + "\n")
    except Exception as exc:
        (out / "failure.json").write_text(
            json.dumps(dict(stage=stage, reason=str(exc) or type(exc).__name__)) + "\n"
        )
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]))
