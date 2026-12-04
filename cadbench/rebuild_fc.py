"""Compile a checked primitive graph to native FreeCAD features in a separate runtime.

Only generated documents are opened. Render arithmetic from a small AST whitelist
so source text can never become a FreeCAD expression or a Python statement.
"""

import argparse
import ast
import json
import math
import operator
from pathlib import Path
import re
import sys

import FreeCAD as App
import Part
import native_graph


OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
}
DIMS = {
    "box": {"Length": "w", "Width": "d", "Height": "h"},
    "cylinder": {"Radius": "r", "Height": "h"},
}
TYPES = {"box": "Box", "cylinder": "Cylinder", "cut": "Cut", "union": "Fuse"}


def number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def property_name(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"invalid parameter name {name!r}")
    return "Param_" + name


def scalar(value, params):
    """Render and independently calculate the dimension in millimetres."""

    def walk(node):
        if isinstance(node, ast.Constant):
            n = number(node.value)
            return repr(n), n
        if isinstance(node, ast.Name) and node.id in params:
            return "Dimensions." + property_name(node.id), number(params[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            text, n = walk(node.operand)
            return (f"(-({text}))", -n) if isinstance(node.op, ast.USub) else (text, n)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            symbol, fn = OPS[type(node.op)]
            left, a = walk(node.left)
            right, b = walk(node.right)
            return f"({left} {symbol} {right})", number(fn(a, b))
        raise ValueError("unsupported arithmetic or unknown parameter")

    if isinstance(value, str):
        if len(value) > 8192:
            raise ValueError("expression too long")
        text, n = walk(ast.parse(value.strip(), mode="eval").body)
    else:
        n = number(value)
        text = repr(n)
    return f"({text}) * 1 mm", n


def dimensions(node, params):
    for prop, key in DIMS[node["op"]].items():
        text, value = scalar(node[key], params)
        if value <= 0:
            raise ValueError(f"nonpositive {prop} on {node['id']}")
        yield prop, text, value
    for axis in "xyz":
        yield "Placement.Base." + axis, *scalar(node[axis], params)


def tilted(doc, node, params):
    if node["axis"] not in ("x", "y", "xy"):
        raise ValueError("unknown rotation axis")
    obj = doc.addObject("Part::Cylinder", "TiltedTool")
    dims = {k: scalar(node[k], params)[0] for k in ("x", "y", "z", "r", "angle", "reach")}
    angle = f"(({dims['angle']}) / 1 mm * 1 deg)"
    c, s = f"cos({angle})", f"sin({angle})"
    axis = "0;1;0" if node["axis"] == "y" else "1;0;0"
    normal = (s, "0", c) if node["axis"] == "y" else ("0", f"(-{s})", c)
    rotation = f"rotation(vector({axis}); {angle})"
    if node["axis"] == "xy":
        tilt = f"(({scalar(node['tilt'], params)[0]}) / 1 mm * 1 deg)"
        normal = (f"({c} * sin({tilt}))", f"(-{s})", f"({c} * cos({tilt}))")
        rotation = f"rotation(vector(0;1;0); {tilt}) * {rotation}"
    base = ";".join(
        f"(({dims[k]}) - ({dims['reach']}) * {d}) / 1 mm"
        for k, d in zip("xyz", normal, strict=True)
    )
    obj.setExpression("Radius", dims["r"])
    obj.setExpression("Height", f"2 * ({dims['reach']})")
    obj.setExpression("Placement", f"placement(vector({base}); {rotation})")
    return obj


def verify_tilt(obj, node, values):
    v = {k: scalar(node[k], values)[1] for k in ("x", "y", "z", "r", "angle", "reach")}
    a = math.radians(v["angle"])
    s, c = math.sin(a), math.cos(a)
    normal = (0, -s, c) if node["axis"] == "x" else (s, 0, c)
    if node["axis"] == "xy":
        b = math.radians(scalar(node["tilt"], values)[1])
        normal = (c * math.sin(b), -s, c * math.cos(b))
    base = [v[k] - v["reach"] * d for k, d in zip("xyz", normal, strict=True)]
    actual = obj.Placement.Rotation.multVec(App.Vector(0, 0, 1))
    if any(
        not math.isclose(a, b, abs_tol=1e-7)
        for a, b in zip(
            (*base, *normal, v["r"], 2 * v["reach"]),
            (*obj.Placement.Base, *actual, obj.Radius.Value, obj.Height.Value),
            strict=True,
        )
    ):
        raise ValueError("tilted placement or dimensions changed unexpectedly")


def compile_doc(doc, job):
    params = job["parameters"]
    variables = doc.addObject("App::VarSet", "Dimensions")
    angles = [n["angle"] for n in job["nodes"] if n["op"] == "revolve"]
    angles.extend(job.get("metadata", {}).get("degrees", []))
    for key, value in params.items():
        name = property_name(key)
        description = key + " (degrees)" if key in angles else key
        if "solver" in job["nodes"][0]:
            description = key + " (" + job["nodes"][0]["solver"]["units"][key] + ")"
        if key == "ProfileScale":
            description += " (unitless multiplier)"
        variables.addProperty("App::PropertyFloat", name, "Design parameters", description)
        setattr(variables, name, number(value))

    if any(n["op"] in native_graph.SPATIAL for n in job["nodes"]):
        if len(job["nodes"]) != 1 or job.get("partdesign"):
            raise ValueError("use default backend for a single spatial recipe")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from cadbench import spatial

        node = job["nodes"][0]
        spatial.resolve(node, params)
        obj = spatial.native(node["op"]).create(doc, node, params, scalar)
        return {node["id"]: obj.Name}

    if any("solver" in n for n in job["nodes"]):
        if len(job["nodes"]) != 1 or job.get("partdesign"):
            raise ValueError("use the default backend for a single solved profile")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from cadbench import solver_schema, solver_writer

        node = job["nodes"][0]
        solver_schema.validate(node, params)
        obj = solver_writer.create(doc, node, params)
        return {node["id"]: obj.Name}

    if job.get("partdesign"):
        import partdesign_writer

        return partdesign_writer.compile_body(doc, job, scalar)
    names = {}
    for node in job["nodes"]:
        key, op = node["id"], node["op"]
        if op == "tilted_cylinder" and key not in names:
            obj = tilted(doc, node, params)
            obj.Visibility = key == job["final"]
            names[key] = obj.Name
            continue
        if op in native_graph.ADVANCED and key not in names:
            import curve_writer

            obj = curve_writer.create(doc, node, params, names, scalar)
            obj.Visibility = key == job["final"]
            names[key] = obj.Name
            continue
        if key in names or op not in TYPES:
            raise ValueError(f"duplicate feature or unsupported operation {key!r}, {op!r}")
        obj = doc.addObject("Part::" + TYPES[op], "Feature")
        if op in DIMS:
            for prop, expression, _ in dimensions(node, params):
                obj.setExpression(prop, expression)
        else:
            obj.Base = doc.getObject(names[node["a"]])
            obj.Tool = doc.getObject(names[node["b"]])
        obj.Visibility = key == job["final"]
        names[key] = obj.Name
    return names


def checked_shape(doc, job, names, values):
    for obj in doc.Objects:
        obj.touch()
    doc.recompute()
    for obj in doc.Objects:
        if not obj.isValid():
            raise ValueError(f"invalid {obj.Name}: {obj.State}")
    if job.get("partdesign"):
        import partdesign_writer

        partdesign_writer.verify(doc, job, names, values, scalar)
    # Check actual property values to catch clipped lengths and lost expressions.
    for node in [] if job.get("partdesign") else job["nodes"]:
        if "solver" in node:
            from cadbench.solver_writer import verify

            verify(doc, node)
            sketch = doc.Profile
            doc.recompute()
            if not sketch.isValid() or not doc.getObject(names[node["id"]]).isValid():
                raise ValueError("invalid solved feature")
            continue
        if node["op"] in native_graph.SPATIAL:
            from cadbench import spatial

            writer = spatial.native(node["op"])
            if hasattr(writer, "verify"):
                writer.verify(doc, node, values, scalar)
            continue
        if node["op"] == "tilted_cylinder":
            verify_tilt(doc.getObject(names[node["id"]]), node, values)
            continue
        if node["op"] in native_graph.ADVANCED:
            import curve_writer

            curve_writer.verify(doc.getObject(names[node["id"]]), node, values, scalar)
        if node["op"] not in DIMS:
            continue
        obj = doc.getObject(names[node["id"]])
        for prop, _, expected in dimensions(node, values):
            if prop.startswith("Placement."):
                actual = getattr(obj.Placement.Base, prop[-1])
            else:
                actual = getattr(obj, prop).Value
            if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7):
                raise ValueError(f"{obj.Name}.{prop} expected {expected}, got {actual}")
    shape = doc.getObject(names[job["final"]]).Shape
    if shape.isNull() or not shape.isValid() or len(shape.Solids) != 1:
        raise ValueError("expected one valid solid")
    if not math.isfinite(shape.Volume) or shape.Volume <= 0:
        raise ValueError("invalid volume")
    return shape


def run(job, out):
    out.mkdir(parents=True, exist_ok=True)
    native = out / "part.FCStd"
    report = out / "native.json"
    edits = job.get("edits", [])
    steps = [out / "part.step"] + [out / f"edit-{i}.step" for i in range(len(edits))]
    if any(p.exists() for p in [native, report, *steps]):
        raise FileExistsError("choose a fresh reconstruction destination")

    doc = App.newDocument("Reconstruction")
    try:
        names = compile_doc(doc, job)
        original = checked_shape(doc, job, names, job["parameters"]).Volume
        sketches = [
            dict(
                name=obj.Name,
                constraints=obj.ConstraintCount,
                fully_constrained=bool(obj.FullyConstrained),
            )
            for obj in doc.Objects
            if obj.TypeId == "Sketcher::SketchObject"
        ]
        if "frame_features" in job.get("metadata", {}) or any(
            n["op"] in native_graph.ADVANCED or n["op"] == "tilted_cylinder" for n in job["nodes"]
        ):
            native_graph.attach(doc, job, names, native)
        doc.saveAs(str(native.resolve()))
    finally:
        App.closeDocument(doc.Name)

    # Preserve the trimming curves on swept helical faces. Reprojecting them
    # from 3D edges during STEP import can move the enclosed volume.
    if any(n["op"] == "helix" for n in job["nodes"]):
        Part.setStaticValue("write.surfacecurve.mode", 1)
    probes = []
    for step, patch in zip(steps, [{}, *edits]):
        # Reopen the untouched baseline for every edit, including multi-parameter edits.
        doc = App.openDocument(str(native.resolve()))
        try:
            if not patch.keys() <= job["parameters"].keys():
                raise ValueError("edit references an unknown parameter")
            for key, value in patch.items():
                setattr(doc.Dimensions, property_name(key), number(value))
            shape = checked_shape(doc, job, names, job["parameters"] | patch)
            if not patch and not math.isclose(shape.Volume, original, rel_tol=1e-9):
                raise ValueError("volume changed on reopen")
            shape.exportStep(str(step.resolve()))
            if not step.stat().st_size:
                raise ValueError("empty STEP export")
            probe = dict(step=step.name, edit=patch, volume_mm3=shape.Volume)
            if job["nodes"][0].get("live") and job["nodes"][0]["op"] == "fc_planes":
                from cadbench.live_fc import probe as live_probe

                probe.update(live_probe(doc))
            if "solver" in job["nodes"][0]:
                sk = doc.Profile
                probe.update(
                    fully_constrained=bool(sk.FullyConstrained),
                    dof=sk.DoF,
                    relations=[
                        [c.Type, c.First, c.FirstPos, c.Second, c.SecondPos, c.Third, c.ThirdPos]
                        for c in sk.Constraints
                    ],
                    datums=[c.Value for c in sk.Constraints],
                )
            probes.append(probe)
        finally:
            App.closeDocument(doc.Name)

    result = dict(
        sketches=sketches,
        backend="PartDesign" if job.get("partdesign") else "Part",
        freecad=".".join(App.Version()[:3]),
        occt=Part.OCC_VERSION,
        parameters={key: "Dimensions." + property_name(key) for key in job["parameters"]},
        objects=names,
        final=names[job["final"]],
        probes=probes,
    )
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(json.loads(args.job.read_text(encoding="utf-8")), args.out)
