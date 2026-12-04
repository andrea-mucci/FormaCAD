"""Compile mixed, dimension-driven plate features and verify their edited solids."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from .design import build, compare_shapes, resolve
from .fixtures import write_json, write_rows
from .hybrid_native import check, graph_digest, native_batch, require
from .import_cq import extract
from .phase1 import read_shape
from .placement import STOCK, dimensions, loop

SIZES = {
    "hole": ("diameter",),
    "slot_x": ("length", "width"),
    "slot_y": ("length", "width"),
    "pocket": ("diameter", "recess"),
    "boss": ("diameter", "height"),
    "counterbore": ("diameter", "mouth", "recess"),
    "countersink": ("diameter", "mouth"),
    "square": ("side",),
}
ANCHORS = {"x": ("left", "right", "center"), "y": ("bottom", "top", "center")}


def _signs(mirror):
    return product(*[(1, -1) if mirror in (axis, "both") else (1,) for axis in "xy"])


def _coordinate(f, axis, sign):
    ref = f[axis]
    start, end, _ = ANCHORS[axis]
    size = "width" if axis == "x" else "depth"
    anchor = f[axis + "_from"]
    expr = {start: f"{ref}-{size}/2", end: f"{size}/2-({ref})", "center": str(ref)}[anchor]
    return ("-" if sign < 0 else "") + f"({expr})"


def _positive(guards, expr, reason):
    guards.append(dict(type="positive", expression=f"({expr})-0.01", reason=reason))


def _tool(f, x, y, guards, profiles):
    kind = f["kind"]
    a = b = f.get("mouth", f.get("diameter", f.get("side")))
    if kind.startswith("slot_"):
        a, b = f["length"], f["width"]
        _positive(guards, f"{a}-{b}", "slot needs straight sides")
        if kind == "slot_y":
            a, b = b, a
    shape = "rect" if kind in ("slot_x", "slot_y", "square") else "circle"
    profiles.append([shape, x, y, f"{a}/2+0.005", f"{b}/2+0.005"])
    if kind.startswith("slot_"):
        return dict(op="extrude", loops=[loop(dict(f, x=x, y=y))], z=-1, h="thickness+2")
    if kind == "square":
        return dict(op="box", x=f"{x}-{a}/2", y=f"{y}-{a}/2", z=-1, w=a, d=a, h="thickness+2")
    r = f["diameter"] + "/2"
    if kind == "hole":
        return dict(op="cylinder", x=x, y=y, z=-1, r=r, h="thickness+2")
    if kind == "boss":
        return dict(op="cylinder", x=x, y=y, z="thickness", r=r, h=f["height"])
    recess = f.get("recess", f"({a}/2-{r})")
    floor = f"thickness-{recess}"
    _positive(guards, floor, "recess must leave material below its floor")
    if kind == "pocket":
        return dict(op="cylinder", x=x, y=y, z=floor, r=r, h=f"{recess}+1")
    # Extend the radial section one millimetre past both stock faces.
    mouth = a + "/2"
    _positive(guards, f"{mouth}-{r}", "mouth must exceed bore radius by more than 0.01 mm")
    section = [[0, -1], [r, -1], [r, floor]]
    top = mouth
    if kind == "counterbore":
        section.append([mouth, floor])
    else:
        top = f"{mouth}+({mouth}-{r})/{recess}"
    section.extend([[top, "thickness+1"], [0, "thickness+1"], [0, -1]])
    return dict(op="revolve", plane="XZ", angle=360, loops=[section], x=x, y=y, z=0)


def _instances(request, p):
    """Resolve positions numerically, independently of graph expression generation."""
    for f in request["features"]:

        def offset(axis):
            name = f[axis]
            if name == 0:
                return 0
            return -p[name[1:]] if name.startswith("-") else p[name]

        x, y = offset("x"), offset("y")
        if f["x_from"] == "left":
            x -= p["width"] / 2
        elif f["x_from"] == "right":
            x = p["width"] / 2 - x
        if f["y_from"] == "bottom":
            y -= p["depth"] / 2
        elif f["y_from"] == "top":
            y = p["depth"] / 2 - y
        sizes = {k: p[v] for k, v in f.items() if k in (*SIZES[f["kind"]], "recess")}
        for sx, sy in _signs(f["mirror"]):
            yield f["kind"], sx * x, sy * y, sizes


def _signature(request, p):
    return tuple(p[k] for k in sorted(STOCK)), sorted(
        (kind, x, y, tuple(sorted(sizes.items()))) for kind, x, y, sizes in _instances(request, p)
    )


def compile_graph(request):
    """Lower validated features into ordinary editable CAD graph nodes."""
    require(
        isinstance(request, dict)
        and set(request) in ({"parameters", "features"}, {"parameters", "features", "edits"}),
        "expected parameters, features and optional edits",
    )
    p = request["parameters"]
    dimensions(p)
    require(STOCK <= p.keys(), "missing stock dimensions")
    features = request["features"]
    require(
        isinstance(features, list) and 1 <= len(features) <= 16,
        "expected one to sixteen feature groups",
    )
    lengths = set(STOCK)
    used = set(STOCK)
    nodes = [
        dict(
            id="plate",
            op="box",
            x="-width/2",
            y="-depth/2",
            z=0,
            w="width",
            d="depth",
            h="thickness",
        )
    ]
    profiles = [["rect", 0, 0, "width/2-0.005", "depth/2-0.005"]]
    guards = [dict(type="nested", profiles=profiles)]
    final = "plate"
    for f in features:
        require(
            isinstance(f, dict) and isinstance(f.get("kind"), str) and f["kind"] in SIZES,
            "unknown feature",
        )
        sizes = set(SIZES[f["kind"]])
        if f["kind"] == "countersink" and "recess" in f:
            sizes.add("recess")
        require(
            set(f) == sizes | {"kind", "x", "y", "x_from", "y_from", "mirror"},
            "wrong feature fields",
        )
        require(f["mirror"] in ("none", "x", "y", "both"), "invalid reflection")
        for axis, choices in ANCHORS.items():
            require(f[axis + "_from"] in choices, "invalid anchor")
            ref = f[axis]
            if type(ref) in (int, float) and ref == 0:
                continue
            require(
                isinstance(ref, str) and ref.removeprefix("-") in p,
                "expected zero or a named coordinate",
            )
            used.add(ref.removeprefix("-"))
        for key in sizes:
            require(isinstance(f[key], str) and f[key] in p, "expected named dimension")
            lengths.add(f[key])
            used.add(f[key])
        for sx, sy in _signs(f["mirror"]):
            tool = _tool(f, _coordinate(f, "x", sx), _coordinate(f, "y", sy), guards, profiles)
            name = f"tool{len(nodes)}"
            nodes.append(dict(id=name, **tool))
            op = "union" if f["kind"] == "boss" else "cut"
            nodes.append(dict(id=f"result{len(nodes)}", op=op, a=final, b=name))
            final = nodes[-1]["id"]
    require(used == p.keys(), "unused parameter")
    for k in sorted(lengths):
        _positive(guards, k, "length must exceed 0.01 mm")
    graph = dict(
        parameters=p.copy(), nodes=nodes, final=final, metadata=dict(units="mm", guards=guards)
    )
    resolve(graph)
    edits = request.get("edits", [])
    require(
        isinstance(edits, list) and len(edits) <= 16, "expected at most sixteen independent edits"
    )
    baseline = _signature(request, p)
    for edit in edits:
        dimensions(edit)
        resolve(graph, edit)
        require(_signature(request, p | edit) != baseline, "unchanged geometry after edit")
    return graph


def oracle(request, edit):
    """Reference a validated request with CadQuery workplanes and analytic volume."""
    import cadquery as cq

    p = request["parameters"] | (edit or {})
    w, d, t = (p[k] for k in ("width", "depth", "thickness"))
    part = cq.Workplane("XY").box(w, d, t, centered=(True, True, False))
    volume = w * d * t
    for kind, x, y, s in _instances(request, p):
        top = cq.Workplane("XY", origin=(x, y, t)).newObject([part.val()]).pushPoints([(0, 0)])
        if kind.startswith("slot_"):
            length, width = s["length"], s["width"]
            part = top.slot2D(length, width, 90 if kind == "slot_y" else 0).cutBlind(-t - 1)
            volume -= t * ((length - width) * width + math.pi * width**2 / 4)
        elif kind == "square":
            part = top.rect(s["side"], s["side"]).cutBlind(-t - 1)
            volume -= t * s["side"] ** 2
        else:
            diameter = s["diameter"]
            area = math.pi * diameter**2 / 4
            if kind == "boss":
                part = top.circle(diameter / 2).extrude(s["height"])
                volume += area * s["height"]
            elif kind in ("hole", "pocket"):
                part = top.hole(diameter, depth=s.get("recess", t + 1))
                volume -= area * s.get("recess", t)
            else:
                mouth = s["mouth"]
                depth = s.get("recess", (mouth - diameter) / 2)
                volume -= area * (t - depth)
                if kind == "counterbore":
                    part = top.cboreHole(diameter, mouth, depth, depth=t + 1)
                    volume -= math.pi * mouth**2 * depth / 4
                else:
                    angle = math.degrees(2 * math.atan2(mouth - diameter, 2 * depth))
                    part = top.cskHole(diameter, mouth, angle, depth=t + 1)
                    volume -= math.pi * depth * (diameter**2 + diameter * mouth + mouth**2) / 12
    solid = part.val()
    require(
        solid.isValid()
        and len(solid.Solids()) == 1
        and math.isclose(solid.Volume(), volume, rel_tol=1e-8),
        "reference volume or topology mismatch",
    )
    return solid


def export(request, out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("choose a fresh destination")
    graph = compile_graph(request)
    edits = request.get("edits", [])
    out.mkdir(parents=True)
    write_json(out / "request.json", request)
    write_json(out / "design.json", graph)
    (out / "part.py").write_text(resolve(graph)[1])
    # Statically reimport the emitted program. No model output is executed as Python.
    program = extract(out / "part.py")
    targets = []
    for edit in [{}, *edits]:
        target = oracle(request, edit)
        match = compare_shapes(target, build(program, edit or None)[0])
        require(match["ok"], "CadQuery source differs from workplane reference")
        targets.append((target, match["relative_difference"]))
    manifest = out / "job.jsonl"
    write_rows(manifest, [dict(id=".", job=dict(graph, edits=edits))])
    failure = native_batch(manifest, 240)
    if failure:
        raise ValueError(failure)
    result = dict(ok=False, graph_sha256=graph_digest(graph), checks=[])
    check(dict(graph=graph, edits=edits), out, None, result)
    native = json.loads((out / "native.json").read_text())
    require(
        len(native["sketches"]) == sum(n["op"] in ("extrude", "revolve") for n in graph["nodes"])
        and all(s["fully_constrained"] for s in native["sketches"]),
        "expected fully constrained sections",
    )
    for probe, (target, difference) in zip(result["checks"], targets, strict=True):
        probe["cadquery_relative_difference"] = difference
        match = compare_shapes(target, read_shape(out / probe["step"]))
        require(match["ok"], "native STEP differs from workplane reference")
        probe["oracle_relative_difference"] = match["relative_difference"]
    write_json(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export(json.loads(args.request.read_text()), args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(result['checks'])} states. Open {args.output / 'part.FCStd'}")


if __name__ == "__main__":
    main()
