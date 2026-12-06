"""Compile mixed, dimension-driven plate features and verify their edited solids."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from . import affine, finish4
from .affine import expand_parameters as expand_parameters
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
    "tilted_x": ("diameter", "angle"),
    "tilted_y": ("diameter", "angle"),
    "bored_boss": ("diameter", "height", "bore"),
    "recessed_boss": ("diameter", "height", "bore", "recess"),
    "compound": ("diameter", "angle", "tilt"),
    "boss_pocket": ("diameter", "recess"),
    "boss_hole": ("diameter",),
}
# Keep the original training vocabulary stable for earlier checkpoints.
GEOMETRY_SIZES = SIZES | {"rectangle": ("length", "width")}
CHILDREN = ("boss_hole", "boss_pocket")
INCLINED = ("tilted_x", "tilted_y", "compound")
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
    if kind == "rectangle":
        a, b = f["length"], f["width"]
    if kind.startswith("slot_"):
        a, b = f["length"], f["width"]
        _positive(guards, f"{a}-{b}", "slot needs straight sides")
        if kind == "slot_y":
            a, b = b, a
    shape = "rect" if kind in ("slot_x", "slot_y", "square", "rectangle") else "circle"
    profiles.append([shape, x, y, f"{a}/2+0.005", f"{b}/2+0.005"])
    if kind.startswith("slot_"):
        return dict(op="extrude", loops=[loop(dict(f, x=x, y=y))], z=-1, h="thickness+2")
    if kind == "rectangle":
        points = [
            [f"({x}){sx}{a}/2", f"({y}){sy}{b}/2"]
            for sx, sy in [("-", "-"), ("+", "-"), ("+", "+"), ("-", "+"), ("-", "-")]
        ]
        return dict(op="extrude", loops=[points], z=-1, h="thickness+2")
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


def _tools(f, x, y, sx, sy, guards, profiles):
    kind = f["kind"]
    if kind == "compound":
        a = ("-" if sy < 0 else "") + f["angle"]
        b = ("-" if sx < 0 else "") + f["tilt"]
        radius = f["diameter"] + "/2"
        profiles.append([kind, x, y, radius, a, b, "thickness"])
        # At the 35 degree limits, the axial projection onto Z is at least
        # cos(35)^2. The long cutter clears both faces across the entire disk.
        yield (
            "cut",
            dict(
                op="tilted_cylinder",
                axis="xy",
                x=x,
                y=y,
                z="thickness",
                angle=a,
                tilt=b,
                r=radius,
                reach=f"2*(thickness+{radius})+1",
            ),
        )
    elif kind in ("tilted_x", "tilted_y"):
        axis = kind[-1]
        sign = sy if axis == "x" else sx
        angle = ("-" if sign < 0 else "") + f["angle"]
        radius = f["diameter"] + "/2"
        profiles.append([kind, x, y, radius, angle, "thickness"])
        # For |tilt| <= 45 degrees, this axial half-length clears both faces,
        # including the full elliptical opening at the oblique exit.
        yield (
            "cut",
            dict(
                op="tilted_cylinder",
                x=x,
                y=y,
                z="thickness",
                axis=axis,
                angle=angle,
                r=radius,
                reach=f"2*thickness+{radius}+1",
            ),
        )
    elif kind in ("bored_boss", "recessed_boss"):
        yield "union", _tool(dict(f, kind="boss"), x, y, guards, profiles)
        _positive(guards, f"{f['diameter']}/2-{f['bore']}/2", "boss wall must exceed 0.01 mm")
        top = f"thickness+{f['height']}"
        floor = -1
        if kind == "recessed_boss":
            floor = f"{top}-{f['recess']}"
            _positive(guards, floor, "boss recess must leave a floor")
        yield (
            "cut",
            dict(op="cylinder", x=x, y=y, z=floor, r=f["bore"] + "/2", h=f"{top}-({floor})+1"),
        )
    else:
        yield ("union" if kind == "boss" else "cut"), _tool(f, x, y, guards, profiles)


def _instances(request, p):
    """Resolve positions numerically, independently of graph expression generation."""
    bosses = {}
    for i, f in enumerate(request["features"], 1):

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
        sizes = {k: p[v] for k, v in f.items() if k in (*GEOMETRY_SIZES[f["kind"]], "recess")}
        mirror = f["mirror"]
        if f["kind"] == "boss":
            bosses[i] = (x, y, mirror, sizes["height"])
        if f["kind"] in CHILDREN:
            px, py, mirror, sizes["height"] = bosses[f["parent"]]
            x += px
            y += py
        for sx, sy in _signs(mirror):
            actual = sizes.copy()
            if f["kind"] == "compound":
                actual["angle"] *= sy
                actual["tilt"] *= sx
            elif "angle" in actual:
                actual["angle"] *= sy if f["kind"] == "tilted_x" else sx
            yield f["kind"], sx * x, sy * y, actual


def _signature(request, p):
    return (
        tuple(p[k] for k in sorted(STOCK)),
        p["finish_size"] if "finish" in request else None,
        sorted(
            (kind, x, y, tuple(sorted(sizes.items())))
            for kind, x, y, sizes in _instances(request, p)
        ),
    )


def compile_graph(request):
    """Lower validated features into ordinary editable CAD graph nodes."""
    require(
        isinstance(request, dict)
        and set(request) - {"edits", "relations", "finish"} == {"parameters", "features"},
        "expected parameters, features and optional finish, relations and edits",
    )
    p, relations = affine.plan(request)
    require(STOCK <= p.keys(), "missing stock dimensions")
    features = request["features"]
    require(
        isinstance(features, list) and 1 <= len(features) <= 16,
        "expected one to sixteen feature groups",
    )
    coordinates = set()
    angles = set()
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
    if "finish" in request:
        finish = request["finish"]
        finish4.validate(finish)
        require(
            "finish_size" in request["parameters"], "Finish size needs an independent parameter."
        )
        lengths.add("finish_size")
        used.add("finish_size")
        nodes.append(
            dict(
                id="finished_plate",
                op=finish["kind"],
                a=final,
                size=finish["size"],
                selector=finish4.SELECTORS[finish["edges"]],
            )
        )
        final = "finished_plate"
    # Cut inclined holes before adding bosses. Their long construction cylinders
    # extend into free space above the plate, where they must not cut another boss.
    require(all(isinstance(f, dict) for f in features), "unknown feature")
    groups = {}
    for index, f in sorted(
        enumerate(features, 1), key=lambda item: item[1].get("kind") not in INCLINED
    ):
        require(
            isinstance(f, dict) and isinstance(f.get("kind"), str) and f["kind"] in GEOMETRY_SIZES,
            "unknown feature",
        )
        sizes = set(GEOMETRY_SIZES[f["kind"]])
        if f["kind"] == "countersink" and "recess" in f:
            sizes.add("recess")
        child = f["kind"] in CHILDREN
        require(
            set(f)
            == sizes
            | {"kind", "x", "y", "x_from", "y_from", "mirror"}
            | ({"parent"} if child else set()),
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
            coord = ref.removeprefix("-")
            used.add(coord)
            coordinates.add(coord)
        for key in sizes:
            require(isinstance(f[key], str) and f[key] in p, "expected named dimension")
            (angles if key in ("angle", "tilt") else lengths).add(f[key])
            used.add(f[key])
        mirror = f["mirror"]
        if child:
            parent = f["parent"]
            require(
                type(parent) is int
                and 1 <= parent < index
                and features[parent - 1]["kind"] == "boss",
                "child parent must be an earlier plain boss",
            )
            require(
                f["x_from"] == f["y_from"] == "center" and mirror == "none",
                "child uses local center offsets and inherits parent reflection",
            )
            base = features[parent - 1]
            mirror = base["mirror"]
            if parent not in groups:
                r = base["diameter"] + "/2-0.005"
                groups[parent] = [["circle", 0, 0, r, r]]
                guards.append(dict(type="nested", profiles=groups[parent]))
            radius = f["diameter"] + "/2"
            clearance = radius + "+0.005"
            groups[parent].append(["circle", f["x"], f["y"], clearance, clearance])
            top = "thickness+" + base["height"]
            floor = -1
            if f["kind"] == "boss_pocket":
                floor = top + "-" + f["recess"]
                _positive(guards, floor, "child pocket must leave a floor")
        for sx, sy in _signs(mirror):
            x, y = _coordinate(f, "x", sx), _coordinate(f, "y", sy)
            if child:
                x = _coordinate(base, "x", sx) + "+" + x
                y = _coordinate(base, "y", sy) + "+" + y
                tools = [
                    (
                        "cut",
                        dict(op="cylinder", x=x, y=y, z=floor, r=radius, h=f"{top}-({floor})+1"),
                    )
                ]
            else:
                tools = _tools(f, x, y, sx, sy, guards, profiles)
            for op, tool in tools:
                name = f"tool{len(nodes)}"
                nodes.append(dict(id=name, **tool))
                nodes.append(dict(id=f"result{len(nodes)}", op=op, a=final, b=name))
                final = nodes[-1]["id"]
    angles = affine.drivers(angles, relations)
    require(
        angles.isdisjoint(affine.drivers(lengths | coordinates, relations)),
        "angle cannot also be a length",
    )
    require(affine.drivers(used, relations) == p.keys(), "unused parameter")
    for k in sorted(lengths):
        _positive(guards, k, "length must exceed 0.01 mm")
    graph = dict(
        parameters=request["parameters"].copy(),
        nodes=nodes,
        final=final,
        metadata=dict(units="mm", guards=guards),
    )
    if "finish" in request:
        graph["metadata"]["plate_finish"] = finish.copy()
    if relations:
        affine.lower(graph, relations)
    if (
        "finish" in request
        or relations
        or any(f["kind"] in (*CHILDREN, "compound") for f in features)
    ):
        graph["metadata"]["frame_features"] = [f.copy() for f in features]
    if angles:
        graph["metadata"]["degrees"] = sorted(angles & graph["parameters"].keys())
    resolve(graph)
    edits = request.get("edits", [])
    require(
        isinstance(edits, list) and len(edits) <= 16, "expected at most sixteen independent edits"
    )
    baseline = _signature(request, p)
    for edit in edits:
        dimensions(edit)
        resolve(graph, edit)
        require(
            _signature(request, expand_parameters(request, edit)) != baseline,
            "unchanged geometry after edit",
        )
    return graph


def restore_frames(graph, features, relations=None, finish=None):
    """Recover the explicit parent references and all edit guards from the stored intent."""
    rebuilt = compile_graph(
        dict(
            parameters=graph["parameters"],
            features=features,
            relations={} if relations is None else relations,
            **({"finish": finish} if finish is not None else {}),
        )
    )
    require(
        "frame_features" in rebuilt["metadata"]
        and all(graph[k] == rebuilt[k] for k in ("nodes", "final")),
        "stored frame dependencies differ from the solid graph",
    )
    graph["metadata"].update(rebuilt["metadata"])


def oracle(request, edit):
    """Reference a validated request with CadQuery workplanes and analytic volume."""
    import cadquery as cq

    p = expand_parameters(request, edit)
    w, d, t = (p[k] for k in ("width", "depth", "thickness"))
    part = cq.Workplane("XY").box(w, d, t, centered=(True, True, False))
    volume = w * d * t
    if "finish" in request:
        finish = request["finish"]
        finish4.validate(finish)
        size = p[finish["size"]]
        selected = part.edges(finish4.SELECTORS[finish["edges"]])
        require(selected.size() == 4, "Expected four exterior edges.")
        part = selected.fillet(size) if finish["kind"] == "fillet" else selected.chamfer(size)
        volume -= finish4.removed_volume(finish, w, d, t, size)
    for kind, x, y, s in sorted(_instances(request, p), key=lambda item: item[0] not in INCLINED):
        top = cq.Workplane("XY", origin=(x, y, t)).newObject([part.val()]).pushPoints([(0, 0)])
        if kind.startswith("slot_"):
            length, width = s["length"], s["width"]
            part = top.slot2D(length, width, 90 if kind == "slot_y" else 0).cutBlind(-t - 1)
            volume -= t * ((length - width) * width + math.pi * width**2 / 4)
        elif kind == "rectangle":
            part = top.rect(s["length"], s["width"]).cutBlind(-t - 1)
            volume -= t * s["length"] * s["width"]
        elif kind == "square":
            part = top.rect(s["side"], s["side"]).cutBlind(-t - 1)
            volume -= t * s["side"] ** 2
        else:
            diameter = s["diameter"]
            area = math.pi * diameter**2 / 4
            if kind in ("boss", "bored_boss", "recessed_boss"):
                part = top.circle(diameter / 2).extrude(s["height"])
                volume += area * s["height"]
                if "bore" in s:
                    z = t + s["height"]
                    face = (
                        cq.Workplane("XY", origin=(x, y, z))
                        .newObject([part.val()])
                        .pushPoints([(0, 0)])
                    )
                    part = face.hole(s["bore"], depth=s.get("recess", z + 1))
                    volume -= math.pi * s["bore"] ** 2 / 4 * s.get("recess", z)
            elif kind in CHILDREN:
                z = t + s["height"]
                face = (
                    cq.Workplane("XY", origin=(x, y, z))
                    .newObject([part.val()])
                    .pushPoints([(0, 0)])
                )
                part = face.hole(diameter, depth=s.get("recess", z + 1))
                volume -= area * s.get("recess", z)
            elif kind in INCLINED:
                a = math.radians(s["angle"])
                sin = math.sin(a)
                cos = math.cos(a)
                normal = (0, -sin, cos) if kind == "tilted_x" else (sin, 0, cos)
                if kind == "compound":
                    b = math.radians(s["tilt"])
                    normal = (cos * math.sin(b), -sin, cos * math.cos(b))
                    cos = normal[2]
                plane = cq.Plane((x, y, t), normal=normal)
                cutter = (
                    cq.Workplane(plane).circle(diameter / 2).extrude(3 * (t + diameter), both=True)
                )
                part = part.cut(cutter)
                volume -= area * t / cos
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
