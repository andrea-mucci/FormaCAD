"""Compile explicit offset holes and round-ended slots into one driven FreeCAD sketch."""

import argparse
import json
import keyword
import math
from pathlib import Path
import re

from .design import build, compare_shapes, resolve
from .fixtures import write_json, write_rows
from .hybrid_native import check, graph_digest, native_batch, require
from .phase1 import read_shape

STOCK = {"width", "depth", "thickness"}


def dimensions(p):
    require(isinstance(p, dict) and len(p) <= 64, "expected at most 64 parameters")
    for k, v in p.items():
        require(
            isinstance(k, str)
            and re.fullmatch("[a-z][a-z0-9_]{0,30}", k)
            and not keyword.iskeyword(k),
            "invalid parameter name",
        )
        require(
            type(v) in (int, float) and -1000 <= v <= 1000,
            "expected finite millimetres within ±1000",
        )


def loop(f):
    """Each four-coordinate segment gives a point on an arc and its endpoint."""
    x, y = f["x"], f["y"]
    if f["kind"] == "slot_y":
        # Exchange local axes to rotate the symmetric profile.
        x, y = y, x
    if f["kind"] == "hole":
        r = f["diameter"] + "/2"
        return [
            [x + "+" + r, y],
            [x, y + "+" + r, x + "-" + r, y],
            [x, y + "-" + r, x + "+" + r, y],
        ]
    w, length = f["width"], f["length"]
    a = f"({length}-{w})/2"
    left, right = f"{x}-{a}", f"{x}+{a}"
    low, high = f"{y}-{w}/2", f"{y}+{w}/2"
    points = [
        [left, low],
        [right, low],
        [f"{x}+{length}/2", y, right, high],
        [left, high],
        [f"{x}-{length}/2", y, left, low],
    ]
    if f["kind"] == "slot_y":
        return [[v for pair in zip(row[1::2], row[::2]) for v in pair] for row in points]
    return points


def compile_graph(request):
    require(
        isinstance(request, dict)
        and set(request) in ({"parameters", "openings"}, {"parameters", "openings", "edits"}),
        "expected parameters, openings and optional edits",
    )
    p, features = request["parameters"], request["openings"]
    dimensions(p)
    require(STOCK <= p.keys(), "missing stock dimensions")
    require(
        isinstance(features, list) and 1 <= len(features) <= 16,
        "expected one to sixteen through openings",
    )
    used = set(STOCK)
    lengths = set(STOCK)
    edges = [
        ["-width/2", "-depth/2"],
        ["width/2", "-depth/2"],
        ["width/2", "depth/2"],
        ["-width/2", "depth/2"],
        ["-width/2", "-depth/2"],
    ]
    loops = [edges]
    profiles = [["rect", 0, 0, "width/2-0.005", "depth/2-0.005"]]
    guards = [dict(type="nested", profiles=profiles)]
    for feature in features:
        require(
            isinstance(feature, dict) and feature.get("kind") in ("hole", "slot_x", "slot_y"),
            "unknown opening",
        )
        hole = feature["kind"] == "hole"
        sizes = {"diameter"} if hole else {"length", "width"}
        require(set(feature) == sizes | {"kind", "x", "y"}, "wrong opening fields")
        f = feature.copy()
        for k in ("x", "y"):
            if type(f[k]) in (int, float) and f[k] == 0:
                f[k] = "0"
            else:
                require(
                    isinstance(f[k], str) and f[k].removeprefix("-") in p,
                    "expected zero or signed center parameter",
                )
                used.add(f[k].removeprefix("-"))
        for k in sizes:
            require(isinstance(f[k], str) and f[k] in p, "expected a named length")
            lengths.add(f[k])
            used.add(f[k])
        if hole:
            a = b = f["diameter"]
        else:
            a, b = f["length"], f["width"]
            guards.append(
                dict(
                    type="positive", expression=f"{a}-{b}-0.01", reason="slot needs straight sides"
                )
            )
            if f["kind"] == "slot_y":
                a, b = b, a
        profiles.append(
            ["circle" if hole else "rect", f["x"], f["y"], a + "/2+0.005", b + "/2+0.005"]
        )
        loops.append(loop(f))
    require(used == p.keys(), "unused parameter")
    guards.extend(
        dict(type="positive", expression=k + "-0.01", reason="length must exceed 0.01 mm")
        for k in sorted(lengths)
    )
    graph = dict(
        parameters=p,
        nodes=[dict(id="plate", op="extrude", loops=loops, z=0, h="thickness")],
        final="plate",
        metadata=dict(units="mm", guards=guards),
    )
    resolve(graph)
    edits = request.get("edits", [])
    require(
        isinstance(edits, list) and len(edits) <= 16, "expected at most sixteen independent edits"
    )
    for edit in edits:
        dimensions(edit)
        resolve(graph, edit)
        require(p | edit != p, "unchanged parameters")
    return graph


def oracle(request, edit):
    """Independent Boolean cuts with CadQuery's built-in slot profile and analytic area."""
    import cadquery as cq

    p = request["parameters"] | edit

    def xy(key):
        if key == 0:
            return 0
        return -p[key[1:]] if key.startswith("-") else p[key]

    w, d, h = p["width"], p["depth"], p["thickness"]
    area = w * d
    solid = cq.Workplane("XY").rect(w, d).extrude(h).val()
    for f in request["openings"]:
        tool = cq.Workplane("XY", origin=(xy(f["x"]), xy(f["y"]), -1))
        if f["kind"] == "hole":
            radius = p[f["diameter"]] / 2
            tool = tool.circle(radius)
            area -= math.pi * radius**2
        else:
            length, width = p[f["length"]], p[f["width"]]
            tool = tool.slot2D(length, width, 90 if f["kind"] == "slot_y" else 0)
            area -= math.pi * (width / 2) ** 2 + width * (length - width)
        solid = solid.cut(tool.extrude(h + 2).val())
    require(
        solid.isValid()
        and len(solid.Solids()) == 1
        and math.isclose(solid.Volume(), area * h, rel_tol=1e-8),
        "invalid reference or unexpected volume",
    )
    return solid


def export(request, out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("choose a fresh destination")
    graph = compile_graph(request)
    edits = request.get("edits", [])
    refs = []
    for edit in [{}, *edits]:
        target = oracle(request, edit)
        require(
            compare_shapes(target, build(graph, edit or None)[0])["ok"],
            "sketch differs from independent cuts",
        )
        refs.append(target)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "request.json", request)
    write_json(out / "design.json", graph)
    (out / "part.py").write_text(resolve(graph)[1])
    manifest = out / "job.jsonl"
    write_rows(manifest, [dict(id=".", job=dict(graph, edits=edits))])
    failure = native_batch(manifest, 180)
    if failure:
        raise ValueError(failure)
    result = dict(ok=False, graph_sha256=graph_digest(graph), checks=[])
    check(dict(graph=graph, edits=edits), out, None, result)
    for probe, target in zip(result["checks"], refs, strict=True):
        match = compare_shapes(target, read_shape(out / probe["step"]))
        require(match["ok"], "native STEP differs from independent cuts")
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
