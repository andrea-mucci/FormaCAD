"""Editable top-face counterbores and countersinks from dimensioned radial sections."""

import argparse
import json
import math
from pathlib import Path

from .design import build, compare_shapes, resolve
from .fixtures import write_json, write_rows
from .hybrid_native import check, graph_digest, native_batch, require
from .phase1 import read_shape
from .placement import STOCK, dimensions


def compile_graph(request):
    """Revolve a stepped or tapered XZ section per opening, then subtract it."""
    require(
        isinstance(request, dict)
        and set(request) in ({"parameters", "holes"}, {"parameters", "holes", "edits"}),
        "expected parameters, holes and optional edits",
    )
    p = request["parameters"]
    dimensions(p)
    require(STOCK <= p.keys(), "missing stock dimensions")
    used = set(STOCK)
    sizes = set(STOCK)
    holes = request["holes"]
    require(isinstance(holes, list) and 1 <= len(holes) <= 16, "expected one to sixteen holes")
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
    outlines = [["rect", 0, 0, "width/2-0.005", "depth/2-0.005"]]
    guards = [dict(type="nested", profiles=outlines)]
    final = "plate"
    for i, hole in enumerate(holes):
        require(
            isinstance(hole, dict) and hole.get("kind") in ("counterbore", "countersink"),
            "expected counterbore or countersink",
        )
        flat = hole["kind"] == "counterbore"
        fields = {"kind", "x", "y", "diameter", "mouth"}
        if flat or "recess" in hole:
            fields.add("recess")
        require(set(hole) == fields, "wrong hole fields")
        for field in fields - {"kind", "x", "y"}:
            name = hole[field]
            require(isinstance(name, str) and name in p, "expected a named dimension")
            sizes.add(name)
            used.add(name)
        for field in ("x", "y"):
            pos = hole[field]
            if type(pos) in (int, float) and pos == 0:
                continue
            require(
                isinstance(pos, str) and pos.removeprefix("-") in p,
                "expected zero or signed coordinate parameter",
            )
            used.add(pos.removeprefix("-"))
        x, y = hole["x"], hole["y"]
        r = hole["diameter"] + "/2"
        R = hole["mouth"] + "/2"
        # With no explicit taper depth the radial difference drives a 90 degree seat.
        recess = hole.get("recess", f"({R}-{r})")
        floor = f"thickness-{recess}"
        guards.extend(
            dict(type="positive", expression=e, reason=msg)
            for e, msg in [
                (f"{R}-{r}-0.01", "mouth must exceed bore radius by more than 0.01 mm"),
                (f"{recess}-0.01", "recess too shallow"),
                (f"{floor}-0.01", "recess leaves insufficient through-hole wall"),
            ]
        )
        outlines.append(["circle", x, y, R + "+0.005", R + "+0.005"])
        # Extend both ends outside stock. Continue the taper above the top face
        # without introducing a coincident circular edge on the face.
        top = R if flat else f"{R}+({R}-{r})/{recess}"
        loop = [[0, -1], [r, -1], [r, floor]]
        if flat:
            loop.append([R, floor])
        loop.extend([[top, "thickness+1"], [0, "thickness+1"], [0, -1]])
        tool = f"profile{i}"
        cut = f"cut{i}"
        nodes.append(
            dict(id=tool, op="revolve", plane="XZ", angle=360, loops=[loop], x=x, y=y, z=0)
        )
        nodes.append(dict(id=cut, op="cut", a=final, b=tool))
        final = cut
    require(p.keys() == used, "unused parameter")
    guards.extend(
        dict(type="positive", expression=f"{k}-0.01", reason="length must exceed 0.01 mm")
        for k in sorted(sizes)
    )
    graph = dict(parameters=p, nodes=nodes, final=final, metadata=dict(units="mm", guards=guards))
    resolve(graph)
    edits = request.get("edits", [])
    require(
        isinstance(edits, list) and len(edits) <= 16, "expected at most sixteen independent edits"
    )
    for edit in edits:
        dimensions(edit)
        resolve(graph, edit)
        require(p | edit != p, "unchanged edit")
    return graph


def oracle(request, edit):
    """Use CadQuery's drilling operations and a separate analytic volume calculation."""
    import cadquery as cq

    p = request["parameters"] | edit
    w, d, t = (p[k] for k in ("width", "depth", "thickness"))
    part = cq.Workplane("XY").box(w, d, t, centered=(True, True, False))
    volume = w * d * t

    def coord(ref):
        if ref == 0:
            return 0
        return -p[ref[1:]] if ref.startswith("-") else p[ref]

    for h in request["holes"]:
        # Each workplane uses the projected global origin even on an asymmetric top.
        top = (
            cq.Workplane("XY", origin=(0, 0, t))
            .newObject([part.val()])
            .pushPoints([(coord(h["x"]), coord(h["y"]))])
        )
        a, b = p[h["diameter"]], p[h["mouth"]]
        depth = p[h["recess"]] if "recess" in h else (b - a) / 2
        volume -= math.pi * a * a * (t - depth) / 4
        if h["kind"] == "counterbore":
            part = top.cboreHole(a, b, depth, depth=t + 1)
            volume -= math.pi * b * b * depth / 4
        else:
            angle = math.degrees(2 * math.atan2(b - a, 2 * depth))
            part = top.cskHole(a, b, angle, depth=t + 1)
            volume -= math.pi * (a * a + a * b + b * b) * depth / 12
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
    targets = []
    for edit in [{}, *edits]:
        target = oracle(request, edit)
        require(
            compare_shapes(target, build(graph, edit or None)[0])["ok"],
            "revolved sections differ from drilling operations",
        )
        targets.append(target)
    out.mkdir(parents=True)
    write_json(out / "request.json", request)
    write_json(out / "design.json", graph)
    (out / "part.py").write_text(resolve(graph)[1])
    manifest = out / "job.jsonl"
    write_rows(manifest, [dict(id=".", job=dict(graph, edits=edits))])
    failure = native_batch(manifest, 240)
    if failure:
        raise ValueError(failure)
    result = dict(ok=False, graph_sha256=graph_digest(graph), checks=[])
    check(dict(graph=graph, edits=edits), out, None, result)
    native = json.loads((out / "native.json").read_text())
    require(
        len(native["sketches"]) == len(request["holes"])
        and all(s["fully_constrained"] for s in native["sketches"]),
        "expected fully constrained sections",
    )
    for probe, target in zip(result["checks"], targets, strict=True):
        match = compare_shapes(target, read_shape(out / probe["step"]))
        require(match["ok"], "native STEP differs from drilling operations")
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
