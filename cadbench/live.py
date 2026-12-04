"""Recover constrained multi-sketch bodies on origin planes with external projections."""

import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from .solver_schema import compile_bindings, finite, identifier, require

PLANES = {
    "YZ_Plane": (0.5, 0.5, 0.5, 0.5),
    "XY_Plane": (0, 0, 0, 1),
    "XZ_Plane": (math.sqrt(0.5), 0, 0, math.sqrt(0.5)),
}


def drivers(node):
    params = {}
    seen = set()
    require(1 < len(node["steps"]) <= 32, "unsupported live history length")
    for i, s in enumerate(node["steps"]):
        name = identifier(s["sketch"])
        require(name not in seen and name.startswith("Sketch"), "duplicate or invalid sketch")
        require(s["plane"] in PLANES, "unsupported origin plane")
        require(
            s["kind"] in ("add", "cut") and (i or s["kind"] == "add") and s["sign"] in (-1, 1),
            "invalid extrusion",
        )
        if s["length"] is not None:
            key = identifier(s["length"])
            require(key not in params and key.endswith("_Length"), "invalid feature length")
            params[key] = finite(s["depth"])
            require(params[key] > 0, "nonpositive depth")
        else:
            require(s["kind"] == "cut", "unsupported through pad")
        links = s["external"]
        require(len(links) <= 32, "too many external references")
        for target, edge in links:
            require(
                target in seen and re.fullmatch(r"Edge[1-9][0-9]{0,3}", edge),
                "invalid external edge",
            )
        dimensions, _, units = compile_bindings(
            dict(
                sketch=name,
                geometry=s["geometry"],
                constraints=s["constraints"],
                source_reversed=False,
                expressions={},
            ),
            external_count=len(links),
        )
        require(set(units.values()) == {"mm"}, "unsupported angular driver")
        for key, value in dimensions.items():
            params[name + key.removeprefix("Sketch")] = value
        seen.add(name)
    return params


def validate(node, params):
    require(node.get("live") is True and node["op"] == "fc_planes", "invalid live recipe")
    require(params.keys() == drivers(node).keys(), "unexpected live drivers")
    for key, v in params.items():
        require(
            type(v) in (int, float) and (finite(v) > 0 or not key.endswith("_Length")),
            "invalid live driver",
        )


def recover(graph, ps):
    m = graph["metadata"]
    require(not any(m["expressions"].values()), "expressions outside supported live subset")
    steps = []
    for s in graph["nodes"][0]["steps"]:
        require(s["kind"] in ("add", "cut") and not s["mid"], "unsupported live feature")
        name = s["sketch"]
        f = m["attached_frames"][name]
        require(f["mode"] == 5 and len(f["support"]) == 1, "expected principal plane")
        ref = f["support"][0]
        plane = ref["obj"]
        require(plane in PLANES and not ref.get("sub"), "expected origin support")
        require(
            math.hypot(*f["origin"]) < 1e-9 and math.dist(f["rotation"], PLANES[plane]) < 1e-9,
            "offset or reversed plane",
        )
        constraints = ps[name]["Constraints"].find("ConstraintList")
        require(
            len(f["constraints"]) == len(constraints) == int(constraints.get("count")),
            "incomplete constraints",
        )
        geometry = []
        for g in f["geometry"]:
            require(len(g["values"]) == 1, "ambiguous geometry")
            geometry.append(
                dict(
                    kind=g["type"].removeprefix("Part::Geom"),
                    construction=g["construction"],
                    values=g["values"][0],
                )
            )
        steps.append(
            dict(
                sketch=name,
                plane=plane,
                geometry=geometry,
                constraints=f["constraints"],
                external=[[r["obj"], r["sub"]] for r in f["external"]],
                kind=s["kind"],
                sign=s["sign"],
                length=s["length"],
                depth=graph["parameters"].get(s["length"]),
            )
        )
    require(any(s["external"] for s in steps), "no cross-sketch projection")
    node = dict(id="body", op="fc_planes", live=True, steps=steps)
    return dict(
        nodes=[node],
        final="body",
        parameters=drivers(node),
        metadata=dict(
            m,
            history_scope="original_constraints",
            scope="Native principal-plane attachments, external edges and original sketch constraints. Tested edits require independent verification.",
        ),
    )


def solved(node, params):
    validate(node, params)
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        request, result = Path(tmp) / "request.json", Path(tmp) / "result.json"
        request.write_text(
            json.dumps(dict(nodes=[node], final=node["id"], parameters=params), allow_nan=False)
        )
        proc = subprocess.run(
            [root / "scripts/freecad-python", root / "cadbench/live_fc.py", request, result],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode or not result.exists():
            raise ValueError(
                "multi-sketch solve failed "
                + (proc.stderr or proc.stdout)[-1000:].decode(errors="replace")
            )
        return json.loads(result.read_text())
