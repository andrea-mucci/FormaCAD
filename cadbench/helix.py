"""Cylindrical right-handed Frenet sweeps with a polygon in the XZ plane."""

import ast
import math
from .design import expression
from .import_cq import arguments, sequence, require
from .sweeps import chain, flag

KEYS = ("pitch", "height", "radius")


def dimensions(pitch, height, radius):
    if (
        not all(1e-5 < x < 1e5 and math.isfinite(x) for x in (pitch, height, radius))
        or not 0.01 <= height / pitch <= 32
    ):
        raise ValueError("unsupported helix dimensions or turn count")


def extract(tree):
    first, *body = tree.body
    require(
        isinstance(first, ast.Import)
        and len(first.names) == 1
        and first.names[0].name == "cadquery",
        "expected CadQuery import",
    )
    alias = first.names[0].asname or "cadquery"
    require(alias != "show_object", "ambiguous import")
    names = {alias, "show_object"}
    params = {}
    wire = path = result = None

    def number(a):
        text = ast.unparse(a)
        expression(text, params)
        return text

    for i, s in enumerate(body):
        if isinstance(s, ast.Expr):
            c = s.value
            require(
                i == len(body) - 1
                and result
                and isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id == "show_object"
                and len(c.args) == 1
                and not c.keywords
                and isinstance(c.args[0], ast.Name)
                and c.args[0].id == result,
                "unsupported helix display",
            )
            continue
        require(
            not result
            and isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name),
            "expected one helix assignment",
        )
        key = s.targets[0].id
        require(key not in names, "reassigned name")
        names.add(key)
        c = s.value
        if not isinstance(c, ast.Call):
            require(not wire, "define dimensions first")
            params[key] = expression(ast.unparse(c), {})[0]
        elif not wire:
            require(ast.unparse(c.func) == alias + ".Wire.makeHelix", "expected cylindrical helix")
            node = dict(
                id="HelicalSweep",
                op="helix",
                **dict(zip(KEYS, map(number, arguments(c, "pitch height radius", 3)))),
            )
            wire = key
        elif not path:
            require(
                ast.unparse(c.func) == alias + ".Workplane" and not c.args,
                "expected Workplane(obj=wire)",
            )
            (obj,) = arguments(c, "obj", 1)
            require(isinstance(obj, ast.Name) and obj.id == wire, "wrong wire")
            path = key
        else:
            plane, steps = chain(c, alias)
            require(
                plane == "XZ" and [k for k, _ in steps] == ["center", "polyline", "close", "sweep"],
                "expected a closed XZ polygon",
            )
            center, poly, close, end = [s for _, s in steps]
            node["center"] = list(map(number, arguments(center, "x y", 2)))
            (points,) = arguments(poly, "listOfXYTuple", 1)
            node["points"] = [list(map(number, sequence(pt))) for pt in sequence(points)]
            require(
                not close.args and not close.keywords and len(end.args) <= 1,
                "unsupported helix options",
            )
            ref, frenet = arguments(end, "path isFrenet", 2)
            require(
                isinstance(ref, ast.Name) and ref.id == path and flag(frenet),
                "expected Frenet sweep along named wire",
            )
            result = key
    require(result, "missing helix result")
    resolve(node, params)
    return dict(
        nodes=[node],
        parameters=params,
        final=node["id"],
        metadata=dict(source_executed=False, output=result, native_dependency="cadbench.helix_fc"),
    )


def resolve(node, params):
    require(
        set(node) == {"id", "op", "center", "points", *KEYS} and node["op"] == "helix",
        "invalid helical sweep",
    )
    values = {k: expression(node[k], params)[0] for k in KEYS}
    dimensions(**values)
    require(
        isinstance(node["points"], list) and 3 <= len(node["points"]) <= 64,
        "expected 3–64 polygon vertices",
    )

    def pair(pt):
        require(isinstance(pt, list) and len(pt) == 2, "expected coordinate pair")
        return [expression(v, params)[0] for v in pt]

    x, z = pair(node["center"])
    pts = [(x + u, z + v) for u, v in map(pair, node["points"])]
    require(
        len(set(pts)) == len(pts) and min(x for x, z in pts) > 1e-5,
        "repeated vertex or axis crossing",
    )
    require(
        max(z for x, z in pts) - min(z for x, z in pts) < values["pitch"] - 1e-5,
        "profile must fit within one pitch",
    )
    return dict(**values, points=pts)


def build(n):
    import cadquery as cq

    path = cq.Wire.makeHelix(**{k: n[k] for k in KEYS})
    section = cq.Wire.makePolygon([(x, 0, z) for x, z in n["points"]], close=True)
    return cq.Solid.sweep(section, [], path, isFrenet=True, transitionMode="right").clean()
