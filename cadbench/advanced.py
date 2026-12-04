"""Analytic line/arc profiles and selected edge finishes shared by the builder and emitter."""

import ast
import inspect
import math
from pprint import pformat

PROFILE = {"extrude", "revolve"}
SHELL = {"shell_top", "inner_chamfer"}
FINISH = {"fillet", "chamfer"} | SHELL
OPS = PROFILE | FINISH | {"frustum"}


def profile_solid(op, loops, plane, amount, offset):
    import cadquery as cq

    def vector(point):
        x, y = point
        return (x, 0, y) if plane == "XZ" else (x, y, 0)

    wires = []
    for loop in loops:
        prev = vector(loop[0])
        edges = []
        for item in loop[1:]:
            end = vector(item[-2:])
            if len(item) == 4:
                edge = cq.Edge.makeThreePointArc(prev, vector(item[:2]), end)
            else:
                edge = cq.Edge.makeLine(prev, end)
            edges.append(edge)
            prev = end
        wire = cq.Wire.assembleEdges(edges)
        if not wire.IsClosed() or not wire.isValid() or len(wire.Edges()) != len(edges):
            raise ValueError("invalid or disconnected profile")
        wires.append(wire)
    face = cq.Face.makeFromWires(wires[0], wires[1:])
    if not face.isValid() or face.Area() <= 1e-10 or len(face.Wires()) != len(wires):
        raise ValueError("invalid planar face or inner loop")
    if op == "revolve":
        bounds = face.BoundingBox()
        if bounds.xmin < -1e-6 and bounds.xmax > 1e-6:
            raise ValueError("profile crosses the rotation axis")
        if not 0 < amount <= 360:
            raise ValueError("sweep must be in (0,360] degrees")
        shape = cq.Solid.revolve(wires[0], wires[1:], amount, (0, 0, 0), vector((0, 1)))
    else:
        if amount <= 0:
            raise ValueError("positive extrusion required")
        shape = cq.Solid.extrudeLinear(wires[0], wires[1:], (0, 0, amount))
    if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
        raise ValueError("profile did not produce a single valid solid")
    return shape.translate(offset)


def finish_solid(base, op, size, selector):
    solid = base.Solids()[0]
    edges = solid.Edges()
    if selector == "|Z":
        edges = [
            e for e in edges if e.geomType() == "LINE" and abs(abs(e.tangentAt().z) - 1) < 1e-10
        ]
    elif selector in (">Z", "<Z"):
        z = (max if selector == ">Z" else min)(e.Center().z for e in edges)
        edges = [e for e in edges if abs(e.Center().z - z) <= 1e-7]
    elif selector != "all":
        raise ValueError("unsupported finish selector")
    if not edges or size <= 0:
        raise ValueError("empty edge selection or invalid finish size")
    shape = solid.fillet(size, edges) if op == "fillet" else solid.chamfer(size, None, edges)
    if (
        not shape.isValid()
        or len(shape.Solids()) != 1
        or abs(shape.Volume() - solid.Volume()) <= 1e-10 * solid.Volume()
    ):
        raise ValueError("invalid or ineffective finish")
    return shape


def shell_solid(base, op, size):
    import cadquery as cq

    if len(base.Solids()) != 1:
        raise ValueError("shell requires one solid")
    top = cq.Workplane("XY").newObject([base.Solids()[0]]).faces(">Z")
    if top.size() != 1 or top.val().geomType() != "PLANE":
        raise ValueError("expected a single planar top")
    if op == "shell_top":
        return top.shell(size).val()
    face = top.val()
    if len(face.innerWires()) != 1:
        raise ValueError("expected one inner rim")
    return base.Solids()[0].chamfer(size, None, face.innerWires()[0].Edges())


def compile_node(n, params, seen):
    from .design import expression

    op = n["op"]
    out = dict(id=n["id"], op=op)

    def field(k, default=None):
        v, text = expression(n.get(k, default), params)
        out[k] = v
        return text

    if op == "frustum":
        if set(n) != {"id", "op", "lower", "upper", "h", "z"}:
            raise ValueError("invalid frustum fields")
        a, b, h, z = map(field, ("lower", "upper", "h", "z"))
        if (
            min(out[k] for k in ("lower", "upper", "h")) <= 1e-6
            or abs(out["lower"] - out["upper"]) < 1e-7
        ):
            raise ValueError("degenerate frustum")
        return out, f"cq.Solid.makeCone({a}, {b}, {h}, (0, 0, {z}))"
    if op in FINISH:
        if (
            set(n) != {"id", "op", "a", "size", "selector"}
            or n["a"] not in seen
            or n["selector"] not in ("|Z", ">Z", "<Z", "all")
        ):
            raise ValueError("invalid finish or unresolved operand")
        out.update(a=n["a"], selector=n["selector"])
        size = field("size")
        if op in SHELL:
            if (
                n["selector"] != ">Z"
                or abs(out["size"]) <= 1e-6
                or (op == "inner_chamfer" and out["size"] < 0)
            ):
                raise ValueError("invalid shell feature")
            return out, f"shell_solid({seen[n['a']]}, {op!r}, {size})"
        if out["size"] <= 1e-6:
            raise ValueError("nonpositive or sub-tolerance finish")
        return out, f"finish_solid({seen[n['a']]}, {op!r}, {size}, {n['selector']!r})"
    required = {"id", "op", "loops"} | ({"z", "h"} if op == "extrude" else {"plane", "angle"})
    allowed = required if op == "extrude" else required | set("xyz")
    if not required <= set(n) <= allowed or n.get("plane", "XY") not in ("XY", "XZ"):
        raise ValueError("invalid profile fields or plane")
    loops = n["loops"]
    if not isinstance(loops, list) or not 1 <= len(loops) <= 64 or sum(map(len, loops)) > 512:
        raise ValueError("invalid profile size")
    out["loops"] = []
    sources = []
    for loop in loops:
        if len(loop) < 3 or len(loop[0]) != 2:
            raise ValueError("expected a start and at least two segments")
        pts, code = [], []
        for item in loop:
            if not isinstance(item, (list, tuple)) or len(item) not in (2, 4):
                raise ValueError("expected a line endpoint or arc midpoint and endpoint")
            vals, texts = zip(*(expression(x, params) for x in item))
            pts.append(list(vals))
            code.append("[" + ", ".join(texts) + "]")
        if math.dist(pts[0], pts[-1][-2:]) > 1e-7:
            raise ValueError("open profile")
        out["loops"].append(pts)
        sources.append("[" + ", ".join(code) + "]")
    if op == "revolve":
        out["plane"] = n["plane"]
        amount = field("angle")
        offset = [field(k, 0) for k in "xyz"]
        if not 0 < out["angle"] <= 360:
            raise ValueError("invalid sweep angle")
    else:
        amount = field("h")
        offset = ["0", "0", field("z")]
        if out["h"] <= 1e-6:
            raise ValueError("invalid extrusion height")
    return (
        out,
        f"profile_solid({op!r}, [{', '.join(sources)}], {out.get('plane', 'XY')!r}, {amount}, ({', '.join(offset)}))",
    )


def construct(n, shapes):
    if n["op"] == "frustum":
        import cadquery as cq

        return cq.Solid.makeCone(n["lower"], n["upper"], n["h"], (0, 0, n["z"]))
    if "solver" in n:
        from .solver_bridge import solved_solid

        node = dict(n)
        params = node.pop("resolved_parameters")
        return solved_solid(node, params)
    if n["op"] in SHELL:
        return shell_solid(shapes[n["a"]], n["op"], n["size"])
    if n["op"] in FINISH:
        return finish_solid(shapes[n["a"]], n["op"], n["size"], n["selector"])
    return profile_solid(
        n["op"],
        n["loops"],
        n.get("plane", "XY"),
        n.get("angle", n.get("h")),
        tuple(n.get(k, 0) for k in "xyz"),
    )


def header(graph):
    # The expression strings are data. Only the arithmetic compiler emits executable expressions.
    data = {k: graph[k] for k in ("nodes", "final")}
    if "frame_features" in graph.get("metadata", {}):
        data["frame_features"] = graph["metadata"]["frame_features"]
        if "plate_finish" in graph["metadata"]:
            data["plate_finish"] = graph["metadata"]["plate_finish"]
        if "relations" in graph["metadata"]:
            data["relations"] = graph["metadata"]["relations"]
    if graph.get("metadata", {}).get("history_scope") == "profile_snapshot":
        data["history_scope"] = "profile_snapshot"
    operations = {n["op"] for n in graph["nodes"]}
    lines = ["CAD_GRAPH = " + pformat(data, width=96, sort_dicts=False), ""]
    from .spatial import OPS as spatial_ops

    if operations & spatial_ops:
        return lines + [
            "# Requires this cadbench checkout on the Python import path.",
            "from cadbench.spatial import build as spatial_build",
            "",
        ]
    if any("solver" in n for n in graph["nodes"]):
        return lines + [
            "# Requires this cadbench checkout and its FreeCAD runtime.",
            "from cadbench.solver_bridge import solved_solid",
            "",
        ]
    for kinds, fn in (
        (PROFILE, profile_solid),
        (FINISH - SHELL, finish_solid),
        (SHELL, shell_solid),
    ):
        if operations & kinds:
            lines.append(inspect.getsource(fn))
    return lines


def read_emitted(tree):
    """Accept only the exact compiler template and literal graph/parameter assignments."""
    if not tree.body:
        return None
    first = tree.body[0]
    if not (
        isinstance(first, ast.Assign)
        and len(first.targets) == 1
        and isinstance(first.targets[0], ast.Name)
        and first.targets[0].id == "CAD_GRAPH"
    ):
        return None
    from .design import resolve

    tables = [
        s
        for s in tree.body
        if isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id == "p"
    ]
    if len(tables) != 1:
        raise ValueError("missing or ambiguous parameter table")
    graph = ast.literal_eval(first.value)
    params = ast.literal_eval(tables[0].value)
    if (
        not isinstance(graph, dict)
        or (("relations" in graph or "plate_finish" in graph) and "frame_features" not in graph)
        or set(graph) - {"frame_features", "relations", "plate_finish"}
        not in ({"nodes", "final"}, {"nodes", "final", "history_scope"})
        or not isinstance(params, dict)
    ):
        raise ValueError("invalid emitted graph")
    scope = graph.pop("history_scope", "translated")
    graph.update(
        parameters=params,
        metadata=dict(source_executed=False, canonical_graph=True, history_scope=scope),
    )
    if any(
        isinstance(n, dict) and ("solver" in n or (n.get("op") == "fc_planes" and n.get("live")))
        for n in graph["nodes"]
    ):
        graph["metadata"]["history_scope"] = "original_constraints"
    if "frame_features" in graph:
        from .unified_geometry import restore_frames

        restore_frames(
            graph,
            graph.pop("frame_features"),
            graph.pop("relations", None),
            graph.pop("plate_finish", None),
        )
    _, code = resolve(graph)
    expected = ast.parse(code)
    # Allow a user to type an integer instead of its equivalent float in p.
    if not isinstance(tables[0].value, ast.Dict) or len(params) != len(tables[0].value.keys):
        raise ValueError("invalid or duplicate parameters")
    for stmt in expected.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "p"
        ):
            stmt.value = tables[0].value
    if ast.dump(tree) != ast.dump(expected):
        raise ValueError("modified generated program")
    return graph
