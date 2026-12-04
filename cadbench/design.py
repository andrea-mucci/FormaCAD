"""Phase 1 solid graph. Lengths are in mm in the source frame."""

import ast
import math
import operator
import re
from . import advanced, spatial

FIELDS = {"box": "xyzwdh", "cylinder": "xyzrh"}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def number(v):
    if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e9:
        raise ValueError("expected finite bounded number")
    return float(v)


def expression(value, params):
    """Evaluate and emit equivalent arithmetic. Never interpolate raw source into code."""
    if type(value) is not str:
        v = number(value)
        return v, repr(v)
    if len(value) > 4096:
        raise ValueError("expression too long")
    tree = ast.parse(value.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 512:
        raise ValueError("expression too complex")

    def visit(n):
        if isinstance(n, ast.Constant):
            v = number(n.value)
            return v, repr(v)
        if isinstance(n, ast.Name) and n.id in params:
            return number(params[n.id]), f"p[{n.id!r}]"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            a, s = visit(n.operand)
            return (-a, f"(-{s})") if isinstance(n.op, ast.USub) else (a, s)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, x = visit(n.left)
            b, y = visit(n.right)
            op = type(n.op)
            symbol = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[op]
            return number(OPS[op](a, b)), f"({x} {symbol} {y})"
        raise ValueError("unknown parameter or unsupported arithmetic")

    return visit(tree.body)


def validate_edits(graph, edit=None):
    """Check assumptions made when lowering profiles and selectors to CSG."""

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    params = graph["parameters"] | (edit or {})
    if relations := graph.get("metadata", {}).get("relations"):
        from .affine import expand_parameters

        # Enforce bounds on independent, intermediate and final values after every edit.
        expand_parameters(dict(parameters=graph["parameters"], relations=relations), edit)

    def val(s):
        return expression(s, params)[0]

    def profile(raw):
        kind, *fields = raw
        if kind == "compound":
            x, y, r, angle, tilt, t = map(val, fields)
            require(max(abs(angle), abs(tilt)) <= 35, "compound rotation outside ±35 degrees")
            require(r > 0 and t > 0, "nonpositive compound dimensions")
            # Parallel horizontal sections are ellipses translated along the bore.
            a, b = map(math.radians, (angle, tilt))
            u, v = -math.tan(b), math.tan(a) / math.cos(b)
            dx, dy = t * u / 2, t * v / 2
            return (
                "rect",
                x + dx,
                y + dy,
                abs(dx) + r * math.hypot(1, u) + 0.005,
                abs(dy) + r * math.hypot(1, v) + 0.005,
            )
        if kind in ("tilted_x", "tilted_y"):
            x, y, r, angle, t = map(val, fields)
            require(abs(angle) <= 45, "tilt outside ±45 degrees")
            require(r > 0 and t > 0, "nonpositive tilted dimensions")
            # Bound the whole oblique hole including both elliptical footprints.
            a = math.radians(angle)
            half = t * math.tan(a) / 2
            wide = r / math.cos(a) + abs(half) + 0.005
            if kind == "tilted_x":
                return "rect", x, y + half, r + 0.005, wide
            return "rect", x - half, y, wide, r + 0.005
        x, y, a, b = map(val, fields)
        require(a > 0 and b > 0, "nonpositive profile dimension")
        return kind, x, y, a, b

    def inside(outer, inner):
        k, x, y, a, b = outer
        t, u, v, c, d = inner
        dx, dy = abs(u - x), abs(v - y)
        if k == "rect":
            return dx + c < a and dy + d < b
        if t == "circle":
            return math.hypot(dx, dy) + c < a
        return math.hypot(dx + c, dy + d) < a

    def apart(left, right):
        k, x, y, a, b = left
        t, u, v, c, d = right
        dx, dy = abs(u - x), abs(v - y)
        if k == t == "rect":
            return dx > a + c or dy > b + d
        if k == t == "circle":
            return math.hypot(dx, dy) > a + c
        if k == "circle":
            return apart(right, left)
        return math.hypot(max(dx - a, 0), max(dy - b, 0)) > c

    metadata = graph.get("metadata", {})
    if "plate_finish" in metadata:
        from .finish4 import clearance

        stock = metadata["guards"][0]
        clearance(
            metadata["plate_finish"],
            params["width"],
            params["depth"],
            params["thickness"],
            params["finish_size"],
            map(profile, stock["profiles"][1:]),
        )
    for guard in metadata.get("guards", []):
        if guard["type"] == "positive":
            require(val(guard["expression"]) > 0, guard["reason"])
        elif guard["type"] in ("nested", "separate"):
            holes = list(map(profile, guard["profiles"]))
            outer = holes.pop(0) if guard["type"] == "nested" else None
            for i, hole in enumerate(holes):
                if outer:
                    require(inside(outer, hole), "inner profile must stay inside outer profile")
                require(all(apart(hole, prev) for prev in holes[:i]), "overlapping inner profiles")
        else:
            raise ValueError("unknown profile topology guard")


def resolve(graph, edit=None):
    params = graph["parameters"].copy()
    if len(params) > 256 or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,127}", k) for k in params
    ):
        raise ValueError("invalid parameter names or count")
    if edit is not None:
        if not edit or not edit.keys() <= params.keys():
            raise ValueError("empty edit or unknown parameter")
        params.update(edit)
    params = {k: number(v) for k, v in params.items()}
    if not 1 <= len(graph["nodes"]) <= 512:
        raise ValueError("invalid graph size")
    if graph.get("metadata", {}).get("guards"):
        validate_edits(graph, edit)
    seen, dependencies, resolved = {}, {}, []
    code = [
        "import cadquery as cq",
        "",
        "# Edit p and rerun. Lengths use mm and sweep angles use degrees.",
        "p = " + repr(params),
        "",
    ]
    for i, n in enumerate(graph["nodes"]):
        key, op = n["id"], n["op"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("missing or duplicate feature ID")
        out = dict(id=key, op=op)
        if op in FIELDS:
            if set(n) != {"id", "op", *FIELDS[op]}:
                raise ValueError("unexpected primitive fields")
            expr = {}
            for f in FIELDS[op]:
                v, expr[f] = expression(n[f], params)
                if f not in "xyz" and v <= 1e-6:
                    raise ValueError("nonpositive or sub-tolerance dimension")
                out[f] = v
            pos = ", ".join(expr[f] for f in "xyz")
            args = ", ".join(expr[f] for f in FIELDS[op][3:])
            method = "makeBox" if op == "box" else "makeCylinder"
            line = f"cq.Solid.{method}({args}, ({pos}))"
            dependencies[key] = set()
        elif op == "tilted_cylinder":
            compound = n.get("axis") == "xy"
            fields = ("x", "y", "z", "r", "angle", "reach") + (("tilt",) if compound else ())
            if set(n) != {"id", "op", "axis", *fields} or n["axis"] not in ("x", "y", "xy"):
                raise ValueError("invalid tilted cylinder")
            out["axis"] = n["axis"]
            expr = {}
            for f in fields:
                out[f], expr[f] = expression(n[f], params)
            limit = 35 if compound else 45
            if (
                min(out["r"], out["reach"]) <= 1e-6
                or max(abs(out["angle"]), abs(out.get("tilt", 0))) > limit
            ):
                raise ValueError("invalid tilted radius, reach or angle")
            reach = expr["reach"]
            pos = ", ".join(expr[f] for f in "xyz")
            line = f"cq.Solid.makeCylinder({expr['r']},2*{reach},(0,0,-{reach}))"
            for axis, field in zip(n["axis"], ("angle", "tilt")):
                vector = (1, 0, 0) if axis == "x" else (0, 1, 0)
                line += f".rotate((0,0,0),{vector},{expr[field]})"
            line += f".translate(({pos}))"
            dependencies[key] = set()
        elif op in spatial.OPS:
            if len(graph["nodes"]) != 1:
                raise ValueError("expected one spatial recipe")
            out["resolved"] = spatial.resolve(n, params)
            line = "spatial_build(CAD_GRAPH['nodes'][0], p)"
            dependencies[key] = set()
        elif "solver" in n:
            from .solver_schema import validate

            if len(graph["nodes"]) != 1 or op not in advanced.PROFILE:
                raise ValueError("expected one solved profile")
            validate(n, params)
            out = dict(n, resolved_parameters=params)
            line = "solved_solid(CAD_GRAPH['nodes'][0], p)"
            dependencies[key] = set()
        elif op in advanced.OPS:
            out, line = advanced.compile_node(n, params, seen)
            dependencies[key] = (
                ({n["a"]} | dependencies[n["a"]]) if op in advanced.FINISH else set()
            )
        elif op in ("cut", "union"):
            if set(n) != {"id", "op", "a", "b"} or any(n[f] not in seen for f in ("a", "b")):
                raise ValueError("Boolean requires two earlier operands")
            a, b = n["a"], n["b"]
            dependencies[key] = {a, b} | dependencies[a] | dependencies[b]
            out.update(a=a, b=b)
            method = "cut" if op == "cut" else "fuse"
            line = f"{seen[a]}.{method}({seen[b]})"
        else:
            raise ValueError(f"unsupported operation {op!r}")
        seen[key] = f"s{i}"
        code.append(f"s{i} = {line}")
        resolved.append(out)
    final = graph["final"]
    if final not in seen or dependencies[final] | {final} != set(seen):
        raise ValueError("missing final feature or disconnected history")
    code.extend(
        [
            "",
            f"result = cq.Workplane('XY').newObject([{seen[final]}])",
            "if 'show_object' in globals():",
            "    show_object(result)",
            "",
        ]
    )
    if "frame_features" in graph.get("metadata", {}) or any(
        n["op"] in advanced.OPS | spatial.OPS | {"tilted_cylinder"} for n in resolved
    ):
        code = advanced.header(graph) + code
    return resolved, "\n".join(code)


def metrics(shape):
    from .geometry import _bounds

    if shape.wrapped.IsNull() or not shape.isValid() or len(shape.Solids()) != 1:
        raise ValueError("expected one valid solid")
    solid = shape.Solids()[0]
    if any(
        len(getattr(shape, k)()) != len(getattr(solid, k)()) for k in ("Faces", "Edges", "Vertices")
    ):
        raise ValueError("stray geometry alongside solid")
    volume, bounds = solid.Volume(), _bounds(solid)
    if not math.isfinite(volume) or volume <= 0 or not all(math.isfinite(x) for x in bounds):
        raise ValueError("invalid volume or bounds")
    return dict(volume_mm3=volume, bounds_mm=bounds, faces=len(solid.Faces()))


def build(graph, edit=None):
    import cadquery as cq

    nodes, code = resolve(graph, edit)
    shapes = {}
    for n in nodes:
        op = n["op"]
        if op in FIELDS:
            pos = tuple(n[f] for f in "xyz")
            fn = cq.Solid.makeBox if op == "box" else cq.Solid.makeCylinder
            s = fn(*(n[f] for f in FIELDS[op][3:]), pos)
        elif op == "tilted_cylinder":
            reach = n["reach"]
            s = cq.Solid.makeCylinder(n["r"], 2 * reach, (0, 0, -reach))
            for axis, field in zip(n["axis"], ("angle", "tilt")):
                vector = (1, 0, 0) if axis == "x" else (0, 1, 0)
                s = s.rotate((0, 0, 0), vector, n[field])
            s = s.translate(tuple(n[k] for k in "xyz"))
        elif op in spatial.OPS:
            s = spatial.module(op).build(n["resolved"])
        elif op in advanced.OPS:
            s = advanced.construct(n, shapes)
        else:
            a, b = shapes[n["a"]], shapes[n["b"]]
            s = a.cut(b) if op == "cut" else a.fuse(b)
        m = metrics(s)
        if op in ("cut", "union"):
            change = m["volume_mm3"] - a.Volume()
            if (change if op == "union" else -change) <= 1e-10 * a.Volume():
                raise ValueError(f"ineffective {op} at {n['id']}")
        shapes[n["id"]] = s
    return shapes[graph["final"]], code


def compare_shapes(a, b):
    from .geometry import compare, MM, _cylinders, _near

    ma, mb = metrics(a), metrics(b)
    result = compare(a, b)
    delta = max(abs(x - y) for x, y in zip(ma["bounds_mm"], mb["bounds_mm"]))
    result.update(max_bound_error_mm=delta, reference=ma, candidate=mb)
    left, right = _cylinders(a, spatial=True), _cylinders(b, spatial=True)
    result.update(reference_cylinders=left, candidate_cylinders=right)
    if result["status"] != "inconclusive" and (
        len(left) != len(right)
        or any(not any(_near(x, y) for y in right) for x in left)
        or any(not any(_near(y, x) for x in left) for y in right)
    ):
        result.update(ok=False, status="fail", error="cylinder position or radius mismatch")
    if delta > MM and result["status"] != "inconclusive":
        result.update(ok=False, status="fail", error="absolute bounding box mismatch")
    return result
