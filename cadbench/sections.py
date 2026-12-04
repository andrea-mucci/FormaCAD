"""Read one interpolated profile extrusion or one parallel-section loft, without execution."""

import ast
import math

from .design import expression


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def extract(tree):
    from .import_cq import Reader, arguments, literal, sequence, span

    methods = {
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    if not ({"spline", "loft"} & methods) or "sweep" in methods:
        return None
    reader = Reader(tree)
    require(
        tree.body
        and isinstance(tree.body[0], ast.Import)
        and len(tree.body[0].names) == 1
        and tree.body[0].names[0].name == "cadquery",
        "expected one CadQuery import",
    )
    alias = tree.body[0].names[0].asname or "cadquery"
    lists = {}
    calls = []
    current = None
    shown = False
    require(alias != "show_object", "ambiguous CadQuery alias")
    names = {alias, "show_object"}
    for stmt in tree.body[1:]:
        require(not shown, "unexpected statement after display")
        if isinstance(stmt, ast.Expr):
            c = stmt.value
            require(
                isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id == "show_object"
                and len(c.args) == 1
                and isinstance(c.args[0], ast.Name)
                and c.args[0].id == current
                and not c.keywords,
                "only display of the final part is supported",
            )
            shown = True
            continue
        require(
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name),
            "expected one named assignment",
        )
        key = stmt.targets[0].id
        require(key not in names or key == current, "reassigned input")
        value = stmt.value
        require(
            all(n.id in names for n in ast.walk(value) if isinstance(n, ast.Name)),
            "forward or unknown reference",
        )
        names.add(key)
        if isinstance(value, (ast.List, ast.Tuple)):
            require(key != current, "overwritten workplane")
            lists[key] = value
        elif not isinstance(value, ast.Call):
            require(
                key != current
                and (
                    type(literal(value)) in (int, float)
                    or isinstance(value, ast.UnaryOp)
                    and type(literal(value.operand)) in (int, float)
                ),
                "expected a named scalar literal",
            )
            reader.names[key] = reader.parameter(key, reader.scalar(value).value)
            reader.parameter_spans[key] = span(value)
        else:
            chain = []
            while isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                chain.append(value)
                value = value.func.value
            require(
                chain and isinstance(value, ast.Name) and value.id == (current or alias),
                "expected a single uninterrupted workplane chain",
            )
            calls.extend(reversed(chain))
            current = key

    generated = []

    def field(n, key):
        value = reader.scalar(n)
        if any(isinstance(t, ast.Name) for t in ast.walk(n)):
            return value.text
        while key in names or key in reader.params:
            key += "_"
        generated.append(key)
        reader.parameter_spans[key] = span(n)
        return reader.parameter(key, value.value).text

    def point(pair, key):
        require(len(pair) == 2, "expected planar coordinates")
        return [field(v, key + "_" + axis) for v, axis in zip(pair, "xy")]

    pending = iter(calls)

    def take(method):
        c = next(pending, None)
        require(c is not None and c.func.attr == method, "expected " + method)
        return c

    (plane,) = arguments(take("Workplane"), "inPlane", 1)
    require(literal(plane) in ("XY", "front"), "expected XY or front")
    node = dict(id="SectionSolid", op="sections")
    if "loft" in methods:
        stock = None
        if "box" in methods:
            stock = [
                field(v, k)
                for v, k in zip(
                    arguments(take("box"), "length width height", 3), ("base_x", "base_y", "base_z")
                )
            ]
            (sel,) = arguments(take("faces"), "selector", 1)
            require(literal(sel) == ">Z", "expected top face")
        profiles = []
        offset = 0
        expect_profile = True
        for c in pending:
            op = c.func.attr
            if op == "loft":
                ruled, combine = arguments(c, "ruled combine", 0)
                require(
                    (
                        combine is None
                        or literal(combine) is True
                        or (stock is None and literal(combine) is False)
                    )
                    and (ruled is None or type(literal(ruled)) is bool),
                    "unsupported loft options",
                )
                require(
                    not expect_profile and next(pending, None) is None, "expected terminal loft"
                )
                node.update(kind="loft", stock=stock, profiles=profiles, ruled=bool(literal(ruled)))
                break
            if op == "workplane":
                (v,) = arguments(c, "offset", 0)
                if expect_profile:
                    require(
                        stock and not profiles and v is None and offset == 0, "unexpected workplane"
                    )
                    offset = "0"
                else:
                    require(v is not None, "missing section offset")
                    offset = field(v, f"rise{len(profiles)}")
                expect_profile = True
                continue
            require(expect_profile and op in ("circle", "rect"), "expected circle or rectangle")
            i = len(profiles)
            args = arguments(c, "radius", 1) if op == "circle" else arguments(c, "xLen yLen", 2)
            sizes = [
                field(v, f"section{i}_{k}")
                for v, k in zip(args, ["radius"] if op == "circle" else ["x", "y"])
            ]
            profiles.append(dict(shape=op, offset=offset, sizes=sizes))
            expect_profile = False
        require(node.get("kind") == "loft", "missing loft")
    else:
        before = [[0, 0]]
        after = []
        points = []
        closed = False
        for c in pending:
            op = c.func.attr
            if op == "extrude":
                (h,) = arguments(c, "until", 1)
                require(
                    closed and next(pending, None) is None, "expected closed terminal extrusion"
                )
                node.update(
                    kind="spline",
                    before=before,
                    points=points,
                    after=after,
                    height=field(h, "height"),
                )
                break
            require(not closed, "unexpected operation after close")
            if op == "moveTo":
                require(c is calls[1], "moveTo only allowed at start")
                before[0] = point(arguments(c, "x y", 2), "start")
            elif op == "lineTo":
                target = after if points else before
                target.append(point(arguments(c, "x y", 2), f"line{len(before) + len(after)}"))
            elif op == "spline":
                require(not points and len(c.args) <= 1, "expected a single interpolating spline")
                pts, include = arguments(c, "listOfXYTuple includeCurrent", 2)
                require(literal(include) is True, "spline must include current endpoint")
                if isinstance(pts, ast.Name):
                    require(pts.id in lists, "unknown spline points")
                    pts = lists.pop(pts.id)
                points = [point(sequence(p), f"knot{i + 1}") for i, p in enumerate(sequence(pts))]
            elif op == "close":
                arguments(c, "", 0)
                closed = True
            else:
                raise ValueError("unsupported spline operation " + op)
        require(node.get("kind") == "spline", "missing spline extrusion")
    require(not lists, "unused point list")
    require(
        all(
            any(
                isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == key
                for n in ast.walk(tree)
            )
            for key in reader.names
        ),
        "unused named parameter",
    )
    resolve(node, reader.params)
    return dict(
        parameters=reader.params,
        nodes=[node],
        final=node["id"],
        metadata=dict(
            source_executed=False,
            parameter_spans=reader.parameter_spans,
            generated_parameters=generated,
            calls=[dict(method=c.func.attr, span=span(c)) for c in calls],
        ),
    )


def resolve(node, params):
    def val(x):
        return expression(x, params)[0]

    def positive(x):
        v = val(x)
        require(v > 1e-6, "nonpositive section dimension")
        return v

    def pair(p):
        require(isinstance(p, list) and len(p) == 2, "expected XY point")
        return [val(x) for x in p]

    try:
        require(node["op"] == "sections", "expected sections")
        base = {"id", "op", "kind"}
        if node["kind"] == "spline":
            require(
                set(node) == base | {"before", "points", "after", "height"}, "invalid spline fields"
            )
            require(
                1 <= len(node["before"]) <= 48
                and 2 <= len(node["points"]) <= 64
                and len(node["after"]) <= 48,
                "unsupported spline size",
            )
            n = dict(
                node,
                height=positive(node["height"]),
                **{k: list(map(pair, node[k])) for k in ("before", "points", "after")},
            )
            path = n["before"] + n["points"] + n["after"]
            require(
                all(math.dist(a, b) > 1e-7 for a, b in zip(path, path[1:] + path[:1])),
                "collapsed profile segment",
            )
            return n
        require(
            node["kind"] == "loft"
            and set(node) == base | {"stock", "profiles", "ruled"}
            and type(node["ruled"]) is bool,
            "invalid loft fields",
        )
        require(2 <= len(node["profiles"]) <= 16, "expected 2 to 16 sections")
        stock = node["stock"]
        if stock is not None:
            require(len(stock) == 3, "invalid stock")
            stock = list(map(positive, stock))
        profiles = []
        for i, p in enumerate(node["profiles"]):
            require(
                set(p) == {"shape", "offset", "sizes"}
                and p["shape"] in ("circle", "rect")
                and len(p["sizes"]) == (1 if p["shape"] == "circle" else 2),
                "invalid loft section",
            )
            offset = val(p["offset"])
            require(offset > 1e-6 if i else offset == 0, "sections must rise from the base")
            profiles.append(dict(p, offset=offset, sizes=list(map(positive, p["sizes"]))))
        return dict(node, stock=stock, profiles=profiles)
    except (IndexError, KeyError, TypeError, ZeroDivisionError, SyntaxError) as e:
        raise ValueError("invalid section data") from e


def build(n):
    import cadquery as cq

    V = cq.Vector
    if n["kind"] == "spline":
        before = [V(x, y, 0) for x, y in n["before"]]
        pts = [before[-1]] + [V(x, y, 0) for x, y in n["points"]]
        tail = [pts[-1]] + [V(x, y, 0) for x, y in n["after"]] + before
        wire = cq.Wire.assembleEdges(
            [cq.Edge.makeSpline(pts)] + [cq.Edge.makeLine(a, b) for a, b in zip(tail, tail[1:])]
        )
        face = cq.Face.makeFromWires(wire)
        require(face.isValid() and face.Area() > 1e-10, "invalid spline boundary")
        return cq.Solid.extrudeLinear(wire, [], (0, 0, n["height"]))
    stock = n["stock"]
    z = stock[2] / 2 if stock else 0
    wires = []
    for section in n["profiles"]:
        z += section["offset"]
        if section["shape"] == "circle":
            wires.append(cq.Wire.makeCircle(section["sizes"][0], V(0, 0, z), V(0, 0, 1)))
        else:
            x, y = [v / 2 for v in section["sizes"]]
            wires.append(
                cq.Wire.makePolygon(
                    [V(a, b, z) for a, b in [(-x, -y), (x, -y), (x, y), (-x, y)]], close=True
                )
            )
    solid = cq.Solid.makeLoft(wires, ruled=n["ruled"])
    if stock:
        solid = cq.Solid.makeBox(*stock, tuple(-v / 2 for v in stock)).fuse(solid).clean()
    return solid if stock else solid.clean()
