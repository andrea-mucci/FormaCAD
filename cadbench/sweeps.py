"""Translate single-output CadQuery pipe sweeps without running input programs."""

import ast
import math
from .design import expression
from .import_cq import require, arguments, sequence, literal


def chain(call, alias):
    steps = []
    while isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
        steps.append((call.func.attr, call))
        call = call.func.value
    require(
        isinstance(call, ast.Name) and call.id == alias and steps and steps[-1][0] == "Workplane",
        "expected a CadQuery workplane chain",
    )
    plane = literal(arguments(steps.pop()[1], "inPlane", 1)[0])
    require(plane in ("XY", "XZ", "YZ"), "unsupported sweep plane")
    return plane, steps[::-1]


def flag(node, default=False):
    if node is None:
        return default
    v = literal(node)
    require(type(v) is bool, "expected literal sweep flag")
    return v


def extract(tree):
    calls = [
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    if "sweep" not in calls:
        return None
    require(calls.count("sweep") == 1, "multiple sweep outputs require separate parts")
    require(
        "makeHelix" not in calls,
        "helical spine cannot yet be reconstructed with verified native phase and tolerance",
    )
    body = list(tree.body)
    first = body.pop(0)
    require(
        isinstance(first, ast.Import)
        and len(first.names) == 1
        and first.names[0].name == "cadquery",
        "expected CadQuery import",
    )
    alias = first.names[0].asname or "cadquery"
    require(alias != "show_object", "ambiguous import alias")
    params, lists = {}, {}
    path = None
    spine = None
    output = None
    names = {alias, "show_object"}

    def number(n):
        require(
            all(not isinstance(a, ast.Name) or a.id in params for a in ast.walk(n)),
            "unknown sweep parameter",
        )
        text = ast.unparse(n)
        expression(text, params)
        return text

    def pair(n):
        items = sequence(n)
        require(len(items) == 2, "expected two coordinates")
        return [number(x) for x in items]

    def points(n):
        if isinstance(n, ast.Name) and n.id in lists:
            return lists[n.id]
        return [pair(x) for x in sequence(n)]

    for i, stmt in enumerate(body):
        if isinstance(stmt, ast.Expr):
            c = stmt.value
            require(
                i == len(body) - 1
                and output
                and isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id == "show_object"
                and not c.keywords
                and len(c.args) == 1
                and isinstance(c.args[0], ast.Name)
                and c.args[0].id == output,
                "unsupported sweep display",
            )
            continue
        require(
            not output
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name),
            "expected single sweep assignment",
        )
        key = stmt.targets[0].id
        require(key not in names, "reassigned sweep name")
        names.add(key)
        c = stmt.value
        if isinstance(c, (ast.Tuple, ast.List)):
            lists[key] = points(c)
            continue
        if not isinstance(c, ast.Call):
            text = number(c)
            require(
                not any(isinstance(a, ast.Name) for a in ast.walk(c)),
                "put derived sweep arithmetic directly in the operation",
            )
            params[key] = expression(text, {})[0]
            continue
        plane, steps = chain(c, alias)
        if steps and steps[-1][0] == "sweep":
            require(path is not None, "missing named sweep spine")
            end = steps.pop()[1]
            require(len(end.args) <= 1, "pass optional sweep flags by keyword")
            path_arg, multi, solid, frenet = arguments(
                end, "path multisection makeSolid isFrenet", 1
            )
            require(
                isinstance(path_arg, ast.Name) and path_arg.id == path,
                "expected the named sweep spine",
            )
            require(flag(solid, True), "only solid sweeps")
            offset = "0"
            profiles = []
            origin = ["0", "0"]
            center = origin
            pending = moved = False
            for k, step in steps:
                if k == "workplane":
                    require(
                        not pending and not moved and not step.args,
                        "expected workplane(offset=...)",
                    )
                    off, option = arguments(step, "offset centerOption", 1)
                    if option is not None:
                        require(
                            literal(option) == "CenterOfMass" and profiles and not moved,
                            "unsupported section origin",
                        )
                        origin = profiles[-1]["center"]
                    center = origin
                    offset = f"({offset})+({number(off)})"
                    pending = True
                    continue
                if k == "moveTo":
                    require(not moved, "repeated section center")
                    center = [
                        f"({base})+({number(v)})"
                        for base, v in zip(origin, arguments(step, "x y", 2))
                    ]
                    moved = True
                    continue
                require(
                    k in ("circle", "rect") and (pending or moved or not profiles),
                    "expected circle or rectangle on each plane",
                )
                dims = arguments(
                    step, "radius" if k == "circle" else "xLen yLen", 1 if k == "circle" else 2
                )
                profiles.append(
                    dict(kind=k, offset=offset, center=center, dims=list(map(number, dims)))
                )
                pending = moved = False
            require(
                not moved and not pending and flag(multi) == (len(profiles) > 1),
                "section count and multisection disagree",
            )
            output = key
            node = dict(
                id="Sweep",
                op="sweeps",
                spine=spine,
                plane=plane,
                profiles=profiles,
                frenet=flag(frenet),
            )
            continue
        require(path is None and plane == "XZ", "expected a single XZ spine")
        path = key
        start = ["0", "0"]
        if steps and steps[0][0] == "moveTo":
            start = list(map(number, arguments(steps.pop(0)[1], "x y", 2)))
        edges = []
        for k, step in steps:
            if k == "lineTo":
                edges.append(list(map(number, arguments(step, "x y", 2))))
            elif k == "threePointArc":
                mid, stop = arguments(step, "point1 point2", 2)
                edges.append(pair(mid) + pair(stop))
            elif k in ("polyline", "spline"):
                require(
                    len(steps) == 1 and len(step.args) == 1, "expected a single point-list path"
                )
                kwargs = {kw.arg: kw.value for kw in step.keywords}
                require(
                    len(kwargs) == len(step.keywords) and set(kwargs) <= {"includeCurrent"},
                    "unsupported point-list path option",
                )
                pts = points(step.args[0])
                if flag(kwargs.get("includeCurrent")):
                    pts = [start, *pts]
                require(len(pts) >= 2, "short spine")
                start, *edges = pts
            else:
                raise ValueError("unsupported sweep path operation")
        spine = dict(spline=bool(steps and steps[-1][0] == "spline"), points=[start, *edges])
    require(output is not None, "missing sweep result")
    resolve(node, params)
    return dict(
        nodes=[node],
        parameters=params,
        final="Sweep",
        metadata=dict(
            source_executed=False,
            output=output,
            fixed_spline=spine["spline"] and not driven_path(spine),
        ),
    )


def driven_path(spine):
    return any(
        isinstance(n, ast.Name)
        for point in spine["points"]
        for value in point
        if isinstance(value, str)
        for n in ast.walk(ast.parse(value, mode="eval"))
    )


def resolve(node, params):
    require(
        set(node) == {"id", "op", "spine", "plane", "profiles", "frenet"}
        and node["op"] == "sweeps"
        and node["plane"] in ("XY", "XZ", "YZ")
        and type(node["frenet"]) is bool,
        "invalid sweep recipe",
    )
    s = node["spine"]
    require(
        set(s) == {"spline", "points"}
        and type(s["spline"]) is bool
        and 2 <= len(s["points"]) <= 128,
        "invalid sweep path",
    )
    pts = []
    for i, pt in enumerate(s["points"]):
        require(
            isinstance(pt, list) and len(pt) in ((2,) if i == 0 or s["spline"] else (2, 4)),
            "invalid spine point",
        )
        values = [expression(x, params)[0] for x in pt]
        require(not i or math.dist(pts[-1][-2:], values[-2:]) > 1e-6, "degenerate spine segment")
        pts.append(values)
    require(1 <= len(node["profiles"]) <= 16, "invalid section count")
    profiles = []
    for p in node["profiles"]:
        require(
            set(p) == {"kind", "offset", "dims", "center"}
            and isinstance(p["center"], list)
            and len(p["center"]) == 2
            and p["kind"] in ("circle", "rect")
            and len(p["dims"]) == (1 if p["kind"] == "circle" else 2),
            "invalid sweep section",
        )
        dims = [expression(x, params)[0] for x in p["dims"]]
        require(min(dims) > 1e-6, "nonpositive sweep section")
        profiles.append(
            dict(
                kind=p["kind"],
                offset=expression(p["offset"], params)[0],
                center=[expression(x, params)[0] for x in p["center"]],
                dims=dims,
            )
        )
    require(
        len({(p["offset"], *p["center"]) for p in profiles}) == len(profiles),
        "coincident section centers",
    )
    return dict(node, spine=dict(spline=s["spline"], points=pts), profiles=profiles)


def build(n):
    import cadquery as cq

    pts = n["spine"]["points"]
    path = cq.Workplane("XZ")
    if n["spine"]["spline"]:
        path = path.spline([tuple(pt) for pt in pts])
    else:
        path = path.moveTo(*pts[0])
        for e in pts[1:]:
            path = (
                path.lineTo(*e) if len(e) == 2 else path.threePointArc(tuple(e[:2]), tuple(e[2:]))
            )
    wires = []
    for p in n["profiles"]:
        section = cq.Workplane(n["plane"]).workplane(offset=p["offset"]).moveTo(*p["center"])
        section = section.circle(*p["dims"]) if p["kind"] == "circle" else section.rect(*p["dims"])
        wires.append(section.val())
    spine = path.wire().val()
    if len(wires) > 1:
        return cq.Solid.sweep_multi(wires, spine, isFrenet=n["frenet"]).clean()
    return cq.Solid.sweep(wires[0], [], spine, isFrenet=n["frenet"], transitionMode="right").clean()
