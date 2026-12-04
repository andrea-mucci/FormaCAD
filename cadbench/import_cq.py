"""Translate a deliberately small CadQuery grammar. Never import or run input scripts."""

import ast
from dataclasses import dataclass, replace
import io
import math
from pathlib import Path
import tokenize
from .design import validate_edits


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Scalar:
    text: str
    value: float

    def __post_init__(self):
        require(len(self.text) <= 512 and math.isfinite(self.value), "invalid or long expression")

    def combine(self, op, other):
        a, b = self.value, other.value
        if op == "+":
            value = a + b
        elif op == "-":
            value = a - b
        elif op == "*":
            value = a * b
        else:
            require(b != 0, "division by zero")
            value = a / b
        return Scalar(f"({self.text}{op}{other.text})", value)

    def __add__(self, other):
        return self.combine("+", other)

    def __sub__(self, other):
        return self.combine("-", other)

    def half(self):
        return self.combine("/", Scalar("2", 2))


ZERO = Scalar("0", 0)
ONE = Scalar("1", 1)
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def constant(value):
    return ZERO if value == 0 else Scalar(repr(float(value)), float(value))


def scale(s, factor):
    return s.combine("*", constant(factor))


def serialize(v):
    if isinstance(v, Scalar):
        return v.text
    if isinstance(v, (tuple, list)):
        return [serialize(x) for x in v]
    return v


def span(n):
    return [n.lineno, n.col_offset, n.end_lineno, n.end_col_offset]


def literal(n, default=None):
    return n.value if isinstance(n, ast.Constant) else default


def sequence(n):
    require(isinstance(n, (ast.List, ast.Tuple)), "expected a literal list or tuple")
    return n.elts


def arguments(call, names, required):
    keys = names.split()
    require(len(call.args) <= len(keys), "too many arguments")
    args = dict(zip(keys, call.args))
    for kw in call.keywords:
        require(kw.arg in keys and kw.arg not in args, f"unsupported or repeated keyword {kw.arg}")
        args[kw.arg] = kw.value
    require(all(k in args for k in keys[:required]), f"expected {names}")
    return [args.get(k) for k in keys]


def centered(n, count):
    if n is None:
        return [True] * count
    flags = [literal(n)] * count if isinstance(n, ast.Constant) else list(map(literal, sequence(n)))
    require(len(flags) == count and all(type(f) is bool for f in flags), "invalid centering")
    return flags


@dataclass(frozen=True)
class Work:
    mode: str = "plane"
    body: str = ""
    bottom: Scalar = ZERO
    height: Scalar | None = None
    profile: tuple = ()
    points: tuple = ((ZERO, ZERO),)
    origin: tuple = (ZERO, ZERO)
    stock: tuple = ()
    bores: tuple = ()
    plane: str = "XY"
    selector: str = ""
    rotating: bool = False
    centroid: tuple = ()


class Reader:
    def __init__(self, tree):
        self.reserved = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.names = {}
        self.params = {}
        self.nodes = {}
        self.origins = {}
        self.parameter_spans = {}
        self.calls = []
        self.imports = []
        self.generated = []
        self.terminals = set()
        self.shown = None
        self.last_work = None
        self.guards = []
        self.fixed_names = set()
        self.patterns = []
        self.pending = None

    def parameter(self, key, value):
        self.params[key] = float(value)
        return Scalar(key, float(value))

    def scalar(self, n):
        if type(literal(n)) in (int, float):
            if n.value == 0:
                return ZERO
            return Scalar(repr(n.value), float(n.value))
        if isinstance(n, ast.Name):
            s = self.names.get(n.id)
            require(isinstance(s, Scalar), f"unknown scalar {n.id}")
            return s
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            s = self.scalar(n.operand)
            return ZERO - s if isinstance(n.op, ast.USub) else s
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return self.scalar(n.left).combine(OPS[type(n.op)], self.scalar(n.right))
        raise ValueError("expected numeric arithmetic")

    def dimension(self, n):
        s = self.scalar(n)
        require(s.value > 0, "expected positive dimension")
        if not any(isinstance(x, ast.Name) for x in ast.walk(n)):
            i = len(self.generated) + 1
            while f"size{i}" in self.reserved or f"size{i}" in self.params:
                i += 1
            key = f"size{i}"
            self.generated.append(key)
            self.parameter_spans[key] = span(n)
            return self.parameter(key, s.value)
        return s

    def add(self, call, op, **fields):
        require(len(self.nodes) < 256, "too many features")
        key = f"n{len(self.nodes) + 1}"
        self.nodes[key] = dict(id=key, op=op, **fields)
        self.origins[key] = span(call)
        self.terminals.add(key)
        for ref in ("a", "b"):
            self.terminals.discard(fields.get(ref))
        return key

    def translate(self, call, body, delta):
        shifted = {}

        def move(key):
            if key not in shifted:
                obj = self.nodes[key].copy()
                op = obj.pop("op")
                del obj["id"]
                require(
                    op in ("box", "cylinder", "cut", "union"),
                    "translation of advanced features unsupported",
                )
                if "a" in obj:
                    obj.update(a=move(obj["a"]), b=move(obj["b"]))
                else:
                    for axis, offset in zip("xyz", delta):
                        obj[axis] = obj[axis] + offset
                shifted[key] = self.add(call, op, **obj)
            return shifted[key]

        self.terminals.discard(body)
        return move(body)

    def work(self, n):
        if isinstance(n, ast.Name):
            obj = self.names.get(n.id)
            require(isinstance(obj, Work), f"unknown workplane {n.id}")
            return obj
        require(isinstance(n, ast.Call), "expected a CadQuery call")
        f = n.func
        owner = (
            self.names.get(f.value.id)
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
            else None
        )
        constructor = (isinstance(f, ast.Name) and self.names.get(f.id) == "constructor") or (
            owner == "module" and f.attr == "Workplane"
        )
        if constructor:
            (plane,) = arguments(n, "inPlane", 0)
            if isinstance(plane, ast.Call):
                fun = plane.func
                require(
                    isinstance(fun, ast.Attribute)
                    and fun.attr == "XY"
                    and isinstance(fun.value, ast.Attribute)
                    and fun.value.attr == "Plane"
                    and isinstance(fun.value.value, ast.Name)
                    and self.names.get(fun.value.value.id) == "module",
                    "expected cq.Plane.XY()",
                )
                arguments(plane, "", 0)
                plane = None
            require(
                plane is None or literal(plane) in ("XY", "front", "XZ"), "unsupported workplane"
            )
            result, method = Work(plane="XZ" if literal(plane) == "XZ" else "XY"), "Workplane"
        else:
            require(isinstance(f, ast.Attribute), "unsupported function")
            method = f.attr
            previous = self.work(f.value)
            if previous.profile or self.pending is not None:
                require(previous is self.pending, "branched or unfinished pending profiles")
            result = self.method(previous, method, n)
            self.pending = result if result.profile else None
        self.calls.append(dict(method=method, span=span(n)))
        return result

    def positive(self, expr, reason):
        self.guards.append(dict(type="positive", expression=expr.text, reason=reason))

    def nested(self, profiles, kind="nested"):
        self.guards.append(
            dict(
                type=kind,
                profiles=[[kind, *(v.text for v in values)] for kind, *values in profiles],
            )
        )

    def prism(self, n, profile, z, h):
        kind, x, y, a, b = profile
        if kind == "circle":
            return self.add(n, "cylinder", x=x, y=y, z=z, r=a, h=h)
        return self.add(n, "box", x=x - a, y=y - b, z=z, w=a + a, d=b + b, h=h)

    def rounded(self, w, n, r):
        require(w.stock, "vertical fillets require rectangular stock")
        x, y, dx, dy = w.stock
        z, h = w.bottom, w.height
        a, b = dx.half() - r, dy.half() - r
        self.nested([("rect", x + dx.half(), y + dy.half(), a, b), *w.bores])
        # Two crossing strips plus four corner cylinders. Replay the original
        # circular cuts only after confirming their outer rims clear the corners.
        left = self.add(n, "box", x=x + r, y=y, z=z, w=a + a, d=dy, h=h)
        right = self.add(n, "box", x=x, y=y + r, z=z, w=dx, d=b + b, h=h)
        body = self.add(n, "union", a=left, b=right)
        for u in (x + r, x + dx - r):
            for v in (y + r, y + dy - r):
                corner = self.add(n, "cylinder", x=u, y=v, z=z, r=r, h=h)
                body = self.add(n, "union", a=body, b=corner)
        key = w.body
        cuts = []
        while self.nodes[key]["op"] == "cut":
            node = self.nodes[key]
            cuts.append(node["b"])
            key = node["a"]
        require(self.nodes[key]["op"] == "box", "expected plain rectangular stock")
        for tool in reversed(cuts):
            body = self.add(n, "cut", a=body, b=tool)
        self.terminals.discard(w.body)
        return Work("solid", body, z, h)

    def mirrored(self, w, n, h):
        """Fill a simple orthogonal half-profile by horizontal scan lines."""
        points = w.profile
        require(
            4 <= len(points) <= 64 and points[0][0].text == points[-1][0].text == "0",
            "mirror endpoints must lie on Y axis",
        )
        require(all(x.value > 0 for x, y in points[1:-1]), "mirror half must stay right of Y axis")
        for index in (0, 1):
            levels = sorted(set(p[index] for p in points), key=lambda v: v.value)
            for a, b in zip(levels, levels[1:]):
                self.positive(b - a, "distinct profile coordinates must retain ordering")
        vertical = []
        edges = list(zip(points, points[1:] + points[:1]))
        for i, ((x, y), (u, v)) in enumerate(edges):
            require((x == u) != (y == v), "expected nondegenerate axis-aligned segments")
            # Reject crossings, touching non-neighbours and retracing.
            for j, ((a, b), (c, d)) in enumerate(edges[:i]):
                if j == i - 1 or (j == 0 and i == len(edges) - 1):
                    require(
                        (x == u) != (a == c),
                        "expected alternating horizontal and vertical segments",
                    )
                    continue
                require(
                    any(
                        max(min(f, g), min(k, end)) > min(max(f, g), max(k, end))
                        for f, g, k, end in [
                            (x.value, u.value, a.value, c.value),
                            (y.value, v.value, b.value, d.value),
                        ]
                    ),
                    "self-intersecting half profile",
                )
            if x == u:
                vertical.append((x, min(y.value, v.value), max(y.value, v.value)))
        strips = []
        for lo, hi in zip(levels, levels[1:]):
            hits = sorted(
                (x for x, a, b in vertical if a <= lo.value and hi.value <= b),
                key=lambda x: x.value,
            )
            require(hits and len(hits) % 2 == 0, "invalid profile scan")
            for left, right in zip(hits[::2], hits[1::2]):
                if left.value == 0:
                    strips.append((ZERO - right, right, lo, hi))
                else:
                    strips.extend([(left, right, lo, hi), (ZERO - right, ZERO - left, lo, hi)])
        placed = []
        body = None
        while strips:
            for strip in strips:
                x, u, y, v = strip
                if not placed or any(
                    (d == y or b == v) and max(x.value, a.value) < min(u.value, c.value)
                    for a, c, b, d in placed
                ):
                    strips.remove(strip)
                    placed.append(strip)
                    part = self.add(n, "box", x=x, y=y, z=w.bottom, w=u - x, d=v - y, h=h)
                    body = self.add(n, "union", a=body, b=part) if body else part
                    break
            else:
                raise ValueError("disconnected mirrored profile")
        return Work("solid", body, w.bottom, h)

    def fixed(self, n):
        """Record non-arithmetic inputs baked into this graph's topology."""
        s = self.scalar(n)
        self.fixed_names.update(
            x.id for x in ast.walk(ast.parse(s.text, mode="eval")) if isinstance(x, ast.Name)
        )
        return s.value

    def count(self, n, minimum=1):
        value = self.fixed(n)
        require(
            value.is_integer() and minimum <= value <= 32, "invalid array counts or polygon sides"
        )
        return int(value)

    def xy(self, n):
        values = sequence(n)
        require(len(values) == 2, "expected a point in the sketch plane")
        return tuple(self.scalar(v) for v in values)

    def segment(self, w, method, n):
        require(
            w.origin == (ZERO, ZERO) or method == "threePointArc", "shifted path origin unsupported"
        )
        path = w.profile or ((ZERO, ZERO),)
        x, y = path[-1][-2:]
        if method == "moveTo":
            require(not w.profile, "moveTo must start a new sketch")
            return replace(
                w, mode="lines", profile=(tuple(map(self.scalar, arguments(n, "x y", 2))),)
            )
        if method == "lineTo":
            item = tuple(map(self.scalar, arguments(n, "x y", 2)))
        elif method == "threePointArc":
            mid, end = arguments(n, "point1 point2", 2)
            item = self.xy(mid) + self.xy(end)
        else:
            end, d = arguments(
                n, "endPoint sag" if method == "sagittaArc" else "endPoint radius", 2
            )
            u, v = self.xy(end)
            dx, dy = u - x, v - y
            # Chord normalization and radius conversion use roots not supported
            # in the scalar grammar. Require constant chords to avoid stale edits.
            require(
                not any(
                    isinstance(t, ast.Name)
                    for s in (dx, dy)
                    for t in ast.walk(ast.parse(s.text, mode="eval"))
                ),
                "sagitta and radius arcs require constant endpoints",
            )
            length = math.hypot(dx.value, dy.value)
            require(length > 1e-8, "zero arc chord")
            if method == "radiusArc":
                r = self.fixed(d)
                require(abs(r) >= length / 2, "radius too small")
                offset = constant(math.copysign(abs(r) - math.sqrt(r * r - length * length / 4), r))
            else:
                offset = self.scalar(d)
            require(abs(offset.value) > 1e-9, "zero arc sag")
            item = (
                (x + u).half() - scale(offset, dy.value / length),
                (y + v).half() + scale(offset, dx.value / length),
                u,
                v,
            )
        return replace(w, mode="lines", profile=path + (item,))

    def revolve(self, w, n):
        angle, start, end = arguments(n, "angleDegrees axisStart axisEnd", 0)
        require(
            w.bottom == ZERO and w.origin == (ZERO, ZERO) and not w.body,
            "expected unshifted revolution profile",
        )
        for arg, point in ((start, (0, 0)), (end, (0, 1))):
            if arg is not None:
                require(
                    tuple(self.fixed(k) for k in sequence(arg)) == point,
                    "expected revolution around positive second axis",
                )
        size = self.dimension(angle) if angle is not None else constant(360)
        require(size.value <= 360, "revolution angle exceeds one turn")
        if w.mode == "profile":
            require(
                len(w.profile) == 1 and w.profile[0][0] == "rect",
                "expected one rectangle or closed path",
            )
            _, x, y, a, b = w.profile[0]
            loop = ((x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b), (x - a, y - b))
        else:
            loop = w.profile
        key = self.add(n, "revolve", plane=w.plane, loops=[loop], angle=size)
        return Work("solid", key)

    def polar(self, w, n):
        radius, start, sweep, count, fill, rotate = arguments(
            n, "radius startAngle angle count fill rotate", 4
        )
        r = self.dimension(radius)
        start, sweep = self.fixed(start), self.fixed(sweep)
        count = self.count(count)
        fill = True if fill is None else literal(fill)
        rotate = True if rotate is None else literal(rotate)
        require(type(fill) is type(rotate) is bool, "array flags must be booleans")
        step = sweep
        if fill:
            step = sweep / (count if abs(math.remainder(sweep, 360)) < 1e-6 else max(1, count - 1))
        points = []
        for i in range(count):
            phi = math.radians(start + i * step)
            points.append(
                (w.origin[0] + scale(r, math.cos(phi)), w.origin[1] + scale(r, math.sin(phi)))
            )
        self.positive(r, "expected positive pattern radius")
        self.patterns.append(
            dict(method="polarArray", count=count, start=start, step=step, radius=r.text)
        )
        return replace(w, mode="points", points=tuple(points), rotating=rotate)

    def polygon(self, w, n):
        sides, dia = arguments(n, "nSides diameter", 2)
        count = self.count(sides, 3)
        radius = self.dimension(dia).half()
        require(not w.rotating and not w.profile, "rotated or mixed polygon arrays unsupported")
        loops = []
        for x, y in w.points:
            loop = tuple(
                (
                    x + scale(radius, math.cos(i * math.tau / count)),
                    y + scale(radius, math.sin(i * math.tau / count)),
                )
                for i in range(count)
            )
            loops.append(loop + (loop[0],))
        return replace(w, mode="polygons", profile=tuple(loops))

    def countersink(self, w, n):
        dia, head, angle, depth = arguments(n, "diameter cskDiameter cskAngle depth", 3)
        angle = self.fixed(angle)
        require(0 < angle < 180, "invalid countersink angle")
        r, s = self.dimension(dia).half(), self.dimension(head).half()
        through = depth is None or literal(depth, False) is None
        depth = w.height + ONE if through else self.dimension(depth)
        slope = 1 / math.tan(math.radians(angle / 2))
        taper = scale(s - r, slope)
        if not through:
            # CadQuery fuses a full cone to the bore. A shorter blind bore
            # would leave a pointed tip beyond our flat-bottom cutter.
            self.positive(depth - scale(s, slope), "blind bore must extend past cone tip")
        self.positive(s - r, "countersink must exceed shank")
        self.positive(depth - taper, "shank must extend beyond countersink")
        self.positive(w.height - taper, "countersink must leave a shoulder")
        # Extend the cutter above the surface without changing its radius at Z=0.
        loop = (
            (ZERO, ONE),
            (s, ONE),
            (s, ZERO),
            (r, ZERO - taper),
            (r, ZERO - depth),
            (ZERO, ZERO - depth),
            (ZERO, ONE),
        )
        body = w.body
        holes = list(w.bores)
        for x, y in w.points:
            tool = self.add(
                n,
                "revolve",
                plane="XZ",
                loops=[loop],
                angle=constant(360),
                x=x,
                y=y,
                z=w.bottom + w.height,
            )
            body = self.add(n, "cut", a=body, b=tool)
            holes.append(("circle", x, y, s, s))
        if w.stock:
            x, y, dx, dy = w.stock
            self.nested([("rect", x + dx.half(), y + dy.half(), dx.half(), dy.half()), *holes])
        return Work("solid", body, w.bottom, w.height, stock=w.stock, bores=tuple(holes))

    def method(self, w, method, n):
        mode = w.mode
        if w.plane == "XZ":
            require(
                method
                in (
                    "moveTo",
                    "lineTo",
                    "hLine",
                    "vLine",
                    "hLineTo",
                    "vLineTo",
                    "polyline",
                    "threePointArc",
                    "sagittaArc",
                    "radiusArc",
                    "rect",
                    "close",
                    "revolve",
                ),
                "XZ is supported only for revolution profiles",
            )
        if method in ("moveTo", "lineTo", "threePointArc", "sagittaArc", "radiusArc") and mode in (
            "plane",
            "lines",
        ):
            return self.segment(w, method, n)
        if method == "mirrorX" and mode == "lines":
            from .contrib import mirrored

            arguments(n, "", 0)
            loop, center = mirrored(w)
            return replace(w, mode="closed", origin=(ZERO, ZERO), profile=loop, centroid=center)
        if method == "close" and mode == "lines":
            require(w.origin == (ZERO, ZERO), "shifted paths must be mirrored")
            arguments(n, "", 0)
            require(len(w.profile) >= 2, "empty path")
            loop = w.profile
            if loop[-1][-2:] != loop[0]:
                loop = loop + (loop[0],)
            return replace(w, mode="closed", profile=loop)
        if method == "extrude" and mode == "closed":
            from .contrib import centroid

            depth, combine = arguments(n, "until combine", 1)
            require(combine is None or literal(combine) is True, "requires additive extrusion")
            h = self.dimension(depth)
            return Work(
                "solid",
                self.add(n, "extrude", loops=[w.profile], z=w.bottom, h=h),
                w.bottom,
                h,
                centroid=w.centroid or centroid(w.profile),
            )
        if method == "revolve" and mode in ("closed", "profile"):
            return self.revolve(w, n)
        if method == "polarArray" and mode == "drill":
            return self.polar(w, n)
        if method == "polygon" and mode in ("plane", "drill", "points", "stock_points"):
            return self.polygon(w, n)
        if method == "extrude" and mode == "polygons":
            require(not w.body and len(w.profile) == 1, "expected one polygon")
            h = self.dimension(arguments(n, "until", 1)[0])
            return Work(
                "solid", self.add(n, "extrude", loops=w.profile, z=w.bottom, h=h), w.bottom, h
            )
        if method == "cutThruAll" and mode == "polygons":
            arguments(n, "", 0)
            require(w.body and w.height, "polygon cut requires stock of known height")
            body = w.body
            for loop in w.profile:
                tool = self.add(
                    n, "extrude", loops=[loop], z=w.bottom - ONE, h=w.height + ONE + ONE
                )
                body = self.add(n, "cut", a=body, b=tool)
            return Work("solid", body, w.bottom, w.height)
        if method == "cskHole" and mode in ("drill", "points") and w.body and not w.profile:
            return self.countersink(w, n)
        if method == "polyline" and mode == "plane":
            (arg,) = arguments(n, "listOfXYTuple", 1)
            points = self.names.get(arg.id) if isinstance(arg, ast.Name) else self.point_list(arg)
            require(
                w.origin == (ZERO, ZERO)
                and isinstance(points, tuple)
                and points
                and all(len(p) == 2 for p in points),
                "expected XY polyline on unshifted plane",
            )
            return replace(w, mode="lines", profile=points)
        if method in ("hLine", "vLine", "hLineTo", "vLineTo") and mode in ("plane", "lines"):
            require(
                len(n.args) == 1
                and not n.keywords
                and (w.origin == (ZERO, ZERO) or method == "vLine"),
                "expected one positional distance",
            )
            points = w.profile or ((ZERO, ZERO),)
            x, y = points[-1][-2:]
            a = self.scalar(n.args[0])
            if method.startswith("h"):
                x = a if method.endswith("To") else x + a
            else:
                y = a if method.endswith("To") else y + a
            return replace(w, mode="lines", profile=points + ((x, y),))
        if method == "mirrorY" and mode == "lines":
            require(w.origin == (ZERO, ZERO), "shifted mirrorY unsupported")
            arguments(n, "", 0)
            return replace(w, mode="mirrored")
        if method == "extrude" and mode == "mirrored":
            (depth,) = arguments(n, "until", 1)
            require(all(len(point) == 2 for point in w.profile), "cannot mirror curved paths")
            return self.mirrored(w, n, self.dimension(depth))
        if method == "workplane" and mode == "plane":
            (offset,) = arguments(n, "offset", 0)
            return replace(w, bottom=w.bottom + (self.scalar(offset) if offset else ZERO))
        if method == "box" and mode == "plane":
            a, b, c, center = arguments(n, "length width height centered", 3)
            dx, dy, h = map(self.dimension, (a, b, c))
            cx, cy, cz = centered(center, 3)
            x, y = ZERO - dx.half() if cx else ZERO, ZERO - dy.half() if cy else ZERO
            z = w.bottom - h.half() if cz else w.bottom
            require(w.origin == (ZERO, ZERO), "shifted box origin unsupported")
            body = self.add(n, "box", x=x, y=y, z=z, w=dx, d=dy, h=h)
            return Work("solid", body, z, h, stock=(x, y, dx, dy))
        if method == "cylinder" and mode == "plane":
            require(w.origin == (ZERO, ZERO), "shifted cylinder origin unsupported")
            height, radius = arguments(n, "height radius", 2)
            h, r = map(self.dimension, (height, radius))
            z = w.bottom - h.half()
            return Work("solid", self.add(n, "cylinder", x=ZERO, y=ZERO, z=z, r=r, h=h), z, h)
        if method == "edges" and mode == "solid":
            (selector,) = arguments(n, "selector", 0)
            require(
                selector is None or literal(selector) in ("|Z", ">Z", "<Z"),
                "unsupported edge selector",
            )
            selector = "all" if selector is None else literal(selector)
            return replace(w, mode="edges", selector=selector)
        if method in ("fillet", "chamfer") and mode == "edges":
            (arg,) = arguments(n, "radius" if method == "fillet" else "length", 1)
            size = self.dimension(arg)
            if method == "fillet" and w.selector == "|Z" and w.stock:
                return self.rounded(w, n, size)
            return Work("solid", self.add(n, method, a=w.body, size=size, selector=w.selector))
        if method == "center" and mode in ("plane", "profile", "drill"):
            dx, dy = map(self.scalar, arguments(n, "x y", 2))
            origin = (w.origin[0] + dx, w.origin[1] + dy)
            return replace(w, origin=origin, points=(origin,))
        if method in ("circle", "rect") and mode in ("plane", "drill", "profile", "points"):
            if method == "circle":
                (radius,) = arguments(n, "radius", 1)
                a = b = self.dimension(radius)
            else:
                x, y, center, flag = arguments(n, "xLen yLen centered forConstruction", 2)
                require(not w.rotating, "rotated rectangle pattern unsupported")
                cx, cy = centered(center, 2)
                construction = literal(flag) if flag is not None else False
                require(type(construction) is bool, "expected literal construction flag")
                dx, dy = self.dimension(x), self.dimension(y)
                if not (cx and cy):
                    require(
                        not construction and mode == "plane",
                        "offset rectangles require an empty plane",
                    )
                    w = replace(
                        w,
                        points=tuple(
                            (x if cx else x + dx.half(), y if cy else y + dy.half())
                            for x, y in w.points
                        ),
                    )
                if construction:
                    require(
                        mode == "drill" and not w.profile,
                        "construction rectangle requires top face",
                    )
                    return replace(w, mode="corners", profile=(dx, dy))
                a, b = dx.half(), dy.half()
            profiles = w.profile + tuple((method, x, y, a, b) for x, y in w.points)
            require(len(profiles) <= 33, "too many profiles")
            return replace(w, mode="profile", profile=profiles, points=w.points)
        if method in ("extrude", "cutBlind", "cutThruAll") and mode == "profile":
            if method == "cutThruAll":
                arguments(n, "", 0)
                require(w.body, "through cut requires a solid")
                h, z = w.height + ONE + ONE, w.bottom - ONE
            else:
                depth, combine = arguments(n, "until combine", 1)
                require(
                    combine is None or (method == "extrude" and literal(combine) is True),
                    "requires additive extrusion",
                )
                if method == "extrude":
                    h = self.dimension(depth)
                    z = w.bottom + w.height if w.body else w.bottom
                else:
                    require(
                        w.body and self.scalar(depth).value < 0,
                        "expected negative top pocket depth",
                    )
                    h = ZERO - self.scalar(depth)
                    z = w.bottom + w.height - h
            if w.body and method != "extrude":
                self.nested(w.profile, "separate")
                body = w.body
                for profile in w.profile:
                    body = self.add(n, "cut", a=body, b=self.prism(n, profile, z, h))
                return Work(
                    "solid",
                    body,
                    w.bottom,
                    w.height,
                    stock=w.stock
                    if not w.bores
                    and method == "cutThruAll"
                    and all(p[0] == "circle" for p in w.profile)
                    else (),
                    bores=w.profile,
                )
            self.nested(w.profile)
            body = self.prism(n, w.profile[0], z, h)
            for profile in w.profile[1:]:
                body = self.add(n, "cut", a=body, b=self.prism(n, profile, z, h))
            if w.body:
                return Work("solid", self.add(n, "union", a=w.body, b=body), w.bottom, w.height + h)
            return Work("solid", body, z, h)
        if method in ("union", "cut") and mode == "solid":
            (arg,) = arguments(n, "toUnion" if method == "union" else "toCut", 1)
            other = self.work(arg)
            require(other.mode == "solid", "Boolean tool must be solid")
            return Work("solid", self.add(n, method, a=w.body, b=other.body))
        if method == "translate" and mode == "solid":
            (vec,) = arguments(n, "vec", 1)
            delta = list(map(self.scalar, sequence(vec)))
            require(len(delta) == 3, "expected translation triple")
            return Work("solid", self.translate(n, w.body, delta))
        if method == "faces" and mode == "solid":
            (selector,) = arguments(n, "selector", 1)
            if literal(selector) == "<Z" and w.height is not None:
                return replace(w, mode="bottom")
            if literal(selector) in ("+Z", ">Z") and w.stock and not w.bores:
                return replace(w, mode="top")
            if literal(selector) == ">Y" and w.stock:
                return replace(w, mode="yface")
            require(
                (literal(selector) == ">Z" or (literal(selector) == "+Z" and w.centroid))
                and w.height is not None,
                "requires a known top plane",
            )
            return replace(w, mode="top")
        if method == "workplane" and mode == "bottom":
            require(
                not n.args
                and len(n.keywords) == 1
                and n.keywords[0].arg == "invert"
                and literal(n.keywords[0].value) is True,
                "expected inverted bottom plane",
            )
            # Keep the original stock as context. Only an unused plane is supported here.
            return replace(w, mode="bottom_plane")
        if method == "shell" and mode == "bottom":
            require(
                w.stock and not w.bores and self.nodes[w.body]["op"] == "box",
                "bottom shell needs plain stock",
            )
            t = ZERO - self.scalar(arguments(n, "thickness", 1)[0])
            x, y, dx, dy = w.stock
            self.positive(t, "bottom shell requires negative thickness")
            self.positive(w.height - t, "shell must leave a roof")
            self.positive(dx - t - t, "shell closes in X")
            self.positive(dy - t - t, "shell closes in Y")
            tool = self.add(
                n,
                "box",
                x=x + t,
                y=y + t,
                z=w.bottom - ONE,
                w=dx - t - t,
                d=dy - t - t,
                h=w.height - t + ONE,
            )
            return Work("solid", self.add(n, "cut", a=w.body, b=tool), w.bottom, w.height)
        if method == "edges" and mode == "top" and w.selector == "rectangular_cavity":
            (sel,) = arguments(n, "selector", 1)
            require(literal(sel) == "not(<X or >X or <Y or >Y)", "unsupported inner rim selector")
            return replace(w, mode="inner_rim")
        if method == "chamfer" and mode == "inner_rim":
            size = self.dimension(arguments(n, "length", 1)[0])
            return Work("solid", self.add(n, "inner_chamfer", a=w.body, size=size, selector=">Z"))
        if method == "shell" and mode == "top":
            arg = arguments(n, "thickness", 1)[0]
            sign = self.scalar(arg).value
            if sign < 0 or not w.stock:
                if sign < 0 and isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                    size = ZERO - self.dimension(arg.operand)
                else:
                    size = self.dimension(arg) if sign > 0 else self.scalar(arg)
                body = self.add(n, "shell_top", a=w.body, size=size, selector=">Z")
                if sign < 0 and w.stock and self.nodes[w.body]["op"] == "box":
                    return Work("solid", body, w.bottom, w.height, selector="rectangular_cavity")
                return Work("solid", body)
            require(
                w.stock and not w.bores and self.nodes[w.body]["op"] == "box",
                "shell requires plain box stock",
            )
            t = self.dimension(arguments(n, "thickness", 1)[0])
            x, y, dx, dy = w.stock
            grown = self.add(
                n,
                "box",
                x=x - t,
                y=y - t,
                z=w.bottom - t,
                w=dx + t + t,
                d=dy + t + t,
                h=w.height + t,
            )
            sides = self.add(n, "fillet", a=grown, size=t, selector="|Z")
            outer = self.add(n, "fillet", a=sides, size=t, selector="<Z")
            return Work("solid", self.add(n, "cut", a=outer, b=w.body))
        if method == "vertices" and mode == "top":
            (selector,) = arguments(n, "selector", 1)
            require(
                literal(selector) == "<XY" and w.stock and not w.bores,
                "expected lower left top vertex on plain box",
            )
            return replace(w, mode="corner")
        if method == "workplane" and mode == "corner":
            require(
                not n.args
                and len(n.keywords) == 1
                and n.keywords[0].arg == "centerOption"
                and literal(n.keywords[0].value) == "CenterOfMass",
                "expected vertex centre",
            )
            origin = w.stock[:2]
            return replace(w, mode="drill", origin=origin, points=(origin,))
        if method == "workplane" and mode == "yface":
            (offset,) = arguments(n, "offset", 1)
            return replace(w, mode="ysplit", origin=(ZERO, self.scalar(offset)))
        if method == "split" and mode == "ysplit":
            top, bottom = arguments(n, "keepTop keepBottom", 0)
            require(
                literal(top, False) is True and literal(bottom, False) is False,
                "only keepTop Y split",
            )
            x, y, dx, dy = w.stock
            offset = w.origin[1]
            self.positive(ZERO - offset, "split must lie below +Y")
            self.positive(dy + offset, "split must lie above -Y")
            cutter = self.add(
                n,
                "box",
                x=x - ONE,
                y=y - ONE,
                z=w.bottom - ONE,
                w=dx + ONE + ONE,
                d=dy + offset + ONE,
                h=w.height + ONE + ONE,
            )
            return Work("solid", self.add(n, "cut", a=w.body, b=cutter))
        if method == "workplane" and mode == "top":
            if n.keywords:
                (option,) = arguments(n, "centerOption", 1)
                require(w.centroid and literal(option) == "CenterOfMass", "unsupported top center")
                return replace(w, mode="drill", origin=w.centroid, points=(w.centroid,))
            arguments(n, "", 0)
            return replace(w, mode="drill")
        if method == "vertices" and mode == "corners":
            arguments(n, "", 0)
            dx, dy = (a.half() for a in w.profile)
            points = tuple(
                (w.origin[0] + x, w.origin[1] + y) for x in (ZERO - dx, dx) for y in (ZERO - dy, dy)
            )
            return replace(w, mode="points", points=points, profile=())
        if method == "pushPoints" and mode in ("drill", "profile", "solid"):
            if mode == "solid":
                require(w.stock and w.origin == (ZERO, ZERO), "solid points require box stock")
            (pts,) = arguments(n, "pntList", 1)
            points = self.names.get(pts.id) if isinstance(pts, ast.Name) else self.point_list(pts)
            require(isinstance(points, tuple), "expected a point list")
            require(
                1 <= len(points) <= 32 and all(len(p) == 2 for p in points),
                "expected 1–32 XY points",
            )
            return replace(
                w,
                mode="stock_points" if mode == "solid" else "points",
                points=tuple((w.origin[0] + x, w.origin[1] + y) for x, y in points),
            )
        if method == "rarray" and mode == "drill":
            a, b, nx, ny, center = arguments(n, "xSpacing ySpacing xCount yCount center", 4)
            cx, cy = centered(center, 2)
            dx, dy = map(self.scalar, (a, b))
            nx, ny = self.count(nx), self.count(ny)
            require(
                type(nx) is type(ny) is int and nx > 0 and ny > 0 and nx * ny <= 32,
                "invalid array counts",
            )
            self.positive(dx, "expected positive X spacing")
            self.positive(dy, "expected positive Y spacing")

            self.patterns.append(
                dict(method="rarray", counts=[nx, ny], spacing=[dx.text, dy.text], center=[cx, cy])
            )

            def offsets(d, count, cent):
                return [scale(d, i - (count - 1) / 2 if cent else i) for i in range(count)]

            return replace(
                w,
                mode="points",
                points=tuple(
                    (w.origin[0] + x, w.origin[1] + y)
                    for x in offsets(dx, nx, cx)
                    for y in offsets(dy, ny, cy)
                ),
            )
        if (
            method in ("hole", "cboreHole")
            and mode in ("drill", "points")
            and w.body
            and not w.profile
        ):
            if method == "hole":
                dia, depth = arguments(n, "diameter depth", 1)
            else:
                dia, diameter, counter_depth, depth = arguments(
                    n, "diameter cboreDiameter cboreDepth depth", 3
                )
            r = self.dimension(dia).half()
            if depth is None or literal(depth, False) is None:
                z, h = w.bottom - ONE, w.height + ONE + ONE
            else:
                h = self.dimension(depth)
                z = w.bottom + w.height - h
            outer = r
            if method == "cboreHole":
                outer = self.dimension(diameter).half()
                recess = self.dimension(counter_depth)
                self.positive(outer - r, "counterbore must exceed shank diameter")
                self.positive(w.height - recess, "counterbore must leave a shoulder")
                self.positive(h - recess, "counterbore must be shallower than shank hole")
            body = w.body
            bores = list(w.bores)
            for x, y in w.points:
                tool = self.add(n, "cylinder", x=x, y=y, z=z, r=r, h=h)
                body = self.add(n, "cut", a=body, b=tool)
                if method == "cboreHole":
                    tool = self.add(
                        n,
                        "cylinder",
                        x=x,
                        y=y,
                        z=w.bottom + w.height - recess,
                        r=outer,
                        h=recess + ONE,
                    )
                    body = self.add(n, "cut", a=body, b=tool)
                bores.append(("circle", x, y, outer, outer))
            return Work("solid", body, w.bottom, w.height, stock=w.stock, bores=tuple(bores))
        raise ValueError(f"unsupported CadQuery operation {method} on {mode}")

    def point_list(self, n):
        return tuple(tuple(map(self.scalar, sequence(pair))) for pair in sequence(n))

    def statement(self, s):
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            require(len(s.names) == 1, "expected a single CadQuery import")
            alias = s.names[0]
            if isinstance(s, ast.Import):
                require(alias.name in ("cadquery", "numpy"), "unsupported import")
                kind = "module" if alias.name == "cadquery" else "numpy"
            else:
                require(
                    s.level == 0 and s.module == "cadquery" and alias.name == "Workplane",
                    "unsupported import",
                )
                kind = "constructor"
            key = alias.asname or alias.name
            require(key not in self.names and key != "show_object", "duplicate import")
            self.names[key] = kind
            self.imports.append(dict(alias=key, kind=kind, span=span(s)))
            return
        if isinstance(s, ast.Expr) and isinstance(literal(s.value), str):
            return
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            f = s.value.func
            require(
                isinstance(f, ast.Name) and f.id == "show_object", "only show_object is supported"
            )
            require(
                self.shown is None and len(s.value.args) == 1 and not s.value.keywords,
                "ambiguous display",
            )
            self.shown = self.work(s.value.args[0])
            require(self.shown.mode == "solid", "expected displayed solid")
            return
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Tuple)
        ):
            names = s.targets[0].elts
            values = sequence(s.value)
            require(
                len(names) == len(values) and all(isinstance(k, ast.Name) for k in names),
                "expected flat tuple assignment",
            )
            require(
                not any(isinstance(x, ast.Name) for x in ast.walk(s.value)),
                "tuple values must be constant numbers",
            )
            for key, val in zip(names, values):
                self.scalar(val)
                self.statement(ast.Assign(targets=[key], value=val))
            return
        require(
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name),
            "expected simple assignment",
        )
        key = s.targets[0].id
        require(
            key.isascii() and not key.startswith("_") and key != "show_object",
            "unsupported variable name",
        )
        prev = self.names.get(key)
        n = s.value
        from .contrib import array_points

        array = array_points(self, n)
        if array is not None:
            require(prev is None, "cannot overwrite a name")
            self.names[key] = array
        elif isinstance(n, (ast.List, ast.Tuple)):
            require(prev is None, "cannot overwrite a name")
            self.names[key] = self.point_list(n)
        elif isinstance(n, ast.Call) or (
            isinstance(n, ast.Name) and isinstance(self.names.get(n.id), Work)
        ):
            require(prev is None or isinstance(prev, Work), "cannot overwrite a scalar or import")
            obj = self.work(n)
            self.last_work = obj
            self.names[key] = obj
        else:
            require(prev is None, "cannot overwrite a parameter")
            value = self.scalar(n)
            if not any(isinstance(v, ast.Name) for v in ast.walk(n)):
                value = self.parameter(key, value.value)
                self.parameter_spans[key] = span(n)
            self.names[key] = value

    def finish(self, comments):
        require(self.pending is None, "unfinished profile")
        require(len(self.terminals) == 1, "expected exactly one terminal solid")
        final = next(iter(self.terminals))
        output = self.shown or self.last_work
        require(
            output is not None and output.mode == "solid" and output.body == final,
            "expected a final solid output",
        )
        require(
            self.shown is None or self.shown.body == final,
            "displayed output differs from terminal solid",
        )
        reachable = {final}
        for key, obj in reversed(self.nodes.items()):
            if key in reachable and "a" in obj:
                reachable.update(obj[k] for k in ("a", "b") if k in obj)
        nodes = [
            {k: serialize(v) for k, v in obj.items()}
            for key, obj in self.nodes.items()
            if key in reachable
        ]

        def used(item):
            if isinstance(item, dict):
                for key, v in item.items():
                    if key not in ("id", "op", "a", "b", "selector", "plane", "reason", "type"):
                        yield from used(v)
            elif isinstance(item, (list, tuple)):
                for v in item:
                    yield from used(v)
            elif isinstance(item, str) and item not in ("rect", "circle"):
                yield from (
                    t.id for t in ast.walk(ast.parse(item, mode="eval")) if isinstance(t, ast.Name)
                )

        identifiers = set(used((nodes, self.guards)))
        require(
            not self.fixed_names.intersection(identifiers),
            "parameter drives both fixed topology and editable dimensions",
        )
        frozen = {k: self.params.pop(k) for k in sorted(self.fixed_names)}
        metadata = dict(
            patterns=self.patterns,
            fixed_inputs=frozen,
            imports=self.imports,
            comments=comments,
            calls=self.calls,
            node_spans={k: self.origins[k] for k in self.nodes if k in reachable},
            generated_parameters=self.generated,
            parameter_spans=self.parameter_spans,
            source_executed=False,
            guards=self.guards,
        )
        graph = dict(parameters=self.params, nodes=nodes, final=final, metadata=metadata)
        validate_edits(graph)
        return graph


def emitted_scalar(node, params):
    """Recover only literal, arithmetic and p['name'] expressions from generated code."""
    if type(literal(node)) in (int, float):
        return repr(node.value)
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "p"
        and isinstance(literal(node.slice), str)
        and node.slice.value in params
    ):
        return node.slice.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"({sign}{emitted_scalar(node.operand, params)})"
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left = emitted_scalar(node.left, params)
        right = emitted_scalar(node.right, params)
        return f"({left}{OPS[type(node.op)]}{right})"
    raise ValueError("unsupported generated dimension")


def read_emitted(tree, comments):
    """Invert the project's emitter, then require the full program to round-trip as syntax."""
    from .design import FIELDS, number, resolve

    require(len(tree.body) >= 5, "incomplete emitted script")
    table = tree.body[1].value
    params, param_spans = {}, {}
    for key, value in zip(table.keys, table.values):
        name = literal(key)
        require(isinstance(name, str) and name not in params, "invalid or duplicate parameter")
        raw = value
        sign = 1
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.USub, ast.UAdd)):
            sign = -1 if isinstance(value.op, ast.USub) else 1
            raw = value.operand
        require(type(literal(raw)) in (int, float), "expected numeric parameter literal")
        params[name] = number(sign * raw.value)
        param_spans[name] = span(value)

    nodes, calls, origins = [], [], {}
    for i, statement in enumerate(tree.body[2:-2]):
        require(isinstance(statement, ast.Assign), "expected generated feature assignment")
        call = statement.value
        require(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and not call.keywords,
            "expected generated feature call",
        )
        name = f"s{i}"
        method = call.func.attr
        if method in ("makeBox", "makeCylinder"):
            op = "box" if method == "makeBox" else "cylinder"
            fields = FIELDS[op]
            require(len(call.args) == len(fields) - 2, "wrong primitive arity")
            xyz = sequence(call.args[-1])
            require(len(xyz) == 3, "expected XYZ position")
            values = [emitted_scalar(v, params) for v in xyz + call.args[:-1]]
            nodes.append(dict(id=name, op=op, **dict(zip(fields, values))))
        else:
            require(
                method in ("cut", "fuse")
                and len(call.args) == 1
                and isinstance(call.func.value, ast.Name)
                and isinstance(call.args[0], ast.Name),
                "expected generated Boolean",
            )
            nodes.append(
                dict(
                    id=name,
                    op="cut" if method == "cut" else "union",
                    a=call.func.value.id,
                    b=call.args[0].id,
                )
            )
        origins[name] = span(call)
        calls.append(dict(method=method, span=span(call)))
    metadata = dict(
        dialect="cadbench.solid/1",
        source_executed=False,
        comments=comments,
        imports=[dict(alias="cq", kind="module", span=span(tree.body[0]))],
        calls=calls,
        node_spans=origins,
        parameter_spans=param_spans,
        generated_parameters=[],
    )
    graph = dict(parameters=params, nodes=nodes, final=nodes[-1]["id"], metadata=metadata)
    _, regenerated = resolve(graph)
    expected = ast.parse(regenerated)
    # Permit editing a float to a signed integer in the parameter table. All table
    # entries were checked above. Everything else, including the display guard,
    # import, targets, receivers and selected result, must match the emitter.
    expected.body[1].value = table
    require(ast.dump(expected) == ast.dump(tree), "script differs from canonical generated grammar")
    return graph


def extract(path: Path):
    with Path(path).open("rb") as f:
        header = f.read(12)
        advanced = header == b"CAD_GRAPH = "
        limit = 262144 if advanced else 65536
        raw = header + f.read(limit + 1 - len(header))
    require(len(raw) <= limit, "source exceeds size limit")
    try:
        source = raw.decode("utf-8-sig")
        # Cap tokens before the recursive parser sees deeply nested arithmetic.
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        require(len(tokens) <= (40000 if advanced else 4096), "too many Python tokens")
        tree = ast.parse(source)
        pending = [(tree, 0)]
        count = 0
        while pending:
            n, depth = pending.pop()
            count += 1
            require(
                count <= (24000 if advanced else 2500) and depth <= 80,
                "Python syntax exceeds limits",
            )
            pending.extend((c, depth + 1) for c in ast.iter_child_nodes(n))
        from .advanced import read_emitted as read_advanced

        emitted = read_advanced(tree)
        if emitted is not None:
            return emitted
        comments = [
            dict(line=t.start[0], text=t.string) for t in tokens if t.type == tokenize.COMMENT
        ]
        if (
            len(tree.body) > 1
            and isinstance(tree.body[1], ast.Assign)
            and isinstance(tree.body[1].value, ast.Dict)
        ):
            return read_emitted(tree, comments)
        block_info = {}
        if any(isinstance(s, (ast.For, ast.FunctionDef)) for s in tree.body):
            from .static_blocks import lower

            tree, block_info = lower(tree)
        from .spatial import extract as spatial_extract

        graph = spatial_extract(tree)
        if graph is not None:
            graph.setdefault("metadata", {}).update(
                comments=comments, source_executed=False, **block_info
            )
            return graph
        reader = Reader(tree)
        statements, branch_info = tree.body, {}
        if any(isinstance(s, ast.If) for s in statements):
            from .fixed_branches import specialize

            statements, branch_info = specialize(tree)
        for s in statements:
            try:
                reader.statement(s)
            except ValueError as exc:
                raise ValueError(f"line {s.lineno}: {exc}") from exc
        graph = reader.finish(comments)
        graph["metadata"].update(branch_info, **block_info)
        return graph
    except (SyntaxError, tokenize.TokenError, RecursionError, OverflowError) as exc:
        raise ValueError(f"invalid or excessive CadQuery syntax: {exc}") from exc
