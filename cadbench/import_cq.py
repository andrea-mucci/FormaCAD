"""Translate a deliberately small CadQuery grammar. Never import or run input scripts."""

import ast
from dataclasses import dataclass, replace
import io
import math
from pathlib import Path
import tokenize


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

    def parameter(self, key, value):
        self.params[key] = float(value)
        return Scalar(key, float(value))

    def scalar(self, n):
        if type(literal(n)) in (int, float):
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
            require(
                plane is None or literal(plane) in ("XY", "front"), "only XY workplanes supported"
            )
            result, method = Work(), "Workplane"
        else:
            require(isinstance(f, ast.Attribute), "unsupported function")
            method = f.attr
            result = self.method(self.work(f.value), method, n)
        self.calls.append(dict(method=method, span=span(n)))
        return result

    def method(self, w, method, n):
        mode = w.mode
        if method == "workplane" and mode == "plane":
            (offset,) = arguments(n, "offset", 0)
            return replace(w, bottom=w.bottom + (self.scalar(offset) if offset else ZERO))
        if method == "box" and mode == "plane":
            a, b, c, center = arguments(n, "length width height centered", 3)
            dx, dy, h = map(self.dimension, (a, b, c))
            cx, cy, cz = centered(center, 3)
            x, y = ZERO - dx.half() if cx else ZERO, ZERO - dy.half() if cy else ZERO
            z = w.bottom - h.half() if cz else w.bottom
            body = self.add(n, "box", x=x, y=y, z=z, w=dx, d=dy, h=h)
            return Work("solid", body, z, h)
        if method == "cylinder" and mode == "plane":
            height, radius = arguments(n, "height radius", 2)
            h, r = map(self.dimension, (height, radius))
            z = w.bottom - h.half()
            return Work("solid", self.add(n, "cylinder", x=ZERO, y=ZERO, z=z, r=r, h=h), z, h)
        if method == "circle" and mode in ("plane", "drill", "circle"):
            (radius,) = arguments(n, "radius", 1)
            r = self.dimension(radius)
            if mode == "circle":
                require(
                    not w.body and len(w.profile) == 1 and r.value < w.profile[0].value,
                    "expected outer then inner radius",
                )
            return replace(w, mode="circle", profile=w.profile + (r,))
        if method == "rect" and mode in ("plane", "drill"):
            a, b, center, flag = arguments(n, "xLen yLen centered forConstruction", 2)
            require(all(centered(center, 2)), "only centered rectangles")
            construction = literal(flag) if flag is not None else False
            require(type(construction) is bool, "expected literal construction flag")
            dims = (self.dimension(a), self.dimension(b))
            if construction is True:
                require(mode == "drill", "construction rectangle requires top face")
            return replace(w, mode="corners" if construction else "rect", profile=dims)
        if method in ("extrude", "cutBlind") and mode in ("rect", "circle"):
            (depth,) = arguments(n, "until", 1)
            if method == "extrude":
                require(not w.body, "only standalone positive extrusion")
                h = self.dimension(depth)
                z = w.bottom
            else:
                require(
                    w.body and self.scalar(depth).value < 0, "expected negative top pocket depth"
                )
                h = ZERO - self.scalar(depth)
                z = w.bottom + w.height - h
            a = w.profile[0]
            if mode == "rect":
                b = w.profile[1]
                body = self.add(n, "box", x=ZERO - a.half(), y=ZERO - b.half(), z=z, w=a, d=b, h=h)
            else:
                body = self.add(n, "cylinder", x=ZERO, y=ZERO, z=z, r=a, h=h)
                if len(w.profile) == 2:
                    tool = self.add(n, "cylinder", x=ZERO, y=ZERO, z=z, r=w.profile[1], h=h)
                    body = self.add(n, "cut", a=body, b=tool)
            if w.body:
                return Work("solid", self.add(n, "cut", a=w.body, b=body))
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
            require(
                literal(selector) == ">Z" and w.height is not None, "requires a known top plane"
            )
            return replace(w, mode="top")
        if method == "workplane" and mode == "top":
            arguments(n, "", 0)
            return replace(w, mode="drill")
        if method == "vertices" and mode == "corners":
            arguments(n, "", 0)
            dx, dy = (a.half() for a in w.profile)
            points = tuple((x, y) for x in (ZERO - dx, dx) for y in (ZERO - dy, dy))
            return replace(w, mode="points", points=points)
        if method == "pushPoints" and mode == "drill":
            (pts,) = arguments(n, "pntList", 1)
            points = self.names.get(pts.id) if isinstance(pts, ast.Name) else self.point_list(pts)
            require(isinstance(points, tuple), "expected a point list")
            require(
                1 <= len(points) <= 32 and all(len(p) == 2 for p in points),
                "expected 1–32 XY points",
            )
            return replace(w, mode="points", points=points)
        if method == "rarray" and mode == "drill":
            a, b, nx, ny = arguments(n, "xSpacing ySpacing xCount yCount", 4)
            dx, dy = map(self.scalar, (a, b))
            nx, ny = literal(nx), literal(ny)
            require(
                type(nx) is type(ny) is int and nx > 0 and ny > 0 and nx * ny <= 32,
                "invalid array counts",
            )
            require(dx.value > 0 and dy.value > 0, "expected positive spacing")

            def offsets(d, count):
                return [
                    d.combine("*", Scalar(str(i - (count - 1) / 2), i - (count - 1) / 2))
                    for i in range(count)
                ]

            return replace(
                w,
                mode="points",
                points=tuple((x, y) for x in offsets(dx, nx) for y in offsets(dy, ny)),
            )
        if method == "hole" and mode in ("drill", "points"):
            dia, depth = arguments(n, "diameter depth", 1)
            r = self.dimension(dia).half()
            if depth is None or literal(depth, False) is None:
                z, h = w.bottom - ONE, w.height + ONE + ONE
            else:
                h = self.dimension(depth)
                z = w.bottom + w.height - h
            body = w.body
            for x, y in w.points:
                tool = self.add(n, "cylinder", x=x, y=y, z=z, r=r, h=h)
                body = self.add(n, "cut", a=body, b=tool)
            return Work("solid", body, w.bottom, w.height)
        raise ValueError(f"unsupported CadQuery operation {method} on {mode}")

    def point_list(self, n):
        return tuple(tuple(map(self.scalar, sequence(pair))) for pair in sequence(n))

    def statement(self, s):
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            require(len(s.names) == 1, "expected a single CadQuery import")
            alias = s.names[0]
            if isinstance(s, ast.Import):
                require(alias.name == "cadquery", "unsupported import")
                kind = "module"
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
        if isinstance(n, (ast.List, ast.Tuple)):
            require(prev is None, "cannot overwrite a name")
            self.names[key] = self.point_list(n)
        elif isinstance(n, ast.Call) or (
            isinstance(n, ast.Name) and isinstance(self.names.get(n.id), Work)
        ):
            require(prev is None or isinstance(prev, Work), "cannot overwrite a scalar or import")
            obj = self.work(n)
            require(obj.mode in ("solid", "plane"), "only bind complete solids or empty workplanes")
            self.names[key] = obj
        else:
            require(prev is None, "cannot overwrite a parameter")
            value = self.scalar(n)
            if not any(isinstance(v, ast.Name) for v in ast.walk(n)):
                value = self.parameter(key, value.value)
                self.parameter_spans[key] = span(n)
            self.names[key] = value

    def finish(self, comments):
        require(len(self.terminals) == 1, "expected exactly one terminal solid")
        final = next(iter(self.terminals))
        require(
            self.shown is None or self.shown.body == final,
            "displayed output differs from terminal solid",
        )
        reachable = {final}
        for key, obj in reversed(self.nodes.items()):
            if key in reachable and "a" in obj:
                reachable.update((obj["a"], obj["b"]))
        nodes = [
            {k: v.text if isinstance(v, Scalar) else v for k, v in obj.items()}
            for key, obj in self.nodes.items()
            if key in reachable
        ]
        metadata = dict(
            imports=self.imports,
            comments=comments,
            calls=self.calls,
            node_spans={k: self.origins[k] for k in self.nodes if k in reachable},
            generated_parameters=self.generated,
            parameter_spans=self.parameter_spans,
            source_executed=False,
        )
        return dict(parameters=self.params, nodes=nodes, final=final, metadata=metadata)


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
        raw = f.read(65537)
    require(len(raw) <= 65536, "source exceeds 64 KiB")
    try:
        source = raw.decode("utf-8-sig")
        # Cap tokens before the recursive parser sees deeply nested arithmetic.
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        require(len(tokens) <= 4096, "too many Python tokens")
        tree = ast.parse(source)
        pending = [(tree, 0)]
        count = 0
        while pending:
            n, depth = pending.pop()
            count += 1
            require(count <= 2500 and depth <= 80, "Python syntax exceeds limits")
            pending.extend((c, depth + 1) for c in ast.iter_child_nodes(n))
        comments = [
            dict(line=t.start[0], text=t.string) for t in tokens if t.type == tokenize.COMMENT
        ]
        if (
            len(tree.body) > 1
            and isinstance(tree.body[1], ast.Assign)
            and isinstance(tree.body[1].value, ast.Dict)
        ):
            return read_emitted(tree, comments)
        reader = Reader(tree)
        for s in tree.body:
            try:
                reader.statement(s)
            except ValueError as exc:
                raise ValueError(f"line {s.lineno}: {exc}") from exc
        return reader.finish(comments)
    except (SyntaxError, tokenize.TokenError, RecursionError, OverflowError) as exc:
        raise ValueError(f"invalid or excessive CadQuery syntax: {exc}") from exc
