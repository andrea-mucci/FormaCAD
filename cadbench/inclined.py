"""Top-face workplanes with an offset and a single local X or Y tilt."""

import ast
import math
from .design import expression
from .import_cq import Reader, Work, arguments, literal, sequence, require, span

FIELDS = "width depth thickness dx dy dz tilt pitch_x pitch_y diameter".split()


class TiltReader(Reader):
    def __init__(self, tree):
        super().__init__(tree)
        self.fields = {}
        self.last = None

    def dim(self, k, n):
        if not any(isinstance(x, ast.Name) for x in ast.walk(n)) and k not in self.reserved:
            self.parameter_spans[k] = span(n)
            self.generated.append(k)
            return self.parameter(k, self.scalar(n).value)
        return self.scalar(n)

    def method(self, w, method, n):
        require(
            w.plane == "XY" and (self.last is None or self.last is w),
            "expected an unbranched top-face operation",
        )
        if w.mode == "plane" and method == "box":
            self.fields.update(
                {
                    k: self.dim(k, v)
                    for k, v in zip(FIELDS[:3], arguments(n, "length width height", 3))
                }
            )
            result = Work("stock")
        elif w.mode == "stock" and method == "faces":
            require(literal(arguments(n, "selector", 1)[0]) == ">Z", "expected top face")
            result = Work("top")
        elif w.mode == "top" and method == "workplane":
            (offset,) = arguments(n, "offset", 0)
            self.offset = self.scalar(offset) if offset is not None else None
            result = Work("attached")
        elif w.mode == "attached" and method == "transformed":
            rotate, offset = arguments(n, "rotate offset", 1)
            angles = sequence(rotate)
            require(len(angles) == 3, "expected three rotation components")
            axes = [
                i
                for i, a in enumerate(angles)
                if self.scalar(a).value or any(isinstance(x, ast.Name) for x in ast.walk(a))
            ]
            require(axes in ([0], [1]), "only a single X or Y tilt is supported")
            self.axis = axes[0]
            self.fields["tilt"] = self.dim("tilt", angles[self.axis])
            xyz = sequence(offset) if offset is not None else [None] * 3
            require(len(xyz) == 3, "expected a three-dimensional offset")
            from .import_cq import ZERO

            for k, v in zip(FIELDS[3:6], xyz):
                self.fields[k] = self.dim(k, v) if v is not None else ZERO
            if self.offset is not None:
                self.fields["dz"] = self.fields["dz"] + self.offset
            result = Work("tilted")
        elif w.mode == "tilted" and method == "rect":
            x, y, center, construction = arguments(n, "xLen yLen centered forConstruction", 2)
            require(
                (center is None or literal(center) is True) and literal(construction) is True,
                "expected centred construction rectangle",
            )
            self.fields.update(pitch_x=self.dim("pitch_x", x), pitch_y=self.dim("pitch_y", y))
            result = Work("corners")
        elif w.mode == "corners" and method == "vertices":
            arguments(n, "", 0)
            result = Work("points")
        elif w.mode == "points" and method == "hole":
            self.fields["diameter"] = self.dim("diameter", arguments(n, "diameter", 1)[0])
            result = Work("solid", self.add(n, "inclined", axis=self.axis, **self.fields))
        else:
            raise ValueError("unsupported operation on rotated workplane")
        self.last = result
        return result


def extract(tree):
    reader = TiltReader(tree)
    for s in tree.body:
        reader.statement(s)
    graph = reader.finish([])
    resolve(graph["nodes"][0], graph["parameters"])
    return graph


def resolve(node, params):
    require(
        set(node) == {"id", "op", "axis", *FIELDS}
        and type(node["axis"]) is int
        and node["axis"] in (0, 1),
        "invalid tilted workplane",
    )
    v = {k: expression(node[k], params)[0] for k in FIELDS}
    require(
        all(v[k] > 1e-6 for k in ("width", "depth", "thickness", "pitch_x", "pitch_y", "diameter")),
        "nonpositive dimension",
    )
    require(abs(v["tilt"]) < 90, "expected tilt below 90 degrees")
    return dict(v, axis=node["axis"])


def tools(v):
    w, d, h = (v[k] for k in FIELDS[:3])
    a = math.radians(v["tilt"])
    c, s = math.cos(a), math.sin(a)
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = i * v["pitch_x"] / 2, j * v["pitch_y"] / 2
        if v["axis"] == 0:
            delta, direction = (x, y * c, y * s), (0, s, -c)
        else:
            delta, direction = (x * c, y, -x * s), (-s, 0, -c)
        base = tuple(t + u for t, u in zip((v["dx"], v["dy"], v["dz"] + h / 2), delta))
        yield base, direction, v["diameter"] / 2, math.hypot(w, d, h)


def build(v):
    import cadquery as cq

    result = cq.Workplane("XY").box(*(v[k] for k in FIELDS[:3])).val()
    for base, direction, r, length in tools(v):
        result = result.cut(cq.Solid.makeCylinder(r, length, base, direction))
    return result.clean()
