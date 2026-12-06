"""Small symbolic transformations for profiles and numeric array translations."""

import ast
from fractions import Fraction

from .import_cq import ZERO, require, sequence, arguments


def linear(text):
    """Exact affine identities prevent inferring symmetry from coincident defaults."""

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return {"": Fraction(str(n.value))}
        if isinstance(n, ast.Name):
            return {n.id: Fraction(1)}
        if isinstance(n, ast.BinOp):
            a, b = walk(n.left), walk(n.right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                sign = -1 if isinstance(n.op, ast.Sub) else 1
                return {k: a.get(k, 0) + sign * b.get(k, 0) for k in a.keys() | b.keys()}
            if isinstance(n.op, ast.Div) and set(b) == {""} and b[""]:
                return {k: v / b[""] for k, v in a.items()}
        raise ValueError("expected affine profile coordinate")

    return {k: v for k, v in walk(ast.parse(text, mode="eval").body).items() if v}


def mirrored(w):
    require(
        len(w.profile) == 4 and [len(p) for p in w.profile] == [2, 2, 4, 2],
        "expected two vertical sides with one arc",
    )
    (x, y), (left, a), (mx, my, right, b), (end, last) = w.profile
    require(
        x == y == left == ZERO
        and end == right
        and not linear(last.text)
        and linear(a.text) == linear(b.text)
        and linear((mx + mx).text) == linear(right.text),
        "expected symmetric half outline on mirror axis",
    )
    ox, oy = w.origin
    left_x, r, m = ox, ox + right, ox + mx
    top, bottom = oy + a, oy - a
    loop = (
        (left_x, top),
        (m, oy + my, r, top),
        (r, bottom),
        (m, oy - my, left_x, bottom),
        (left_x, top),
    )
    return loop, (m, oy)


def centroid(loop):
    if len(loop) != 5 or any(len(p) != 2 for p in loop):
        return ()
    (x, y), b, (u, v), d, end = loop
    if end == (x, y) and (b, d) in [((u, y), (x, v)), ((x, v), (u, y))]:
        return ((x + u).half(), (y + v).half())
    return ()


def array_points(reader, n):
    """Exactly a literal N by 2 numeric array plus one XY vector."""
    if not isinstance(n, ast.BinOp) or not isinstance(n.op, ast.Add):
        return None
    call = n.left
    if not isinstance(call, ast.Call):
        return None
    f = call.func
    require(
        isinstance(f, ast.Attribute)
        and f.attr == "array"
        and isinstance(f.value, ast.Name)
        and reader.names.get(f.value.id) == "numpy",
        "unsupported array expression",
    )
    (rows,) = arguments(call, "object", 1)
    points = reader.point_list(rows)
    delta = list(map(reader.scalar, sequence(n.right)))
    require(
        1 <= len(points) <= 128 and len(delta) == 2 and all(len(p) == 2 for p in points),
        "expected an XY array and translation",
    )
    return tuple(tuple(a + b for a, b in zip(p, delta)) for p in points)
