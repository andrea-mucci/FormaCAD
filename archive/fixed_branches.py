"""Specialize straight-line CadQuery examples with literal configuration switches."""

import ast
from .import_cq import require, literal, span

ALLOWED_CALLS = {
    "Workplane",
    "box",
    "faces",
    "shell",
    "workplane",
    "rarray",
    "circle",
    "extrude",
    "cut",
    "union",
    "translate",
    "cylinder",
    "hole",
    "pushPoints",
    "rect",
    "edges",
    "fillet",
    "chamfer",
    "center",
    "polyline",
    "close",
    "vLine",
    "threePointArc",
    "mirrorX",
}


def specialize(tree):
    controls = {
        n.id
        for stmt in ast.walk(tree)
        if isinstance(stmt, ast.If)
        for n in ast.walk(stmt.test)
        if isinstance(n, ast.Name)
    }
    fixed = {}
    decisions = []
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Call):
            f = stmt.func
            require(
                (isinstance(f, ast.Attribute) and f.attr in ALLOWED_CALLS)
                or (isinstance(f, ast.Name) and f.id == "show_object"),
                "unsupported call in conditional program",
            )
        if isinstance(stmt, ast.stmt):
            require(
                isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.If, ast.Expr)),
                "unsupported conditional statement",
            )

    def condition(n):
        if isinstance(n, ast.Name) and type(fixed.get(n.id)) is bool:
            return fixed[n.id]
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            return all([condition(x) for x in n.values])
        if (
            isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and isinstance(n.ops[0], ast.Gt)
            and isinstance(n.left, ast.Name)
        ):
            a, b = fixed.get(n.left.id), literal(n.comparators[0])
            require(type(a) is int and type(b) is int, "expected fixed integer switch")
            return a > b
        raise ValueError("unsupported branch condition")

    class Substitute(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id not in controls:
                return n
            require(isinstance(n.ctx, ast.Load) and n.id in fixed, "unbound or reassigned switch")
            return ast.copy_location(ast.Constant(fixed[n.id]), n)

    def select(statements, top):
        out = []
        for s in statements:
            if isinstance(s, ast.If):
                chosen = condition(s.test)
                decisions.append(dict(span=span(s.test), taken=chosen))
                out.extend(select(s.body if chosen else s.orelse, False))
            elif (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id in controls
            ):
                key = s.targets[0].id
                require(
                    top and key not in fixed and type(literal(s.value)) in (int, bool),
                    "expected unique literal switch",
                )
                fixed[key] = literal(s.value)
            else:
                out.append(Substitute().visit(s))
        return out

    result = select(tree.body, True)
    return result, dict(fixed_switches=fixed, selected_branches=decisions)
