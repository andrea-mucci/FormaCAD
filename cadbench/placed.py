"""Named CadQuery instances with shared parameters and rigid display transforms."""

import ast
import copy
import math
from .import_cq import Reader, require, sequence, Work
from .design import expression, resolve


def transform(node):
    from OCP.gp import gp_Trsf, gp_Pnt, gp_Dir, gp_Ax1, gp_Vec

    def scalar(n):
        v = expression(ast.unparse(n), {})[0]
        require(math.isfinite(v), "nonfinite placement")
        return v

    def vector(n):
        v = list(map(scalar, sequence(n)))
        require(len(v) == 3, "expected three coordinates")
        return v

    combined = gp_Trsf()
    while isinstance(node, ast.Call):
        require(isinstance(node.func, ast.Attribute) and not node.keywords, "unsupported placement")
        step = gp_Trsf()
        if node.func.attr == "translate" and len(node.args) == 1:
            step.SetTranslation(gp_Vec(*vector(node.args[0])))
        elif node.func.attr == "rotate" and len(node.args) == 3:
            a, b = map(vector, node.args[:2])
            delta = [y - x for x, y in zip(a, b)]
            require(math.hypot(*delta) > 1e-10, "zero rotation axis")
            step.SetRotation(gp_Ax1(gp_Pnt(*a), gp_Dir(*delta)), math.radians(scalar(node.args[2])))
        else:
            raise ValueError("expected rigid display transform")
        combined.Multiply(step)
        node = node.func.value
    require(isinstance(node, ast.Name), "display a named component")
    t, q = combined.TranslationPart(), combined.GetRotation()
    return node.id, [t.X(), t.Y(), t.Z()], [q.X(), q.Y(), q.Z(), q.W()]


def extract(tree):
    from .scenes import instance

    reader = Reader(tree)
    shown = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            c = stmt.value
            require(
                isinstance(c.func, ast.Name)
                and c.func.id == "show_object"
                and len(c.args) == 1
                and not c.keywords,
                "unexpected display call",
            )
            name, t, q = transform(c.args[0])
            obj = reader.names.get(name)
            require(isinstance(obj, Work) and obj.mode == "solid", "unknown displayed part")
            shown.append((name, obj, t, q))
        else:
            reader.statement(stmt)
    require(
        2 <= len(shown) <= 64 and {o.body for _, o, _, _ in shown} == reader.terminals,
        "display every terminal part",
    )
    parts = []
    nodes = {}
    for i, (name, obj, t, q) in enumerate(shown):
        copy_reader = copy.deepcopy(reader)
        copy_reader.shown = obj
        copy_reader.terminals = {obj.body}
        graph = copy_reader.finish([])
        resolve(graph)
        nodes.update({n["id"]: n for n in graph["nodes"]})
        parts.append(instance(f"{name}_{i + 1}", "placed", t, q, target=obj.body))
    return dict(
        kind="placed",
        parts=parts,
        graph=dict(
            parameters=graph["parameters"],
            nodes=[nodes[k] for k in reader.nodes if k in nodes],
            final=graph["final"],
            metadata=graph["metadata"],
        ),
    )
