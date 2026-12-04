"""Lower small literal range loops and pure expression helpers without evaluation."""

import ast
import copy
from .import_cq import require, span, literal

LIMIT = 2500


def budget(node):
    stack = [(node, 0)]
    count = 0
    while stack:
        n, depth = stack.pop()
        count += 1
        require(count <= LIMIT and depth <= 80, "expanded syntax exceeds limits")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(n))
    return count


def numeric(n):
    if isinstance(n, ast.Name):
        return True
    if isinstance(n, ast.Constant):
        return type(n.value) in (int, float)
    if isinstance(n, ast.UnaryOp):
        return isinstance(n.op, (ast.USub, ast.UAdd)) and numeric(n.operand)
    return (
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div))
        and numeric(n.left)
        and numeric(n.right)
    )


def substitute(node, bindings):
    # Charge before copying, including every repeated use of a temporary.
    cost = budget(node)
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in bindings:
            require(isinstance(n.ctx, ast.Load), "cannot reassign substituted name")
            cost += budget(bindings[n.id])
            require(cost <= LIMIT, "expanded syntax exceeds limits")

    class Replace(ast.NodeTransformer):
        def visit_Name(self, n):
            return copy.deepcopy(bindings[n.id]) if n.id in bindings else n

    result = Replace().visit(copy.deepcopy(node))
    budget(result)
    return result


def definition(fn):
    a = fn.args
    require(
        not (
            fn.decorator_list
            or fn.returns
            or getattr(fn, "type_params", [])
            or a.posonlyargs
            or a.kwonlyargs
            or a.vararg
            or a.kwarg
            or a.defaults
            or any(p.annotation for p in a.args)
        ),
        "expected unannotated required helper arguments",
    )
    args = [p.arg for p in a.args]
    require(len(args) == len(set(args)) and len(args) <= 16, "invalid helper arguments")
    body = fn.body
    if isinstance(body[0], ast.Expr) and isinstance(literal(body[0].value), str):
        body = body[1:]
    require(
        body and isinstance(body[-1], ast.Return) and body[-1].value is not None,
        "expected one final return",
    )
    locals_ = {}
    for stmt in body[:-1]:
        require(
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and numeric(stmt.value),
            "expected arithmetic helper temporary",
        )
        key = stmt.targets[0].id
        require(key not in args and key not in locals_, "duplicate helper local")
        locals_[key] = stmt.value
    known = set(args)
    for key, value in locals_.items():
        require(
            all(n.id in known for n in ast.walk(value) if isinstance(n, ast.Name)),
            "helper arithmetic must use its inputs",
        )
        known.add(key)
    return args, locals_, body[-1].value


def lower(tree):
    helpers = {}
    loops = []
    calls = []
    used = set()
    reserved = {"range", "show_object"}
    aliases = {
        x.asname or x.name
        for stmt in tree.body
        if isinstance(stmt, (ast.Import, ast.ImportFrom))
        for x in stmt.names
    }
    stores = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    require("range" not in aliases | stores, "shadowed range")
    indices = {
        n.target.id
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
    }
    require(not indices.intersection(aliases | reserved), "invalid loop index")

    class Inline(ast.NodeTransformer):
        def __init__(self):
            self.active = set()
            self.cost = 0

        def visit_Call(self, node):
            if not isinstance(node.func, ast.Name) or node.func.id not in helpers:
                return self.generic_visit(node)
            name = node.func.id
            require(
                name not in self.active and len(self.active) < 8 and len(calls) < 64,
                "recursive or excessive helper calls",
            )
            args, temps, expr = helpers[name]
            require(len(node.args) <= len(args), "too many helper arguments")
            bound = dict(zip(args, node.args))
            for kw in node.keywords:
                require(kw.arg in args and kw.arg not in bound, "invalid helper keyword")
                bound[kw.arg] = kw.value
            require(
                set(bound) == set(args) and all(numeric(v) for v in bound.values()),
                "expected named or arithmetic arguments",
            )
            for key, value in temps.items():
                bound[key] = substitute(value, bound)
            result = substitute(expr, bound)
            require(
                set(bound)
                <= {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
                | {n.id for v in temps.values() for n in ast.walk(v) if isinstance(n, ast.Name)},
                "unused helper input",
            )
            self.cost += budget(result)
            require(self.cost <= 4 * LIMIT, "excessive helper expansion")
            used.add(name)
            calls.append(dict(name=name, span=span(node)))
            self.active.add(name)
            result = self.visit(result)
            self.active.remove(name)
            return result

    inline = Inline()
    output = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            name = stmt.name
            require(
                name not in helpers and name not in aliases | reserved | stores, "shadowed helper"
            )
            args, temps, expr = definition(stmt)
            # No unbound globals except the imported constructor and earlier helpers.
            require(
                all(
                    n.id in set(args) | set(temps) | aliases | set(helpers)
                    for n in ast.walk(expr)
                    if isinstance(n, ast.Name)
                ),
                "unsupported helper capture",
            )
            helpers[name] = (args, temps, expr)
            continue
        if isinstance(stmt, ast.For):
            it = stmt.iter
            require(
                isinstance(stmt.target, ast.Name)
                and not stmt.orelse
                and isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "range"
                and 1 <= len(it.args) <= 3
                and not it.keywords,
                "expected a literal range",
            )
            require(
                all(isinstance(s, ast.Assign) for s in stmt.body), "loop body must be assignments"
            )
            require(
                all(type(literal(x)) is int and abs(literal(x)) <= 10000 for x in it.args),
                "expected small literal range bounds",
            )
            values = range(*(literal(x) for x in it.args))
            require(1 <= len(values) <= 32, "range must contain 1–32 items")
            loops.append(dict(index=stmt.target.id, values=list(values), span=span(stmt)))
            for value in values:
                for s in stmt.body:
                    output.append(
                        inline.visit(
                            substitute(
                                s,
                                {
                                    stmt.target.id: ast.copy_location(
                                        ast.Constant(value), stmt.target
                                    )
                                },
                            )
                        )
                    )
                budget(ast.Module(body=output, type_ignores=[]))
        else:
            output.append(inline.visit(stmt))
    require(used == set(helpers), "unused helper")
    result = ast.Module(body=output, type_ignores=[])
    budget(result)
    require(
        not any(isinstance(n, ast.Name) and n.id in indices for n in ast.walk(result)),
        "loop index used outside its iteration",
    )
    return result, dict(inlined_calls=calls, expanded_ranges=loops)
