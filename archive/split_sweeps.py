"""Separate independent named sweep solids without executing a multi-output program."""

import argparse
import ast
import copy
import hashlib
from pathlib import Path

from .design import expression
from .fixtures import write_json, write_rows
from .import_cq import require, sequence
from .sweeps import extract


def split(raw):
    require(len(raw) <= 65536, "oversized sweep source")
    tree = ast.parse(raw)
    require(len(list(ast.walk(tree))) <= 2500, "oversized sweep tree")
    require(
        tree.body
        and isinstance(tree.body[0], ast.Import)
        and len(tree.body[0].names) == 1
        and tree.body[0].names[0].name == "cadquery",
        "expected CadQuery import",
    )
    alias = tree.body[0].names[0].asname or "cadquery"
    definitions = {}
    used = set()
    parts = []
    displays = set()
    for stmt in tree.body[1:]:
        if isinstance(stmt, ast.Assign):
            require(
                len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name),
                "expected one named assignment",
            )
            name = stmt.targets[0].id
            require(name not in (alias, "section_scale", "show_object"), "reserved identifier")
            deps = set()
            for n in ast.walk(stmt.value):
                if isinstance(n, ast.Name) and n.id != alias:
                    require(n.id in definitions, "unbound dependency")
                    deps.update(definitions[n.id])
            definitions[name] = deps | {stmt}
            continue
        require(
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call), "unsupported statement"
        )
        c = stmt.value
        require(
            isinstance(c.func, ast.Name)
            and c.func.id == "show_object"
            and len(c.args) == 1
            and not c.keywords,
            "expected one displayed sweep",
        )
        target = c.args[0]
        translation = [0.0, 0.0, 0.0]
        if isinstance(target, ast.Call):
            require(
                isinstance(target.func, ast.Attribute)
                and target.func.attr == "translate"
                and len(target.args) == 1
                and not target.keywords,
                "expected literal display translation",
            )
            translation = [expression(ast.unparse(x), {})[0] for x in sequence(target.args[0])]
            require(len(translation) == 3, "expected three translation coordinates")
            target = target.func.value
        require(
            isinstance(target, ast.Name) and target.id in definitions and target.id not in displays,
            "missing or repeated displayed variable",
        )
        name = target.id
        displays.add(name)
        used.update(definitions[name])
        statements = copy.deepcopy(
            sorted(definitions[name], key=lambda s: (s.lineno, s.col_offset))
        )
        original = ast.Module([tree.body[0], *statements], [])
        require(extract(original) is not None, "expected one supported sweep for each output")
        for call in ast.walk(statements[-1]):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in ("circle", "rect")
            ):
                for arg in [*call.keywords]:
                    arg.value = ast.BinOp(
                        arg.value, ast.Mult(), ast.Name("section_scale", ast.Load())
                    )
                call.args = [
                    ast.BinOp(a, ast.Mult(), ast.Name("section_scale", ast.Load()))
                    for a in call.args
                ]
        original.body.insert(1, ast.parse("section_scale=1").body[0])
        program = ast.unparse(ast.fix_missing_locations(original))
        require(extract(ast.parse(program)) is not None, "invalid derived sweep")
        parts.append((name, translation, program))
    require(
        parts and used == {s for s in tree.body if isinstance(s, ast.Assign)},
        "missing displays or unaccounted assignments",
    )
    return parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with a.source.open("rb") as f:
        raw = f.read(65537)
    parts = split(raw)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (name, shift, program) in enumerate(parts):
        path = a.output / f"part-{i:03d}.py"
        path.write_text(program + "\n")
        rows.append(dict(source=path.name, output=name, display_translation_mm=shift))
    write_rows(a.output / "manifest.jsonl", [dict(source=r["source"]) for r in rows])
    write_json(
        a.output / "parts.json",
        dict(
            source_sha256=hashlib.sha256(raw).hexdigest(),
            outputs=rows,
            scope="Original construction frames. Display translations recorded separately. Added section_scale control defaults to 1. No reference checks or training approval.",
        ),
    )


if __name__ == "__main__":
    main()
