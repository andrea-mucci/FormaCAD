"""Count static package dependencies of the current review commands in a source tree."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def dependencies(root, module):
    path = root.joinpath(*module.split("."))
    package = module if path.is_dir() else module.rpartition(".")[0]
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            yield base
            for item in node.names:
                child = root.joinpath(*base.split("."), item.name)
                if child.with_suffix(".py").is_file() or (child / "__init__.py").is_file():
                    yield base + "." + item.name


def graph(root, commands):
    pending = {"formacad.cli." + value[0] for value in commands.values()}
    edges = {}
    while pending:
        module = pending.pop()
        edges[module] = set(dependencies(root, module))
        for dep in edges[module]:
            if dep == "formacad" or dep.startswith("formacad."):
                parts = dep.split(".")
                pending.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
        pending.difference_update(edges)
    return edges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from formacad.__main__ import COMMANDS

    modules = graph(args.source, COMMANDS)
    print(
        json.dumps(
            dict(
                commands=len(COMMANDS),
                package_modules=len(modules),
                evaluation_modules=sum(m.startswith("formacad.eval") for m in modules),
            )
        )
    )
